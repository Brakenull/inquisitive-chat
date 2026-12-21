"""Daily job: scrape the help center, upload only new or changed articles, log the counts.

    python main.py          # needs GEMINI_API_KEY, FILE_SEARCH_STORE_NAME, DATABASE_URL

The change key is the SHA-256 of each article's Markdown. Postgres (state.py) remembers
the hash and Gemini document of every article, because the cron container has no disk.

Each article is reconciled against both the table and the store:
- The row's document is current (same hash, still in the store): skipped.
- No row (or the row's hash matches but its document is gone): a store document whose
  content_hash metadata matches is adopted: skipped, nothing uploaded. This fills an
  empty table from documents uploaded earlier, and recovers a new article whose upload
  succeeded but whose row write failed.
- Otherwise the article is uploaded: added, or updated if it had a row. A row whose
  hash differs is always re-uploaded, even if the store holds a matching copy.
Then the row is written, and only after that are the article's other documents deleted
(old versions, orphans, duplicates). Uploading before deleting means the chat never
loses an article mid-run, and a failed delete is retried next run because the leftover
document no longer matches the row.

Articles that left the help center are removed from the store and the table, unless the
scrape looks incomplete (MAX_ARTICLES set, or far fewer articles than known).

Exit code: 0, or 1 if setup fails (env, database, Gemini auth, scrape) or more than
FAIL_RATE_LIMIT of the articles fail. One failing article never stops the run.
"""

from __future__ import annotations

import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone

from google import genai
from google.genai import types

import scraper
from state import Row, State
from uploader import (
    UPLOAD_WORKERS,
    _metadata_value,
    content_hash,
    delete_document,
    documents_by_article,
    ensure_store,
    make_client,
    upload_markdown,
)

log = logging.getLogger(__name__)

FAIL_RATE_LIMIT = 0.2  # exit 1 when more than this share of articles fail
PRUNE_MIN_RATIO = 0.5  # skip removals when a scrape returns less than this share of known articles


@dataclass(frozen=True)
class Article:
    id: int
    filename: str
    markdown: str
    updated_at: str

    @property
    def digest(self) -> str:
        return content_hash(self.markdown)


def scrape_articles(limit: int | None = None) -> list[Article]:
    """All published articles as Markdown, exactly as scraper.py would write them."""
    return [
        Article(
            id=int(raw["id"]),
            filename=scraper.filename_for(raw),
            markdown=scraper.article_to_markdown(raw),
            updated_at=raw.get("updated_at") or "",
        )
        for raw in scraper.fetch_articles(limit=limit)
    ]


def sync_article(
    client: genai.Client,
    store_name: str,
    state: State,
    article: Article,
    row: Row | None,
    docs: list[types.Document],
) -> str:
    """Bring one article up to date. Returns "added", "updated" or "skipped"."""
    digest = article.digest
    usable = [d for d in docs if d.state != types.DocumentState.STATE_FAILED]
    if row and row.content_hash == digest and row.document_name in {d.name for d in usable}:
        keep = row.document_name
    elif row is None or row.content_hash == digest:
        # Adopt a matching document already in the store. Never when the row's hash
        # differs: the table says the article changed, so it is uploaded again.
        keep = next((d.name for d in usable if _metadata_value(d, "content_hash") == digest), None)
    else:
        keep = None

    if keep is None:  # 1. upload first
        keep = upload_markdown(client, store_name, article.id, article.filename, article.markdown)
        outcome = "updated" if row else "added"
    else:
        outcome = "skipped"

    current = Row(article.id, digest, article.updated_at, keep)
    if row != current:  # 2. then write the row
        state.upsert(current)

    stale = {d.name for d in docs} | ({row.document_name} if row and row.document_name else set())
    for name in sorted(stale - {keep}):  # 3. then drop old versions and orphans
        delete_document(client, name)
    return outcome


def remove_article(client: genai.Client, state: State, article_id: int, row: Row | None, docs: list[types.Document]) -> None:
    names = {d.name for d in docs} | ({row.document_name} if row and row.document_name else set())
    for name in sorted(names):
        delete_document(client, name)
    if row:
        state.delete(article_id)


def run(
    client: genai.Client,
    store_name: str,
    state: State,
    articles: list[Article],
    prune: bool = True,
    workers: int = UPLOAD_WORKERS,
) -> dict[str, int]:
    """Sync the store and the table with `articles`. Raises only if setup reads fail."""
    rows = state.load()
    store_docs = documents_by_article(client, store_name)
    counts = {"added": 0, "updated": 0, "skipped": 0, "failed": 0, "removed": 0}
    unchanged: list[int] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                sync_article, client, store_name, state, a, rows.get(a.id), store_docs.get(str(a.id), [])
            ): a
            for a in articles
        }
        for future in as_completed(futures):
            article = futures[future]
            try:
                outcome = future.result()
            except Exception as exc:
                log.error("failed %s: %s", article.filename, exc)
                outcome = "failed"
            counts[outcome] += 1
            if outcome == "skipped" and article.id in rows:
                unchanged.append(article.id)
            elif outcome != "skipped":
                log.info("%s %s", outcome, article.filename)

    state.touch(unchanged)

    seen = {a.id for a in articles}
    known = set(rows) | {int(k) for k in store_docs if k.isdigit()}
    gone = sorted(known - seen)
    if gone and not prune:
        log.info("not removing %d unseen articles: partial scrape (MAX_ARTICLES)", len(gone))
    elif gone and len(seen) < PRUNE_MIN_RATIO * len(known):
        log.warning("not removing %d unseen articles: scrape returned %d of %d known", len(gone), len(seen), len(known))
    elif gone:
        for article_id in gone:
            try:
                remove_article(client, state, article_id, rows.get(article_id), store_docs.get(str(article_id), []))
                counts["removed"] += 1
                log.info("removed article %d (no longer in the help center)", article_id)
            except Exception as exc:
                log.error("failed to remove article %d: %s", article_id, exc)
                counts["failed"] += 1
    return counts


def summary(counts: dict[str, int]) -> str:
    return "added={added} updated={updated} skipped={skipped} failed={failed}".format(**counts)


def exit_code(counts: dict[str, int], total: int) -> int:
    return 1 if counts["failed"] and counts["failed"] > FAIL_RATE_LIMIT * max(total, 1) else 0


def main() -> int:
    from dotenv import load_dotenv

    load_dotenv()
    # stdout: Railway shows stderr lines as errors.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    started_at = datetime.now(timezone.utc)
    limit = int(os.environ["MAX_ARTICLES"]) if os.environ.get("MAX_ARTICLES") else None

    try:
        database_url = os.environ.get("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is not set")
        if not database_url.startswith(("postgresql://", "postgres://")):
            # Checked here because psycopg's parse error quotes the value, password included.
            raise RuntimeError(
                "DATABASE_URL must be a URL starting with postgresql:// "
                "(on Railway: ${{Postgres.DATABASE_URL}}, no quotes)"
            )
        state = State.connect(database_url)
    except Exception as exc:
        log.error("setup failed (database): %s", exc)
        return 1

    with state:  # closes the connection before exit
        try:
            client = make_client()
            store_name = ensure_store(client, os.environ.get("FILE_SEARCH_STORE_NAME"))
            articles = scrape_articles(limit)
            if not articles:
                raise RuntimeError("the scrape returned no articles")
            log.info("scraped %d articles", len(articles))
            counts = run(client, store_name, state, articles, prune=limit is None)
        except Exception as exc:
            log.error("setup failed: %s", exc)
            return 1
        try:
            state.record_run(started_at, counts)
        except Exception as exc:
            log.warning("could not record the run: %s", exc)

    log.info(summary(counts))
    return exit_code(counts, len(articles))


if __name__ == "__main__":
    sys.exit(main())
