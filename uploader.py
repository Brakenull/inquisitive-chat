"""Gemini File Search store helpers, plus a CLI that uploads data/*.md.

    python scraper.py       # writes data/*.md
    python uploader.py      # uploads new/changed files, skips the rest

Every document carries article_id, article_url, updated_at and content_hash as custom
metadata, so the store itself says what it holds and re-running never duplicates files.

Chunking: 450 tokens with 60 overlap. Help articles are short and step-based, so small
chunks keep one procedure together, and the overlap avoids splitting a step from its
heading. The API does not return chunk counts, so the logged count is an estimate.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from google import genai
from google.genai import errors, types

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
STORE_DISPLAY_NAME = "help-center-articles"
MAX_TOKENS_PER_CHUNK = 450
MAX_OVERLAP_TOKENS = 60
CHARS_PER_TOKEN = 4  # rule of thumb for English, used only for the chunk estimate
HTTP_TIMEOUT_MS = 60_000
POLL_INTERVAL = 2.0
POLL_TIMEOUT = 300.0
UPLOAD_WORKERS = 4


def make_client() -> genai.Client:
    """Client that retries 429 and 5xx with backoff. Raises if GEMINI_API_KEY is missing."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=HTTP_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=5),
        ),
    )


def ensure_store(client: genai.Client, store_name: str | None = None) -> str:
    """Return the store's resource name, creating the store only if there is none.

    Without `store_name`, a store with our display name is reused, so forgetting to save
    the name in .env does not create a second store.
    """
    if store_name:
        return client.file_search_stores.get(name=store_name).name
    for store in client.file_search_stores.list():
        if store.display_name == STORE_DISPLAY_NAME:
            log.info("reusing store; set FILE_SEARCH_STORE_NAME=%s", store.name)
            return store.name
    store = client.file_search_stores.create(config={"display_name": STORE_DISPLAY_NAME})
    log.info("created store; set FILE_SEARCH_STORE_NAME=%s", store.name)
    return store.name


def content_hash(markdown: str) -> str:
    return hashlib.sha256(markdown.encode("utf-8")).hexdigest()


def estimate_chunks(markdown: str) -> int:
    """Estimated chunk count for the configured chunk size and overlap."""
    tokens = math.ceil(len(markdown) / CHARS_PER_TOKEN)
    if tokens <= MAX_TOKENS_PER_CHUNK:
        return 1
    step = MAX_TOKENS_PER_CHUNK - MAX_OVERLAP_TOKENS
    return math.ceil((tokens - MAX_OVERLAP_TOKENS) / step)


def _header_value(markdown: str, label: str) -> str:
    match = re.search(rf"^{re.escape(label)}: (.+)$", markdown, re.MULTILINE)
    return match.group(1).strip() if match else ""


def build_metadata(article_id: int | str, markdown: str) -> list[dict]:
    """Custom metadata for one article, read from the header scraper.py writes."""
    values = {
        "article_id": str(article_id),
        "article_url": _header_value(markdown, "Article URL"),
        "updated_at": _header_value(markdown, "Updated"),
        "content_hash": content_hash(markdown),
    }
    return [{"key": key, "string_value": value} for key, value in values.items() if value]


def upload_markdown(
    client: genai.Client, store_name: str, article_id: int | str, filename: str, markdown: str
) -> str:
    """Upload one article, wait until it is indexed, and return its document name."""
    operation = client.file_search_stores.upload_to_file_search_store(
        file_search_store_name=store_name,
        file=io.BytesIO(markdown.encode("utf-8")),
        config={
            "display_name": filename,
            "mime_type": "text/markdown",
            "custom_metadata": build_metadata(article_id, markdown),
            "chunking_config": {
                "white_space_config": {
                    "max_tokens_per_chunk": MAX_TOKENS_PER_CHUNK,
                    "max_overlap_tokens": MAX_OVERLAP_TOKENS,
                }
            },
        },
    )
    deadline = time.monotonic() + POLL_TIMEOUT
    while not operation.done:
        if time.monotonic() > deadline:
            raise TimeoutError(f"{filename}: indexing not finished after {POLL_TIMEOUT:.0f}s")
        time.sleep(POLL_INTERVAL)
        operation = client.operations.get(operation)
    if operation.error:
        raise RuntimeError(f"{filename}: indexing failed: {operation.error}")
    if not operation.response or not operation.response.document_name:
        raise RuntimeError(f"{filename}: upload returned no document name")
    return operation.response.document_name


def delete_document(client: genai.Client, document_name: str) -> None:
    """Delete a document and its chunks. One that is already gone counts as deleted."""
    try:
        client.file_search_stores.documents.delete(name=document_name, config={"force": True})
    except errors.ClientError as exc:
        if exc.code != 404:
            raise


def documents_by_article(client: genai.Client, store_name: str) -> dict[str, list[types.Document]]:
    """All documents in the store, grouped by their article_id metadata."""
    grouped: dict[str, list[types.Document]] = defaultdict(list)
    for doc in client.file_search_stores.documents.list(parent=store_name, config={"page_size": 20}):
        article_id = _metadata_value(doc, "article_id")
        if article_id:
            grouped[article_id].append(doc)
    return dict(grouped)


def _metadata_value(doc: types.Document, key: str) -> str | None:
    return next((m.string_value for m in doc.custom_metadata or [] if m.key == key), None)


def sync_file(client: genai.Client, store_name: str, path: Path, existing: list[types.Document]) -> tuple[str, int]:
    """Bring one file's documents up to date. Returns (outcome, estimated chunks)."""
    markdown = path.read_text(encoding="utf-8")
    digest = content_hash(markdown)
    current = next(
        (
            doc
            for doc in existing
            if _metadata_value(doc, "content_hash") == digest and doc.state != types.DocumentState.STATE_FAILED
        ),
        None,
    )
    # Old versions, failed documents and duplicates.
    for doc in existing:
        if doc is not current:
            delete_document(client, doc.name)
    if current:
        return "skipped", 0
    upload_markdown(client, store_name, path.name.split("-", 1)[0], path.name, markdown)
    return ("updated" if existing else "added"), estimate_chunks(markdown)


def upload_directory(
    client: genai.Client, store_name: str, data_dir: Path = DATA_DIR, limit: int | None = None
) -> dict[str, int]:
    """Upload every new or changed .md file. One failing file does not stop the others."""
    paths = sorted(data_dir.glob("*.md"))[:limit]
    existing = documents_by_article(client, store_name)
    counts = {"added": 0, "updated": 0, "skipped": 0, "failed": 0, "chunks": 0}
    with ThreadPoolExecutor(max_workers=UPLOAD_WORKERS) as pool:
        futures = {
            pool.submit(sync_file, client, store_name, path, existing.get(path.name.split("-", 1)[0], [])): path
            for path in paths
        }
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                outcome, chunks = future.result()
            except Exception as exc:
                log.error("failed %s: %s", futures[future].name, exc)
                outcome, chunks = "failed", 0
            counts[outcome] += 1
            counts["chunks"] += chunks
            if done % 25 == 0:
                log.info("progress %d/%d", done, len(paths))
    return counts


def main() -> int:
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request otherwise
    limit = int(os.environ["MAX_ARTICLES"]) if os.environ.get("MAX_ARTICLES") else None
    if not any(DATA_DIR.glob("*.md")):
        log.error("no .md files in %s; run python scraper.py first", DATA_DIR)
        return 1
    try:
        client = make_client()
        store_name = ensure_store(client, os.environ.get("FILE_SEARCH_STORE_NAME"))
        counts = upload_directory(client, store_name, limit=limit)
    except Exception as exc:
        log.error("upload setup failed: %s", exc)
        return 1
    log.info(
        "files uploaded=%d (added=%d updated=%d) skipped=%d failed=%d, chunks embedded=~%d (estimate)",
        counts["added"] + counts["updated"],
        counts["added"],
        counts["updated"],
        counts["skipped"],
        counts["failed"],
        counts["chunks"],
    )
    store = client.file_search_stores.get(name=store_name)
    log.info(
        "store %s: active=%s pending=%s failed=%s",
        store_name,
        store.active_documents_count or 0,
        store.pending_documents_count or 0,
        store.failed_documents_count or 0,
    )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
