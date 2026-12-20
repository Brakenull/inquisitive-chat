"""Fetch help-center articles from the Zendesk API and convert them to clean Markdown.

Run directly to write data/<id>-<slug>.md files:

    python scraper.py            # all articles
    MAX_ARTICLES=40 python scraper.py

Cleaning decisions (see README):
- Root-relative and protocol-relative URLs are rewritten to absolute ones, so links
  still work once the Markdown is detached from the help-center site.
- In-page anchor links (href="#...") are unwrapped to plain text: they point at
  sections of the page, which mean nothing in a retrieved chunk.
- Images are dropped (screenshots with filename or empty alt text add noise and
  no retrievable meaning); embedded videos become a plain link.
- One-column "NOTE"/"TIP" callout tables become blockquotes; real tables stay tables.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Iterator
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup, Tag
from markdownify import ATX, markdownify
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)

BASE_URL = "https://support.optisigns.com"
ARTICLES_URL = f"{BASE_URL}/api/v2/help_center/en-us/articles.json?per_page=100"
DATA_DIR = Path(__file__).parent / "data"
TIMEOUT = 30

# Tags whose content is never article text.
DROP_TAGS = ["script", "style", "noscript", "img", "svg", "button", "form", "input", "colgroup"]
# Inline/structural tags that are removed when they hold no text and no media.
EMPTY_REMOVABLE = ["p", "span", "strong", "b", "em", "i", "u", "div", "li", "font", "a",
                   "h1", "h2", "h3", "h4", "h5", "h6"]


def make_session() -> requests.Session:
    """Session that retries connection errors, 429 and 5xx with backoff (honours Retry-After)."""
    retry = Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "help-center-scraper/1.0"
    return session


def fetch_articles(session: requests.Session | None = None, limit: int | None = None) -> Iterator[dict]:
    """Yield published articles, following next_page until done or `limit` is reached."""
    session = session or make_session()
    url: str | None = ARTICLES_URL
    count = 0
    while url:
        resp = session.get(url, timeout=TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
        for article in payload.get("articles", []):
            if article.get("draft"):
                continue
            yield article
            count += 1
            if limit is not None and count >= limit:
                return
        url = payload.get("next_page")


def _absolute(url: str, page_url: str) -> str:
    if url.startswith("//"):
        return "https:" + url
    if url.startswith(("http://", "https://", "mailto:", "tel:")):
        return url
    return urljoin(page_url, url)


def _is_empty(tag: Tag) -> bool:
    if tag.find(["iframe", "video", "br", "table", "pre", "code"]):
        return False
    return not tag.get_text(strip=True).replace("\xa0", "")


def _callout_to_blockquote(table: Tag, soup: BeautifulSoup) -> None:
    """Turn a one-column table (Zendesk NOTE/TIP box) into a blockquote."""
    quote = soup.new_tag("blockquote")
    for row in table.find_all("tr"):
        cell = row.find(["td", "th"])
        if cell is None or _is_empty(cell):
            continue
        para = soup.new_tag("p")
        for child in list(cell.children):
            para.append(child.extract())
        quote.append(para)
    (table.find_parent("figure") or table).replace_with(quote)


def clean_html(html: str, page_url: str) -> BeautifulSoup:
    soup = BeautifulSoup(html or "", "html.parser")

    for tag in soup.find_all(DROP_TAGS):
        tag.decompose()
    for hr in soup.find_all("hr"):
        hr.decompose()

    # Embedded media -> plain link so the reference survives.
    for media in soup.find_all(["iframe", "video"]):
        src = media.get("src")
        if not src:
            media.decompose()
            continue
        link = soup.new_tag("a", href=_absolute(src, page_url))
        link.string = "Video" if media.name == "video" or "youtube" in src else "Embedded content"
        para = soup.new_tag("p")
        para.append(link)
        media.replace_with(para)

    for a in soup.find_all("a"):
        href = (a.get("href") or "").strip()
        if not href or href.startswith("#"):
            # Named anchors (<a name=...>) and in-page TOC links.
            a.unwrap()
            continue
        a.attrs = {"href": _absolute(href, page_url)}

    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if rows and all(len(r.find_all(["td", "th"], recursive=False)) <= 1 for r in rows):
            _callout_to_blockquote(table, soup)

    # Single title per file: the body's own h1s become h2s.
    for h1 in soup.find_all("h1"):
        h1.name = "h2"

    # Remove empty wrappers, innermost first, so emptied parents go too.
    for tag in reversed(soup.find_all(EMPTY_REMOVABLE)):
        if tag.parent is not None and _is_empty(tag):
            tag.decompose()

    # Styling attributes are noise; keep only what markdownify needs.
    for tag in soup.find_all(True):
        keep = {k: v for k, v in tag.attrs.items() if k in ("href", "class") and tag.name in ("a", "code")}
        tag.attrs = keep

    return soup


def _code_language(el: Tag) -> str:
    code = el.find("code") if el.name == "pre" else el
    for cls in (code.get("class") or []) if code else []:
        if cls.startswith("language-") and cls != "language-auto":
            return cls.removeprefix("language-")
    return ""


def html_to_markdown(html: str, page_url: str = BASE_URL) -> str:
    soup = clean_html(html, page_url)
    md = markdownify(
        str(soup),
        heading_style=ATX,
        bullets="-",
        code_language_callback=_code_language,
        strip=["span", "font", "u", "div", "figure"],
        table_infer_header=True,
    )
    md = md.replace("\xa0", " ")
    md = re.sub(r"[ \t]+\n", "\n", md)       # trailing whitespace
    md = re.sub(r"\n{3,}", "\n\n", md)       # blank-line runs
    return md.strip() + "\n"


def article_to_markdown(article: dict) -> str:
    title = (article.get("title") or "").strip()
    body = html_to_markdown(article.get("body") or "", article["html_url"])
    return (
        f"# {title}\n\n"
        f"Article URL: {article['html_url']}\n"
        f"Updated: {article.get('updated_at', '')}\n\n"
        f"{body}"
    )


def slugify(text: str, max_len: int = 80) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "article"


def filename_for(article: dict) -> str:
    return f"{article['id']}-{slugify(article.get('title') or '')}.md"


def scrape(out_dir: Path = DATA_DIR, limit: int | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for article in fetch_articles(limit=limit):
        path = out_dir / filename_for(article)
        path.write_text(article_to_markdown(article), encoding="utf-8")
        written.append(path)
    log.info("wrote %d markdown files to %s", len(written), out_dir)
    return written


def main() -> int:
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    limit = int(os.environ["MAX_ARTICLES"]) if os.environ.get("MAX_ARTICLES") else None
    try:
        scrape(limit=limit)
    except requests.RequestException as exc:
        log.error("scrape failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
