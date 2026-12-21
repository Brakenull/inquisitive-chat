"""OptiBot: answers questions from the File Search store, with cited article URLs.

    uvicorn app:app --reload             # chat server: POST /chat, GET /health, UI at /
    python app.py                        # sanity check: a sample and an off-topic question
    python app.py "How do I ...?"        # ask one question
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

from uploader import make_client

load_dotenv()  # uvicorn imports this module directly; real env vars take precedence
log = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.8-flash"
MAX_SOURCES = 3
NO_ANSWER = "Sorry, I couldn't generate an answer. Please try rephrasing your question."

# Required wording: do not edit.
SYSTEM_PROMPT = """\
You are OptiBot, the customer-support bot for OptiSigns.com.
• Tone: helpful, factual, concise.
• Only answer using the uploaded docs.
• Max 5 bullet points; else link to the doc.
• Cite up to 3 "Article URL:" lines per reply."""

ARTICLE_URL = re.compile(r"https?://support\.optisigns\.com/hc/[\w-]+/articles/(\d+)[\w%-]*")


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    return make_client()


def ask(question: str, client: genai.Client | None = None) -> dict:
    """Answer from the store. Returns {"answer": str, "sources": [url, ...]}."""
    store_name = os.environ.get("FILE_SEARCH_STORE_NAME")
    if not store_name:
        raise RuntimeError("FILE_SEARCH_STORE_NAME is not set")
    response = (client or get_client()).models.generate_content(
        model=os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[types.Tool(file_search=types.FileSearch(file_search_store_names=[store_name]))],
        ),
    )
    answer = (response.text or "").strip()
    if not answer:
        log.warning("empty answer, finish_reason=%s", _finish_reason(response))
        return {"answer": NO_ANSWER, "sources": []}
    metadata = response.candidates[0].grounding_metadata
    return {"answer": answer, "sources": extract_sources(answer, metadata)}


def _finish_reason(response: types.GenerateContentResponse) -> object:
    return response.candidates[0].finish_reason if response.candidates else "no candidates"


def _chunk_url(chunk: types.GroundingChunk) -> str | None:
    """Article URL of a retrieved chunk, from the metadata uploader.py attaches."""
    context = chunk.retrieved_context
    for item in (context.custom_metadata if context else None) or []:
        if item.key == "article_url":
            return item.string_value
    # Only an article's first chunk contains its "Article URL:" line.
    match = re.search(r"^Article URL: (\S+)", (context.text if context else None) or "", re.MULTILINE)
    return match.group(1) if match else None


def extract_sources(answer: str, metadata: types.GroundingMetadata | None) -> list[str]:
    """Up to MAX_SOURCES article URLs, one per article, most relevant first.

    Order: articles the answer links to, then articles backing specific passages. If the
    API reports no passage support, all retrieved articles are used. A link in the answer
    counts only if it appears in the retrieved content, so invented URLs are dropped.
    """
    chunks = (metadata.grounding_chunks if metadata else None) or []
    supports = (metadata.grounding_supports if metadata else None) or []

    retrieved = [_chunk_url(chunk) for chunk in chunks]
    known: dict[str, str] = {}  # article id -> URL
    for url in retrieved:
        if url and (match := ARTICLE_URL.match(url)):
            known.setdefault(match.group(1), url)
    for chunk in chunks:  # articles linked from the retrieved text
        text = (chunk.retrieved_context.text if chunk.retrieved_context else None) or ""
        for match in ARTICLE_URL.finditer(text):
            known.setdefault(match.group(1), match.group(0))

    linked = [known.get(match.group(1)) for match in ARTICLE_URL.finditer(answer)]
    indices = [i for support in supports for i in support.grounding_chunk_indices or []]
    grounded = [retrieved[i] for i in indices if i < len(retrieved)] if indices else retrieved
    return list(dict.fromkeys(url for url in linked + grounded if url))[:MAX_SOURCES]


def count_bullets(answer: str) -> int:
    return len(re.findall(r"^\s*(?:[-*•]|\d+[.)])\s+", answer, re.MULTILINE))


# --- HTTP server ------------------------------------------------------------------

MAX_MESSAGE_CHARS = 1000
RATE_WINDOW = 60.0  # seconds
RATE_PER_IP = 10  # requests per window per client
RATE_GLOBAL = 60  # requests per window overall, so many IPs cannot drain the quota either
INDEX_HTML = Path(__file__).parent / "static" / "index.html"


class RateLimiter:
    """Sliding-window limiter kept in memory: fine for a single small instance."""

    def __init__(self, per_key: int, total: int, window: float) -> None:
        self.per_key, self.total, self.window = per_key, total, window
        self._hits: dict[str, deque[float]] = {}
        self._all: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        cutoff = now - self.window
        with self._lock:
            for hits in (self._all, self._hits.get(key, deque())):
                while hits and hits[0] <= cutoff:
                    hits.popleft()
            for k in [k for k, v in self._hits.items() if not v]:  # forget idle clients
                del self._hits[k]
            hits = self._hits.setdefault(key, deque())
            if len(hits) >= self.per_key or len(self._all) >= self.total:
                return False
            hits.append(now)
            self._all.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
            self._all.clear()


limiter = RateLimiter(RATE_PER_IP, RATE_GLOBAL, RATE_WINDOW)
app = FastAPI(title="OptiBot", docs_url=None, redoc_url=None, openapi_url=None)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


def client_ip(request: Request) -> str:
    # Behind Railway's proxy the peer is the proxy. The proxy appends the real client
    # address to X-Forwarded-For, so the last entry is the one a client cannot forge.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded.strip():
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request) -> dict:
    # A sync handler: FastAPI runs it in a thread pool, so the blocking Gemini call
    # does not stall other requests.
    message = body.message.strip()
    if not message:
        raise HTTPException(400, "Please type a question.")
    if len(message) > MAX_MESSAGE_CHARS:
        raise HTTPException(400, f"Please keep questions under {MAX_MESSAGE_CHARS} characters.")
    if not limiter.allow(client_ip(request)):
        raise HTTPException(429, "Too many questions. Please wait a minute and try again.")
    try:
        return ask(message)
    except Exception:
        log.exception("ask failed")
        raise HTTPException(502, "The assistant is unavailable right now. Please try again later.")


def _print_result(question: str, result: dict) -> None:
    print(f"\nQ: {question}\n\n{result['answer']}\n\nSources:")
    for url in result["sources"]:
        print(f"  {url}")
    print(f"[bullets={count_bullets(result['answer'])} sources={len(result['sources'])}]")


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    sys.stdout.reconfigure(encoding="utf-8")  # answers contain characters cp1252 lacks

    if argv:
        question = " ".join(argv)
        _print_result(question, ask(question))
        return 0

    question = "How do I add a YouTube video?"
    result = ask(question)
    _print_result(question, result)
    ok = count_bullets(result["answer"]) <= 5 and 1 <= len(result["sources"]) <= MAX_SOURCES
    print("PASS" if ok else "FAIL", "- expected at most 5 bullets and 1 to 3 sources")

    question = "Who won the World Cup?"
    _print_result(question, ask(question))
    print("CHECK BY EYE - expected a refusal, ideally with no sources")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
