from types import SimpleNamespace

import pytest
from google.genai import types

import app

BASE = "https://support.optisigns.com/hc/en-us/articles"


def chunk(url=None, text=""):
    metadata = [{"key": "article_url", "string_value": url}] if url else None
    return {"retrieved_context": {"text": text, "custom_metadata": metadata}}


def grounding(chunks, *supports):
    return types.GroundingMetadata(
        grounding_chunks=chunks,
        grounding_supports=[{"grounding_chunk_indices": s} for s in supports],
    )


def fake_client(text, metadata=None):
    calls = []

    def generate_content(**kwargs):
        calls.append(kwargs)
        parts = [{"text": text}] if text else []
        return types.GenerateContentResponse(
            candidates=[{"content": {"role": "model", "parts": parts}, "grounding_metadata": metadata}]
        )

    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content), calls=calls)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("FILE_SEARCH_STORE_NAME", "fileSearchStores/test")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")


def test_system_prompt_is_verbatim():
    assert app.SYSTEM_PROMPT.splitlines() == [
        "You are OptiBot, the customer-support bot for OptiSigns.com.",
        "• Tone: helpful, factual, concise.",
        "• Only answer using the uploaded docs.",
        "• Max 5 bullet points; else link to the doc.",
        '• Cite up to 3 "Article URL:" lines per reply.',
    ]


def test_ask_uses_store_prompt_and_model():
    client = fake_client("Do this.", grounding([chunk(f"{BASE}/1-A")], [0]))
    assert app.ask("How?", client) == {"answer": "Do this.", "sources": [f"{BASE}/1-A"]}
    call = client.calls[0]
    assert call["model"] == "test-model"
    assert call["contents"] == "How?"
    assert call["config"].system_instruction == app.SYSTEM_PROMPT
    assert call["config"].tools[0].file_search.file_search_store_names == ["fileSearchStores/test"]


def test_ask_handles_empty_answer_and_missing_grounding():
    assert app.ask("How?", fake_client("")) == {"answer": app.NO_ANSWER, "sources": []}
    assert app.ask("How?", fake_client("Not in the docs.")) == {"answer": "Not in the docs.", "sources": []}


def test_ask_requires_store(monkeypatch):
    monkeypatch.delenv("FILE_SEARCH_STORE_NAME")
    with pytest.raises(RuntimeError, match="FILE_SEARCH_STORE_NAME"):
        app.ask("How?", fake_client("x"))


def test_sources_are_deduplicated_and_capped():
    chunks = [chunk(f"{BASE}/{i}-A") for i in (1, 1, 2, 3, 4)]
    assert app.extract_sources("x", grounding(chunks)) == [f"{BASE}/{i}-A" for i in (1, 2, 3)]


def test_only_supporting_chunks_are_cited():
    chunks = [chunk(f"{BASE}/{i}-A") for i in (1, 2, 3)]
    assert app.extract_sources("x", grounding(chunks, [2], [2, 0])) == [f"{BASE}/3-A", f"{BASE}/1-A"]


def test_links_in_answer_come_first_and_invented_ones_are_dropped():
    chunks = [chunk(f"{BASE}/1-A"), chunk(f"{BASE}/2-B")]
    answer = f"See.\nArticle URL: {BASE}/999-Fake\nArticle URL: {BASE}/2-B."
    assert app.extract_sources(answer, grounding(chunks, [0])) == [f"{BASE}/2-B", f"{BASE}/1-A"]


def test_url_read_from_chunk_text_without_metadata():
    chunks = [chunk(text=f"# T\n\nArticle URL: {BASE}/7-T\nUpdated: x")]
    assert app.extract_sources("x", grounding(chunks)) == [f"{BASE}/7-T"]


def test_count_bullets():
    assert app.count_bullets("Intro\n• a\n- b\n* c\n1. d\n**bold** text\n") == 4


# --- HTTP server ---------------------------------------------------------------------

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def http(monkeypatch):
    app.limiter.reset()
    asked = []

    def fake_ask(question):
        asked.append(question)
        return {"answer": "Do this.", "sources": [f"{BASE}/1-A"]}

    monkeypatch.setattr(app, "ask", fake_ask)
    client = TestClient(app.app)
    client.asked = asked
    yield client
    app.limiter.reset()


def test_health(http):
    assert http.get("/health").status_code == 200


def test_index_serves_ui_without_key(http, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-123")
    res = http.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "secret-key-123" not in res.text


def test_chat_returns_answer_and_sources(http):
    res = http.post("/chat", json={"message": "  How?  "})
    assert res.status_code == 200
    assert res.json() == {"answer": "Do this.", "sources": [f"{BASE}/1-A"]}
    assert http.asked == ["How?"]


@pytest.mark.parametrize("message", ["", "   \n ", "x" * (app.MAX_MESSAGE_CHARS + 1)])
def test_chat_rejects_empty_and_long_messages(http, message):
    assert http.post("/chat", json={"message": message}).status_code == 400
    assert http.asked == []


def test_chat_accepts_message_at_the_limit(http):
    assert http.post("/chat", json={"message": "x" * app.MAX_MESSAGE_CHARS}).status_code == 200


def test_chat_rejects_bad_body(http):
    assert http.post("/chat", json={}).status_code == 422
    assert http.post("/chat", json={"message": 5}).status_code == 422


def test_chat_is_rate_limited_per_ip(http):
    for _ in range(app.RATE_PER_IP):
        assert http.post("/chat", json={"message": "q"}, headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
    assert http.post("/chat", json={"message": "q"}, headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 429
    # The proxy appends the real address, so a forged first entry does not help.
    assert http.post("/chat", json={"message": "q"}, headers={"X-Forwarded-For": "9.9.9.9, 1.1.1.1"}).status_code == 429
    assert http.post("/chat", json={"message": "q"}, headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 200


def test_chat_hides_upstream_errors(http, monkeypatch):
    def boom(question):
        raise RuntimeError("API key invalid: secret-key-123")

    monkeypatch.setattr(app, "ask", boom)
    res = http.post("/chat", json={"message": "q"})
    assert res.status_code == 502
    assert "secret" not in res.text


def test_rate_limiter_window_and_global_cap():
    limiter = app.RateLimiter(per_key=2, total=3, window=60)
    assert limiter.allow("a", 0) and limiter.allow("a", 1)
    assert not limiter.allow("a", 2)  # per-key cap
    assert limiter.allow("b", 3)
    assert not limiter.allow("c", 4)  # global cap
    assert limiter.allow("a", 61)  # oldest hit left the window
