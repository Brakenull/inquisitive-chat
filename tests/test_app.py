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
