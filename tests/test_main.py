import logging
import os
import uuid
from datetime import datetime, timezone

import pytest
from google.genai import types

import main
import uploader
from state import Row
from test_uploader import STORE, FakeClient


def article(article_id, body="Body", updated="2026-01-01T00:00:00Z"):
    url = f"https://support.optisigns.com/hc/en-us/articles/{article_id}-T"
    markdown = f"# T{article_id}\n\nArticle URL: {url}\nUpdated: {updated}\n\n{body}\n"
    return main.Article(article_id, f"{article_id}-t.md", markdown, updated)


class FakeState:
    """In-memory stand-in for state.State."""

    def __init__(self):
        self.rows = {}
        self.touched = []
        self.fail_upsert_for = set()

    def load(self):
        return dict(self.rows)

    def upsert(self, row):
        if row.article_id in self.fail_upsert_for:
            raise RuntimeError("db down")
        self.rows[row.article_id] = row

    def touch(self, ids):
        self.touched.extend(ids)

    def delete(self, article_id):
        del self.rows[article_id]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(uploader.time, "sleep", lambda s: None)


@pytest.fixture
def env():
    return FakeClient(), FakeState()


def sync(client, state, articles, **kwargs):
    return main.run(client, STORE, state, articles, workers=1, **kwargs)


def docs_of(client, article_id):
    return [d for d in client.docs.values() if uploader._metadata_value(d, "article_id") == str(article_id)]


def test_first_run_adds_everything_and_second_run_skips(env):
    client, state = env
    articles = [article(1), article(2), article(3)]
    assert sync(client, state, articles) == {"added": 3, "updated": 0, "skipped": 0, "failed": 0, "removed": 0}
    assert sorted(state.rows) == [1, 2, 3]
    assert state.rows[1].content_hash == articles[0].digest
    assert state.rows[1].document_name in client.docs

    uploads = len(client.uploads)
    assert sync(client, state, articles) == {"added": 0, "updated": 0, "skipped": 3, "failed": 0, "removed": 0}
    assert len(client.uploads) == uploads
    assert sorted(state.touched) == [1, 2, 3]


def test_changed_hash_in_table_is_reported_as_updated(env):
    client, state = env
    articles = [article(1), article(2)]
    sync(client, state, articles)
    old_doc = state.rows[1].document_name
    state.rows[1] = Row(1, "changed", state.rows[1].updated_at, old_doc)  # the manual M5 check

    counts = sync(client, state, articles)
    assert (counts["updated"], counts["skipped"]) == (1, 1)
    assert old_doc not in client.docs
    assert [d.name for d in docs_of(client, 1)] == [state.rows[1].document_name]
    assert state.rows[1].content_hash == articles[0].digest


def test_failed_row_write_on_update_leaves_no_duplicates(env):
    client, state = env
    sync(client, state, [article(1)])
    state.fail_upsert_for.add(1)
    assert sync(client, state, [article(1, body="New")])["failed"] == 1

    state.fail_upsert_for.clear()
    assert sync(client, state, [article(1, body="New")])["updated"] == 1
    assert [d.name for d in docs_of(client, 1)] == [state.rows[1].document_name]


def test_changed_content_replaces_the_document(env):
    client, state = env
    sync(client, state, [article(1)])
    old_doc = state.rows[1].document_name

    counts = sync(client, state, [article(1, body="New body")])
    assert counts["updated"] == 1
    assert old_doc not in client.docs
    assert len(docs_of(client, 1)) == 1
    assert state.rows[1].content_hash == article(1, body="New body").digest


def test_empty_table_adopts_documents_already_in_the_store(env):
    client, state = env
    articles = [article(1), article(2)]
    for a in articles:  # what uploader.py left behind in M2
        uploader.upload_markdown(client, STORE, a.id, a.filename, a.markdown)
    uploads = len(client.uploads)

    assert sync(client, state, articles)["skipped"] == 2
    assert len(client.uploads) == uploads
    assert {i: r.document_name in client.docs for i, r in state.rows.items()} == {1: True, 2: True}


def test_orphans_and_duplicates_are_deleted(env):
    client, state = env
    sync(client, state, [article(1)])
    orphan = uploader.upload_markdown(client, STORE, 1, "1-t.md", article(1, body="Old").markdown)
    duplicate = uploader.upload_markdown(client, STORE, 1, "1-t.md", article(1).markdown)

    assert sync(client, state, [article(1)])["skipped"] == 1
    assert orphan not in client.docs and duplicate not in client.docs
    assert [d.name for d in docs_of(client, 1)] == [state.rows[1].document_name]


def test_document_missing_from_store_is_uploaded_again(env):
    client, state = env
    sync(client, state, [article(1)])
    del client.docs[state.rows[1].document_name]

    assert sync(client, state, [article(1)])["updated"] == 1
    assert state.rows[1].document_name in client.docs


def test_failed_document_is_replaced(env):
    client, state = env
    sync(client, state, [article(1)])
    client.docs[state.rows[1].document_name].state = types.DocumentState.STATE_FAILED

    assert sync(client, state, [article(1)])["updated"] == 1
    assert len(docs_of(client, 1)) == 1


def test_failed_upload_writes_no_row_and_does_not_stop_the_run(env):
    client, state = env
    client.fail_for.add("2-t.md")
    counts = sync(client, state, [article(1), article(2), article(3)])
    assert (counts["added"], counts["failed"]) == (2, 1)
    assert 2 not in state.rows

    client.fail_for.clear()
    assert sync(client, state, [article(1), article(2), article(3)])["added"] == 1


def test_failed_row_write_is_recovered_without_duplicates(env):
    client, state = env
    state.fail_upsert_for.add(1)
    assert sync(client, state, [article(1)])["failed"] == 1
    assert len(docs_of(client, 1)) == 1  # uploaded, but the row is missing

    state.fail_upsert_for.clear()
    uploads = len(client.uploads)
    assert sync(client, state, [article(1)])["skipped"] == 1
    assert len(client.uploads) == uploads
    assert len(docs_of(client, 1)) == 1


def test_removed_articles_are_deleted(env):
    client, state = env
    sync(client, state, [article(i) for i in (1, 2, 3)])
    gone_doc = state.rows[3].document_name

    counts = sync(client, state, [article(1), article(2)])
    assert counts["removed"] == 1
    assert 3 not in state.rows and gone_doc not in client.docs


def test_no_removals_on_partial_scrape(env):
    client, state = env
    sync(client, state, [article(i) for i in (1, 2, 3)])
    assert sync(client, state, [article(1)], prune=False)["removed"] == 0  # MAX_ARTICLES set
    assert sync(client, state, [article(1)])["removed"] == 0  # 1 of 3 known: looks broken
    assert sorted(state.rows) == [1, 2, 3]


def test_summary_and_exit_code():
    counts = {"added": 1, "updated": 2, "skipped": 3, "failed": 4, "removed": 0}
    assert main.summary(counts) == "added=1 updated=2 skipped=3 failed=4"
    assert main.exit_code({**counts, "failed": 0}, 10) == 0
    assert main.exit_code({**counts, "failed": 2}, 10) == 0
    assert main.exit_code({**counts, "failed": 3}, 10) == 1


def test_scrape_articles_matches_scraper_output(monkeypatch):
    raw = {"id": 7, "title": "How to X", "html_url": "https://h/7", "updated_at": "u", "body": "<p>Hi</p>"}
    monkeypatch.setattr(main.scraper, "fetch_articles", lambda limit=None: iter([raw]))
    [a] = main.scrape_articles()
    assert (a.id, a.filename, a.updated_at) == (7, "7-how-to-x.md", "u")
    assert a.markdown == main.scraper.article_to_markdown(raw)


def test_main_fails_without_database_url(monkeypatch, caplog):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with caplog.at_level(logging.ERROR):
        assert main.main() == 1
    assert "DATABASE_URL" in caplog.text


# --- state.py against a real Postgres (skipped unless TEST_DATABASE_URL is set) -----

@pytest.fixture
def pg_state():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("set TEST_DATABASE_URL to run Postgres tests")
    import psycopg

    from state import State

    schema = f"test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(f"CREATE SCHEMA {schema}")
        try:
            with State.connect(url, options=f"-c search_path={schema}") as state:
                yield state
        finally:
            admin.execute(f"DROP SCHEMA {schema} CASCADE")


def test_state_round_trip(pg_state):
    pg_state.init_schema()  # idempotent
    pg_state.upsert(Row(1, "h1", "u1", "doc1"))
    pg_state.upsert(Row(2, "h2", None, None))
    pg_state.upsert(Row(1, "h1b", "u1b", "doc1b"))
    pg_state.touch([1, 2])
    pg_state.touch([])
    assert pg_state.load() == {1: Row(1, "h1b", "u1b", "doc1b"), 2: Row(2, "h2", None, None)}
    pg_state.delete(2)
    assert list(pg_state.load()) == [1]
    counts = {"added": 1, "updated": 0, "skipped": 5, "failed": 0, "removed": 0}
    pg_state.record_run(datetime.now(timezone.utc), counts)
    assert pg_state.conn.execute("SELECT added, skipped FROM runs").fetchall() == [(1, 5)]


@pytest.mark.parametrize("value", ["postgres.railway.internal", '"postgresql://u:secret@h/db"'])
def test_main_rejects_malformed_database_url_without_echoing_it(monkeypatch, caplog, value):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("DATABASE_URL", value)
    with caplog.at_level(logging.ERROR):
        assert main.main() == 1
    assert "must be a URL starting with postgresql://" in caplog.text
    assert value not in caplog.text
