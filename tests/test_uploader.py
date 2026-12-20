from types import SimpleNamespace

import pytest
from google.genai import errors, types

import uploader

STORE = "fileSearchStores/test"
MD = "# Title\n\nArticle URL: https://x.com/hc/1\nUpdated: 2026-01-02T03:04:05Z\n\nBody\n"


class FakeClient:
    """In-memory stand-in for the parts of genai.Client that uploader.py uses."""

    def __init__(self, stores=()):
        self.docs = {}
        self.stores = list(stores)
        self.uploads = []
        self.fail_for = set()
        self.op_error = None
        self.file_search_stores = SimpleNamespace(
            get=lambda name: SimpleNamespace(name=name),
            list=lambda: list(self.stores),
            create=self._create,
            upload_to_file_search_store=self._upload,
            documents=SimpleNamespace(
                list=lambda parent, config=None: list(self.docs.values()), delete=self._delete
            ),
        )
        self.operations = SimpleNamespace(get=self._poll)

    def _create(self, config):
        store = SimpleNamespace(name="fileSearchStores/new", display_name=config["display_name"])
        self.stores.append(store)
        return store

    def _upload(self, file_search_store_name, file, config):
        if config["display_name"] in self.fail_for:
            raise RuntimeError("boom")
        parsed = types.UploadToFileSearchStoreConfig(**config)  # rejects unknown field names
        name = f"{file_search_store_name}/documents/{len(self.uploads)}"
        self.uploads.append((file.read().decode("utf-8"), parsed))
        self.docs[name] = types.Document(
            name=name, custom_metadata=parsed.custom_metadata, state="STATE_ACTIVE"
        )
        return types.UploadToFileSearchStoreOperation(name=name, done=False)

    def _poll(self, operation):
        return types.UploadToFileSearchStoreOperation(
            name=operation.name, done=True, error=self.op_error, response={"document_name": operation.name}
        )

    def _delete(self, name, config):
        if name not in self.docs:
            raise errors.ClientError(404, {"error": {"message": "not found"}})
        del self.docs[name]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(uploader, "POLL_INTERVAL", 0)


def counts_of(result):
    return {k: v for k, v in result.items() if k != "chunks"}


def test_upload_polls_and_sends_metadata_and_chunking():
    client = FakeClient()
    name = uploader.upload_markdown(client, STORE, 1, "1-title.md", MD)
    assert name in client.docs
    text, config = client.uploads[0]
    assert text == MD
    assert {m.key: m.string_value for m in config.custom_metadata} == {
        "article_id": "1",
        "article_url": "https://x.com/hc/1",
        "updated_at": "2026-01-02T03:04:05Z",
        "content_hash": uploader.content_hash(MD),
    }
    assert config.chunking_config.white_space_config.max_tokens_per_chunk == 450
    assert config.chunking_config.white_space_config.max_overlap_tokens == 60


def test_failed_operation_raises():
    client = FakeClient()
    client.op_error = {"message": "bad file"}
    with pytest.raises(RuntimeError, match="bad file"):
        uploader.upload_markdown(client, STORE, 1, "1-title.md", MD)


def test_rerun_skips_unchanged_and_replaces_changed(tmp_path):
    client = FakeClient()
    (tmp_path / "1-a.md").write_text(MD, encoding="utf-8")
    (tmp_path / "2-b.md").write_text(MD, encoding="utf-8")
    first = uploader.upload_directory(client, STORE, tmp_path)
    assert first == {"added": 2, "updated": 0, "skipped": 0, "failed": 0, "chunks": 2}

    second = uploader.upload_directory(client, STORE, tmp_path)
    assert second == {"added": 0, "updated": 0, "skipped": 2, "failed": 0, "chunks": 0}

    (tmp_path / "2-b.md").write_text(MD + "more\n", encoding="utf-8")
    third = uploader.upload_directory(client, STORE, tmp_path)
    assert counts_of(third) == {"added": 0, "updated": 1, "skipped": 1, "failed": 0}
    assert len(client.docs) == 2


def test_failed_document_is_uploaded_again(tmp_path):
    client = FakeClient()
    (tmp_path / "1-a.md").write_text(MD, encoding="utf-8")
    uploader.upload_directory(client, STORE, tmp_path)
    next(iter(client.docs.values())).state = types.DocumentState.STATE_FAILED
    result = uploader.upload_directory(client, STORE, tmp_path)
    assert counts_of(result) == {"added": 0, "updated": 1, "skipped": 0, "failed": 0}
    assert len(client.docs) == 1


def test_one_failure_does_not_stop_the_rest(tmp_path):
    client = FakeClient()
    client.fail_for = {"1-a.md"}
    (tmp_path / "1-a.md").write_text(MD, encoding="utf-8")
    (tmp_path / "2-b.md").write_text(MD, encoding="utf-8")
    result = uploader.upload_directory(client, STORE, tmp_path)
    assert counts_of(result) == {"added": 1, "updated": 0, "skipped": 0, "failed": 1}


def test_ensure_store_creates_once_then_reuses():
    client = FakeClient()
    assert uploader.ensure_store(client) == "fileSearchStores/new"
    assert uploader.ensure_store(client) == "fileSearchStores/new"
    assert len(client.stores) == 1
    assert uploader.ensure_store(client, STORE) == STORE


def test_deleting_a_missing_document_is_fine():
    uploader.delete_document(FakeClient(), f"{STORE}/documents/gone")


def test_estimate_chunks():
    assert uploader.estimate_chunks("short") == 1
    assert uploader.estimate_chunks("x" * 450 * 4) == 1
    assert uploader.estimate_chunks("x" * 451 * 4) == 2
    assert uploader.estimate_chunks("x" * 840 * 4) == 2
    assert uploader.estimate_chunks("x" * 841 * 4) == 3
