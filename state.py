"""Postgres state for the daily job: which version of each article is in the store.

The cron container has no persistent disk, so this table is the only memory between runs.
Tables are created on connect with CREATE TABLE IF NOT EXISTS.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime

import psycopg

CONNECT_TIMEOUT = 10  # seconds

SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS articles (
      article_id    BIGINT PRIMARY KEY,
      content_hash  TEXT NOT NULL,
      updated_at    TEXT,
      document_name TEXT,          -- Gemini document id, needed to delete old versions
      last_seen     TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS runs (
      id          BIGSERIAL PRIMARY KEY,
      started_at  TIMESTAMPTZ NOT NULL,
      finished_at TIMESTAMPTZ NOT NULL DEFAULT now(),
      added       INTEGER NOT NULL,
      updated     INTEGER NOT NULL,
      skipped     INTEGER NOT NULL,
      failed      INTEGER NOT NULL,
      removed     INTEGER NOT NULL
    )
    """,
]


@dataclass(frozen=True)
class Row:
    article_id: int
    content_hash: str
    updated_at: str | None
    document_name: str | None


class State:
    """The articles and runs tables. Each write is its own transaction.

    Methods may be called from several threads: a lock serialises use of the connection.
    """

    def __init__(self, conn: psycopg.Connection) -> None:
        self.conn = conn
        self._lock = threading.Lock()

    @classmethod
    def connect(cls, url: str, **kwargs) -> State:
        """Connect and create the tables if needed. Extra kwargs go to psycopg.connect."""
        conn = psycopg.connect(url, autocommit=True, connect_timeout=CONNECT_TIMEOUT, **kwargs)
        state = cls(conn)
        try:
            state.init_schema()
        except BaseException:
            conn.close()
            raise
        return state

    def __enter__(self) -> State:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    def init_schema(self) -> None:
        with self._lock, self.conn.transaction():
            for statement in SCHEMA:
                self.conn.execute(statement)

    def load(self) -> dict[int, Row]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT article_id, content_hash, updated_at, document_name FROM articles"
            ).fetchall()
        return {row[0]: Row(*row) for row in rows}

    def upsert(self, row: Row) -> None:
        with self._lock, self.conn.transaction():
            self.conn.execute(
                """
                INSERT INTO articles (article_id, content_hash, updated_at, document_name, last_seen)
                VALUES (%s, %s, %s, %s, now())
                ON CONFLICT (article_id) DO UPDATE SET
                  content_hash = EXCLUDED.content_hash,
                  updated_at = EXCLUDED.updated_at,
                  document_name = EXCLUDED.document_name,
                  last_seen = now()
                """,
                (row.article_id, row.content_hash, row.updated_at, row.document_name),
            )

    def touch(self, article_ids: list[int]) -> None:
        """Mark unchanged articles as seen in this run."""
        if not article_ids:
            return
        with self._lock, self.conn.transaction():
            self.conn.execute(
                "UPDATE articles SET last_seen = now() WHERE article_id = ANY(%s)", (list(article_ids),)
            )

    def delete(self, article_id: int) -> None:
        with self._lock, self.conn.transaction():
            self.conn.execute("DELETE FROM articles WHERE article_id = %s", (article_id,))

    def record_run(self, started_at: datetime, counts: dict[str, int]) -> None:
        with self._lock, self.conn.transaction():
            self.conn.execute(
                """
                INSERT INTO runs (started_at, added, updated, skipped, failed, removed)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    started_at,
                    counts["added"],
                    counts["updated"],
                    counts["skipped"],
                    counts["failed"],
                    counts["removed"],
                ),
            )
