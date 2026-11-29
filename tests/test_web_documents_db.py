"""ingestion/web_documents.process_pending against the shared Postgres test DB.

On a connection shaped like the poller's (non-autocommit, dict rows):
  * a research brief is chunked, contextualized and embedded with its prefix in one pass
  * a web_scrape or search_result_set artifact is never chunked, and an unembedded chunk
    of an unserved kind is not embedded
  * without an LLM the chunks are embedded bare, prefix NULL; a later pass with one
    contextualizes and re-embeds them
  * an embed write whose prefix changed meanwhile (the other writer contextualized it)
    does not mark the chunk embedded
"""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
from psycopg.rows import dict_row

from ingestion import web_documents as wd
from tests.helpers.embed import onehot

_DB_URL = os.environ["SYNAPSE_DB_URL"]  # conftest pins this to the test database

BRIEF = (
    "# Drip coffee machines\n\n"
    + "The Fellow Aiden brews to SCA Gold Cup temperature and holds it steady. " * 30
    + "\n\n## Ratio Six\n\n"
    + "The Ratio Six uses a single showerhead and a glass carafe with no hot plate. " * 30
)


@pytest.fixture()
def web_tables(conn):
    conn.execute("TRUNCATE web_artifacts, web_chunks RESTART IDENTITY CASCADE")
    yield conn
    conn.execute("TRUNCATE web_artifacts, web_chunks RESTART IDENTITY CASCADE")


@pytest.fixture()
def pconn(web_tables):
    """A connection like the poller's Database holds."""
    with psycopg.connect(_DB_URL, autocommit=False, row_factory=dict_row) as c:
        yield c


def _mk(conn, *, tool_use_id: str, kind: str, content: str = BRIEF) -> int:
    row = conn.execute(
        """
        INSERT INTO web_artifacts (kind, tool_name, tool_use_id, url, content_markdown,
                                   synthesized, fetched_at)
        VALUES (%s, 'test', %s, 'research://x', %s, true, %s)
        RETURNING id
        """,
        (kind, tool_use_id, content, datetime(2026, 9, 1, tzinfo=UTC)),
    ).fetchone()
    return int(row[0])


def _chunks(conn, aid: int) -> list[tuple[Any, ...]]:
    return conn.execute(
        "SELECT id, context_prefix, is_embedded, embedding IS NOT NULL "
        "FROM web_chunks WHERE web_artifact_id = %s ORDER BY idx",
        (aid,),
    ).fetchall()


class _Embedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed(self, texts: list[str], task: str = "document") -> list[list[float]]:
        self.texts.extend(texts)
        return [onehot(i) for i in range(len(texts))]


class _Resp:
    def __init__(self, text: str) -> None:
        self.content = [type("C", (), {"text": text})()]


class _LLM:
    def __init__(self) -> None:
        self.messages = self
        self.calls = 0

    def create(self, **kw: Any) -> _Resp:
        self.calls += 1
        n = int(re.search(r"Below are (\d+) chunks", kw["messages"][0]["content"]).group(1))
        return _Resp(
            json.dumps({"contexts": [{"idx": i, "context": f"ctx {i}"} for i in range(n)]})
        )


@pytest.mark.db
def test_a_brief_is_processed_in_one_pass_and_other_kinds_are_left_alone(web_tables, pconn):
    brief = _mk(web_tables, tool_use_id="brief:coffee:2026-09-01", kind="research_brief")
    scrape = _mk(web_tables, tool_use_id="toolu_1", kind="web_scrape")
    srs = _mk(web_tables, tool_use_id="toolu_2", kind="search_result_set")
    # An old unembedded chunk of an unserved kind: the stage must not embed it.
    web_tables.execute(
        "INSERT INTO web_chunks (web_artifact_id, idx, content, char_start, char_end) "
        "VALUES (%s, 0, 'old scrape chunk', 0, 16)",
        (scrape,),
    )
    emb, llm = _Embedder(), _LLM()

    stats = wd.process_pending(pconn, emb, llm, limit=5)

    rows = _chunks(web_tables, brief)
    assert len(rows) > 1
    assert stats.chunked == 1 and stats.chunks == len(rows)
    assert stats.contextualized == 1 and stats.embedded == len(rows)
    assert all(r[1].startswith("ctx ") and r[2] and r[3] for r in rows)
    assert len(emb.texts) == len(rows)  # embedded once, with the prefix
    assert all(t.startswith("ctx ") for t in emb.texts)
    assert _chunks(web_tables, srs) == []
    assert [r[2] for r in _chunks(web_tables, scrape)] == [False]

    # Nothing left: a second pass is idle.
    again = wd.process_pending(pconn, emb, llm, limit=5)
    assert not again.worked()


@pytest.mark.db
def test_without_an_llm_chunks_embed_bare_then_a_later_pass_contextualizes(web_tables, pconn):
    brief = _mk(web_tables, tool_use_id="brief:coffee:2026-09-01", kind="research_brief")
    emb = _Embedder()

    wd.process_pending(pconn, emb, None, limit=5)

    rows = _chunks(web_tables, brief)
    assert rows and all(r[1] is None and r[2] and r[3] for r in rows)

    stats = wd.process_pending(pconn, emb, _LLM(), limit=5)

    assert stats.contextualized == 1 and stats.embedded == len(rows)
    assert all(r[1].startswith("ctx ") and r[2] for r in _chunks(web_tables, brief))


@pytest.mark.db
def test_an_embed_of_a_stale_prefix_does_not_mark_the_chunk_embedded(web_tables, pconn):
    aid = _mk(web_tables, tool_use_id="brief:coffee:2026-09-01", kind="research_brief")
    web_tables.execute(
        "INSERT INTO web_chunks (web_artifact_id, idx, content, char_start, char_end) "
        "VALUES (%s, 0, 'chunk', 0, 5)",
        (aid,),
    )
    rows = wd.pending_embed(pconn, 10, wd.SERVED_KINDS)
    pconn.commit()
    # The other writer contextualizes the chunk while this one embeds it bare.
    web_tables.execute("UPDATE web_chunks SET context_prefix = 'ctx', is_embedded = false")

    assert wd.write_embeddings(pconn, rows, [onehot(0)]) == 0
    pconn.commit()

    assert [r[1:3] for r in _chunks(web_tables, aid)] == [("ctx", False)]


@pytest.mark.db
def test_chunk_artifact_skips_an_artifact_that_already_has_chunks(web_tables, pconn):
    aid = _mk(web_tables, tool_use_id="brief:coffee:2026-09-01", kind="research_brief")
    first = wd.chunk_artifact(pconn, aid)
    pconn.commit()
    assert first and first > 1
    assert wd.chunk_artifact(pconn, aid) is None
    pconn.commit()
    assert len(_chunks(web_tables, aid)) == first
