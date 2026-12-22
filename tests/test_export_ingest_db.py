"""POST /ingest with a data export's conversations, against the database.

``synapse import claude-ai`` and ``synapse import chatgpt`` send conversations in the
``claude_ai`` and ``chatgpt`` formats. The same export can go in through the server-side
backfills (ingestion/claude_ai_backfill.py, ingestion/openai_backfill.py). Both ways must
store one copy of each turn: same platform, same span id, whichever ran first.

Runs against the shared Postgres test DB (tagged into the ``db`` xdist group via
conftest). Every id starts with a per-test ``exporttest-<hex>-`` prefix and each test
deletes exactly its own rows before and after.
"""

from __future__ import annotations

import uuid

import pytest

from tests.test_export_import import chatgpt_convo, claude_convo


@pytest.fixture()
def tag(conn):
    prefix = f"exporttest-{uuid.uuid4().hex[:12]}-"

    def _wipe():  # extraction_queue rows go with their episodes (ON DELETE CASCADE)
        conn.execute("DELETE FROM episodes WHERE session_id LIKE %s", (prefix + "%",))

    _wipe()
    yield prefix
    _wipe()


def _post(db_url, fmt: str, conversations: list[dict]):
    from fastmcp import FastMCP
    from starlette.testclient import TestClient

    from mcp_server.ingest_route import register

    m = FastMCP("test-export-ingest-db")
    register(m, lambda: db_url, lambda r: True)
    body = {"format": fmt, "source": "import", "records": conversations}
    return TestClient(m.http_app()).post("/ingest", json=body)


def _rows(conn, sid: str) -> list[tuple]:
    return conn.execute(
        "SELECT sequence, platform, span_id, project FROM episodes "
        "WHERE session_id = %s ORDER BY sequence",
        (sid,),
    ).fetchall()


def _queued(conn, sid: str) -> int:
    return conn.execute(
        "SELECT count(*) FROM extraction_queue WHERE session_id = %s", (sid,)
    ).fetchone()[0]


def _backfill(db_url, episodes) -> int:
    from ingestion.backfill import write_backfill_session
    from ingestion.db import Database

    db = Database(db_url)
    try:
        return write_backfill_session(db, episodes[0].session_id, episodes)
    finally:
        db.close()


def test_a_claude_import_and_the_backfill_store_one_copy(conn, db_url, tag) -> None:
    from ingestion.claude_ai_client import ClaudeAIParser

    first, second = claude_convo(tag + "c1", 2), claude_convo(tag + "c2", 1)
    r = _post(db_url, "claude_ai", [first, second])
    assert r.status_code == 200, r.text
    assert r.json() == {"status": "ok", "ingested": 3, "span_collisions": 0}
    sid = tag + "c1"
    assert _rows(conn, sid) == [
        (1, "claude_ai", f"claude_ai:{sid}:{sid}-a0", None),
        (2, "claude_ai", f"claude_ai:{sid}:{sid}-a1", None),
    ]
    assert _queued(conn, sid) == 2  # each new turn is queued for extraction
    # The import again, then the backfill of the same export: nothing new.
    assert _post(db_url, "claude_ai", [first, second]).json()["ingested"] == 0
    assert _backfill(db_url, ClaudeAIParser.parse_conversation(first)) == 0
    assert len(_rows(conn, sid)) == 2
    # The other order: a conversation the backfill stored is skipped by the import.
    third = claude_convo(tag + "c3", 2)
    assert _backfill(db_url, ClaudeAIParser.parse_conversation(third)) == 2
    assert _post(db_url, "claude_ai", [third]).json()["ingested"] == 0
    assert len(_rows(conn, tag + "c3")) == 2


def test_a_chatgpt_import_and_the_backfill_store_one_copy(conn, db_url, tag) -> None:
    from ingestion.openai_client import OpenAIChatParser

    convo = chatgpt_convo(tag + "g1", 2)
    temporary = chatgpt_convo(tag + "g2", 1, is_do_not_remember=True)
    r = _post(db_url, "chatgpt", [convo, temporary])
    assert r.status_code == 200, r.text
    assert r.json() == {"status": "ok", "ingested": 2, "span_collisions": 0}
    sid = tag + "g1"
    assert _rows(conn, sid) == [
        (1, "chatgpt", f"chatgpt:{sid}-a0", None),
        (2, "chatgpt", f"chatgpt:{sid}-a1", None),
    ]
    assert _rows(conn, tag + "g2") == []  # the server refuses a temporary chat too
    assert _post(db_url, "chatgpt", [convo]).json()["ingested"] == 0
    assert _backfill(db_url, OpenAIChatParser.parse_conversation(convo)) == 0
    assert len(_rows(conn, sid)) == 2
