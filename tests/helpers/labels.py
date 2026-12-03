"""Rows and a stand-in classifier for the audience-label tests (schema 072).

One place for the INSERTs: the labeller tests (``test_audience_labels_db.py``) and the
serving tests (``test_label_rule_db.py``) seed the same tables, and :func:`seed_corpus`
is the one corpus both count and read.
"""

from __future__ import annotations

import uuid

from ingestion import fact_audience as fa
from ingestion.llm_client import LLMHTTPError
from mcp_server import kg_pg
from tests.helpers.embed import onehot
from tests.helpers.surfaces import clear_surfaces

WORK = "work-proj"
OTHER = "other-proj"
PRIVATE = "sensitivity:private"
SAFE = "sensitivity:work-safe"


def wipe(conn) -> None:
    """Empty every table the label tests write (KG first: truncating episodes fires 056)."""
    conn.execute("TRUNCATE kg_relationships, kg_entities RESTART IDENTITY CASCADE")
    conn.execute("TRUNCATE episodes, extraction_queue RESTART IDENTITY CASCADE")
    conn.execute("DELETE FROM timeline_events")
    conn.execute("DELETE FROM notes")
    conn.execute("DELETE FROM preferences")
    clear_surfaces(conn)


def add_episode(
    conn,
    project,
    content,
    audience=None,
    surface_id=None,
    session_id=None,
    seq=1,
    human_turn=None,
):
    return conn.execute(
        "INSERT INTO episodes (session_id, sequence, project, content, human_turn, surface_id, "
        "  audience, label_version, label_model) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (
            session_id or f"lr-{uuid.uuid4().hex[:8]}",
            seq,
            project,
            content,
            human_turn,
            surface_id,
            audience,
            1 if audience else None,
            "test-model" if audience else None,
        ),
    ).fetchone()[0]


def add_event(conn, fact, project, audience=None, source_ref=None, surface_id=None):
    return conn.execute(
        "INSERT INTO timeline_events (t_valid, fact, source, source_ref, project, salience, "
        "  audience, surface_id) "
        "VALUES (now() - interval '1 hour', %s, %s, %s, %s, 2, %s, %s) RETURNING id",
        (
            fact,
            "chat" if (source_ref or "").startswith("ep:") else "git:test",
            source_ref or f"sha-{uuid.uuid4().hex[:10]}",
            project,
            audience,
            surface_id,
        ),
    ).fetchone()[0]


def add_pref(conn, pref, project, audience=None, retired=False):
    return conn.execute(
        "INSERT INTO preferences (owner_id, project, pref, polarity, audience, t_invalid) "
        "VALUES ('default', %s, %s, 'rule', %s, %s) RETURNING id",
        (project, pref, audience, "2026-01-01T00:00:00+00:00" if retired else None),
    ).fetchone()[0]


def add_note(
    conn, hook, project, audience, type_="project", content="same", source=None, body="body"
):
    """A note with stored ``audience``. ``content`` is the verdict on its text (schema
    074): by default the same as the audience, as if the labeller agreed; None leaves it
    unclassified. ``source`` is ``audience_source`` (None on rows older than 074)."""
    verdict = audience if content == "same" else content
    return conn.execute(
        "INSERT INTO notes (owner_id, project, type, hook, body, audience, content_audience, "
        "  label_version, label_model, audience_source) "
        "VALUES ('default', %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
        (
            project,
            type_,
            hook,
            body,
            audience,
            verdict,
            1 if verdict else None,
            "test-model" if verdict else None,
            source,
        ),
    ).fetchone()[0]


def note_label(conn, note_id):
    return conn.execute(
        "SELECT content_audience, label_version, label_model, audience_source "
        "FROM notes WHERE id = %s",
        (note_id,),
    ).fetchone()


def add_fact(conn, uid, text, ep, audience):
    """A live fact both text legs can serve. Its source project is ``ep``'s (056)."""
    conn.execute(
        "INSERT INTO kg_relationships (uuid, owner_id, src_uuid, tgt_uuid, name, fact, "
        "  fact_embedding, episodes, t_valid, audience) "
        "VALUES (%s, 'default', 'ent-x', 'ent-y', 'RELATES', %s, %s::vector, %s::jsonb, "
        "        '2026-01-01T00:00:00+00:00', %s)",
        (uid, text, kg_pg._vec_literal(onehot(0)), "[]" if ep is None else f"[{ep}]", audience),
    )


def label_of(conn, table, row_id):
    return conn.execute(
        f"SELECT audience, label_version, label_model FROM {table} WHERE id = %s", (row_id,)
    ).fetchone()


def seed_corpus(conn) -> dict[str, dict[str, int]]:
    """Every kind of item in each state that matters. Keys name the state."""
    eps = {
        "safe": add_episode(conn, WORK, "widget safe turn", "work-safe"),
        "personal": add_episode(conn, WORK, "widget personal turn", "personal"),
        "pending": add_episode(conn, WORK, "widget pending turn", None),
        "other-safe": add_episode(conn, OTHER, "widget other safe turn", "work-safe"),
        "other-personal": add_episode(conn, OTHER, "widget other personal turn", "personal"),
        "noproj-safe": add_episode(conn, None, "widget noproj safe turn", "work-safe"),
        "own-pending": add_episode(conn, OTHER, "widget own pending turn", None, "dev-scoped"),
    }
    for key in ("safe", "personal", "pending", "other-safe", "noproj-safe"):
        project = {"other-safe": OTHER, "noproj-safe": None}.get(key, WORK)
        audience = {"personal": "personal", "pending": None}.get(key, "work-safe")
        add_event(conn, f"{key} event", project, audience)
        add_pref(conn, f"{key} pref", project, audience)
    add_event(conn, "own-pending event", OTHER, None, surface_id="dev-scoped")
    notes = {
        "safe": add_note(conn, "safe note", WORK, "work-safe"),
        "personal": add_note(conn, "personal note", WORK, "personal"),
        "other-safe": add_note(conn, "other safe note", OTHER, "work-safe"),
        "global-safe": add_note(conn, "global safe note", None, "work-safe", "feedback"),
    }
    add_fact(conn, "f-safe", "widget safe fact", eps["safe"], "work-safe")
    add_fact(conn, "f-personal", "widget personal fact", eps["safe"], "personal")
    add_fact(conn, "f-pending", "widget pending fact", eps["safe"], None)
    add_fact(conn, "f-other-safe", "widget other safe fact", eps["other-safe"], "work-safe")
    add_fact(conn, "f-noprov-safe", "widget noprov safe fact", None, "work-safe")
    return {"eps": eps, "notes": notes}


class Judge:
    """Stands in for ``structured_call``: private when a line says SECRET, else work-safe.
    Raises ``fail`` from the call after ``fail_after`` have succeeded, or for any call
    whose lines include ``poison``. ``seen`` is every line it was shown, in order."""

    def __init__(self, fail=None, fail_after=0, poison=None):
        self.calls = 0
        self.seen: list[str] = []
        self.prompts: list[str] = []
        self.fail, self.fail_after, self.poison = fail, fail_after, poison

    def __call__(self, llm, **kw):
        self.calls += 1
        if self.fail is not None and self.calls > self.fail_after:
            raise self.fail
        head, tail = kw["base_prompt"].split(" one per line as <n>|<text>:\n", 1)
        lines = [ln.split("|", 1)[1] for ln in tail.split("\n\nReply with ONLY", 1)[0].split("\n")]
        if self.poison and any(self.poison in ln for ln in lines):
            raise LLMHTTPError("HTTP 400")
        self.seen += lines
        self.prompts.append(head)
        return fa.FactAudienceReply(
            facts=[
                fa.FactLabel(n=i, labels=[PRIVATE if "SECRET" in ln else SAFE])
                for i, ln in enumerate(lines, start=1)
            ]
        )
