"""A note's content label (schema 074), against a real database.

* **Schema.** Four columns on ``notes``; rewriting the hook or the body clears the
  verdict; ``notes_history`` records whether an old audience was stated.
* **The labeller** classifies hook and body of every live note whose audience was not
  stated, and changes nothing a caller is served with the label rule off.
* **Serving.** Off: the stored audience decides, as it always did. On: a stated
  audience decides, otherwise the verdict does, and no verdict is no serve.
* **Writing.** On, a work-safe credential's ``remember`` is reconciled only against
  the notes it could be served. A new credential with no stated projects gets none.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path

import psycopg
import pytest

_DB_URL = os.environ.get(
    "SYNAPSE_TEST_URL", "postgresql://synapse:synapse@127.0.0.1:5432/synapse_test"
)

try:
    _probe = psycopg.connect(_DB_URL, connect_timeout=2)
    _probe.close()
except Exception:  # pragma: no cover - environment dependent
    pytest.skip("no test DB reachable", allow_module_level=True)

import ingestion.notes as notes_mod  # noqa: E402
from ingestion import audience_labels, schema_check, surfaces  # noqa: E402
from ingestion import episode_audience as ea  # noqa: E402
from ingestion import fact_audience as fa  # noqa: E402
from ingestion import note_audience as na  # noqa: E402
from ingestion.db import Database  # noqa: E402
from ingestion.db_notes import select_board_notes  # noqa: E402
from ingestion.llm_client import LLMHTTPError  # noqa: E402
from ingestion.notes import _OWNER, reconcile_note  # noqa: E402
from ingestion.poller import Poller  # noqa: E402
from ingestion.surfaces import (  # noqa: E402
    LABELS_PROBE,
    NOTE_LABEL_PROBE,
    OWN_SURFACE_PROBE,
    TRUST_RENAME_PROBE,
    ScopedAudience,
    SurfaceTrust,
    mint_surface,
)
from tests.helpers.embed import OneHotEmbedder, onehot  # noqa: E402
from tests.helpers.labels import OTHER, WORK, Judge, add_note, note_label, wipe  # noqa: E402
from tests.helpers.surfaces import register_device  # noqa: E402

_SCHEMA = Path(__file__).resolve().parent.parent / "schema"
_SLOT = 41

_SCOPED = SurfaceTrust(
    surface_id="dev-scoped", allowed_projects=(WORK,), known=True, credential_bound=True
)
_EVERY = SurfaceTrust(
    surface_id="dev-every", allowed_projects=("*",), known=True, credential_bound=True
)
_FULL = SurfaceTrust(surface_id="dev-full", trust="full", known=True, credential_bound=True)


@pytest.fixture()
def clean(conn):
    def _reset():
        for probe in (LABELS_PROBE, NOTE_LABEL_PROBE, OWN_SURFACE_PROBE, TRUST_RENAME_PROBE):
            probe.reset()

    wipe(conn)
    _reset()
    yield conn
    wipe(conn)
    _reset()


@pytest.fixture()
def reader(clean):
    register_device(clean, "tok-reader", trust="work-safe", projects=[WORK], surface_id="reader")
    return clean


@pytest.fixture()
def judge(monkeypatch):
    j = Judge()
    monkeypatch.setattr(fa, "structured_call", j)
    return j


@pytest.fixture()
def off(monkeypatch):
    monkeypatch.delenv(surfaces.SERVE_LABELLED_ENV, raising=False)


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv(surfaces.SERVE_LABELLED_ENV, "1")


def _connect(db_url):
    return lambda: psycopg.connect(db_url)


def _history(conn, note_id=None):
    where = "" if note_id is None else "WHERE note_id = %s"
    return conn.execute(
        f"SELECT audience, audience_source, body FROM notes_history {where} ORDER BY id",
        () if note_id is None else (note_id,),
    ).fetchall()


def _coverage(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        r = next(r for r in audience_labels.coverage(c) if r.kind == "notes")
    return (r.work_safe, r.personal, r.pending)


# ---------------------------------------------------------------------------
# Schema 074
# ---------------------------------------------------------------------------


def test_074_is_registered_after_073_and_does_not_block_boot():
    runner = (_SCHEMA.parent / "scripts" / "apply_schema.sh").read_text()
    assert runner.index("073_work_safe_trust.sql") < runner.index("074_note_content_label.sql")
    assert schema_check.is_optional_migration(_SCHEMA / "074_note_content_label.sql")


@pytest.mark.parametrize("name", ["072_audience_labels.sql", "074_note_content_label.sql"])
def test_a_label_migration_validates_outside_its_do_block_and_bounds_its_lock_wait(name):
    sql = (_SCHEMA / name).read_text()
    code = "\n".join(ln for ln in sql.splitlines() if not ln.lstrip().startswith("--"))
    assert "SET lock_timeout" in code and "RESET lock_timeout" in code
    blocks = code.split("DO $$")[1:]
    assert blocks and all("VALIDATE" not in b.split("$$;", 1)[0] for b in blocks)
    assert code.count("VALIDATE CONSTRAINT") >= 2
    assert "CREATE INDEX" not in code  # no index holds a label column


def test_074_is_a_no_op_twice_and_the_probe_sees_its_columns(clean, db_url):
    n = add_note(clean, "a note", WORK, "work-safe", source="explicit")
    sql = (_SCHEMA / "074_note_content_label.sql").read_text()
    with psycopg.connect(db_url, autocommit=True) as c:
        c.execute(sql)
        c.execute(sql)
        assert NOTE_LABEL_PROBE.ready(c, "twice")
    assert note_label(clean, n) == ("work-safe", 1, "test-model", "explicit")


def test_only_legal_values_are_stored(clean):
    n = add_note(clean, "a note", WORK, "work-safe")
    for col in ("content_audience", "audience_source"):
        with pytest.raises(psycopg.errors.CheckViolation):
            clean.execute(f"UPDATE notes SET {col} = 'internal' WHERE id = %s", (n,))


def test_rewriting_the_hook_or_the_body_clears_the_verdict_and_nothing_else_does(clean):
    for col in ("hook", "body"):
        n = add_note(clean, f"{col} note", WORK, "work-safe", source="derived")
        clean.execute("UPDATE notes SET updated_at = now(), project = %s WHERE id = %s", (OTHER, n))
        clean.execute(f"UPDATE notes SET {col} = {col} WHERE id = %s", (n,))
        assert note_label(clean, n) == ("work-safe", 1, "test-model", "derived")
        clean.execute(f"UPDATE notes SET {col} = 'rewritten' WHERE id = %s", (n,))
        assert note_label(clean, n) == (None, None, None, "derived")  # the source is kept


def test_history_keeps_whether_the_old_audience_was_stated(clean):
    clean.execute("DELETE FROM notes_history")  # another file's notes may have had this id
    n = add_note(clean, "a note", WORK, "work-safe", source="explicit")
    clean.execute("UPDATE notes SET body = 'second text' WHERE id = %s", (n,))
    clean.execute(
        "UPDATE notes SET audience = 'personal', audience_source = 'derived' WHERE id = %s", (n,)
    )
    # A verdict is not a version of the note: writing one records nothing.
    clean.execute("UPDATE notes SET content_audience = 'personal' WHERE id = %s", (n,))
    assert _history(clean, n) == [
        ("work-safe", "explicit", "body"),
        ("work-safe", "explicit", "second text"),
    ]
    clean.execute("DELETE FROM notes WHERE id = %s", (n,))
    assert _history(clean, n)[-1] == ("personal", "derived", "second text")


# ---------------------------------------------------------------------------
# The labeller
# ---------------------------------------------------------------------------


def test_a_note_is_labelled_from_its_hook_and_body_unless_its_audience_was_stated(
    reader, db_url, judge
):
    plain = add_note(reader, "cache note", WORK, "personal", content=None, body="how it works")
    in_hook = add_note(reader, "a SECRET hook", WORK, "work-safe", content=None, source="derived")
    in_body = add_note(reader, "deploy note", None, "work-safe", content=None, body="x SECRET y")
    stated = add_note(reader, "stated SECRET", WORK, "work-safe", content=None, source="explicit")
    retired = add_note(reader, "old note", WORK, "work-safe", content=None)
    reader.execute("UPDATE notes SET superseded_by = %s WHERE id = %s", (plain, retired))
    assert _coverage(db_url) == (1, 0, 3)  # the stated one counts by its audience
    before = _history(reader)

    stats = na.label_pending(_connect(db_url), object(), model="m1")
    assert stats.labelled == {"work-safe": 1, "personal": 2}
    assert stats.line() == "note audience: labelled 3 (personal=2, work-safe=1)"
    assert note_label(reader, plain) == ("work-safe", ea.LABEL_VERSION, "m1", None)
    assert note_label(reader, in_hook) == ("personal", ea.LABEL_VERSION, "m1", "derived")
    assert note_label(reader, in_body)[0] == "personal"
    assert note_label(reader, stated) == (None, None, None, "explicit")  # not sent at all
    assert note_label(reader, retired)[0] is None
    assert "[note: cache note] cache note how it works" in judge.seen
    assert not any("stated SECRET" in line or "old note" in line for line in judge.seen)
    # The stored audience is nobody's to rewrite here, and a verdict is not a new version.
    stored = dict(reader.execute("SELECT id, audience FROM notes").fetchall())
    assert (stored[plain], stored[in_hook], stored[in_body]) == (
        "personal",
        "work-safe",
        "work-safe",
    )
    assert _history(reader) == before
    assert _coverage(db_url) == (2, 2, 0)
    assert na.label_pending(_connect(db_url), object()).labelled == {}

    # An edit is a new text: pending again, and labelled again.
    reader.execute("UPDATE notes SET body = 'now SECRET' WHERE id = %s", (plain,))
    assert _coverage(db_url) == (1, 2, 1)
    na.label_pending(_connect(db_url), object(), model="m1")
    assert note_label(reader, plain)[0] == "personal"


def test_a_note_that_cannot_be_classified_is_personal_and_an_outage_writes_nothing(
    reader, db_url, monkeypatch
):
    good = add_note(reader, "good note", WORK, "work-safe", content=None)
    bad = add_note(reader, "POISON note", WORK, "work-safe", content=None)
    monkeypatch.setattr(fa, "structured_call", Judge(fail=LLMHTTPError("HTTP 503")))
    stats = na.label_pending(_connect(db_url), object(), model="m1")
    assert stats.stopped == "classifier failing"
    assert note_label(reader, good)[0] is None and note_label(reader, bad)[0] is None
    monkeypatch.setattr(fa, "structured_call", Judge(poison="POISON"))
    reader.execute("UPDATE notes SET label_model = NULL")  # the outage's strikes
    na.label_pending(_connect(db_url), object(), model="m1")
    assert note_label(reader, bad)[:3] == ("personal", ea.LABEL_VERSION, "error:m1")
    assert note_label(reader, good)[0] == "work-safe"


def test_notes_are_not_labelled_before_074_or_without_a_scoped_credential(clean, db_url, judge):
    n = add_note(clean, "a note", WORK, "work-safe", content=None)
    assert na.label_pending(_connect(db_url), object()).skipped.startswith("no work-safe")
    tx = psycopg.connect(db_url)
    try:
        tx.execute("ALTER TABLE notes DROP COLUMN content_audience CASCADE")
        NOTE_LABEL_PROBE.reset()
        stats = na.label_pending(lambda: nullcontext(tx), object(), force=True)
        assert stats.skipped == "schema 074 not applied"
    finally:
        tx.rollback()
        tx.close()
    NOTE_LABEL_PROBE.reset()
    assert judge.calls == 0 and note_label(clean, n)[0] is None
    assert na.label_pending(_connect(db_url), object(), force=True).labelled == {"work-safe": 1}


def test_the_poller_labels_notes_and_has_a_switch(reader, db_url, judge, monkeypatch):
    n = add_note(reader, "a note", WORK, "personal", content=None)
    db = Database(db_url)
    try:
        poller = Poller(db=db, extraction_pipeline=None, audience_llm=object())
        monkeypatch.setenv("SYNAPSE_NOTE_AUDIENCE", "0")
        assert poller.label_note_audience() == 0
        monkeypatch.delenv("SYNAPSE_NOTE_AUDIENCE")
        assert Poller(db=db, extraction_pipeline=None).label_note_audience() == 0  # no client
        assert poller.label_note_audience() == 1
    finally:
        db.close()
    assert note_label(reader, n)[0] == "work-safe"


# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------

_STATES = {
    # hook: (stored audience, verdict on the text, audience_source)
    "agree": ("work-safe", "work-safe", None),
    "derived-safe-text-private": ("work-safe", "personal", "derived"),
    "derived-private-text-safe": ("personal", "work-safe", None),
    "derived-safe-unclassified": ("work-safe", None, "derived"),
    "stated-safe-text-private": ("work-safe", "personal", "explicit"),
    "stated-private-text-safe": ("personal", "work-safe", "explicit"),
    "stated-safe-unclassified": ("work-safe", None, "explicit"),
}
_STORED_SAFE = sorted(k for k, v in _STATES.items() if v[0] == "work-safe")


def _seed_states(conn, project=WORK):
    return [
        add_note(conn, hook, project, audience, content=verdict, source=source)
        for hook, (audience, verdict, source) in _STATES.items()
    ]


def _served(db_url, ids, st, project=WORK):
    db = Database(db_url)
    try:
        by_id = sorted(n["hook"] for n in db.get_notes_by_ids(ids, audience=st.audience_filter))
    finally:
        db.close()
    with psycopg.connect(db_url, row_factory=psycopg.rows.dict_row) as c:
        board = sorted(
            n["hook"] for n in select_board_notes(c, "default", project, st.audience_filter)
        )
    assert by_id == board, (by_id, board)
    return by_id


def test_off_the_stored_audience_decides_and_the_verdict_is_not_read(clean, db_url, off):
    ids = _seed_states(clean)
    assert _served(db_url, ids, _SCOPED) == _STORED_SAFE
    assert _served(db_url, ids, _FULL) == sorted(_STATES)
    # The statements do not name a 074 column, so the image can run before the file.
    tx = psycopg.connect(db_url, row_factory=psycopg.rows.dict_row)
    try:
        for col in ("content_audience", "label_version", "label_model", "audience_source"):
            tx.execute(f"ALTER TABLE notes DROP COLUMN {col} CASCADE")
        board = select_board_notes(tx, "default", WORK, _SCOPED.audience_filter)
        assert sorted(n["hook"] for n in board) == _STORED_SAFE
    finally:
        tx.rollback()
        tx.close()


def test_on_a_stated_audience_decides_and_otherwise_the_text_does(clean, db_url, on):
    ids = _seed_states(clean)
    assert _served(db_url, ids, _SCOPED) == [
        "agree",
        "derived-private-text-safe",
        "stated-safe-text-private",
        "stated-safe-unclassified",
    ]
    assert _served(db_url, ids, _FULL) == sorted(_STATES)
    # The same notes in another project: the label is not enough without the scope.
    clean.execute("UPDATE notes SET project = %s", (OTHER,))
    clean.execute(
        "UPDATE notes SET content_audience = v.c, label_version = 1 "
        "FROM (VALUES " + ", ".join(["(%s, %s)"] * len(_STATES)) + ") AS v(h, c) "
        "WHERE hook = v.h",
        [x for hook, (_a, verdict, _s) in _STATES.items() for x in (hook, verdict)],
    )
    assert _served(db_url, ids, _SCOPED, OTHER) == []
    assert len(_served(db_url, ids, _EVERY, OTHER)) == 4


def test_on_before_074_no_note_is_served_in_place_of_the_rule(clean, db_url, on):
    _seed_states(clean)
    tx = psycopg.connect(db_url, row_factory=psycopg.rows.dict_row)
    try:
        tx.execute("ALTER TABLE notes DROP COLUMN content_audience CASCADE")
        with pytest.raises(psycopg.errors.UndefinedColumn):
            select_board_notes(tx, "default", WORK, _SCOPED.audience_filter)
    finally:
        tx.rollback()
        tx.close()


def test_on_a_note_from_a_full_trust_machine_is_served_once_its_text_is_classified(
    reader, db_url, on, judge
):
    """The work board keeps gaining notes: nothing about the writer decides the label."""
    db = Database(db_url)
    try:
        made = reconcile_note(
            db,
            OneHotEmbedder(_SLOT),
            object(),
            hook="build cache layout",
            body="where the cache lives",
            type="project",
            project=WORK,
            source_ref=None,
            caller_restricted=False,
        )
        secret = reconcile_note(
            db,
            OneHotEmbedder(_SLOT + 1),
            object(),
            hook="a SECRET thing",
            body="text",
            type="project",
            project=WORK,
            source_ref=None,
            caller_restricted=False,
        )
    finally:
        db.close()
    ids = [made["note_id"], secret["note_id"]]
    assert note_label(reader, ids[0]) == (None, None, None, "derived")
    assert _served(db_url, ids, _SCOPED) == []  # unclassified is not served
    na.label_pending(_connect(db_url), object())
    assert _served(db_url, ids, _SCOPED) == ["build cache layout"]


# ---------------------------------------------------------------------------
# remember(): what a work-safe credential's write is reconciled against
# ---------------------------------------------------------------------------


@pytest.fixture()
def confirm(monkeypatch):
    calls: list[dict] = []

    def _fake(*a, **k):
        calls.append(k)
        return "contradicts"

    monkeypatch.setattr(notes_mod, "parse_with_retry", _fake)
    return calls


def _stored(db, hook, project, audience, verdict, source=None):
    note_id = db.insert_note(
        owner_id=_OWNER,
        project=project,
        type="project",
        hook=hook,
        body="old body",
        embedding=onehot(_SLOT),
        embed_model="test",
        source_ref=None,
        audience=audience,
        audience_source=source,
    )
    with db._conn() as c:
        c.execute(
            "UPDATE notes SET content_audience = %s, label_version = 1 WHERE id = %s",
            (verdict, note_id),
        )
    return note_id


def _remember(db, st, **kw):
    scope = st.audience_filter
    return reconcile_note(
        db,
        OneHotEmbedder(_SLOT),
        object(),
        hook="the new statement",
        body="new body",
        type="project",
        project=WORK,
        source_ref=None,
        caller_restricted=True,
        caller_scope=scope if isinstance(scope, ScopedAudience) else None,
        **kw,
    )


def _live(conn):
    return sorted(
        r[0] for r in conn.execute("SELECT hook FROM notes WHERE superseded_by IS NULL").fetchall()
    )


def test_on_a_write_never_touches_a_note_the_credential_could_not_be_served(
    clean, db_url, on, confirm
):
    db = Database(db_url)
    try:
        _stored(db, "other project", OTHER, "work-safe", "work-safe")
        _stored(db, "no project", None, "work-safe", "work-safe")
        _stored(db, "private text", WORK, "work-safe", "personal")
        _stored(db, "unclassified", WORK, "work-safe", None)
        _stored(db, "stated personal", WORK, "personal", "work-safe", "explicit")
        res = _remember(db, _SCOPED)
    finally:
        db.close()
    # Every stored note is the nearest match and the stub would retire it. None is even
    # put to the confirm call, so the outcome says nothing about what exists.
    assert res["outcome"] == "created" and confirm == []
    assert _live(clean) == sorted(
        [
            "other project",
            "no project",
            "private text",
            "unclassified",
            "stated personal",
            "the new statement",
        ]
    )


def test_on_a_write_still_reconciles_against_a_note_in_its_scope(clean, db_url, on, confirm):
    db = Database(db_url)
    try:
        # Stored personal by the project rule, but the text is work-safe: served, so it
        # is this credential's to contradict.
        old = _stored(db, "in scope", WORK, "personal", "work-safe")
        res = _remember(db, _SCOPED)
    finally:
        db.close()
    assert res["outcome"] == "superseded" and res["prev_id"] == old and len(confirm) == 1
    assert _live(clean) == ["the new statement"]
    # The new note's audience was derived, so it is served once its text is classified.
    assert note_label(clean, res["note_id"]) == (None, None, None, "derived")


def test_off_a_write_is_reconciled_against_the_work_safe_tier_as_before(
    clean, db_url, off, confirm
):
    db = Database(db_url)
    try:
        old = _stored(db, "other project", OTHER, "work-safe", "personal")
        _stored(db, "personal tier", WORK, "personal", "work-safe")
        res = _remember(db, _SCOPED)
    finally:
        db.close()
    assert res["outcome"] == "superseded" and res["prev_id"] == old
    assert _live(clean) == ["personal tier", "the new statement"]


def test_a_stated_audience_is_recorded_and_a_restatement_with_one_makes_it_stated(
    clean, db_url, off, monkeypatch
):
    monkeypatch.setattr(notes_mod, "parse_with_retry", lambda *a, **k: "same")
    db = Database(db_url)
    try:
        kw = dict(type="user", project=None, source_ref=None)
        first = reconcile_note(db, OneHotEmbedder(_SLOT), object(), hook="a rule", body="v1", **kw)
        assert note_label(clean, first["note_id"])[3] == "derived"
        clean.execute(
            "UPDATE notes SET content_audience = 'work-safe', label_version = 1 WHERE id = %s",
            (first["note_id"],),
        )
        again = reconcile_note(
            db, OneHotEmbedder(_SLOT), object(), hook="a rule", body="v2", audience="personal", **kw
        )
        assert again["outcome"] == "updated" and again["note_id"] == first["note_id"]
        # Stated now, and the old verdict went with the old text.
        assert note_label(clean, first["note_id"]) == (None, None, None, "explicit")
        later = reconcile_note(
            db, OneHotEmbedder(_SLOT), object(), hook="a rule", body="v3", audience=None, **kw
        )
        assert later["outcome"] == "updated"
        assert note_label(clean, first["note_id"])[3] == "explicit"  # a restatement keeps it
        stated = reconcile_note(
            db,
            OneHotEmbedder(_SLOT + 5),
            object(),
            hook="another rule",
            body="b",
            audience="personal",
            **kw,
        )
        assert note_label(clean, stated["note_id"])[3] == "explicit"
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Mint: an unstated scope
# ---------------------------------------------------------------------------


def test_on_an_unstated_scope_is_empty_and_off_it_is_inherited(clean, db_url, monkeypatch):
    register_device(clean, "tok-1", trust="work-safe", projects=[WORK], surface_id="one")
    monkeypatch.delenv(surfaces.SERVE_LABELLED_ENV, raising=False)
    assert mint_surface(db_url, "second laptop", None, None)["surface"]["allowed_projects"] == [
        WORK
    ]
    monkeypatch.setenv(surfaces.SERVE_LABELLED_ENV, "1")
    made = mint_surface(db_url, "harness", None, None)["surface"]
    assert made["trust"] == "work-safe" and made["allowed_projects"] == []
    stated = mint_surface(db_url, "harness two", "work-safe", [OTHER])["surface"]
    assert stated["allowed_projects"] == [OTHER]


# ---------------------------------------------------------------------------
# Who may state that a note is work-safe
# ---------------------------------------------------------------------------


def _write(db, slot, hook, **kw):
    return reconcile_note(
        db,
        OneHotEmbedder(slot),
        object(),
        hook=hook,
        body="text",
        type="project",
        project=WORK,
        source_ref=None,
        **kw,
    )["note_id"]


def test_only_a_full_trust_caller_can_state_that_a_note_is_work_safe(reader, db_url, on, judge):
    db = Database(db_url)
    try:
        scope = _SCOPED.audience_filter
        limited = dict(caller_restricted=True, caller_scope=scope)
        by_full = _write(db, 50, "full says safe SECRET", audience="work-safe")
        by_limited = _write(db, 51, "limited says safe SECRET", audience="work-safe", **limited)
        by_limited_ok = _write(db, 52, "limited says safe", audience="work-safe", **limited)
        by_unknown = _write(
            db, 53, "unknown says safe SECRET", audience="work-safe", caller_known=False
        )
        personal = _write(db, 54, "limited says personal", audience="personal", **limited)
    finally:
        db.close()
    ids = [by_full, by_limited, by_limited_ok, by_unknown, personal]
    assert [note_label(reader, i)[3] for i in ids] == [
        "explicit",
        "derived",
        "derived",
        "derived",
        "explicit",
    ]
    # Before the classifier has read them, only the full-trust statement is served.
    assert _served(db_url, ids, _SCOPED) == ["full says safe SECRET"]
    na.label_pending(_connect(db_url), object())
    assert _served(db_url, ids, _SCOPED) == ["full says safe SECRET", "limited says safe"]


def test_a_limited_callers_rewrite_of_a_stated_note_waits_for_the_classifier(
    reader, db_url, on, judge, monkeypatch
):
    monkeypatch.setattr(notes_mod, "parse_with_retry", lambda *a, **k: "same")
    db = Database(db_url)
    try:
        note = _write(db, 55, "the deploy steps", audience="work-safe")  # stated, full trust
        assert _served(db_url, [note], _SCOPED) == ["the deploy steps"]
        res = reconcile_note(
            db,
            OneHotEmbedder(55),
            object(),
            hook="the deploy steps and a SECRET",
            body="text",
            type="project",
            project=WORK,
            source_ref=None,
            audience="work-safe",
            caller_restricted=True,
            caller_scope=_SCOPED.audience_filter,
        )
    finally:
        db.close()
    assert res["outcome"] == "updated" and res["note_id"] == note
    assert note_label(reader, note) == (None, None, None, "derived")
    assert _served(db_url, [note], _SCOPED) == []
    na.label_pending(_connect(db_url), object())
    assert note_label(reader, note)[0] == "personal" and _served(db_url, [note], _SCOPED) == []
