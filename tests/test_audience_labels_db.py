"""Audience labels on episodes, timeline events and preferences (schema 072), and the
stages that write them.

  * **Schema.** The three tables carry a label; rewriting the text clears it.
  * **The labellers** cover every episode newest first, copy an episode's label onto its
    timeline events, label the rest and the preferences from their text, never replace a
    label, and stop without writing when the backend fails.
  * **Coverage and the backfill loop**, and the ``synapse-admin labels`` readout.

What a credential is SERVED under these labels is ``test_label_rule_db.py``.
"""

from __future__ import annotations

import os
import uuid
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

from ingestion import audience_labels, surface_admin  # noqa: E402
from ingestion import episode_audience as ea  # noqa: E402
from ingestion import fact_audience as fa  # noqa: E402
from ingestion import item_audience as ia  # noqa: E402
from ingestion import note_audience as na  # noqa: E402
from ingestion.db import Database  # noqa: E402
from ingestion.llm_client import LLMHTTPError, UsageLimitError, stage_model  # noqa: E402
from ingestion.models import Episode  # noqa: E402
from ingestion.poller import Poller  # noqa: E402
from ingestion.surfaces import LABELS_PROBE, NOTE_LABEL_PROBE, OWN_SURFACE_PROBE  # noqa: E402
from tests.helpers.labels import (  # noqa: E402
    WORK,
    Judge,
    add_episode,
    add_event,
    add_fact,
    add_note,
    add_pref,
    label_of,
    note_label,
    seed_corpus,
    wipe,
)
from tests.helpers.surfaces import register_device, register_full  # noqa: E402

_SCHEMA = Path(__file__).resolve().parent.parent / "schema"


@pytest.fixture()
def clean(conn):
    def _reset():
        for probe in (LABELS_PROBE, NOTE_LABEL_PROBE, OWN_SURFACE_PROBE):
            probe.reset()

    wipe(conn)
    _reset()
    yield conn
    wipe(conn)
    _reset()


@pytest.fixture()
def corpus(clean):
    return seed_corpus(clean)


# ---------------------------------------------------------------------------
# Schema 072: the label columns and their reset triggers
# ---------------------------------------------------------------------------


def test_072_is_registered_and_does_not_block_boot():
    """The labellers probe for the columns and nothing reads them until they exist, so
    the boot guard must start this build on a database still at 071."""
    from ingestion.schema_check import is_optional_migration

    assert "072_audience_labels.sql" in (_SCHEMA.parent / "scripts" / "apply_schema.sh").read_text()
    assert is_optional_migration(_SCHEMA / "072_audience_labels.sql")


def test_the_probe_sees_all_nine_columns(clean, db_url):
    with psycopg.connect(db_url) as c:
        assert LABELS_PROBE.ready(c, "all-nine")
    tx = psycopg.connect(db_url)
    try:
        tx.execute("ALTER TABLE preferences DROP COLUMN label_model")
        LABELS_PROBE.reset()
        assert not LABELS_PROBE.ready(tx, "one-missing")
    finally:
        tx.rollback()
        tx.close()


@pytest.mark.parametrize(
    "table,text_col,make",
    [
        ("episodes", "content", lambda c: add_episode(c, WORK, "a turn", "work-safe")),
        ("timeline_events", "fact", lambda c: add_event(c, "an event", WORK, "work-safe")),
        ("preferences", "pref", lambda c: add_pref(c, "a pref", WORK, "work-safe")),
    ],
)
def test_rewriting_the_text_clears_the_label_and_nothing_else_does(clean, table, text_col, make):
    row_id = make(clean)
    clean.execute(
        f"UPDATE {table} SET label_version = 1, label_model = 'm' WHERE id = %s", (row_id,)
    )
    # A statement that sets the text to what it already is, or touches another column.
    clean.execute(f"UPDATE {table} SET {text_col} = {text_col} WHERE id = %s", (row_id,))
    clean.execute(f"UPDATE {table} SET project = 'moved' WHERE id = %s", (row_id,))
    assert label_of(clean, table, row_id) == ("work-safe", 1, "m")
    clean.execute(f"UPDATE {table} SET {text_col} = {text_col} || ' more' WHERE id = %s", (row_id,))
    assert label_of(clean, table, row_id) == (None, None, None)


@pytest.mark.parametrize("table", ["episodes", "timeline_events", "preferences"])
def test_only_the_two_audiences_are_legal(clean, table):
    make = {
        "episodes": lambda: add_episode(clean, WORK, "t", "restricted"),
        "timeline_events": lambda: add_event(clean, "e", WORK, "restricted"),
        "preferences": lambda: add_pref(clean, "p", WORK, "restricted"),
    }[table]
    with pytest.raises(psycopg.errors.CheckViolation):
        make()


def test_a_grown_turn_comes_back_unlabelled_through_the_ingest_upsert(clean, db_url):
    """The path that really rewrites a turn: the label written for the short text must not
    stand for the longer one."""
    db = Database(db_url)
    try:
        sid = f"lr-{uuid.uuid4().hex[:8]}"
        rec = dict(session_id=sid, sequence=1, project=WORK, source="test")
        ep_id = db.upsert_episode(Episode(content="first half", **rec))
        clean.execute(
            "UPDATE episodes SET audience = 'work-safe', label_version = 1, label_model = 'm' "
            "WHERE id = %s",
            (ep_id,),
        )
        db.upsert_episode(Episode(content="first half and a private second half", **rec))
    finally:
        db.close()
    rows = clean.execute(
        "SELECT content, audience FROM episodes WHERE session_id = %s", (sid,)
    ).fetchall()
    assert rows == [("first half and a private second half", None)]


# ---------------------------------------------------------------------------
# The labellers
# ---------------------------------------------------------------------------


@pytest.fixture()
def judge(monkeypatch):
    j = Judge()
    monkeypatch.setattr(fa, "structured_call", j)
    return j


@pytest.fixture()
def reader(clean):
    """An approved work-safe credential with a project scope: the stages' precondition."""
    register_device(clean, "tok-reader", trust="restricted", projects=[WORK], surface_id="reader")
    return clean


def _connect(db_url):
    return lambda: psycopg.connect(db_url)


def test_every_episode_is_labelled_whatever_its_project_newest_first(reader, db_url, judge):
    a = add_episode(reader, WORK, "a build log")
    b = add_episode(reader, "family", "a SECRET about a relative")
    c = add_episode(reader, None, "a turn with no project")
    stats = ea.label_pending(_connect(db_url), object(), model="m1")
    assert stats.labelled == {"work-safe": 2, "personal": 1}
    assert label_of(reader, "episodes", a) == ("work-safe", ea.LABEL_VERSION, "m1")
    assert label_of(reader, "episodes", b) == ("personal", ea.LABEL_VERSION, "m1")
    assert label_of(reader, "episodes", c)[0] == "work-safe"
    assert judge.seen == ["a turn with no project", "a SECRET about a relative", "a build log"]
    assert "excerpts of conversations" in judge.prompts[0]  # the episode prompt, not the fact one
    assert ea.label_pending(_connect(db_url), object()).labelled == {}
    assert judge.calls == 1


def test_one_private_window_makes_a_long_turn_personal(reader, db_url, judge):
    filler = " ".join(f"line{i}" for i in range(600))
    long_safe = add_episode(reader, WORK, filler)
    long_private = add_episode(reader, WORK, filler + " SECRET " + filler)
    ea.label_pending(_connect(db_url), object(), batch=5, calls=50)
    assert label_of(reader, "episodes", long_safe)[0] == "work-safe"
    assert label_of(reader, "episodes", long_private)[0] == "personal"
    assert judge.calls > 1


def test_an_empty_turn_and_an_oversize_turn_need_no_call(reader, db_url, judge):
    empty = add_episode(reader, WORK, "   ")
    huge = add_episode(reader, WORK, "word " * (ea.WINDOW_CHARS * (ea.MAX_WINDOWS + 2) // 5))
    stats = ea.label_pending(_connect(db_url), object(), model="m1")
    assert label_of(reader, "episodes", empty) == ("work-safe", ea.LABEL_VERSION, "empty")
    assert label_of(reader, "episodes", huge) == ("personal", ea.LABEL_VERSION, "oversize:m1")
    assert judge.calls == 0
    assert stats.labelled == {"work-safe/empty": 1, "personal/oversize": 1}


def test_a_label_is_never_replaced_and_never_lands_on_a_changed_text(reader, db_url, monkeypatch):
    kept = add_episode(reader, WORK, "already labelled SECRET", "work-safe")
    grown = add_episode(reader, WORK, "short text")

    class _Racing(Judge):
        def __call__(self, llm, **kw):
            # The turn grows while the classifier is reading the old text.
            reader.execute(
                "UPDATE episodes SET content = 'short text SECRET' WHERE id = %s", (grown,)
            )
            return super().__call__(llm, **kw)

    monkeypatch.setattr(fa, "structured_call", _Racing())
    ea.label_pending(_connect(db_url), object())
    assert label_of(reader, "episodes", kept)[0] == "work-safe"  # not this stage's to judge
    assert label_of(reader, "episodes", grown)[0] is None  # the verdict was for another text
    monkeypatch.setattr(fa, "structured_call", Judge())
    ea.label_pending(_connect(db_url), object())
    assert label_of(reader, "episodes", grown)[0] == "personal"


def test_the_stage_runs_only_while_a_work_safe_credential_has_a_scope(clean, db_url, judge):
    ep = add_episode(clean, WORK, "a turn")
    register_full(clean)
    register_device(clean, "tok-none", trust="restricted", projects=[], surface_id="none")
    for run in (
        lambda: ea.label_pending(_connect(db_url), object()),
        lambda: ia.label_pending(_connect(db_url), object(), ia.TIMELINE),
        lambda: ia.label_pending(_connect(db_url), object(), ia.PREFERENCES),
    ):
        assert run().skipped == "no work-safe credential has a project scope"
    assert judge.calls == 0 and label_of(clean, "episodes", ep)[0] is None
    # The operator's backfill labels regardless.
    assert ea.label_pending(_connect(db_url), object(), force=True).labelled == {"work-safe": 1}
    ep2 = add_episode(clean, WORK, "another turn")
    register_device(clean, "tok-scoped", trust="restricted", projects=[WORK], surface_id="scoped")
    assert not ea.label_pending(_connect(db_url), object()).skipped
    assert label_of(clean, "episodes", ep2)[0] == "work-safe"


def test_nothing_is_labelled_before_072(reader, db_url, judge):
    ep = add_episode(reader, WORK, "a turn")
    tx = psycopg.connect(db_url)
    try:
        tx.execute("ALTER TABLE timeline_events DROP COLUMN audience CASCADE")
        LABELS_PROBE.reset()
        for stats in (
            ea.label_pending(lambda: nullcontext(tx), object()),
            ia.label_pending(lambda: nullcontext(tx), object(), ia.PREFERENCES),
        ):
            assert stats.skipped == "schema 072 not applied"
    finally:
        tx.rollback()
        tx.close()
    assert judge.calls == 0 and label_of(reader, "episodes", ep)[0] is None


def test_a_usage_limit_or_a_dead_backend_writes_nothing_more(reader, db_url, monkeypatch):
    ids = [add_episode(reader, WORK, f"turn {i}") for i in range(6)]
    monkeypatch.setattr(fa, "structured_call", Judge(fail=UsageLimitError("limit"), fail_after=1))
    stats = ea.label_pending(_connect(db_url), object(), batch=2, calls=3)
    assert stats.stopped == "usage limit" and stats.labelled == {"work-safe": 2}
    monkeypatch.setattr(fa, "structured_call", Judge(fail=LLMHTTPError("HTTP 503")))
    stats = ea.label_pending(_connect(db_url), object(), batch=2, calls=3)
    assert stats.stopped == "classifier failing" and not stats.labelled
    labelled = [i for i in ids if label_of(reader, "episodes", i)[0]]
    assert len(labelled) == 2  # nothing guessed for the rest


def test_one_turn_that_breaks_calls_is_personal_and_does_not_block_the_queue(
    reader, db_url, monkeypatch
):
    good = [add_episode(reader, WORK, f"turn {i}") for i in range(3)]
    bad = add_episode(reader, WORK, "POISON turn")
    more = [add_episode(reader, WORK, f"later turn {i}") for i in range(3)]
    monkeypatch.setattr(fa, "structured_call", Judge(poison="POISON"))
    stats = ea.label_pending(_connect(db_url), object(), batch=4, calls=4, model="m1")
    assert not stats.stopped
    assert label_of(reader, "episodes", bad) == ("personal", ea.LABEL_VERSION, "error:m1")
    assert all(label_of(reader, "episodes", i)[0] == "work-safe" for i in good + more)


def test_workers_split_the_cycle_and_label_the_same_turns(reader, db_url, monkeypatch):
    ids = [
        add_episode(reader, WORK, f"turn {i}" + (" SECRET" if i % 3 == 0 else ""))
        for i in range(12)
    ]
    made: list[object] = []
    seen_llms: set[int] = set()

    class _Tracking(Judge):
        def __call__(self, llm, **kw):
            seen_llms.add(id(llm))
            return super().__call__(llm, **kw)

    monkeypatch.setattr(fa, "structured_call", _Tracking())

    def _make():
        made.append(object())
        return made[-1]

    stats = ea.label_pending(
        _connect(db_url), object(), batch=2, calls=2, workers=3, make_llm=_make
    )
    assert sum(stats.labelled.values()) == 12 and stats.labelled["personal"] == 4
    assert len(made) == 3 and seen_llms == {id(m) for m in made}  # one client per worker
    assert all(label_of(reader, "episodes", i)[0] for i in ids)
    # Without a client factory there is one worker, on the client that was passed.
    more = add_episode(reader, WORK, "one more")
    ea.label_pending(_connect(db_url), object(), batch=2, calls=1, workers=3)
    assert label_of(reader, "episodes", more)[0] == "work-safe"


def test_a_timeline_event_takes_its_source_episodes_label(reader, db_url, judge):
    safe = add_episode(reader, WORK, "t", "work-safe")
    personal = add_episode(reader, WORK, "t", "personal")
    pending = add_episode(reader, WORK, "t", None)
    fallback = add_episode(reader, WORK, "t", "personal")
    reader.execute("UPDATE episodes SET label_model = 'oversize:m' WHERE id = %s", (fallback,))
    ev = {
        "safe": add_event(reader, "from a safe turn SECRET", WORK, source_ref=f"ep:{safe}"),
        "safe-2": add_event(reader, "second event of it", WORK, source_ref=f"ep:{safe}#2"),
        "personal": add_event(reader, "from a personal turn", WORK, source_ref=f"ep:{personal}"),
        "waiting": add_event(reader, "its turn is not labelled", WORK, source_ref=f"ep:{pending}"),
        "fallback": add_event(reader, "its turn was too long", WORK, source_ref=f"ep:{fallback}"),
        "gone": add_event(reader, "its turn was deleted", WORK, source_ref="ep:999999999"),
        "git": add_event(reader, "merged a SECRET branch", WORK),
        "git-safe": add_event(reader, "merged a branch", WORK),
    }
    stats = ia.label_pending(_connect(db_url), object(), ia.TIMELINE, model="m1")
    got = {k: label_of(reader, "timeline_events", v) for k, v in ev.items()}
    assert got["safe"] == got["safe-2"] == ("work-safe", 0, "episode")
    assert got["personal"] == ("personal", 0, "episode")
    assert got["waiting"] == (None, None, None)
    # No episode verdict to copy: judged from their own text.
    assert (
        got["fallback"] == got["gone"] == got["git-safe"] == ("work-safe", fa.LABEL_VERSION, "m1")
    )
    assert got["git"] == ("personal", fa.LABEL_VERSION, "m1")
    assert stats.labelled == {"from episode": 3, "work-safe": 3, "personal": 1}
    assert "its turn is not labelled" not in judge.seen
    # Once the turn is labelled, its event follows on the next cycle.
    reader.execute(
        "UPDATE episodes SET audience = 'personal', label_version = 1, label_model = 'm1' "
        "WHERE id = %s",
        (pending,),
    )
    ia.label_pending(_connect(db_url), object(), ia.TIMELINE)
    assert label_of(reader, "timeline_events", ev["waiting"]) == ("personal", 0, "episode")


def test_live_preferences_are_labelled_from_their_text_and_relabelled_after_a_merge(
    reader, db_url, judge
):
    safe = add_pref(reader, "User wants terse commit messages", WORK)
    private = add_pref(reader, "User wants reminders about a SECRET matter", None)
    retired = add_pref(reader, "an old preference", WORK, retired=True)
    stats = ia.label_pending(_connect(db_url), object(), ia.PREFERENCES, model="m1")
    assert stats.labelled == {"work-safe": 1, "personal": 1}
    assert label_of(reader, "preferences", safe) == ("work-safe", fa.LABEL_VERSION, "m1")
    assert label_of(reader, "preferences", private)[0] == "personal"
    assert label_of(reader, "preferences", retired)[0] is None  # never served, never sent
    assert "Facts" in judge.prompts[0] or "facts" in judge.prompts[0]  # the fact prompt
    db = Database(db_url)
    try:
        db.merge_preference_text(
            safe, "User wants terse commit messages and SECRET detail", None, "m"
        )
    finally:
        db.close()
    assert label_of(reader, "preferences", safe)[0] is None
    ia.label_pending(_connect(db_url), object(), ia.PREFERENCES)
    assert label_of(reader, "preferences", safe)[0] == "personal"


def test_the_poller_runs_both_stages_and_sits_out_after_a_stop(reader, db_url, monkeypatch):
    ep = add_episode(reader, WORK, "a turn")
    ev = add_event(reader, "an event", WORK)
    pref = add_pref(reader, "a preference", WORK)
    monkeypatch.setattr(fa, "structured_call", Judge())
    db = Database(db_url)
    try:
        poller = Poller(db=db, extraction_pipeline=None, audience_llm=object())
        assert poller.label_episode_audience() == 1
        assert poller.label_item_audience() == 2
        assert Poller(db=db, extraction_pipeline=None).label_episode_audience() == 0  # no client
        monkeypatch.setenv("SYNAPSE_EPISODE_AUDIENCE", "0")
        monkeypatch.setenv("SYNAPSE_ITEM_AUDIENCE", "0")
        add_episode(reader, WORK, "another")
        assert poller.label_episode_audience() == 0 and poller.label_item_audience() == 0
        monkeypatch.delenv("SYNAPSE_EPISODE_AUDIENCE")
        monkeypatch.delenv("SYNAPSE_ITEM_AUDIENCE")
        add_event(reader, "another event", WORK)
        monkeypatch.setattr(fa, "structured_call", Judge(fail=UsageLimitError("limit")))
        assert poller.label_episode_audience() == 0 and poller.label_item_audience() == 0
        monkeypatch.setattr(fa, "structured_call", Judge())
        assert poller.label_episode_audience() == 0  # paused
        assert poller.label_item_audience() == 0
    finally:
        db.close()
    assert label_of(reader, "episodes", ep)[0] == "work-safe"
    assert label_of(reader, "timeline_events", ev)[0] == "work-safe"
    assert label_of(reader, "preferences", pref)[0] == "work-safe"


# ---------------------------------------------------------------------------
# Coverage, the backfill loop, the admin readout
# ---------------------------------------------------------------------------


def _by_kind(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        return {r.kind: r for r in audience_labels.coverage(c)}


def test_coverage_counts_each_kind_by_label(corpus, db_url):
    cov = _by_kind(db_url)
    assert (cov["episodes"].work_safe, cov["episodes"].personal, cov["episodes"].pending) == (
        3,
        2,
        2,
    )
    assert (cov["timeline"].work_safe, cov["timeline"].personal, cov["timeline"].pending) == (
        3,
        1,
        2,
    )
    assert (cov["preferences"].work_safe, cov["preferences"].pending) == (3, 1)
    assert (cov["facts"].work_safe, cov["facts"].personal, cov["facts"].pending) == (3, 1, 1)
    assert (cov["notes"].work_safe, cov["notes"].personal, cov["notes"].pending) == (3, 1, 0)
    assert cov["episodes"].total == 7
    assert "pending=2" in cov["episodes"].line() and "labelled=71.4%" in cov["episodes"].line()
    with psycopg.connect(db_url, autocommit=True) as c:
        assert not audience_labels.complete(audience_labels.coverage(c))


def test_a_kind_that_cannot_be_counted_is_not_reported_as_done(clean, db_url):
    tx = psycopg.connect(db_url)
    try:
        tx.execute("ALTER TABLE preferences DROP COLUMN audience CASCADE")
        rows = audience_labels.coverage(tx)
        prefs = next(r for r in rows if r.kind == "preferences")
        assert prefs.missing and "not available" in prefs.line()
        assert not audience_labels.complete(rows)
        # The other kinds are still counted on the same connection.
        assert next(r for r in rows if r.kind == "notes").missing == ""
    finally:
        tx.rollback()
        tx.close()


def test_the_backfill_loop_runs_until_nothing_is_pending(clean, db_url, judge):
    """No work-safe credential exists: the loop is the operator's and labels anyway."""
    eps = [add_episode(clean, f"proj-{i % 3}", f"turn {i}") for i in range(9)]
    ev = add_event(clean, "an event", WORK, source_ref=f"ep:{eps[0]}")
    add_pref(clean, "a preference", WORK)
    add_fact(clean, "bf-1", "a fact", eps[0], None)
    said: list[str] = []
    done = audience_labels.run(
        _connect(db_url), lambda: object(), workers=2, batch=2, report=said.append, key=db_url
    )
    assert done is True and said[-1].startswith("round ")
    cov = _by_kind(db_url)
    assert all(cov[k].pending == 0 for k in ("episodes", "timeline", "preferences", "facts"))
    assert label_of(clean, "timeline_events", ev) == ("work-safe", 0, "episode")
    with psycopg.connect(db_url, autocommit=True) as c:
        assert audience_labels.complete([r for r in audience_labels.coverage(c) if r.kind != "web"])


def test_the_backfill_loop_stops_when_the_backend_does(clean, db_url, monkeypatch):
    add_episode(clean, WORK, "a turn")
    monkeypatch.setattr(fa, "structured_call", Judge(fail=UsageLimitError("limit")))
    said: list[str] = []
    assert audience_labels.run(_connect(db_url), lambda: object(), report=said.append) is False
    assert len(said) == 1 and "usage limit" in said[0]


def test_the_admin_readout_says_what_is_pending(corpus, db_url, capsys):
    assert surface_admin.main(["--db-url", db_url, "labels"]) == 1  # something is pending
    out = capsys.readouterr().out
    assert "episodes" in out and "pending=2" in out
    # Web research left unlabelled by another test file would keep the exit code at 1.
    tables = ("episodes", "timeline_events", "preferences", "kg_relationships", "web_artifacts")
    with psycopg.connect(db_url, autocommit=True) as c:
        for table in tables:
            c.execute(f"UPDATE {table} SET audience = 'personal' WHERE audience IS NULL")
    assert surface_admin.main(["--db-url", db_url, "labels"]) == 0
    assert "pending=0" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# A turn that keeps breaking calls, a new prompt version, the request lead, no index
# ---------------------------------------------------------------------------

#: Six windows, and every one of them breaks the call it is in.
_POISON_TURN = " ".join(["POISON"] * 500)


def _cycle(db_url):
    return ea.label_pending(_connect(db_url), object(), batch=4, calls=4, model="m1")


def test_a_turn_that_breaks_every_call_is_tried_alone_after_three_cycles(
    reader, db_url, monkeypatch
):
    """It is the newest pending turn, so every cycle starts with it and stops there. The
    strikes take it out of the way, and alone it is shown to be the cause."""
    good = [add_episode(reader, WORK, f"turn {i}") for i in range(3)]
    bad = add_episode(reader, WORK, _POISON_TURN)
    assert len(ea.windows(_POISON_TURN)) == 6
    monkeypatch.setattr(fa, "structured_call", Judge(poison="POISON"))
    for n in range(1, ea.STRIKE_LIMIT + 1):
        stats = _cycle(db_url)
        assert stats.stopped == "classifier failing" and not stats.labelled
        assert label_of(reader, "episodes", bad) == (None, None, f"|failed:{n}")
        assert all(label_of(reader, "episodes", i) == (None, None, None) for i in good)
    stats = _cycle(db_url)
    assert not stats.stopped
    assert stats.labelled == {"work-safe": 3, "personal/error": 1}
    assert label_of(reader, "episodes", bad) == ("personal", ea.LABEL_VERSION, "error:m1")
    assert all(label_of(reader, "episodes", i)[0] == "work-safe" for i in good)


def test_an_outage_never_labels_a_suspect(reader, db_url, monkeypatch):
    suspect = add_episode(reader, WORK, "an ordinary turn")
    reader.execute("UPDATE episodes SET label_model = '|failed:3' WHERE id = %s", (suspect,))
    # The backend is down: the probe before the turn fails.
    monkeypatch.setattr(fa, "structured_call", Judge(fail=LLMHTTPError("HTTP 503")))
    assert _cycle(db_url).stopped == "classifier failing"
    assert label_of(reader, "episodes", suspect) == (None, None, "|failed:3")
    # It goes down after the first probe: the turn fails, and so does the probe after it.
    dying = Judge(fail=LLMHTTPError("HTTP 503"), fail_after=1)
    monkeypatch.setattr(fa, "structured_call", dying)
    stats = _cycle(db_url)
    assert stats.stopped == "classifier failing" and not stats.labelled and dying.calls > 2
    assert label_of(reader, "episodes", suspect) == (None, None, "|failed:3")
    # It is back: the suspect was never the cause, and gets an ordinary label.
    monkeypatch.setattr(fa, "structured_call", Judge())
    assert _cycle(db_url).labelled == {"work-safe": 1}
    assert label_of(reader, "episodes", suspect) == ("work-safe", ea.LABEL_VERSION, "m1")


def test_the_backfill_loop_gets_past_a_turn_that_breaks_calls(clean, db_url, monkeypatch):
    good = [add_episode(clean, WORK, f"turn {i}") for i in range(3)]
    bad = add_episode(clean, WORK, _POISON_TURN)
    monkeypatch.setattr(fa, "structured_call", Judge(poison="POISON"))
    said: list[str] = []
    done = audience_labels.run(
        _connect(db_url), lambda: object(), workers=1, batch=4, report=said.append, key=db_url
    )
    assert done is True and len(said) == ea.STRIKE_LIMIT + 2
    assert label_of(clean, "episodes", bad)[::2] == ("personal", "error:" + stage_model(ea.STAGE))
    assert all(label_of(clean, "episodes", i)[0] == "work-safe" for i in good)


def test_the_backfill_loop_gives_up_on_an_outage_with_nothing_labelled(clean, db_url, monkeypatch):
    ids = [add_episode(clean, WORK, f"turn {i}") for i in range(3)]
    monkeypatch.setattr(fa, "structured_call", Judge(fail=LLMHTTPError("HTTP 503")))
    said: list[str] = []
    done = audience_labels.run(
        _connect(db_url), lambda: object(), workers=1, report=said.append, key=db_url
    )
    assert done is False and len(said) == ea.STRIKE_LIMIT + 2
    assert all(label_of(clean, "episodes", i)[0] is None for i in ids)


def test_the_backfill_holds_batch_and_workers_to_the_stage_limits(clean, db_url, monkeypatch):
    seen: dict[str, int] = {}

    def _episodes(connect, llm, **kw):
        if "workers" in kw:  # the episodes; notes go through the same function
            seen.update(batch=kw["batch"], workers=kw["workers"])
        return ea.LabelStats()

    def _facts(connect, llm, **kw):
        seen["fact_batch"] = kw["batch"]
        return fa.LabelStats()

    monkeypatch.setattr(ea, "label_pending", _episodes)
    monkeypatch.setattr(fa, "label_pending", _facts)
    audience_labels.run(
        _connect(db_url),
        lambda: object(),
        workers=10**6,
        batch=10**6,
        max_rounds=1,
        report=lambda s: None,
        key=db_url,
    )
    assert seen == {"batch": ea.MAX_BATCH, "workers": ea.MAX_WORKERS, "fact_batch": fa.MAX_BATCH}
    # The stage clamps for itself too: a caller cannot ask for a larger call.
    add_episode(clean, WORK, "a turn")
    monkeypatch.undo()
    monkeypatch.setattr(fa, "structured_call", Judge())
    assert ea.label_pending(_connect(db_url), object(), batch=10**6, force=True).labelled


def test_every_window_of_a_turn_carries_its_request(reader, db_url, judge):
    filler = " ".join(f"line{i}" for i in range(400))
    add_episode(reader, WORK, filler, human_turn="summarise  the\nbuild log")
    ea.label_pending(_connect(db_url), object(), calls=10)
    assert len(judge.seen) > 2
    assert all(line.startswith("[user asked: summarise the build log] ") for line in judge.seen)


def test_a_private_request_makes_every_window_of_its_turn_private(reader, db_url, judge):
    filler = " ".join(f"line{i}" for i in range(400))
    ep = add_episode(reader, WORK, filler, human_turn="look up my SECRET thing")
    ea.label_pending(_connect(db_url), object(), calls=10)
    assert label_of(reader, "episodes", ep)[0] == "personal"


def test_a_new_prompt_version_makes_old_labels_pending_again(reader, db_url, judge, monkeypatch):
    ep = add_episode(reader, WORK, "a SECRET turn", "work-safe")
    copied = add_event(reader, "an event", WORK, "work-safe", source_ref=f"ep:{ep}")
    reader.execute(
        "UPDATE timeline_events SET label_version = 0, label_model = 'episode' WHERE id = %s",
        (copied,),
    )
    own = add_event(reader, "a SECRET event", WORK, "work-safe")
    pref = add_pref(reader, "a SECRET preference", WORK, "work-safe")
    reader.execute("UPDATE timeline_events SET label_version = 1 WHERE id = %s", (own,))
    reader.execute("UPDATE preferences SET label_version = 1 WHERE id = %s", (pref,))
    note = add_note(reader, "a SECRET note", WORK, "work-safe")
    stated = add_note(reader, "stated SECRET note", WORK, "work-safe", source="explicit")

    def _run_all():
        return [
            ea.label_pending(_connect(db_url), object(), model="m2"),
            na.label_pending(_connect(db_url), object(), model="m2"),
            ia.label_pending(_connect(db_url), object(), ia.TIMELINE, model="m2"),
            ia.label_pending(_connect(db_url), object(), ia.PREFERENCES, model="m2"),
        ]

    assert all(not s.labelled for s in _run_all()) and judge.calls == 0  # all current
    monkeypatch.setattr(ea, "LABEL_VERSION", 2)
    monkeypatch.setattr(fa, "LABEL_VERSION", 2)
    cov = _by_kind(db_url)
    pending = {k: cov[k].pending for k in ("episodes", "timeline", "preferences", "notes")}
    assert pending == {"episodes": 1, "timeline": 1, "preferences": 1, "notes": 1}
    # Until it is relabelled an item is served as it was.
    assert label_of(reader, "episodes", ep) == ("work-safe", 1, "test-model")

    _run_all()
    assert label_of(reader, "episodes", ep) == ("personal", 2, "m2")
    assert label_of(reader, "timeline_events", copied) == ("personal", 0, "episode")
    assert label_of(reader, "timeline_events", own) == ("personal", 2, "m2")
    assert label_of(reader, "preferences", pref) == ("personal", 2, "m2")
    assert note_label(reader, note)[:3] == ("personal", 2, "m2")
    assert note_label(reader, stated)[:3] == ("work-safe", 1, "test-model")  # stated: not sent
    cov = _by_kind(db_url)
    assert all(cov[k].pending == 0 for k in ("episodes", "timeline", "preferences", "notes"))
    calls = judge.calls
    assert all(not s.labelled for s in _run_all()) and judge.calls == calls


def test_a_strike_on_a_label_that_is_being_replaced_leaves_the_label(reader, db_url, monkeypatch):
    ep = add_episode(reader, WORK, _POISON_TURN, "work-safe")
    monkeypatch.setattr(ea, "LABEL_VERSION", 2)
    monkeypatch.setattr(fa, "structured_call", Judge(poison="POISON"))
    assert _cycle(db_url).stopped == "classifier failing"
    assert label_of(reader, "episodes", ep) == ("work-safe", 1, "test-model|failed:1")
    _cycle(db_url)
    assert label_of(reader, "episodes", ep) == ("work-safe", 1, "test-model|failed:2")


def test_no_index_holds_a_label_column_so_a_label_write_can_be_a_hot_update(clean):
    rows = clean.execute(
        "SELECT tablename, indexdef FROM pg_indexes "
        "WHERE tablename IN ('episodes', 'timeline_events', 'preferences', 'notes')"
    ).fetchall()
    assert rows
    for table, indexdef in rows:
        names = ("label_version", "label_model", "content_audience", "audience_source")
        if table != "notes":  # notes.audience is schema 053's and is not written by a labeller
            names += ("audience",)
        assert not any(n in indexdef for n in names), indexdef


def test_preferences_that_break_every_call_are_tried_alone_after_three_cycles(
    reader, db_url, monkeypatch
):
    good = [add_pref(reader, f"a rule {i}", WORK) for i in range(2)]
    bad = [add_pref(reader, f"POISON rule {i}", WORK) for i in range(4)]
    monkeypatch.setattr(fa, "structured_call", Judge(poison="POISON"))

    def cycle():
        return ia.label_pending(
            _connect(db_url), object(), ia.PREFERENCES, batch=2, calls=4, model="m1"
        )

    for n in range(1, ea.STRIKE_LIMIT + 1):
        stats = cycle()
        assert stats.stopped == "classifier failing" and not stats.labelled
        assert all(label_of(reader, "preferences", i) == (None, None, f"|failed:{n}") for i in bad)
        assert all(label_of(reader, "preferences", i)[0] is None for i in good)
    stats = cycle()
    assert not stats.stopped and stats.labelled == {"work-safe": 2, "personal/error": 4}
    assert all(
        label_of(reader, "preferences", i) == ("personal", fa.LABEL_VERSION, "error:m1")
        for i in bad
    )
    assert all(label_of(reader, "preferences", i)[0] == "work-safe" for i in good)


def test_an_outage_never_labels_a_suspect_preference(reader, db_url, monkeypatch):
    pref = add_pref(reader, "an ordinary rule", WORK)
    reader.execute("UPDATE preferences SET label_model = '|failed:3' WHERE id = %s", (pref,))
    for judge in (
        Judge(fail=LLMHTTPError("HTTP 503")),
        Judge(fail=LLMHTTPError("HTTP 503"), fail_after=1),  # down after the first probe
    ):
        monkeypatch.setattr(fa, "structured_call", judge)
        stats = ia.label_pending(_connect(db_url), object(), ia.PREFERENCES, model="m1")
        assert stats.stopped == "classifier failing" and not stats.labelled
        assert label_of(reader, "preferences", pref) == (None, None, "|failed:3")
    monkeypatch.setattr(fa, "structured_call", Judge())
    ia.label_pending(_connect(db_url), object(), ia.PREFERENCES, model="m1")
    assert label_of(reader, "preferences", pref) == ("work-safe", fa.LABEL_VERSION, "m1")
