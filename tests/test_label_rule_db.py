"""Two trust levels and the label rule against a real database (schema 073; the labels
are schema 072, ``test_audience_labels_db.py``).

  * **Schema 073.** ``restricted`` rows become ``work-safe``; both spellings stay legal
    and resolve to the same verdict; a mint before 073 stores the old spelling.
  * **Off is the old serve.** With ``SYNAPSE_SERVE_LABELLED`` unset a work-safe credential
    is served what a restricted surface was: labels are not read on any path.
  * **On is one rule.** An item is served iff it is labelled work-safe and its project is
    in scope, on every read path; ``*`` is every project; own uploads stay readable; an
    unlabelled item is never served. The leak test at the end is the done criterion: a
    credential scoped to one project is served nothing personal.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import psycopg
import pytest
from psycopg.rows import dict_row

_DB_URL = os.environ.get(
    "SYNAPSE_TEST_URL", "postgresql://synapse:synapse@127.0.0.1:5432/synapse_test"
)

try:
    _probe = psycopg.connect(_DB_URL, connect_timeout=2)
    _probe.close()
except Exception:  # pragma: no cover - environment dependent
    pytest.skip("no test DB reachable", allow_module_level=True)

from ingestion import episode_audience as ea  # noqa: E402
from ingestion import fact_audience as fa  # noqa: E402
from ingestion import surface_admin, surfaces  # noqa: E402
from ingestion.db import Database  # noqa: E402
from ingestion.db_notes import select_board_notes  # noqa: E402
from ingestion.surfaces import (  # noqa: E402
    FULL_TRUST,
    LABELS_PROBE,
    NOTE_LABEL_PROBE,
    OWN_SURFACE_PROBE,
    TRUST_RENAME_PROBE,
    UNKNOWN_SURFACE,
    SurfaceTrust,
    mint_surface,
    resolve_caller,
    revoke_surface,
    token_hash,
)
from mcp_server import kg_pg  # noqa: E402
from mcp_server.board import _banner_stats  # noqa: E402
from mcp_server.preferences_routes import _top_rows  # noqa: E402
from mcp_server.timeline_routes import _recent_events  # noqa: E402
from tests.helpers.embed import onehot  # noqa: E402
from tests.helpers.labels import (  # noqa: E402
    WORK,
    Judge,
    add_episode,
    add_event,
    add_fact,
    add_note,
    add_pref,
    label_of,
    seed_corpus,
    wipe,
)
from tests.helpers.surfaces import clear_surfaces, register_device, register_full  # noqa: E402

_SCHEMA = Path(__file__).resolve().parent.parent / "schema"

#: A work-safe credential scoped to WORK, one scoped to every project, one to nothing.
_SCOPED = SurfaceTrust(
    surface_id="dev-scoped", allowed_projects=(WORK,), known=True, credential_bound=True
)
_EVERY = SurfaceTrust(
    surface_id="dev-every", allowed_projects=("*",), known=True, credential_bound=True
)
_EMPTY = SurfaceTrust(surface_id="dev-empty", known=True, credential_bound=True)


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
def corpus(clean):
    return seed_corpus(clean)


@pytest.fixture()
def off(monkeypatch):
    monkeypatch.delenv(surfaces.SERVE_LABELLED_ENV, raising=False)


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv(surfaces.SERVE_LABELLED_ENV, "1")


# ---------------------------------------------------------------------------
# Schema 073: two trust levels
# ---------------------------------------------------------------------------


def test_073_is_registered_after_072_and_does_not_block_boot():
    """Both spellings are read alike, so the boot guard must start this build on a
    database still at 072 (the image lands before the migration is applied)."""
    from ingestion.schema_check import is_optional_migration

    runner = (_SCHEMA.parent / "scripts" / "apply_schema.sh").read_text()
    assert runner.index("072_audience_labels.sql") < runner.index("073_work_safe_trust.sql")
    assert is_optional_migration(_SCHEMA / "073_work_safe_trust.sql")


def test_073_renames_restricted_rows_and_is_a_no_op_twice(clean, db_url):
    register_device(
        clean, "tok-old-spelling", trust="restricted", projects=[WORK], surface_id="old"
    )
    register_full(clean)
    sql = (_SCHEMA / "073_work_safe_trust.sql").read_text()
    for _ in range(2):
        clean.execute(sql)
        rows = dict(clean.execute("SELECT surface_id, trust FROM surfaces").fetchall())
        assert rows["old"] == "work-safe" and "full" in rows.values()
    # The device still resolves, to the same scope.
    st = resolve_caller(db_url, token_hash_hex=token_hash("tok-old-spelling"))
    assert (st.trust, st.allowed_projects, st.known) == ("work-safe", (WORK,), True)


def test_a_row_073_has_not_reached_resolves_to_the_same_verdict(clean, db_url):
    register_device(clean, "tok-a", trust="restricted", projects=[WORK], surface_id="a")
    register_device(clean, "tok-b", trust="work-safe", projects=[WORK], surface_id="b")
    a = resolve_caller(db_url, token_hash_hex=token_hash("tok-a"))
    b = resolve_caller(db_url, token_hash_hex=token_hash("tok-b"))
    assert (a.trust, a.allowed_projects) == (b.trust, b.allowed_projects) == ("work-safe", (WORK,))


def test_mint_writes_work_safe_and_revoke_resets_to_it(clean, db_url):
    out = mint_surface(db_url, "laptop", "restricted", [WORK])  # a released client's word
    sid = out["surface"]["surface_id"]
    assert out["surface"]["trust"] == "work-safe"
    stored = clean.execute("SELECT trust FROM surfaces WHERE surface_id = %s", (sid,)).fetchone()
    assert stored == ("work-safe",)
    full = mint_surface(db_url, "desk", "full", [])["surface"]["surface_id"]
    assert revoke_surface(db_url, full) == 1
    assert clean.execute(
        "SELECT trust, status FROM surfaces WHERE surface_id = %s", (full,)
    ).fetchone() == ("work-safe", "revoked")


def test_before_073_the_work_safe_level_is_stored_in_the_old_spelling(clean, db_url):
    """Image first, migration second: a mint in between must not hit the old CHECK."""
    tx = psycopg.connect(db_url)
    try:
        tx.execute("ALTER TABLE surfaces DROP CONSTRAINT surfaces_trust_chk")
        tx.execute(
            "ALTER TABLE surfaces ADD CONSTRAINT surfaces_trust_chk "
            "CHECK (trust IN ('full', 'restricted'))"
        )
        TRUST_RENAME_PROBE.reset()
        assert surfaces._stored_trust(tx, "pre-073", "work-safe") == "restricted"
        assert surfaces._stored_trust(tx, "pre-073", "full") == "full"
    finally:
        tx.rollback()
        tx.close()
    TRUST_RENAME_PROBE.reset()
    with psycopg.connect(db_url) as c:
        assert surfaces._stored_trust(c, "post-073", "work-safe") == "work-safe"


def test_an_unstated_scope_inherits_the_others_but_never_every_project(clean, db_url):
    register_device(clean, "tok-1", trust="work-safe", projects=[WORK], surface_id="one")
    register_device(clean, "tok-2", trust="work-safe", projects=["*"], surface_id="two")
    inherited = mint_surface(db_url, "second laptop", None, None)["surface"]
    assert inherited["trust"] == "work-safe" and inherited["allowed_projects"] == [WORK]
    stated = mint_surface(db_url, "harness", "work-safe", ["*"])["surface"]
    assert stated["allowed_projects"] == ["*"]


def test_the_admin_cli_mints_the_every_project_scope(clean, db_url, capsys):
    assert surface_admin.main(["--db-url", db_url, "mint", "harness", "--projects", "*"]) == 0
    assert "trust=work-safe" in capsys.readouterr().out
    row = clean.execute("SELECT trust, allowed_projects FROM surfaces").fetchone()
    assert row == ("work-safe", ["*"])


def test_either_spelling_of_the_level_starts_the_label_stages(clean, db_url, monkeypatch):
    monkeypatch.setattr(fa, "structured_call", Judge())
    for n, trust in enumerate(("restricted", "work-safe")):
        clear_surfaces(clean)
        ep = add_episode(clean, WORK, f"a turn {n}")
        register_device(clean, f"tok-{n}", trust=trust, projects=[WORK], surface_id=f"dev-{n}")
        stats = ea.label_pending(lambda: psycopg.connect(db_url), object())
        assert not stats.skipped, trust
        assert label_of(clean, "episodes", ep)[0] == "work-safe"


@pytest.mark.parametrize("value,state", [(None, "off"), ("1", "on")])
def test_the_admin_readout_names_the_switch(clean, db_url, capsys, monkeypatch, value, state):
    if value is None:
        monkeypatch.delenv(surfaces.SERVE_LABELLED_ENV, raising=False)
    else:
        monkeypatch.setenv(surfaces.SERVE_LABELLED_ENV, value)
    surface_admin.main(["--db-url", db_url, "labels"])
    out = capsys.readouterr().out
    assert f"label rule (SYNAPSE_SERVE_LABELLED) in this process: {state}" in out


# ---------------------------------------------------------------------------
# Serving. One corpus, read with the switch off and on.
# ---------------------------------------------------------------------------


class _Emb:
    def embed(self, texts, task="document"):
        return [onehot(0) for _ in texts]


def _engine(db_url):
    """A Recall whose embedding and rerank are stubbed; the episode legs stay real."""
    from mcp_server.recall import Recall

    r = Recall(db_url, "")
    r._ensure_embedder = lambda: _Emb()
    r._rerank_pool_scored = lambda q, pool: [(i, 0.9) for i in range(len(pool))]
    r._compact_to_passages = lambda q, eps, n, **_k: [
        {"id": e["id"], "text": e.get("content", "")} for e in eps
    ]
    r._search_web_reranked = lambda q, emb, **_k: []
    r._search_kg = lambda *a, **k: ([], [])
    r._fetch_superseded_pairs_pg = lambda *a, **k: []
    r._surface_supersessions = lambda *a, **k: []
    r._episode_supersessions = lambda *a, **k: {}
    r._increment_retrieval_counts = lambda ids: None
    r._increment_fact_retrieval_counts = lambda *a, **k: None
    r._record_metrics = lambda m: None
    r._search_notes = lambda *a, **k: []
    return r


def _key(text: str) -> str:
    return text.removeprefix("widget ").rsplit(" ", 1)[0].replace(" ", "-")


def _read(db_url, corpus, st) -> dict[str, list[str]]:
    """What ``st`` is served on every read path, as sorted state keys per path."""
    r = _engine(db_url)
    own = st.own_surface
    allowed = st.project_filter
    out = r.recall("widget", trust=st)
    assert "warnings" not in out, out.get("warnings")
    served = {
        "recall": [_key(e["text"]) for e in out.get("episodes") or []],
        "full_turns": [
            _key(e["content"]) for e in r.recall_episodes("widget", trust=st)["episodes"]
        ],
        "fetch": [
            _key(e["content"])
            for e in r.fetch([f"e:{i}" for i in corpus["eps"].values()], trust=st)["episodes"]
        ],
        "banner": [str(_banner_stats(db_url, allowed_projects=allowed, own_surface=own)[0])],
        "timeline": [
            e["fact"].removesuffix(" event")
            for e in _recent_events(db_url, 30, 0, 20, None, allowed, own)
        ],
        "preferences": [p["pref"].removesuffix(" pref") for p in _top_rows(db_url, 50, allowed)],
    }
    db = Database(db_url)
    try:
        ids = list(corpus["notes"].values())
        got = db.get_notes_by_ids(ids, audience=st.audience_filter)
        served["notes"] = [n["hook"].removesuffix(" note").replace(" ", "-") for n in got]
    finally:
        db.close()
    with psycopg.connect(db_url, row_factory=dict_row) as c:
        board = select_board_notes(c, "default", WORK, st.audience_filter)
        served["board_notes"] = [n["hook"].removesuffix(" note").replace(" ", "-") for n in board]
    if allowed is None or allowed:
        with psycopg.connect(db_url) as c:
            facts, _seeds = kg_pg.search_kg_postgres(
                c, "widget", onehot(0), "default", [], 20, allowed
            )
        served["facts"] = [_key(f["fact"]).removeprefix("f-") for f in facts]
    else:
        served["facts"] = []  # recall skips the KG legs for an empty allowlist
    return {k: sorted(v) for k, v in served.items()}


_IN_WORK = ["pending", "personal", "safe"]


def test_off_a_work_safe_credential_is_served_as_a_restricted_surface_always_was(
    corpus, db_url, off, conn
):
    """The labels exist and are ignored: project allowlist, own uploads, the work-safe
    notes tier, provenance-proven facts with the 066 label."""
    got = _read(db_url, corpus, _SCOPED)
    episodes = sorted([*_IN_WORK, "own-pending"])
    assert got["recall"] == got["full_turns"] == got["fetch"] == episodes
    assert got["banner"] == ["4"]
    assert got["timeline"] == sorted([*_IN_WORK, "own-pending"])
    assert got["preferences"] == _IN_WORK
    # Notes: the tier alone, whatever the project.
    assert got["notes"] == ["global-safe", "other-safe", "safe"]
    assert got["board_notes"] == ["global-safe", "safe"]
    # Facts: provenance inside the allowlist AND (work-safe OR unlabelled before the
    # cutover). The corpus's unlabelled fact is newer than the cutover stamp.
    assert got["facts"] == ["safe"]


def test_off_the_labels_change_nothing_at_all(corpus, db_url, off, conn):
    """Same corpus, every episode/event/preference label wiped: the serve is identical.
    This is the check that the old path does not read the new columns."""
    before = _read(db_url, corpus, _SCOPED)
    for table in ("episodes", "timeline_events", "preferences"):
        conn.execute(
            f"UPDATE {table} SET audience = NULL, label_version = NULL, label_model = NULL"
        )
    assert _read(db_url, corpus, _SCOPED) == before
    for table in ("episodes", "timeline_events", "preferences"):
        conn.execute(f"UPDATE {table} SET audience = 'personal'")
    assert _read(db_url, corpus, _SCOPED) == before


def test_off_serving_does_not_need_schema_072(corpus, db_url, off):
    """Image first, 072 later: with the switch off no statement names the label columns."""
    tx = psycopg.connect(db_url, autocommit=False)
    try:
        for table in ("episodes", "timeline_events", "preferences"):
            for col in ("audience", "label_version", "label_model"):
                tx.execute(f"ALTER TABLE {table} DROP COLUMN {col} CASCADE")
        for allowed, own in ((_SCOPED.project_filter, "dev-scoped"), (None, None)):
            scope = surfaces.episode_scope_sql(allowed, own)
            where, params = scope if scope else ("TRUE", [])
            n = tx.execute(f"SELECT count(*) FROM episodes WHERE {where}", params).fetchone()[0]
            m = tx.execute(
                f"SELECT count(*) FROM timeline_events WHERE {where}", params
            ).fetchone()[0]
            assert (n, m) == ((4, 4) if allowed is not None else (7, 6))
    finally:
        tx.rollback()
        tx.close()


def test_on_a_scoped_credential_is_served_labelled_items_of_its_projects_only(corpus, db_url, on):
    got = _read(db_url, corpus, _SCOPED)
    # Its own upload stays readable though unlabelled and outside the scope.
    assert got["recall"] == got["full_turns"] == got["fetch"] == ["own-pending", "safe"]
    assert got["banner"] == ["2"]
    assert got["timeline"] == ["own-pending", "safe"]
    assert got["preferences"] == ["safe"]
    # A note needs its project in scope too: the global and the other project's are out.
    assert got["notes"] == got["board_notes"] == ["safe"]
    # No unlabelled fall-through, and provenance must still sit inside the scope.
    assert got["facts"] == ["safe"]


def test_on_every_project_is_the_label_alone(corpus, db_url, on):
    got = _read(db_url, corpus, _EVERY)
    safe = ["noproj-safe", "other-safe", "safe"]
    assert got["recall"] == got["full_turns"] == got["fetch"] == safe
    assert got["banner"] == ["3"]
    assert got["timeline"] == got["preferences"] == safe
    assert got["notes"] == ["global-safe", "other-safe", "safe"]
    assert got["facts"] == ["noprov-safe", "other-safe", "safe"]


@pytest.mark.parametrize("st", [_EMPTY, UNKNOWN_SURFACE], ids=["empty-scope", "unknown"])
def test_on_an_empty_scope_is_served_nothing(corpus, db_url, on, st):
    got = _read(db_url, corpus, st)
    assert all(v in ([], ["0"]) for v in got.values()), got


@pytest.mark.parametrize("switch", ["off", "on"])
def test_full_trust_is_served_everything_either_way(corpus, db_url, monkeypatch, switch):
    if switch == "on":
        monkeypatch.setenv(surfaces.SERVE_LABELLED_ENV, "1")
    else:
        monkeypatch.delenv(surfaces.SERVE_LABELLED_ENV, raising=False)
    got = _read(db_url, corpus, FULL_TRUST)
    assert len(got["recall"]) == len(got["fetch"]) == 7 and got["banner"] == ["7"]
    assert len(got["timeline"]) == 6 and len(got["preferences"]) == 5
    assert len(got["notes"]) == 4 and len(got["facts"]) == 5


def test_on_a_fetched_session_shows_only_its_labelled_turns(clean, db_url, on):
    sid = f"lr-{uuid.uuid4().hex[:8]}"
    add_episode(clean, WORK, "turn one safe", "work-safe", session_id=sid, seq=1)
    add_episode(clean, WORK, "turn two personal", "personal", session_id=sid, seq=2)
    add_episode(clean, WORK, "turn three pending", None, session_id=sid, seq=3)
    out = _engine(db_url).fetch_session(sid, trust=_SCOPED)
    assert [t.get("head") or t.get("content") for t in out["turns"]] == ["turn one safe"]
    hidden = f"lr-{uuid.uuid4().hex[:8]}"
    add_episode(clean, WORK, "all personal", "personal", session_id=hidden)
    assert "error" in _engine(db_url).fetch_session(hidden, trust=_SCOPED)


def test_on_the_session_start_routes_follow_the_bearer(clean, db_url, on):
    """/timeline/recent and /preferences/top through HTTP, scoped by a real device row."""
    from fastmcp import FastMCP
    from starlette.testclient import TestClient

    from mcp_server.preferences_routes import register as reg_prefs
    from mcp_server.timeline_routes import register as reg_timeline

    tok = f"tok-{uuid.uuid4().hex}"
    register_device(clean, tok, trust="work-safe", projects=[WORK])
    for key, audience in (("safe", "work-safe"), ("personal", "personal"), ("pending", None)):
        add_event(clean, f"{key} event", WORK, audience)
        add_pref(clean, f"{key} pref", WORK, audience)

    def _trust(request):
        bearer = request.headers.get("authorization", "").removeprefix("Bearer ")
        return resolve_caller(db_url, token_hash_hex=token_hash(bearer))

    m = FastMCP("test-label-rule")
    reg_timeline(m, db_url, lambda r: True, "", _trust)
    reg_prefs(m, db_url, lambda r: True, _trust)
    with TestClient(m.http_app()) as client:
        h = {"Authorization": f"Bearer {tok}"}
        tl = client.post("/timeline/recent", json={"days": 30, "min_salience": 0}, headers=h)
        pr = client.get("/preferences/top?limit=50", headers=h)
    assert [i["fact"] for i in tl.json()["items"]] == ["safe event"]
    assert [i["pref"] for i in pr.json()["items"]] == ["safe pref"]


def test_on_without_schema_072_the_reads_fail_closed(corpus, db_url, on):
    """The switch turned on too early: a statement that names a missing column raises,
    and nothing is served in its place."""
    tx = psycopg.connect(db_url, autocommit=False)
    try:
        tx.execute("ALTER TABLE episodes DROP COLUMN audience CASCADE")
        where, params = surfaces.episode_scope_sql(_SCOPED.project_filter, None)
        with pytest.raises(psycopg.errors.UndefinedColumn):
            tx.execute(f"SELECT count(*) FROM episodes WHERE {where}", params)
    finally:
        tx.rollback()
        tx.close()


def test_a_scoped_work_safe_credential_is_served_no_personal_item_on_any_path(clean, db_url, on):
    """The leak test. One project in scope; personal material sits INSIDE that project
    (a memory search quoted in a work turn, a preference, an event, a fact, a note) and
    in other projects. Every one is labelled personal or not labelled. Nothing that
    carries the marker may come back on any read path, and the work-safe item of each
    kind does."""
    marker = "PRIVATEMARK"
    safe_ep = add_episode(clean, WORK, "widget build fix turn", "work-safe")
    eps = {
        "safe": safe_ep,
        "quoted": add_episode(clean, WORK, f"widget turn quoting {marker} salary talk", "personal"),
        "fresh": add_episode(clean, WORK, f"widget turn {marker} not labelled yet", None),
        "elsewhere": add_episode(clean, "career", f"widget {marker} interview prep", "personal"),
        "elsewhere-safe": add_episode(clean, "career", f"widget {marker} mislabelled", "work-safe"),
    }
    add_event(clean, "shipped the widget build fix", WORK, "work-safe")
    add_event(clean, f"{marker} recruiter call", WORK, "personal")
    add_event(clean, f"{marker} unlabelled event", WORK, None)
    add_pref(clean, "User wants terse commit messages", WORK, "work-safe")
    add_pref(clean, f"{marker} User only wants permanent roles", WORK, "personal")
    add_pref(clean, f"{marker} unlabelled pref", WORK, None)
    notes = [
        add_note(clean, "widget build note", WORK, "work-safe"),
        add_note(clean, f"{marker} offer note", WORK, "personal"),
        add_note(clean, f"{marker} global note", None, "work-safe", "user"),
        add_note(clean, f"{marker} other project note", "career", "work-safe"),
        # Stored work-safe by a rule (the device, the project), but the text is not.
        add_note(clean, f"{marker} in a work project note", WORK, "work-safe", content="personal"),
        add_note(clean, f"{marker} unclassified note", WORK, "work-safe", content=None),
    ]
    add_fact(clean, "k-safe", "widget build uses the new cache", safe_ep, "work-safe")
    add_fact(clean, "k-personal", f"widget {marker} salary fact", safe_ep, "personal")
    add_fact(clean, "k-pending", f"widget {marker} unlabelled fact", safe_ep, None)
    add_fact(
        clean, "k-elsewhere", f"widget {marker} career fact", eps["elsewhere-safe"], "work-safe"
    )

    st = _SCOPED
    r = _engine(db_url)
    allowed = st.project_filter
    texts: list[str] = []
    texts += [e["text"] for e in r.recall("widget", trust=st).get("episodes") or []]
    texts += [e["content"] for e in r.recall_episodes("widget", trust=st)["episodes"]]
    texts += [e["content"] for e in r.fetch([f"e:{i}" for i in eps.values()], trust=st)["episodes"]]
    texts += [e["fact"] for e in _recent_events(db_url, 30, 0, 50, None, allowed, st.own_surface)]
    texts += [p["pref"] for p in _top_rows(db_url, 50, allowed)]
    db = Database(db_url)
    try:
        texts += [n["hook"] for n in db.get_notes_by_ids(notes, audience=st.audience_filter)]
    finally:
        db.close()
    with psycopg.connect(db_url, row_factory=dict_row) as c:
        texts += [n["hook"] for n in select_board_notes(c, "default", WORK, st.audience_filter)]
    with psycopg.connect(db_url) as c:
        facts, _ = kg_pg.search_kg_postgres(c, "widget", onehot(0), "default", [], 20, allowed)
    texts += [f["fact"] for f in facts]

    assert not [t for t in texts if marker in t]
    assert sorted(set(texts)) == [
        "User wants terse commit messages",
        "shipped the widget build fix",
        "widget build fix turn",
        "widget build note",
        "widget build uses the new cache",
    ]
