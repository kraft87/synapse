import os
from unittest.mock import patch
from urllib.parse import urlsplit

import psycopg
import pytest

DB_URL = os.environ.get(
    "SYNAPSE_TEST_URL", "postgresql://synapse:synapse@127.0.0.1:5432/synapse_test"
)


def _refuse_production(url: str) -> None:
    """Abort the run if the test DSN names anything but a scratch database.

    The fixtures below TRUNCATE episodes, kg_entities, notes and friends. pytest.ini
    loads .env, which carries the production SYNAPSE_DB_URL beside SYNAPSE_TEST_URL, so
    one typo (or a copy-pasted export) is the whole distance between a test run and
    wiping live memory. Allowlist the shapes that are disposable by construction --
    `*_test` locally, `ci_<run>_<attempt>` in CI -- and refuse everything else."""
    name = urlsplit(url).path.lstrip("/")
    if not name.endswith("_test") and not name.startswith("ci_"):
        raise RuntimeError(
            f"SYNAPSE_TEST_URL points at database {name!r}, which is not a scratch "
            "database (expected a name ending in '_test' or starting with 'ci_'). "
            "The DB fixtures TRUNCATE real tables -- refusing to run."
        )


_refuse_production(DB_URL)

# Code under test that reads SYNAPSE_DB_URL directly (ingestion.kg_pg_read/kg_pg_write)
# would otherwise pick up the production DSN that .env just loaded into this process.
# Pin it to the test database so a missing monkeypatch cannot reach prod.
os.environ["SYNAPSE_DB_URL"] = DB_URL

# Files whose tests touch the shared Postgres test DB. The collection hook below
# auto-tags every test in these files with `xdist_group="db"`, which pins them
# onto a single xdist worker so TRUNCATE/INSERT operations don't race across
# parallel workers. Pure-Python test files are left untagged and fan out freely.
_DB_FILES = {
    "test_db.py",
    "test_note_label_db.py",
    "test_episode_append_db.py",
    "test_poller.py",
    "test_schema.py",
    "test_mcp_server.py",
    "test_web_artifacts.py",
    "test_web_enqueue.py",
    "test_backfill_web_chunks.py",
    "test_web_documents_db.py",
    "test_ingest_research_brief_db.py",
    "test_export_ingest_db.py",
    "test_contradiction.py",
    "test_extractor.py",
    "test_extraction_twins_db.py",
    "test_extraction_races_db.py",
    "test_kg_pg_write.py",
    "test_kg_pg_read.py",
    "test_skills_provider.py",
    "test_skills_lane_v2.py",
    "test_skills_review_queue.py",
    "test_skill_accept_applies.py",
    "test_skills_autopilot.py",
    "test_skill_retire.py",
    "test_supersede_leg.py",
    "test_self_session_facts.py",
    "test_config_lane.py",
    "test_config_proposer_db.py",
    "test_config_review_queue.py",
    "test_recluster_config_proposals_db.py",
    "test_config_review_routes.py",
    "test_config_review_routes_065.py",
    "test_timeline_routes.py",
    "test_preferences_routes.py",
    "test_recall_metrics.py",
    "test_notes_store.py",
    "test_notes_curation.py",
    "test_remember_notes.py",
    "test_remember_routes.py",
    "test_board.py",
    "test_board_serves_db.py",
    "test_dashboard_routes.py",
    "test_telemetry_kinds.py",
    "test_import_notes.py",
    "test_tool_surface.py",
    "test_restamp_inherited_dates.py",
    "test_recall_feedback.py",
    "test_private_session_routes.py",
    "test_audience_scoping.py",
    "test_kg_source_projects.py",
    "test_one_memory_db.py",
    "test_retired_tool_args.py",
    "test_kg_hop_order_db.py",
    "test_kg_fact_audience_db.py",
    "test_bm25_filter_db.py",
    "test_fact_audience_db.py",
    "test_kg_owner_cli.py",
    "test_surface_routes.py",
    "test_credential_trust.py",
    "test_serving_notice.py",
    "test_root_surface_lane.py",
    "test_own_surface_episodes.py",
    "test_audience_labels_db.py",
    "test_label_rule_db.py",
    "test_config_scope.py",
    "test_local_tz_dates.py",
    "test_pg_pool.py",
    "test_project_identity_db.py",
    "test_relabel_projects_db.py",
    "test_skill_trust_scoping.py",
    "test_ingest_span_collision_db.py",
    "test_span_prefix_migration_db.py",
    "test_web_audience_db.py",
    "test_repair_numbered_entity_magnets_db.py",
    "test_rename_owner_in_facts_db.py",
    "test_one_memory_merge_067_db.py",
    "test_one_memory_cleanup_069_db.py",
    "test_note_tiers_db.py",
    "test_preference_merge_db.py",
    "test_redact_stored_secrets_db.py",
    "test_apply_schema_runner_db.py",
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        file_name = os.path.basename(str(item.fspath))
        if file_name in _DB_FILES:
            item.add_marker(pytest.mark.xdist_group(name="db"))
            item.add_marker(pytest.mark.db)


@pytest.fixture()
def no_retry_sleep():
    """Short-circuit tenacity's backoff sleep so retry tests don't stall.

    Opt-in (NOT autouse): request it directly, or via a local autouse shim in
    files that want it applied to every test."""
    with patch("tenacity.nap.time.sleep"):
        yield


@pytest.fixture(scope="session", autouse=True)
def _session_pool():
    """SYNAPSE_TEST_POOL=1 runs the suite the way the server runs: one pool open on the
    test DB for the whole session, so every call that goes through ingestion/pg_pool
    borrows from it. CI runs the DB suite both ways. Unset, nothing is opened."""
    if os.environ.get("SYNAPSE_TEST_POOL") != "1":
        yield
        return
    from ingestion import pg_pool

    pg_pool.open_pool(DB_URL)
    yield
    pg_pool.close_pool(DB_URL)


@pytest.fixture(scope="session")
def db_url():
    return DB_URL


@pytest.fixture(scope="session")
def conn(db_url):
    with psycopg.connect(db_url, autocommit=True) as c:
        yield c


@pytest.fixture()
def clean_tables(conn):
    """Truncate all data tables before each test. Opt-in via parameter, not autouse."""
    conn.execute("""
        TRUNCATE episodes, search_cache,
                 ingestion_state, extraction_queue RESTART IDENTITY CASCADE
    """)
    yield


@pytest.fixture()
def full_surface(conn):
    """A registered trust='full' surface id (schema 053), for tests that are about
    something other than audience scoping.

    Serving is fail-closed: no surface means restricted means empty. Tests that exercise
    ordinary full-corpus serving must therefore name a trusted host explicitly — pass
    this fixture's value as ``surface=``. Registrations are torn down after each test so
    one test's grant can never widen the next one's."""
    from tests.helpers.surfaces import clear_surfaces, register_full

    clear_surfaces(conn)
    sid = register_full(conn)
    yield sid
    clear_surfaces(conn)


@pytest.fixture(autouse=True)
def _reset_dedup_index_cache():
    """The dedup module caches the hydrated entity index process-wide (one shared
    copy instead of one per worker thread). Tests build indexes from per-test
    fake KG clients under the same owner, so the cache must be dropped between
    tests or one test's entities leak into the next."""
    from ingestion import dedup

    dedup._index_cache_reset()
    yield
    dedup._index_cache_reset()


@pytest.fixture(autouse=True)
def _reset_allowlist_variant_cache():
    """ingestion.surfaces caches each allowlist's stored casings for a minute; a test
    that relabels or seeds episodes must not be served the previous test's variants."""
    from ingestion import surfaces

    surfaces._variant_cache.clear()
    yield
    surfaces._variant_cache.clear()


@pytest.fixture(autouse=True)
def _reset_fact_audience_probe():
    """The schema-066 probe caches its answer per database URL for the process. Tests
    drop the columns in a rolled-back transaction, and the fact-audience tests apply or
    remove them under a running engine, so no test may inherit another's cached answer."""
    from ingestion.surfaces import FACT_AUDIENCE_PROBE

    FACT_AUDIENCE_PROBE.reset()
    yield
    FACT_AUDIENCE_PROBE.reset()


@pytest.fixture(autouse=True)
def _not_a_oneshot_call(monkeypatch):
    """Keep the one-shot guard (plugin/scripts/oneshot.py) out of every test but its own.
    The guard reads the command line of the Claude Code process the suite runs under, so
    a suite started from a `claude -p` call would see its session-start hooks print
    nothing. tests/test_oneshot_guard.py clears this to test the guard."""
    monkeypatch.setenv("SYNAPSE_ONESHOT", "1")


@pytest.fixture(autouse=True)
def _scratch_synapse_home(tmp_path_factory, monkeypatch):
    """Point SYNAPSE_HOME (~/.synapse: the client's config.json, lib/ and bin/) at an
    empty scratch dir for every test. Many client tests isolate CLAUDE_CONFIG_DIR and
    SYNAPSE_DATA_DIR but not HOME, so without this a developer's real config.json would
    leak into their resolution, and a login or enroll test would write to it.
    Subprocesses inherit it through the environment. A test that needs its own home
    sets SYNAPSE_HOME again."""
    monkeypatch.setenv("SYNAPSE_HOME", str(tmp_path_factory.mktemp("synapse-home")))
