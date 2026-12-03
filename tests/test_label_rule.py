"""Two trust levels and the label rule (schema 072/073): the parts that need no database.

``full`` reads everything. ``work-safe`` reads, with ``SYNAPSE_SERVE_LABELLED`` off, what a
restricted surface always read; with it on, only items labelled work-safe inside its
project scope. These tests pin both halves:

  * Off is the old serve, to the character: the same filter values, of the same types,
    and the same SQL text for every predicate, so no read path can tell the switch exists.
  * On is one rule: label AND project scope, ``*`` for every project, own uploads kept,
    no unlabelled fall-through.
  * The pre-073 spelling ``restricted`` is the work-safe level wherever it comes in.
"""

from __future__ import annotations

import pytest

from ingestion import surfaces
from ingestion.surfaces import (
    ALL_PROJECTS,
    FULL_TRUST,
    NOTE_LABEL_SQL,
    UNKNOWN_SURFACE,
    LabelledAllowlist,
    ScopedAudience,
    SurfaceTrust,
    derive_audience,
    episode_scope_sql,
    normalize_trust,
    note_scope_sql,
    serve_labelled,
)
from mcp_server.kg_pg import scope_predicate

_WORK = SurfaceTrust(
    surface_id="dev-w", allowed_projects=("alpha", "beta"), known=True, credential_bound=True
)
_EVERY = SurfaceTrust(
    surface_id="dev-e", allowed_projects=(ALL_PROJECTS,), known=True, credential_bound=True
)

# The restricted fact rule as it was before the label rule existed, character for
# character (schema 056 provenance + 066 label with its legacy clause).
_LEGACY_FACT_RULE = (
    "source_projects IS NOT NULL AND cardinality(source_projects) > 0 "
    "AND source_projects <@ %s::text[]"
)


@pytest.fixture()
def off(monkeypatch):
    monkeypatch.delenv(surfaces.SERVE_LABELLED_ENV, raising=False)


@pytest.fixture()
def on(monkeypatch):
    monkeypatch.setenv(surfaces.SERVE_LABELLED_ENV, "1")


# ---------------------------------------------------------------------------
# The switch
# ---------------------------------------------------------------------------


def test_the_label_rule_is_off_unless_the_setting_turns_it_on(monkeypatch):
    monkeypatch.delenv(surfaces.SERVE_LABELLED_ENV, raising=False)
    assert serve_labelled() is False
    for value in ("", "0", "false", "no", "off", "maybe"):
        monkeypatch.setenv(surfaces.SERVE_LABELLED_ENV, value)
        assert serve_labelled() is False, value
    for value in ("1", "true", "YES", " on "):
        monkeypatch.setenv(surfaces.SERVE_LABELLED_ENV, value)
        assert serve_labelled() is True, value


# ---------------------------------------------------------------------------
# Off: the serve before 072/073, unchanged
# ---------------------------------------------------------------------------


def test_off_the_filters_are_the_plain_values_they_always_were(off):
    # Exact types: a read path that asks "is this the label rule" must get no.
    assert type(_WORK.project_filter) is list and _WORK.project_filter == ["alpha", "beta"]
    assert type(_WORK.audience_filter) is str and _WORK.audience_filter == "work-safe"
    assert type(UNKNOWN_SURFACE.project_filter) is list and UNKNOWN_SURFACE.project_filter == []
    assert FULL_TRUST.project_filter is None and FULL_TRUST.audience_filter is None


def test_off_every_predicate_is_the_old_text(off):
    allowed = _WORK.project_filter
    assert episode_scope_sql(allowed, None) == ("project = ANY(%s)", [["alpha", "beta"]])
    assert episode_scope_sql(allowed, "dev-w") == (
        "(project = ANY(%s) OR surface_id = %s)",
        [["alpha", "beta"], "dev-w"],
    )
    assert note_scope_sql(_WORK.audience_filter) == (["audience = %s"], ["work-safe"])
    assert note_scope_sql(None) == ([], [])
    assert scope_predicate(fact_audience=False, allowlist=allowed) == _LEGACY_FACT_RULE
    with_label = scope_predicate(fact_audience=True, allowlist=allowed)
    assert with_label == scope_predicate(fact_audience=True)  # the allowlist changes nothing
    assert with_label.startswith(_LEGACY_FACT_RULE + " AND ")
    assert "fact_audience_legacy_max_id" in with_label  # the pre-066 clause is still there
    assert scope_predicate("p", fact_audience=False, allowlist=allowed) == (
        "p.source_projects IS NOT NULL AND cardinality(p.source_projects) > 0 "
        "AND p.source_projects <@ %s::text[]"
    )


def test_off_the_every_project_scope_is_an_ordinary_entry_that_matches_no_project(off):
    assert _EVERY.project_filter == ["*"] and type(_EVERY.project_filter) is list
    assert episode_scope_sql(_EVERY.project_filter, None) == ("project = ANY(%s)", [["*"]])


def test_off_replies_still_say_restricted(off):
    assert _WORK.reported == "restricted" and UNKNOWN_SURFACE.reported == "restricted"
    assert FULL_TRUST.reported == "full"


def test_off_note_derivation_keeps_the_project_union_rule(off):
    class _Db:
        def restricted_surface_projects(self):
            return ["Alpha"]

    assert (
        derive_audience(_Db(), explicit=None, caller_restricted=False, project="alpha")
        == "work-safe"
    )


# ---------------------------------------------------------------------------
# On: label AND project scope
# ---------------------------------------------------------------------------


def test_on_the_filters_carry_the_rule(on):
    allowed = _WORK.project_filter
    assert isinstance(allowed, LabelledAllowlist) and allowed == ["alpha", "beta"]
    assert surfaces.labelled(allowed) and not surfaces.all_projects(allowed)
    audience = _WORK.audience_filter
    assert isinstance(audience, ScopedAudience) and audience == "work-safe"
    assert audience.projects == ("alpha", "beta") and not audience.all_projects
    assert surfaces.all_projects(_EVERY.project_filter) and _EVERY.audience_filter.all_projects
    # Full trust is untouched by the switch.
    assert FULL_TRUST.project_filter is None and FULL_TRUST.audience_filter is None


def test_on_an_episode_needs_the_label_and_the_project(on):
    assert episode_scope_sql(_WORK.project_filter, None) == (
        "(project = ANY(%s) AND audience = 'work-safe')",
        [["alpha", "beta"]],
    )
    # Own uploads stay readable, labelled or not.
    assert episode_scope_sql(_WORK.project_filter, "dev-w") == (
        "((project = ANY(%s) AND audience = 'work-safe') OR surface_id = %s)",
        [["alpha", "beta"], "dev-w"],
    )


def test_on_every_project_leaves_the_label_alone_to_decide(on):
    assert episode_scope_sql(_EVERY.project_filter, None) == ("audience = 'work-safe'", [])
    assert episode_scope_sql(_EVERY.project_filter, "dev-e") == (
        "(audience = 'work-safe' OR surface_id = %s)",
        ["dev-e"],
    )
    assert note_scope_sql(_EVERY.audience_filter) == ([f"{NOTE_LABEL_SQL} = %s"], ["work-safe"])


def test_on_an_empty_scope_is_nothing_not_everything(on):
    none = SurfaceTrust(surface_id="dev-n", known=True, credential_bound=True)
    assert episode_scope_sql(none.project_filter, None) == (
        "(project = ANY(%s) AND audience = 'work-safe')",
        [[]],
    )
    assert note_scope_sql(none.audience_filter) == (
        [f"{NOTE_LABEL_SQL} = %s", "project = ANY(%s)"],
        ["work-safe", []],
    )
    # An unknown caller is the same empty scope.
    assert surfaces.labelled(UNKNOWN_SURFACE.project_filter)
    assert not surfaces.all_projects(UNKNOWN_SURFACE.project_filter)


def test_on_a_note_needs_the_tier_and_the_project(on):
    assert note_scope_sql(_WORK.audience_filter) == (
        [f"{NOTE_LABEL_SQL} = %s", "project = ANY(%s)"],
        ["work-safe", ["alpha", "beta"]],
    )


def test_on_a_note_whose_audience_was_not_stated_is_served_by_its_text():
    assert "audience_source = 'explicit' THEN audience ELSE content_audience" in NOTE_LABEL_SQL


def test_on_a_search_leg_over_any_table_but_episodes_serves_nothing(on):
    """Chunks and summaries hold episode text and carry no label. No read path searches
    them today; the generic legs refuse, so one cannot be added by passing a table name."""
    from mcp_server.recall_episode_search import RecallEpisodeSearchMixin

    class _Legs(RecallEpisodeSearchMixin):
        _db_url = ""

        def _pg(self):
            raise AssertionError("no statement may run")

        def _settings(self):
            return {}

    allowed = _WORK.project_filter
    assert isinstance(allowed, LabelledAllowlist)
    assert _Legs()._bm25_table("chunks", "widget", None, 5, "chunk", None, allowed) == []
    assert _Legs()._vector_table("chunks", "[0]", None, 5, "chunk", None, allowed) == []


@pytest.mark.parametrize("fact_audience", [True, False])
def test_on_a_fact_needs_the_label_with_no_unlabelled_fall_through(on, fact_audience):
    rule = scope_predicate(fact_audience=fact_audience, allowlist=_WORK.project_filter)
    assert rule == _LEGACY_FACT_RULE + " AND audience = 'work-safe'"
    assert "fact_audience_legacy_max_id" not in rule
    every = scope_predicate("n", fact_audience=fact_audience, allowlist=_EVERY.project_filter)
    assert every == "%s::text[] IS NOT NULL AND n.audience = 'work-safe'"
    # One placeholder in every form: the callers bind the allowlist exactly once.
    assert rule.count("%s") == every.count("%s") == 1


def test_on_a_known_credential_reports_work_safe_and_an_unknown_caller_restricted(on):
    assert _WORK.reported == "work-safe"
    # Released clients key their not-enrolled notice on this word.
    assert UNKNOWN_SURFACE.reported == "restricted"
    assert FULL_TRUST.reported == "full"


def test_on_a_scope_never_decides_a_notes_label(on):
    class _Db:
        def restricted_surface_projects(self):  # pragma: no cover - must not be asked
            raise AssertionError("the project union must not be read under the label rule")

    kw = dict(explicit=None, project="alpha")
    assert derive_audience(_Db(), caller_restricted=False, **kw) == "personal"
    # Rules 1 and 2 are not about scope and stay.
    assert derive_audience(_Db(), caller_restricted=True, **kw) == "work-safe"
    assert (
        derive_audience(_Db(), explicit="work-safe", caller_restricted=False, project=None)
        == "work-safe"
    )


def test_a_copy_of_the_allowlist_loses_the_rule_on_purpose(on):
    """The marker is the type. Code that rebuilds the list must pass the original on;
    this pins the hazard the class docstring names."""
    assert not surfaces.labelled(list(_WORK.project_filter))


# ---------------------------------------------------------------------------
# Two levels, one legacy spelling
# ---------------------------------------------------------------------------


def test_there_are_two_trust_levels():
    assert surfaces.TRUST_LEVELS == ("full", "work-safe")


@pytest.mark.parametrize("given", [None, "", "restricted", "Restricted ", "work-safe"])
def test_unstated_and_the_old_spelling_are_work_safe(given):
    assert normalize_trust(given) == "work-safe"


def test_full_is_only_ever_explicit_and_anything_else_is_refused():
    assert normalize_trust("full") == "full"
    for bad in ("strict", "admin", "personal"):
        with pytest.raises(ValueError):
            normalize_trust(bad)


def test_a_verdict_built_from_the_old_spelling_is_work_safe():
    st = SurfaceTrust(surface_id="dev-x", trust="restricted", known=True)
    assert st.trust == "work-safe" and st.restricted
    assert UNKNOWN_SURFACE.trust == "work-safe" and UNKNOWN_SURFACE.restricted
    assert not FULL_TRUST.restricted


def test_the_trust_and_audience_constants_are_separate_names():
    # Same word, different columns: code compares each with its own constant.
    assert surfaces.WORK_SAFE_TRUST == surfaces.RESTRICTED_AUDIENCE == "work-safe"
    assert surfaces.WORK_SAFE_TRUST in surfaces.TRUST_LEVELS
    assert surfaces.RESTRICTED_AUDIENCE in surfaces.AUDIENCES


def test_a_stored_row_in_either_spelling_resolves_to_the_same_verdict():
    def _row(trust):
        return {"status": "approved", "trust": trust, "allowed_projects": ["alpha"]}

    old = surfaces._row_to_trust("dev-x", _row("restricted"), credential_bound=True)
    new = surfaces._row_to_trust("dev-x", _row("work-safe"), credential_bound=True)
    assert old == new and old.trust == "work-safe"
