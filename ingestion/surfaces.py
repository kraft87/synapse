"""Credential-bound surface trust + the audience derivation rule (schema 053/054).

The serving-side half of audience scoping. Every serving path (board, recall,
recall_full_turns, fetch, fetch_session, plain-HTTP /recall) resolves the calling
surface through :func:`resolve_caller` and filters what it serves accordingly; the
write path (remember → reconcile_note) resolves the audience tag through
:func:`derive_audience`.

**A surface is a CREDENTIAL, not a hostname (schema 054).** The first cut of audience
scoping keyed trust on the plugin's self-reported ``SYNAPSE_SURFACE``, accepted under
the one shared machine token — which meant the untrusted machine chose which trust row
applied to it. A device token closes that: the token IS the surface identity, so there
is nothing left to claim. Two kinds of caller resolve here:

1. **Device token** — ``sha256(token)`` matches ``surfaces.token_hash``. The row's
   trust applies, and only when ``status='approved'``. Devices get their token by
   ENROLLING, which requires an OAuth/OIDC identity this deployment's allowlist admits
   (``mcp_server/surface_routes``): the owner standing at the new machine is the
   authority for what that machine is, so the grant lands live with no second step.
2. **``oauth:<login>``** — MCP callers on the OAuth/OIDC lane (the claude.ai connector)
   present a verified identity rather than a device token; ``mcp_server/caller_trust``
   derives the id and passes it as ``legacy_surface_id``.

The third kind, a root-token caller naming its own ``surface`` id, is gone. It was kept
for one release after 054 as a migration window and it let anyone holding the shared
root token borrow any row's trust, ``full`` included. A root-token caller now resolves
to :data:`UNKNOWN_SURFACE` whatever it sends (``mcp_server/caller_trust``). Legacy
hostname rows still exist but no caller can select them; restricted ones keep feeding
:func:`restricted_project_union`, and full ones are inert (revoke them at leisure).

Fail-closed is the whole point, so it is concentrated in ONE place: every failure mode
of :func:`resolve_caller` — no credential, no row, a non-approved row, missing table,
unreachable database, a malformed row — returns :data:`UNKNOWN_SURFACE`, which is
``restricted`` with an empty allowlist. There is no code path that turns an error into
``full``. Callers must not "handle" a lookup failure by skipping the filter; they get a
restricted verdict and serve the empty intersection.

``known`` distinguishes "a surfaces row said restricted" from "we could not tell". Both
restrict SERVING identically. They differ on the WRITE side only: rule 2 of the audience
precedence (a remember() from a restricted surface defaults ``work-safe``) fires on a
REGISTERED restricted surface, never on an unknown one — defaulting an unclassified note
to ``work-safe`` because a credential went unrecognised would invert the fail-closed
posture into a leak.

Lookups are uncached on purpose. A cache would serve a stale ``full`` verdict after a
surface is demoted or revoked, which is the one staleness this system cannot afford; the
read is an index hit on a table with a handful of rows.
"""

from __future__ import annotations

import hashlib
import logging
import os
import secrets
import time
from dataclasses import dataclass, replace
from typing import Any

import psycopg
from psycopg.rows import dict_row

from ingestion import pg_pool
from ingestion.schema_check import ColumnProbe

logger = logging.getLogger(__name__)

AUDIENCES = ("personal", "work-safe")

#: The two trust levels (schema 073). Trust names the audience a credential may read:
#: ``full`` reads everything; ``work-safe`` reads items labelled work-safe, within its
#: project scope. The level shares its spelling with the audience label
#: (:data:`RESTRICTED_AUDIENCE`), and they are different columns: compare
#: ``surfaces.trust`` with :data:`WORK_SAFE_TRUST` and an item's ``audience`` with
#: :data:`RESTRICTED_AUDIENCE`, never one with the other. A credential is minted per
#: harness install, so one machine may hold credentials of different levels.
TRUST_LEVELS = ("full", "work-safe")
WORK_SAFE_TRUST = "work-safe"

#: The spelling of :data:`WORK_SAFE_TRUST` before schema 073. Read as work-safe wherever a
#: trust value comes in (a surfaces row, a client's mint request, an OAuth claim) for one
#: release, and still written to a database 073 has not reached (:func:`_stored_trust`).
LEGACY_TRUST = "restricted"

#: The ``allowed_projects`` entry that puts every project in a work-safe credential's
#: scope, items with no project included. It counts only under the label rule
#: (:func:`serve_labelled`); as a plain allowlist entry it matches no project.
ALL_PROJECTS = "*"
STATUSES = ("approved", "revoked")

#: Only this status serves anything. Revoking clears the token hash too, so a revoked
#: row is unreachable by credential AND inert by status — belt and braces.
APPROVED = "approved"
REVOKED = "revoked"

#: The default audience for an unclassified note — never leaves a trusted host.
DEFAULT_AUDIENCE = "personal"
#: The audience a work-safe credential is served.
RESTRICTED_AUDIENCE = "work-safe"

#: The rollout switch for the label rule. Off (the default), a work-safe credential is
#: served exactly what a restricted surface was served before schema 072/073: its project
#: allowlist, its own uploads, the work-safe notes tier, provenance-proven facts. On, ONE
#: rule covers every kind of item: it is served iff it is labelled ``work-safe`` AND its
#: project is in the credential's scope (web research has no project: label only). An
#: unlabelled item is never served; the caller's own uploads stay readable. Turn it on
#: once the labellers have covered the store (``synapse-admin labels``).
SERVE_LABELLED_ENV = "SYNAPSE_SERVE_LABELLED"


def serve_labelled() -> bool:
    """True when :data:`SERVE_LABELLED_ENV` turns the label rule on. Read on every call,
    so it follows the process environment and nothing caches a stale answer."""
    return os.environ.get(SERVE_LABELLED_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def normalize_trust(value: str | None) -> str:
    """The trust level ``value`` names: one of :data:`TRUST_LEVELS`. Unstated is
    ``work-safe`` (an unasked question never resolves to full access), and so is the
    pre-073 spelling. Raises ``ValueError`` for anything else."""
    level = (value or "").strip().lower() or WORK_SAFE_TRUST
    if level == LEGACY_TRUST:
        return WORK_SAFE_TRUST
    if level not in TRUST_LEVELS:
        raise ValueError(f"invalid trust {value!r} — expected one of {TRUST_LEVELS}")
    return level


class LabelledAllowlist(list):  # type: ignore[type-arg]
    """A work-safe credential's project scope under the label rule (:func:`serve_labelled`).

    It is a list, so every read path that takes an allowlist takes it unchanged. The type
    is the message: the functions that spell a scope predicate (:func:`episode_scope_sql`,
    ``kg_pg.scope_predicate``, the preferences read) ask :func:`labelled` and apply the
    label rule. ``all_projects`` is the ``*`` scope: no project test at all. Copying it
    (``list(x)``, ``x + y``) drops the type: pass it on as it is.
    """

    all_projects: bool

    def __init__(self, projects: Any = (), all_projects: bool = False) -> None:
        super().__init__(projects)
        self.all_projects = all_projects


class ScopedAudience(str):
    """A work-safe credential's notes filter under the label rule: the ``work-safe`` tier
    AND the project scope.

    It is the tier string, so every notes read that takes ``audience`` takes it unchanged;
    :func:`note_scope_sql` is the one place the notes predicate is spelled, and it adds
    ``project = ANY(projects)`` unless the scope is every project. A note with no project
    is never in a list. The web leg passes the same value and reads it as the tier alone:
    web research has no project."""

    projects: tuple[str, ...]
    all_projects: bool

    def __new__(
        cls, audience: str, projects: tuple[str, ...] = (), all_projects: bool = False
    ) -> ScopedAudience:
        self = super().__new__(cls, audience)
        self.projects = tuple(projects)
        self.all_projects = all_projects
        return self


def labelled(allowed_projects: list[str] | None) -> bool:
    """True when ``allowed_projects`` carries the label rule (a :class:`LabelledAllowlist`)."""
    return isinstance(allowed_projects, LabelledAllowlist)


def all_projects(allowed_projects: list[str] | None) -> bool:
    """True when ``allowed_projects`` is the label rule with every project in scope."""
    return isinstance(allowed_projects, LabelledAllowlist) and allowed_projects.all_projects


#: The label a note is served under with the label rule on (schema 074): the stored
#: audience when it was stated on remember(), otherwise the classifier's verdict on the
#: note's text. NULL (a derived audience on a text not classified yet) is never served.
NOTE_LABEL_SQL = "(CASE WHEN audience_source = 'explicit' THEN audience ELSE content_audience END)"

#: How a stored ``notes.audience`` came about (schema 074).
EXPLICIT_SOURCE = "explicit"
DERIVED_SOURCE = "derived"


def note_scope_sql(audience: str | None) -> tuple[list[str], list[Any]]:
    """The notes predicate for a caller's ``audience`` filter, as (clauses, params) to AND
    into a statement over ``notes``. None (full trust) is no clause; a tier is
    ``audience = %s``, the stored column, as it always was. A :class:`ScopedAudience`
    (the label rule) tests :data:`NOTE_LABEL_SQL` instead, so a note whose audience was
    only derived is served by what its text says, and adds ``project = ANY(%s)``, which a
    note with no project never passes, unless its scope is every project. On a database
    without schema 074 that statement raises and the caller serves no note."""
    if audience is None:
        return [], []
    if not isinstance(audience, ScopedAudience):
        return ["audience = %s"], [str(audience)]
    clauses: list[str] = [f"{NOTE_LABEL_SQL} = %s"]
    params: list[Any] = [str(audience)]
    if not audience.all_projects:
        clauses.append("project = ANY(%s)")
        params.append(list(audience.projects))
    return clauses, params


@dataclass(frozen=True)
class SurfaceTrust:
    """The resolved trust verdict for one calling surface.

    ``allowed_projects`` is meaningful only when :attr:`restricted` — a full-trust
    surface serves everything and never consults it.
    """

    surface_id: str | None = None
    trust: str = WORK_SAFE_TRUST
    allowed_projects: tuple[str, ...] = ()
    known: bool = False
    #: True only when the SERVER established which surface this is: a device token
    #: (schema 054) or a verified OAuth identity. False for the legacy self-reported
    #: hostname lane, whose id is whatever the caller chose to send. Provenance
    #: (schema 057) rides on this flag, never on ``known`` alone.
    credential_bound: bool = False

    def __post_init__(self) -> None:
        # One spelling inside the server: a verdict built from the pre-073 value (an
        # OAuth claim issued before the rename, a row 073 has not reached) is work-safe.
        if self.trust == LEGACY_TRUST:
            object.__setattr__(self, "trust", WORK_SAFE_TRUST)

    @property
    def restricted(self) -> bool:
        """True unless a surfaces row explicitly granted full trust: a work-safe
        credential, or a caller no row was found for."""
        return self.trust != "full"

    @property
    def all_projects(self) -> bool:
        """True when the project scope is every project (:data:`ALL_PROJECTS`)."""
        return ALL_PROJECTS in self.allowed_projects

    @property
    def reported(self) -> str:
        """The trust value a reply states. ``full`` is ``full``. A work-safe credential is
        ``work-safe`` once the label rule serves it; until then, and always for a caller
        with no credential row, it is the pre-073 ``restricted``: replies with the switch
        off stay what they were, and released clients key their not-enrolled notice on
        that word."""
        if not self.restricted:
            return self.trust
        return WORK_SAFE_TRUST if self.known and serve_labelled() else LEGACY_TRUST

    @property
    def project_filter(self) -> list[str] | None:
        """Project allowlist to apply to episode/timeline reads, or None for no filter.

        A restricted surface always gets a LIST — empty for an unknown surface, which
        makes ``project = ANY('{}')`` false for every row (NULL project included). That
        is the intended fail-closed serve: nothing, rather than everything. A KNOWN,
        credential-bound restricted surface additionally reads the rows it ingested
        itself: :attr:`own_surface` always travels with this filter (schema 057).

        Under the label rule (:func:`serve_labelled`) it is a :class:`LabelledAllowlist`:
        the same list, which the scope functions read as "and the row must be labelled
        work-safe", with the ``*`` scope marked on it.
        """
        if not self.restricted:
            return None
        if serve_labelled():
            return LabelledAllowlist(self.allowed_projects, self.all_projects)
        return list(self.allowed_projects)

    @property
    def stamp_surface_id(self) -> str | None:
        """The provenance stamp for a row this caller WRITES (schema 057), or None.

        Only a server-established identity stamps. A self-reported hostname must not:
        stamping from it would let any root-token holder file rows under a work host's
        id, and :attr:`own_surface` would then serve them there.
        """
        if self.known and self.credential_bound and self.surface_id:
            return self.surface_id
        return None

    @property
    def own_surface(self) -> str | None:
        """The surface id whose OWN rows a restricted read may also serve, or None.

        Anything a restricted host uploaded is that host's work by definition, so it may
        read it back without an allowlist entry. None for full trust (no filter to widen)
        and for every unknown or self-reported caller: those keep the allowlist-only,
        fail-closed serve. Rows stamped NULL (pre-057, root token) never match.
        """
        return self.stamp_surface_id if self.restricted else None

    @property
    def audience_filter(self) -> str | None:
        """Notes audience to filter on, or None for no filter (full trust). Under the
        label rule it is a :class:`ScopedAudience`: the tier and the project scope."""
        if not self.restricted:
            return None
        if serve_labelled():
            return ScopedAudience(RESTRICTED_AUDIENCE, self.allowed_projects, self.all_projects)
        return RESTRICTED_AUDIENCE


def episode_scope_sql(
    allowed_projects: list[str] | None, own_surface: str | None = None
) -> tuple[str, list[Any]] | None:
    """The restricted-surface row predicate for episode/timeline reads, or None.

    ``None`` means full trust: apply no predicate. Otherwise the predicate is
    ``project = ANY(allowed)``, widened to ``(project = ANY(allowed) OR surface_id =
    own)`` when the caller is a credential-bound restricted surface (schema 057). This
    is the one place the SQL is spelled, so no read path can drift into its own variant.

    ``ANY('{}')`` matches nothing (NULL project included) and ``surface_id = %s`` never
    matches a NULL stamp, so an unknown surface still serves nothing at all. Pass
    ``own_surface`` only after :func:`own_surface_if_ready` said the column exists.
    """
    if allowed_projects is None:
        return None
    if labelled(allowed_projects):
        # The label rule: a row is served iff it is labelled work-safe (NULL, not labelled
        # yet, and 'personal' both fail) and its project is in scope; with every project
        # in scope the label alone decides, a row with no project included. The caller's
        # own uploads stay readable without a label. On a database without 072 the
        # statement raises UndefinedColumn and the handlers serve nothing.
        if all_projects(allowed_projects):
            if own_surface:
                return "(audience = 'work-safe' OR surface_id = %s)", [own_surface]
            return "audience = 'work-safe'", []
        projects = list(allowed_projects)
        if own_surface:
            return (
                "((project = ANY(%s) AND audience = 'work-safe') OR surface_id = %s)",
                [projects, own_surface],
            )
        return "(project = ANY(%s) AND audience = 'work-safe')", [projects]
    if own_surface:
        return "(project = ANY(%s) OR surface_id = %s)", [allowed_projects, own_surface]
    return "project = ANY(%s)", [allowed_projects]


#: Schema 057 adds ``surface_id`` to episodes AND timeline_events. The code ships before
#: the migration is applied by hand, so every read or write that would name the column
#: asks this probe first and keeps the pre-057 statement until both columns exist.
OWN_SURFACE_PROBE = ColumnProbe(
    "SELECT 1 FROM pg_attribute "
    "WHERE attname = 'surface_id' AND NOT attisdropped "
    "  AND attrelid IN (to_regclass('episodes'), to_regclass('timeline_events')) "
    "HAVING count(*) = 2",
    "schema 057 (episodes/timeline_events.surface_id)",
)


#: Schema 072 adds ``audience`` / ``label_version`` / ``label_model`` to episodes,
#: timeline_events and preferences. The poller's labellers ask this first and label nothing
#: until all nine columns exist. Serving does not ask: a read under the label rule names
#: ``audience`` outright, and on a database without it the statement fails and the
#: handlers serve nothing.
LABELS_PROBE = ColumnProbe(
    "SELECT 1 FROM pg_attribute "
    "WHERE NOT attisdropped "
    "  AND attrelid IN (to_regclass('episodes'), to_regclass('timeline_events'), "
    "                   to_regclass('preferences')) "
    "  AND attname IN ('audience', 'label_version', 'label_model') "
    "HAVING count(*) = 9",
    "schema 072 (audience labels)",
)

#: Schema 074 adds ``notes.content_audience`` / ``label_version`` / ``label_model`` /
#: ``audience_source``. The note writers and the note labeller ask this first; until the
#: columns exist nothing records a source or a verdict.
NOTE_LABEL_PROBE = ColumnProbe(
    "SELECT 1 FROM pg_attribute "
    "WHERE NOT attisdropped AND attrelid = to_regclass('notes') "
    "  AND attname IN ('content_audience', 'label_version', 'label_model', 'audience_source') "
    "HAVING count(*) = 4",
    "schema 074 (note content label)",
)

#: Schema 073 lets ``surfaces.trust`` hold ``work-safe``. Until it is applied the CHECK
#: refuses the value, so a write of the work-safe level stores the pre-073 spelling
#: (:func:`_stored_trust`), which every read takes as the same level.
TRUST_RENAME_PROBE = ColumnProbe(
    "SELECT 1 FROM pg_constraint "
    "WHERE conname = 'surfaces_trust_chk' AND conrelid = to_regclass('surfaces') "
    "  AND pg_get_constraintdef(oid) LIKE '%work-safe%'",
    "schema 073 (work-safe trust)",
)


def _stored_trust(conn: Any, key: str, level: str) -> str:
    """The value to write to ``surfaces.trust`` for ``level``: itself, except that the
    work-safe level is written in its pre-073 spelling on a database 073 has not reached."""
    if level == WORK_SAFE_TRUST and not TRUST_RENAME_PROBE.ready(conn, key):
        return LEGACY_TRUST
    return level


#: Schema 063 adds ``web_artifacts.audience``. Restricted web serving, the poller's labeller
#: and the brief script's ``--audience`` all ask this first; until the column exists a
#: restricted caller is served no web chunks (the pre-063 answer) and nothing is labelled.
WEB_AUDIENCE_PROBE = ColumnProbe(
    "SELECT 1 FROM pg_attribute "
    "WHERE attrelid = to_regclass('web_artifacts') "
    "  AND attname = 'audience' AND NOT attisdropped",
    "schema 063 (web_artifacts.audience)",
)


#: Schema 066 adds kg_relationships.audience / label_version / label_model and
#: kg_entities.is_self. Restricted KG serving, the owner-seed exclusion, the poller's
#: fact labeller and `synapse-admin owner` ask this first; until all four exist, a
#: restricted caller is served no KG facts (provenance alone cannot tell a personal fact
#: from a work one in one memory), nothing is excluded or labelled, and full trust is
#: unchanged.
FACT_AUDIENCE_PROBE = ColumnProbe(
    "SELECT 1 FROM pg_attribute "
    "WHERE NOT attisdropped AND ("
    "  (attrelid = to_regclass('kg_relationships') "
    "   AND attname IN ('audience', 'label_version', 'label_model')) "
    "  OR (attrelid = to_regclass('kg_entities') AND attname = 'is_self')) "
    "HAVING count(*) = 4",
    "schema 066 (kg_relationships.audience, kg_entities.is_self)",
)


def own_surface_columns_ready(conn: Any, key: str = "") -> bool:
    """True when schema 057's provenance columns exist on ``conn``'s database."""
    return OWN_SURFACE_PROBE.ready(conn, key)


def own_surface_if_ready(conn: Any, key: str, own_surface: str | None) -> str | None:
    """``own_surface`` when it may be used in SQL on ``conn``, else None.

    None in means None out without a probe, so full-trust and unknown callers never send
    the probe and their statements are exactly the pre-057 ones. Before 057 is applied a
    restricted caller falls back to the allowlist-only predicate, its pre-057 serve.
    """
    if not own_surface:
        return None
    return own_surface if OWN_SURFACE_PROBE.ready(conn, key) else None


def own_surface_served(db_url: str, trust: SurfaceTrust | None) -> bool:
    """True when ``trust`` is served the rows it ingested itself on ``db_url``'s database:
    a credential-bound restricted caller, on a database with schema 057 applied.

    Answers from the probe's cache when it can, so after the first call it costs nothing;
    otherwise it borrows one connection to probe. Any failure answers False."""
    if trust is None or not trust.own_surface or not db_url:
        return False
    cached = OWN_SURFACE_PROBE.cached(db_url)
    if cached is not None:
        return cached
    try:
        with pg_pool.connection(db_url, connect_timeout=5) as conn:
            return OWN_SURFACE_PROBE.ready(conn, db_url)
    except Exception as e:
        logger.warning("own-surface probe failed (%s); treating schema 057 as not applied", e)
        return False


# ---------------------------------------------------------------------------
# Case-insensitive allowlists
# ---------------------------------------------------------------------------

#: A valid, whole-table btree index on episodes that leads with ``project`` (schema 001's
#: ``episodes_project_idx``, or 061's ``(project, created_at)``). The variant walk below is
#: a skip scan over it; without one it would read the whole table per step, so until one
#: exists an allowlist matches exactly as written (the pre-0.21 behaviour).
PROJECT_INDEX_PROBE = ColumnProbe(
    "SELECT 1 FROM pg_index i "
    "JOIN pg_class ic ON ic.oid = i.indexrelid "
    "JOIN pg_am am ON am.oid = ic.relam AND am.amname = 'btree' "
    "JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0] "
    "WHERE i.indrelid = to_regclass('episodes') AND i.indisvalid "
    "AND i.indpred IS NULL AND a.attname = 'project' LIMIT 1",
    "an episodes index leading with project",
)

#: Every stored label whose lower-case form is in the list: a skip scan over the distinct
#: projects (one index probe each), filtered as it goes.
_CASE_VARIANTS_SQL = """
WITH RECURSIVE labeled(project) AS (
  (SELECT project FROM episodes WHERE project > '' ORDER BY project LIMIT 1)
  UNION ALL
  SELECT (SELECT e.project FROM episodes e WHERE e.project > labeled.project
          ORDER BY e.project LIMIT 1)
  FROM labeled WHERE labeled.project IS NOT NULL
)
SELECT project FROM labeled WHERE lower(project) = ANY(%s)
"""

#: Variants found per allowlist, briefly. Staleness can only under-serve: a casing that
#: first appears inside the window is matched once it expires.
_VARIANT_TTL_SECONDS = 60.0
_variant_cache: dict[tuple[str, tuple[str, ...]], tuple[float, tuple[str, ...]]] = {}


def expand_allowlist(conn: Any, key: str, allowed: tuple[str, ...]) -> tuple[str, ...]:
    """``allowed`` plus every stored casing of each entry, so an allowlist matches its
    projects case-insensitively while each read keeps its exact ``project = ANY(...)`` /
    ``source_projects <@ ...`` predicate (and the indexes behind them).

    A project's label keeps its folder's case, and the same folder can reach the server
    in several casings (a Windows path typed in lower case, a clone made under another
    name). Returns ``allowed`` unchanged on any failure: an allowlist is never widened
    beyond its own spellings by an error."""
    if not allowed:
        return allowed
    folded = tuple(sorted({p.lower() for p in allowed}))
    now = time.monotonic()
    hit = _variant_cache.get((key, folded))
    if hit is not None and now - hit[0] < _VARIANT_TTL_SECONDS:
        found = hit[1]
    else:
        try:
            if not PROJECT_INDEX_PROBE.ready(conn, key):
                return allowed
            found = tuple(
                str(r[0] if not isinstance(r, dict) else r["project"])
                for r in conn.execute(_CASE_VARIANTS_SQL, (list(folded),)).fetchall()
            )
        except Exception as e:
            logger.warning("allowlist case expansion failed (%s); matching exactly", e)
            return allowed
        _variant_cache[(key, folded)] = (now, found)
    return allowed + tuple(p for p in found if p not in allowed)


def _with_case_variants(conn: Any, key: str, st: SurfaceTrust) -> SurfaceTrust:
    if not st.restricted or not st.allowed_projects:
        return st
    expanded = expand_allowlist(conn, key, st.allowed_projects)
    return st if expanded == st.allowed_projects else replace(st, allowed_projects=expanded)


#: The verdict for "no surface id", "no such surface", or any lookup failure.
UNKNOWN_SURFACE = SurfaceTrust()

#: Convenience for callers that already hold a full-trust decision (tests, CLI tools).
FULL_TRUST = SurfaceTrust(trust="full", known=True)


def token_hash(token: str) -> str:
    """The stored form of a device token: sha256 hex. The token itself is never stored.

    A device token is a bearer credential the server hands out once. Hashing means a
    dump of `surfaces` cannot be replayed against the API, and the unique index on the
    hash is what guarantees one credential resolves to exactly one surface.
    """
    return hashlib.sha256(token.encode()).hexdigest()


def new_device_token() -> str:
    """A fresh device token — 32 bytes of urandom, URL-safe (fits a bearer header)."""
    return secrets.token_urlsafe(32)


def _row_to_trust(surface_id: str, row: Any, credential_bound: bool = False) -> SurfaceTrust:
    """A surfaces row → verdict. A revoked row is UNKNOWN, not "restricted-known": it
    must not even set the write-side ``caller_restricted`` flag, because that flag
    WIDENS what a note is later served to."""
    if str(row.get("status") or "") != APPROVED:
        return UNKNOWN_SURFACE
    try:
        trust = normalize_trust(str(row["trust"] or ""))
    except ValueError:  # pragma: no cover - CHECK constraint prevents it
        logger.warning("surface %r has unknown trust %r: work-safe", surface_id, row["trust"])
        trust = WORK_SAFE_TRUST
    projects = tuple(str(p) for p in (row["allowed_projects"] or ()))
    return SurfaceTrust(
        surface_id=surface_id,
        trust=trust,
        allowed_projects=projects,
        known=True,
        credential_bound=credential_bound,
    )


#: Written out in full rather than interpolated: every SQL string in this module is a
#: literal, so a reader (and a static scanner) can see there is no query construction
#: anywhere near a credential.
_SELECT_BY_TOKEN = (
    "SELECT surface_id, trust, allowed_projects, status FROM surfaces WHERE token_hash = %s"
)
#: The id lane only ever matches a CREDENTIAL-LESS row (``oauth:<login>``, a legacy
#: hostname). A device row, the dashboard's full-trust ``dash:<login>`` rows included,
#: is reachable by its token and nothing else, so even an id that leaked out of a log or
#: a listing cannot be turned into that device's scope.
_SELECT_BY_ID = (
    "SELECT surface_id, trust, allowed_projects, status FROM surfaces "
    "WHERE surface_id = %s AND token_hash IS NULL"
)

#: Don't rewrite the row on every single request — one bump per device per window is
#: all an operator "is this laptop still alive" column needs.
_LAST_SEEN_WINDOW = "5 minutes"

_TOUCH_SQL = (
    "UPDATE surfaces SET last_seen_at = now() WHERE token_hash = %s "
    "AND (last_seen_at IS NULL OR last_seen_at < now() - %s::interval)"
)


def _touch_last_seen(conn: Any, th: str) -> None:
    """Best-effort liveness stamp on the device row. Swallows everything.

    Authentication must not depend on a WRITE succeeding: a read-only replica, a full
    disk, or a lock wait would otherwise turn a liveness nicety into a total outage.
    """
    try:
        conn.execute(_TOUCH_SQL, (th, _LAST_SEEN_WINDOW))
    except Exception as e:  # pragma: no cover - defensive
        logger.debug("last_seen_at stamp failed: %s", e)


def resolve_caller(
    db_url: str,
    token_hash_hex: str | None = None,
    legacy_surface_id: str | None = None,
) -> SurfaceTrust:
    """Resolve one caller to its trust verdict. NEVER raises, never fails open.

    Exactly one of the two credentials is consulted, in this order:

    * ``token_hash_hex`` — the sha256 of a device token (schema 054). The row it names
      is the caller's surface; nothing the caller *says* can change which row that is.
    * ``legacy_surface_id`` — a SERVER-DERIVED id, never a value a caller supplied. The
      one live user is ``oauth:<login>``, derived from a VERIFIED identity. It matches
      credential-less rows only (see ``_SELECT_BY_ID``). The name predates the removal
      of the self-reported ``surface`` lane and is kept so call sites stay stable.

    A root-token caller never reaches this function with an id: it resolves to
    :data:`UNKNOWN_SURFACE` in ``mcp_server/caller_trust``.

    Missing credential, missing row, non-approved row, missing table (a deployment
    behind schema/054), or an unreachable database all yield :data:`UNKNOWN_SURFACE` —
    restricted with an empty allowlist.
    """
    if not db_url:
        return UNKNOWN_SURFACE
    th = (token_hash_hex or "").strip()
    sid = (legacy_surface_id or "").strip()
    if not th and not sid:
        return UNKNOWN_SURFACE
    try:
        with pg_pool.connection(db_url) as conn, conn.cursor(row_factory=dict_row) as cur:
            if th:
                row = cur.execute(_SELECT_BY_TOKEN, (th,)).fetchone()
                if row is not None:
                    _touch_last_seen(conn, th)
            else:
                row = cur.execute(_SELECT_BY_ID, (sid,)).fetchone()
            if row is None:
                # A hostname/oauth id with no row keeps its id on the verdict (it is not
                # secret and it makes an empty board diagnosable). A token that matched
                # nothing keeps NOTHING — echoing a credential-derived id back would be
                # an oracle.
                return SurfaceTrust(surface_id=sid or None)
            # Only the token lane is credential-bound here. The id lane is either a
            # deprecated self-reported hostname or an ``oauth:<login>`` id that
            # mcp_server.caller_trust derived from a verified identity and marks bound
            # itself.
            st = _row_to_trust(str(row["surface_id"]), row, credential_bound=bool(th))
            return _with_case_variants(conn, db_url, st)
    except Exception as e:
        # Fail CLOSED and say so: an operator staring at an empty board needs the reason.
        logger.warning("surface resolve failed (%s); treating as restricted", e)
        return UNKNOWN_SURFACE


def lookup_surface(db_url: str, surface_id: str | None) -> SurfaceTrust:
    """Alias for the id lane of :func:`resolve_caller`, for in-process callers.

    The engine's ``surface=`` arguments (``Recall.recall``, ``build_board``) resolve
    through here. They take server-derived ids only; no route or tool forwards a
    caller-supplied value into them.
    """
    return resolve_caller(db_url, legacy_surface_id=surface_id)


# ---------------------------------------------------------------------------
# Write side: audience derivation
# ---------------------------------------------------------------------------


def restricted_project_union(db: Any) -> set[str]:
    """Every project any REGISTERED restricted surface is allowed to read.

    This is the provenance rule behind audience precedence #3: a note filed under a
    project that some work host can already read episodes from is work-safe by
    construction, so the work board keeps receiving new notes without anyone inventing
    a second classification step. Fail-closed (empty set) on any error — the caller then
    falls through to ``personal``.
    """
    try:
        return set(db.restricted_surface_projects())
    except Exception as e:
        logger.warning("restricted-project union failed (%s); deriving audience as personal", e)
        return set()


def derive_audience(
    db: Any,
    *,
    explicit: str | None,
    caller_restricted: bool,
    project: str | None,
) -> str:
    """The audience tag for a note being written, in spec precedence order.

    1. ``explicit`` — an ``audience`` argument on remember() wins outright.
    2. ``caller_restricted`` — a write from a REGISTERED restricted surface defaults
       ``work-safe``, symmetric with what that host is allowed to read (otherwise notes
       written at work vanish from the work board on the next session).
    3. ``project`` in the union of work-safe surfaces' allowlists ⇒ ``work-safe``. Only
       while the label rule is off (:func:`serve_labelled`): the rule ties a note's label
       to the scopes that exist when it is written, which the label rule must not do.
    4. Otherwise ``personal``.

    Note that an UNKNOWN surface must not set ``caller_restricted``: unknown restricts
    reads, but it must never widen a write.
    """
    if explicit:
        if explicit not in AUDIENCES:
            raise ValueError(f"invalid audience {explicit!r} — expected one of {AUDIENCES}")
        return explicit
    if caller_restricted:
        return RESTRICTED_AUDIENCE
    if serve_labelled():
        # Under the label rule a credential's scope decides what it READS. It must not
        # also decide what a note is labelled, or widening one credential's scope would
        # relabel every later note of that project for all of them. Rule 3 is off.
        return DEFAULT_AUDIENCE
    if project and project.lower() in {p.lower() for p in restricted_project_union(db)}:
        return RESTRICTED_AUDIENCE
    return DEFAULT_AUDIENCE


# ---------------------------------------------------------------------------
# Enrollment / registration CRUD (the routes in mcp_server/surface_routes.py)
#
# One creation path (mint_surface, aliased enroll_surface) and one destruction path
# (revoke_surface). There is deliberately no "approve" and no pending state: a device
# token is only ever created by a caller who has ALREADY proved they may create one —
# an allowlisted OAuth identity, an approved full-trust device, or shell access to the
# database. A second confirmation step after an owner-authenticated request confirms
# nothing, and a state that serves nothing is a state that silently breaks a laptop.
# ---------------------------------------------------------------------------


class SchemaMissing(Exception):
    """schema/053+054 not applied on this deployment — reported as 503, never as success."""


def _surface_row(r: Any) -> dict[str, Any]:
    """One surfaces row in operator-view shape. The token is NEVER in here — only its
    presence, as ``has_token``: the hash is a credential-equivalent for offline attack
    and the plaintext exists exactly once, at mint time, in the mint response."""
    last = r.get("last_seen_at")
    return {
        "surface_id": r["surface_id"],
        # One spelling outward: a row 073 has not reached reads as the level it is.
        "trust": WORK_SAFE_TRUST if r["trust"] == LEGACY_TRUST else r["trust"],
        "status": r["status"],
        "label": r.get("label"),
        "allowed_projects": list(r["allowed_projects"] or []),
        "has_token": bool(r.get("token_hash")),
        "last_seen_at": last.isoformat() if last else None,
        "created_at": r["created_at"].isoformat(),
        "updated_at": r["updated_at"].isoformat(),
    }


#: The operator view. Spelled out rather than interpolated, like every other query in
#: this module: nothing here builds SQL from anything at runtime.
_LIST_SQL = (
    "SELECT surface_id, trust, status, label, allowed_projects, token_hash,"
    " last_seen_at, created_at, updated_at"
    " FROM surfaces ORDER BY (status <> 'approved'), surface_id"
)


def list_surfaces(db_url: str) -> list[dict[str, Any]]:
    """Every surface, live ones first. Operator read — "who can see what"."""
    with pg_pool.connection(db_url, row_factory=dict_row) as conn:
        try:
            rows = conn.execute(_LIST_SQL).fetchall()
        except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn) as e:
            raise SchemaMissing from e
    return [_surface_row(r) for r in rows]


def _new_surface_id(kind: str = "dev") -> str:
    """An OPAQUE surface id. Deliberately not the hostname: keying a row on a
    self-reported name is how hostname spoofing gets reintroduced through the back door
    (enroll as 'trusted-laptop', inherit that row's grant). The label carries the
    hostname for humans; the id carries nothing."""
    return f"{kind}-{secrets.token_hex(6)}"


def _insert_surface(
    conn: Any,
    *,
    surface_id: str,
    trust: str,
    label: str | None,
    allowed_projects: list[str],
    th: str | None,
) -> dict[str, Any]:
    row = conn.execute(
        "INSERT INTO surfaces (surface_id, trust, allowed_projects, token_hash, status, label) "
        "VALUES (%s, %s, %s, %s, 'approved', %s) "
        "RETURNING surface_id, trust, status, label, allowed_projects, token_hash, "
        "          last_seen_at, created_at, updated_at",
        (surface_id, trust, allowed_projects, th, label),
    ).fetchone()
    assert row is not None, "INSERT ... RETURNING returned nothing"
    return _surface_row(row)


def _approved_restricted_projects(conn: Any) -> list[str]:
    """Every project an approved restricted surface may already read.

    A second work machine should see the same work projects as the first; making the
    operator re-list them by hand is how a scope silently drifts between devices. Same
    set audience derivation reads for precedence rule 3.
    """
    rows = conn.execute(
        "SELECT DISTINCT unnest(allowed_projects) AS project FROM surfaces "
        "WHERE trust <> 'full' AND status = 'approved'"
    ).fetchall()
    # "Every project" is one credential's stated scope, never something to inherit.
    return sorted(str(r["project"]) for r in rows if r["project"] not in (None, "", ALL_PROJECTS))


def mint_surface(
    db_url: str,
    label: str | None,
    trust: str | None = None,
    allowed_projects: list[str] | None = None,
) -> dict[str, Any]:
    """Create an APPROVED device surface and return its brand-new token.

    Returns ``{"surface": {...}, "token": "<plaintext, shown ONCE>"}``. Only the hash is
    stored, so nothing can hand the token back later — including this function.

    This is the one creation path, used by both callers that are allowed to create a
    credential, and the row lands approved in both cases because the CALLER is already
    the authority:

    * ``POST /surfaces/enroll`` — the machine being enrolled proved an OAuth/OIDC
      identity that this deployment's allowlist admits. That is the owner standing at
      the new machine saying what it is; there is nothing further to confirm.
    * ``POST /surfaces/mint`` — an already-trusted device (or the break-glass CLI)
      pre-creating a token for a headless box that will never run a browser flow.

    ``trust`` defaults to ``work-safe`` when unstated (:func:`normalize_trust`; released
    clients send the pre-073 ``restricted``, which is the same level). That default is for
    CLIENTS, not for humans: the plugin's install prompt makes the person choose (and
    defaults to personal, the single-user common case), so an enrollment that arrives
    with no stated role came from a client that did not ask — and an unasked question
    must not resolve to full access. With the label rule off, a work-safe surface with
    no stated projects inherits the union of what other approved work-safe surfaces
    already read (never the ``*`` scope; released clients rely on this); empty when there
    are none, which serves only what that device uploads itself (schema 057). With the
    rule on (:func:`serve_labelled`, read in THIS process) nothing is inherited: an
    unstated scope is empty.
    """
    granted = normalize_trust(trust)
    explicit = (
        [str(p).strip() for p in allowed_projects if str(p).strip()]
        if allowed_projects is not None
        else None
    )
    tok = new_device_token()
    with pg_pool.connection(db_url, autocommit=False, row_factory=dict_row) as conn:
        try:
            with conn.transaction():
                projects: list[str] = []
                if granted == WORK_SAFE_TRUST:
                    if explicit is not None:
                        projects = explicit
                    elif not serve_labelled():
                        projects = _approved_restricted_projects(conn)
                    # Under the label rule an unstated scope is no project: inheriting was
                    # a way to give a second work machine the first one's allowlist, and
                    # it would hand a new credential a scope nobody chose for it.
                surface = _insert_surface(
                    conn,
                    surface_id=_new_surface_id(),
                    trust=_stored_trust(conn, db_url, granted),
                    label=(label or "").strip()[:200] or None,
                    allowed_projects=projects,
                    th=token_hash(tok),
                )
        except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn) as e:
            raise SchemaMissing from e
    logger.info(
        "surface created: %s trust=%s projects=%s label=%r",
        surface["surface_id"],
        surface["trust"],
        surface["allowed_projects"],
        surface["label"],
    )
    return {"surface": surface, "token": tok}


#: Enrollment and minting are the same database operation; they differ only in who is
#: allowed to ask, which is a routing concern. Named separately so call sites read as
#: what they mean.
enroll_surface = mint_surface


#: Surface-id namespace for a browser session issued by the dashboard login flow.
DASH_SURFACE_PREFIX = "dash:"


def issue_dash_token(db_url: str, identity: str) -> str:
    """Mint the full-trust device token the dashboard login hands to a browser.

    One row per identity (``dash:<login>``), so signing in repeatedly does not grow the
    operator's surface list. The token is REGENERATED on every login: only the hash is
    stored, so an existing row's plaintext cannot be recovered to hand out again. The
    practical consequence is that the newest login wins and older browser sessions for
    the same identity get a 401 — which is also the cheapest "log out everywhere".

    Full trust is correct here and not a shortcut: the identity already cleared the
    IdP's authentication AND this deployment's login allowlist, which is a strictly
    stronger check than any device token can make.
    """
    ident = (identity or "").strip().lower()
    if not ident:
        raise ValueError("identity required")
    tok = new_device_token()
    with pg_pool.connection(db_url) as conn:
        try:
            conn.execute(
                "INSERT INTO surfaces (surface_id, trust, allowed_projects, token_hash, status, label) "
                "VALUES (%s, 'full', '{}', %s, 'approved', %s) "
                "ON CONFLICT (surface_id) DO UPDATE SET token_hash = EXCLUDED.token_hash, "
                "  trust = 'full', status = 'approved', updated_at = now()",
                (f"{DASH_SURFACE_PREFIX}{ident}", token_hash(tok), f"dashboard ({ident})"),
            )
        except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn) as e:
            raise SchemaMissing from e
    return tok


def upsert_surface(
    db_url: str, surface_id: str, trust: str, allowed_projects: list[str]
) -> dict[str, Any]:
    """Register or re-register one CREDENTIAL-LESS surface by id — the ``oauth:<login>``
    lane. (A legacy hostname row can still be written, but no caller resolves to one any
    more; a restricted one only widens the project-union rule of audience derivation.)

    Device surfaces never come through here: their id is server-generated and their
    trust is set by :func:`mint_surface` at creation, so a PUT that could name an
    arbitrary id must not be able to promote one. It writes ``status='approved'``
    because an operator PUT is itself the grant for an identity row.

    Deliberately not a PATCH: a partial update of a security allowlist is how a stale
    entry survives a demotion. The caller states the whole intended state every time.
    """
    trust = normalize_trust(trust)
    projects = [str(p).strip() for p in allowed_projects if str(p).strip()]
    with pg_pool.connection(db_url, row_factory=dict_row) as conn:
        try:
            trust = _stored_trust(conn, db_url, trust)
            row = conn.execute(
                "INSERT INTO surfaces (surface_id, trust, allowed_projects, status) "
                "VALUES (%s, %s, %s, 'approved') "
                "ON CONFLICT (surface_id) DO UPDATE SET trust = EXCLUDED.trust, "
                "  allowed_projects = EXCLUDED.allowed_projects, status = 'approved', "
                "  updated_at = now() "
                # A device row must not be reachable by id: that would let a PUT hand an
                # already-issued token full trust without an owner-authenticated enrollment.
                "  WHERE surfaces.token_hash IS NULL "
                "RETURNING surface_id, trust, status, label, allowed_projects, token_hash, "
                "          last_seen_at, created_at, updated_at",
                (surface_id, trust, projects),
            ).fetchone()
        except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn) as e:
            raise SchemaMissing from e
    if row is None:
        raise ValueError(f"{surface_id!r} is a device surface — use enroll/mint/revoke")
    return _surface_row(row)


def revoke_surface(db_url: str, surface_id: str) -> int:
    """Revoke a surface: status='revoked', token_hash=NULL, trust back to the floor.

    REVOKE, not DELETE. Clearing the hash is what kills the credential — the next
    request carrying that token matches no row and 401s. The row itself stays so the
    operator keeps an audit trail of what was once trusted, and the trust/allowlist
    reset means even a resurrection by hand starts from the fail-closed state.

    Returns the number of rows changed (0 for an unknown id — idempotent, not an error).
    """
    with pg_pool.connection(db_url) as conn:
        try:
            cur = conn.execute(
                "UPDATE surfaces SET status = 'revoked', token_hash = NULL, "
                "  trust = %s, allowed_projects = '{}', updated_at = now() "
                "WHERE surface_id = %s AND status <> 'revoked'",
                (_stored_trust(conn, db_url, WORK_SAFE_TRUST), surface_id),
            )
            return cur.rowcount
        except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn) as e:
            raise SchemaMissing from e


#: Pre-054 name. Revocation replaced deletion (the row is the audit trail), but the
#: DELETE /surfaces/{id} verb and its callers kept their spelling.
delete_surface = revoke_surface
