"""Preferences read route — the session-start block's server seam.

The plugin's SessionStart hook is a THIN CLIENT (no DSN, no Voyage key): it GETs the
top standing preferences here and prints a bounded block into context. The server owns
the DB. Mirrors the timeline milestones route: machine-token auth (custom routes bypass
FastMCP's auth middleware by design), PG work in a threadpool, fail-soft JSON.

Route (GET):
  /preferences/top?limit=8  -> {"status": "ok", "items": [{pref, polarity, assert_count, since}]}

The block itself is rendered HERE (``top_block``) and served with the board by
``GET /context?parts=board,preferences`` (mcp_server/board.py), so a session start is one
request and every harness shows the same lines. ``/preferences/top`` stays for the
clients released before that, which render the items themselves.

Ranked by (assert_count DESC, last_asserted DESC): the strongest, most-recently-reasserted
preferences first. Across every project for the owner — a standing preference ("never use
tables") shapes every session, not just its originating project's.

Scoped by the caller's BEARER, like the board digest (schema 053/054): full trust is
unchanged, a restricted device gets only preferences from its project allowlist, and an
unknown caller (the root token included) gets none.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import psycopg
from psycopg.rows import class_row
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse

from ingestion import pg_pool
from ingestion.surfaces import UNKNOWN_SURFACE, SurfaceTrust, all_projects, labelled
from mcp_server.http_helpers import err, unauthorized

logger = logging.getLogger(__name__)

# Single-owner constant, mirroring kg_pg_write.OWNER / the recall leg.
_OWNER = os.environ.get("SYNAPSE_KG_OWNER_ID", "default")
_MAX_LIMIT = 50
#: Preferences in the session-start block: few enough to apply to every turn.
BLOCK_LINES = 7
_HEADER = "[Synapse preferences]"
_MARK = {"like": "likes", "dislike": "dislikes", "rule": "rule"}


@dataclass(frozen=True, slots=True)
class _PreferenceRow:
    """One standing preference, as the route serves it, and its id (kept off the
    route's reply: ``_top_preferences``)."""

    id: int
    pref: str
    polarity: str
    assert_count: int
    since: str


def _top_preferences(
    db_url: str, limit: int, allowed_projects: list[str] | None = None
) -> list[dict[str, Any]]:
    """``_top_rows`` without the ids: what ``/preferences/top`` serves."""
    rows = _top_rows(db_url, limit, allowed_projects)
    return [{k: v for k, v in row.items() if k != "id"} for row in rows]


def _top_rows(
    db_url: str, limit: int, allowed_projects: list[str] | None = None
) -> list[dict[str, Any]]:
    """Live preferences for the session-start block, strongest first. Degrades to []
    if migration 035 hasn't been applied on this deployment yet.

    ``allowed_projects`` is the restricted caller's allowlist (None = full trust, no
    filter); ``project = ANY('{}')`` matches nothing, NULL project included, so an
    unknown caller is served nothing. There is deliberately no own-surface widening
    here (schema 057): a preference carries only its FIRST turn's ``source_ref``, and
    ``merge_preference_text`` folds detail from later turns into the stored text without
    recording where it came from, so that ref cannot prove which device the text is
    from.

    Under the label rule (``surfaces.serve_labelled``) a preference must also be labelled
    ``work-safe`` (schema 072; the label is cleared whenever a merge rewrites the text),
    and the ``*`` scope drops the project test. On a database without 072 that statement
    fails and the caller serves nothing."""
    sql = (
        "SELECT id, pref, polarity, assert_count, left(first_seen::text, 10) AS since "
        "FROM preferences WHERE owner_id = %s AND t_invalid IS NULL"
    )
    params: list[Any] = [_OWNER]
    if labelled(allowed_projects):
        sql += " AND audience = 'work-safe'"
    if allowed_projects is not None and not all_projects(allowed_projects):
        sql += " AND project = ANY(%s)"
        params.append(allowed_projects)
    sql += " ORDER BY assert_count DESC, last_asserted DESC LIMIT %s"
    params.append(limit)
    with pg_pool.connection(db_url) as conn:
        try:
            cur = conn.cursor(row_factory=class_row(_PreferenceRow))
            return [asdict(r) for r in cur.execute(sql, params).fetchall()]
        except psycopg.errors.UndefinedTable:
            return []


def _shown(items: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The items ``render_block`` gives a line: of the first ``BLOCK_LINES``, those with
    a ``pref``."""
    return [item for item in list(items)[:BLOCK_LINES] if item.get("pref")]


def render_block(items: Iterable[Mapping[str, Any]]) -> str:
    """The session-start block for ``items`` (``_top_preferences`` rows): the header and
    one ``  - (<likes|dislikes|rule>) <pref>`` line each, at most ``BLOCK_LINES``; ""
    when there is no line to show. The text a client before ``/context?parts=`` renders
    from ``/preferences/top`` (synapse_client.context.preferences_block), line for
    line."""
    lines = [_HEADER]
    for item in _shown(items):
        polarity = item.get("polarity")
        lines.append(f"  - ({_MARK.get(polarity, polarity or '')}) {item['pref']}")
    return "\n".join(lines) if len(lines) > 1 else ""


def top_served(db_url: str, trust: SurfaceTrust) -> tuple[str, list[int]]:
    """``render_block`` for the top preferences a caller with ``trust`` is served (the
    same scoping as ``/preferences/top``: ``_top_rows``), and the ids of the rows it
    shows, in its order. Raises what the query raises."""
    rows = _top_rows(db_url, BLOCK_LINES, trust.project_filter)
    return render_block(rows), [int(row["id"]) for row in _shown(rows)]


def top_block(db_url: str, trust: SurfaceTrust) -> str:
    """``top_served``'s text alone."""
    return top_served(db_url, trust)[0]


def register(
    mcp: Any,
    db_url: str,
    authorized: Callable[[Request], bool],
    resolve_trust: Callable[[Request], SurfaceTrust] | None = None,
) -> None:
    """``resolve_trust`` maps a request to its bearer-resolved verdict. Not supplied, every
    caller is treated as an unknown surface and served nothing (fail closed)."""
    if not db_url:
        logger.info("preferences routes disabled (no DB_URL)")
        return

    @mcp.custom_route("/preferences/top", methods=["GET"])  # type: ignore[misc]
    async def preferences_top(request: Request) -> JSONResponse:
        """Top standing user preferences for the plugin's session-start block. Bounded
        and time-agnostic by design — a small factual block, not query-blind recall."""
        if not authorized(request):
            return unauthorized()
        try:
            limit = min(int(request.query_params.get("limit", "8")), _MAX_LIMIT)
        except (TypeError, ValueError):
            limit = 8
        limit = max(limit, 1)
        try:
            st = (
                await run_in_threadpool(resolve_trust, request)
                if resolve_trust
                else UNKNOWN_SURFACE
            )
            items = await run_in_threadpool(_top_preferences, db_url, limit, st.project_filter)
        except Exception as e:
            logger.warning("preferences top failed: %s", e)
            return err(str(e)[:200], 500)
        return JSONResponse({"status": "ok", "items": items})
