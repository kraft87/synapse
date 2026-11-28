"""Timeline event ingest route — the DB seam that keeps timeline feeders DSN-free.

Feeders run where the source lives (the plugin's git feeder reads local checkouts on
each surface) and can't hold a database DSN or a Voyage key, so they POST plain event
rows here; the SERVER embeds and upserts. Mirrors /ingest + the skill/config sync
routes: machine-token auth (custom routes bypass FastMCP's auth middleware by design),
PG work in a threadpool, fail-soft JSON.

Route (POST):
  /timeline/events  {"events": [{t_valid, fact, source, source_ref, project?, salience?}]}
                    -> {"status": "ok", "inserted": N, "skipped": M}

Idempotent: UNIQUE(source, source_ref) + ON CONFLICT DO NOTHING, and already-present
events are filtered BEFORE embedding, so a feeder can re-push its full history for free
(the git feeder's model: one event per SHA, re-runs skip).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import psycopg
from psycopg.rows import class_row
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse

from ingestion import pg_pool
from ingestion.embedding import create_embedder, embed_dims, embed_provider
from ingestion.surfaces import (
    UNKNOWN_SURFACE,
    SurfaceTrust,
    episode_scope_sql,
    own_surface_if_ready,
)
from mcp_server.http_helpers import err, unauthorized

logger = logging.getLogger(__name__)

_MAX_BATCH = 1000  # bounds per-call embed cost


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def _embed_text(project: str | None, fact: str) -> str:
    # Metadata-enriched embed string — short naked facts under-fill a 2048-dim space,
    # so give the model the project for grip (2026-07-01 design review).
    return f"Project: {project or '-'} | {fact}"


def _event_domain(e: dict[str, Any]) -> str | None:
    """The stored ``domain`` for one pushed event (schema 038).

    Git-sourced events are technical by construction; other pushers may label
    explicitly; anything else stays NULL, which fails open at read.
    """
    domain = e.get("domain")
    if domain not in ("personal", "technical"):
        domain = "technical" if str(e["source"]).startswith("git:") else None
    return domain


def _ingest_events(
    db_url: str, voyage_api_key: str, cleaned: list[dict[str, Any]]
) -> tuple[int, int]:
    """Embed + upsert validated events. Returns (inserted, skipped).

    Already-present (source, source_ref) pairs are filtered BEFORE embedding so
    re-pushes cost nothing. Without a Voyage key, rows land with NULL embedding
    (keyless dev/test; a later re-embed pass can fill them) rather than failing.
    """
    with pg_pool.connection(db_url) as conn:
        # Composite-tuple ANY isn't supported by psycopg; two plain ANYs over-fetch
        # (cross-product) but the result is only a membership set, so that's harmless.
        rows = conn.execute(
            "SELECT source, source_ref FROM timeline_events "
            "WHERE source = ANY(%s) AND source_ref = ANY(%s)",
            ([e["source"] for e in cleaned], [e["source_ref"] for e in cleaned]),
        ).fetchall()
    existing = {(r[0], r[1]) for r in rows}
    fresh = [e for e in cleaned if (e["source"], e["source_ref"]) not in existing]
    if not fresh:
        return 0, len(cleaned)

    # Embedding is a network call and may itself read the database (the embedder's
    # meta check), so no connection is held across it.
    vecs: list[list[float] | None]
    embed_model: str | None = None
    if embed_provider() == "voyage" and not voyage_api_key:
        # Keyless dev/test on the default (Voyage) backend: rows land with
        # NULL embedding; a later re-embed pass can fill them.
        vecs = [None] * len(fresh)
    else:
        emb = create_embedder(voyage_api_key=voyage_api_key, db_url=db_url)
        embed_model = emb.model_name
        vecs = list(
            emb.embed([_embed_text(e["project"], e["fact"]) for e in fresh], task="document")
        )

    inserted = 0
    with pg_pool.connection(db_url) as conn:
        for e, vec in zip(fresh, vecs, strict=True):
            domain = _event_domain(e)
            inserted += conn.execute(
                "INSERT INTO timeline_events "
                "(t_valid, fact, source, source_ref, project, salience, embedding, embed_model, "
                " event_type, domain) "
                f"VALUES (%s,%s,%s,%s,%s,%s,%s::vector({embed_dims()}),%s,%s,%s) "
                "ON CONFLICT (source, source_ref) DO NOTHING",
                (
                    e["t_valid"],
                    e["fact"],
                    e["source"],
                    e["source_ref"],
                    e["project"],
                    e["salience"],
                    _vec_literal(vec) if vec is not None else None,
                    embed_model if vec is not None else None,
                    e.get("event_type"),
                    domain,
                ),
            ).rowcount
    return inserted, len(cleaned) - inserted


# Diversity cap on the digest: max N events per (project, day). Recency-only
# selection lets one intense work session monopolize every slot — observed
# 2026-08-15, when a single day's PR arc filled 7 of the board's 10 lines and
# pushed the rest of the week out entirely. Within a day, higher salience wins
# a slot before recency. The cap trades arc completeness for week coverage.
_PER_PROJECT_DAY = 3


@dataclass(frozen=True, slots=True)
class _MilestoneRow:
    """One event of the milestones feed, as the route serves it."""

    id: int
    date: str
    fact: str
    project: str | None
    salience: int
    event_type: str | None


def _recent_events(
    db_url: str,
    days: int,
    min_salience: int,
    limit: int,
    project: str | None,
    allowed_projects: list[str] | None = None,
    own_surface: str | None = None,
    exclude_projects: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Pure time-window read (no embeddings): the session-start milestones feed.

    ``allowed_projects`` (schema 053) is the board's restricted-surface filter. There is
    deliberately no ``audience`` column on timeline_events — it already carries `domain`
    (038), which fails OPEN, and a second overlapping label with the opposite fail
    semantics would drift. The project allowlist is the filter instead, and
    ``project = ANY(...)`` excludes NULL-project events by construction: an unlabeled
    event has no provenance to clear it, so it stays off restricted boards.

    ``own_surface`` (schema 057) also admits events whose source turn the calling
    surface ingested itself; the gate copies that stamp onto the event at write time.

    ``exclude_projects`` is the board's hidden-project list (board.hidden_projects): events
    of those projects are left out whatever the trust verdict. The list is lower-case and
    the match ignores the label's case. The test is NULL-safe the
    other way round from the allowlist: an unlabeled event is not one of the hidden
    projects, so it stays. Like the allowlist it is part of the query, never a pass over
    the rows, so a failure cannot return the events unfiltered.
    """
    with pg_pool.connection(db_url) as conn:
        q = (
            "SELECT id, date, fact, project, salience, event_type FROM ("
            "  SELECT id, left(t_valid::text, 10) AS date, fact, project, salience, "
            "         event_type, t_valid, row_number() OVER ("
            "           PARTITION BY project, t_valid::date "
            "           ORDER BY salience DESC, t_valid DESC) AS day_rank "
            "  FROM timeline_events "
            "  WHERE t_valid > now() - make_interval(days => %s) AND salience >= %s "
        )
        params: list[Any] = [days, min_salience]
        if project:
            q += "AND project = %s "
            params.append(project)
        own = own_surface_if_ready(conn, db_url, own_surface)  # None before schema 057
        scope = episode_scope_sql(allowed_projects, own)
        if scope is not None:
            q += f"AND {scope[0]} "
            params.extend(scope[1])
        if exclude_projects:
            q += "AND (project IS NULL OR NOT (lower(project) = ANY(%s))) "
            params.append(exclude_projects)
        q += ") ranked WHERE day_rank <= %s ORDER BY t_valid DESC LIMIT %s"
        params.extend([_PER_PROJECT_DAY, limit])
        rows = conn.cursor(row_factory=class_row(_MilestoneRow)).execute(q, params).fetchall()
        return [asdict(r) for r in rows]


def register(
    mcp: Any,
    db_url: str,
    authorized: Callable[[Request], bool],
    voyage_api_key: str,
    resolve_trust: Callable[[Request], SurfaceTrust] | None = None,
) -> None:
    """``resolve_trust`` maps a request to its bearer-resolved verdict (schema 054). The
    read route filters by it; when it is not supplied the route treats every caller as
    an unknown surface and serves nothing, so a wiring slip fails closed, never open."""
    if not db_url:
        logger.info("timeline routes disabled (no DB_URL)")
        return

    @mcp.custom_route("/timeline/recent", methods=["POST"])  # type: ignore[misc]
    async def timeline_recent(request: Request) -> JSONResponse:
        """Recent high-salience events for the plugin's session-start milestones block.
        Body: {days?=7, min_salience?=2, limit?=5, project?}. Time-scoped and tiny by
        design — this is a bounded factual block, not query-blind recall injection.

        Scoped like the board digest (schema 053/057): a restricted caller sees only
        events in its project allowlist or derived from turns it ingested itself; an
        unknown caller sees nothing. The scope comes from the bearer, never the body."""
        if not authorized(request):
            return unauthorized()
        try:
            body = await request.json()
        except Exception:
            body = {}
        days = min(int(body.get("days") or 7), 90)
        min_sal = int(body.get("min_salience") or 2)
        limit = min(int(body.get("limit") or 5), 20)
        try:
            st = (
                await run_in_threadpool(resolve_trust, request)
                if resolve_trust
                else UNKNOWN_SURFACE
            )
            items = await run_in_threadpool(
                _recent_events,
                db_url,
                days,
                min_sal,
                limit,
                body.get("project"),
                st.project_filter,
                st.own_surface,
            )
        except Exception as e:
            logger.warning("timeline recent failed: %s", e)
            return err(str(e)[:200], 500)
        return JSONResponse({"status": "ok", "items": items})

    @mcp.custom_route("/timeline/events", methods=["POST"])  # type: ignore[misc]
    async def timeline_events(request: Request) -> JSONResponse:
        if not authorized(request):
            return unauthorized()
        try:
            body = await request.json()
        except Exception:
            return err("invalid JSON body", 400)
        events = body.get("events")
        if not isinstance(events, list) or not events:
            return err("body must contain a non-empty 'events' list", 400)
        if len(events) > _MAX_BATCH:
            return err(f"max {_MAX_BATCH} events per call", 400)
        cleaned: list[dict[str, Any]] = []
        for i, e in enumerate(events):
            if not isinstance(e, dict):
                return err(f"events[{i}] not an object", 400)
            missing = [k for k in ("t_valid", "fact", "source", "source_ref") if not e.get(k)]
            if missing:
                return err(f"events[{i}] missing {missing}", 400)
            sal = e.get("salience", 1)
            et = e.get("event_type")
            cleaned.append(
                {
                    "t_valid": str(e["t_valid"]),
                    "fact": str(e["fact"]).strip(),
                    "source": str(e["source"]),
                    "source_ref": str(e["source_ref"]),
                    "project": e.get("project"),
                    "salience": sal if isinstance(sal, int) and 0 <= sal <= 2 else 1,
                    "event_type": et
                    if et in ("decision", "action", "finding", "milestone")
                    else None,
                }
            )

        try:
            inserted, skipped = await run_in_threadpool(
                _ingest_events, db_url, voyage_api_key, cleaned
            )
        except psycopg.errors.UndefinedTable:
            return err("timeline_events missing (apply schema/033)", 503)
        except Exception as e:
            logger.warning("timeline ingest failed: %s", e)
            return err(str(e)[:200], 500)
        return JSONResponse({"status": "ok", "inserted": inserted, "skipped": skipped})
