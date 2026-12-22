"""ingest route registration with explicit runtime dependencies."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from ingestion.project_label import clean_label
from ingestion.surfaces import SurfaceTrust
from mcp_server.http_helpers import err, unauthorized

logger = logging.getLogger(__name__)


#: The ``format`` values whose records are conversations of a vendor's data export.
EXPORT_FORMATS = ("claude_ai", "chatgpt")


def _export_episodes(record_format: str, records: list[Any], source_label: str) -> list[Any]:
    """The episodes of exported conversations (``EXPORT_FORMATS``), by the backfills'
    parsers. A record that is not a conversation is skipped."""
    if record_format == "claude_ai":
        from ingestion.claude_ai_client import ClaudeAIParser

        return [
            ep
            for convo in records
            if isinstance(convo, dict)
            for ep in ClaudeAIParser.parse_conversation(convo)
        ]
    from ingestion.openai_client import OpenAIChatParser

    return [
        ep
        for convo in records
        if isinstance(convo, dict)
        for ep in OpenAIChatParser.parse_conversation(convo, source_label)
    ]


def register(
    mcp: FastMCP,
    db_url: Callable[[], str],
    _machine_authorized: Callable[[Request], bool],
    _request_trust: Callable[[Request], SurfaceTrust] | None = None,
) -> Any:
    """``_request_trust`` resolves the caller from its BEARER (schema 054); its
    credential-bound surface id is stamped on every episode written (schema 057). Omitted,
    or for the root token / an unknown credential, episodes are stamped NULL."""

    @mcp.custom_route("/ingest", methods=["POST"])
    async def ingest_turns(request: Request) -> JSONResponse:
        """Direct-push ingest endpoint — replaces the Logfire poll for Claude Code.

        A Claude Code ``Stop`` hook POSTs a bounded TAIL of the session transcript
        (raw JSONL records) here on every turn. We parse with the SAME ``JSONLParser``
        the disk sweep uses, then dedup by span_id (a turn's stable last-record uuid):
        already-stored turns are skipped, new turns append at ``max(sequence)+1``. The
        parser's positional sequence is NOT used as the key — a tail would renumber it
        from 1 and collide — so identity rides on span_id and the sweep/push still
        converge idempotently. A full-transcript POST stays correct too (all old turns
        skip), so this is backward compatible with the pre-tail hook.

        Any client that runs the real ``claude`` CLI fires this same hook.
        Body: {"records": [...], "project": optional, "source": optional,
        "format": optional ("claude_code" default | "codex" | "messages" | "claude_ai" |
        "chatgpt"), "session_id": optional}.

        ``format: "codex"`` parses the records as Codex CLI rollout lines via
        ``CodexRolloutParser`` instead. A pushed tail usually lacks the rollout's
        session_meta line, so the Codex hook passes ``session_id`` (from the
        rollout filename) as a fallback identity hint. Everything downstream —
        span_id dedup, private sessions, contamination guards — is shared.

        ``format: "messages"`` takes OpenAI-style chat messages from a client with no
        transcript file (``MessagesParser``). It requires ``client`` (the platform label,
        see ``valid_client``) and ``session_id``; ``cwd`` and ``model`` are optional.

        ``format: "claude_ai"`` and ``format: "chatgpt"`` take conversations as the vendor's
        data export holds them (``synapse import claude-ai`` / ``chatgpt``): each record is
        one conversation of the export's ``conversations.json``, whole. They are parsed by
        the parsers the server-side backfills use (``ClaudeAIParser``,
        ``OpenAIChatParser``), so an import and a backfill of the same export give the same
        span ids. ``project`` is not read: an exported conversation has none.

        Provenance (schema 057): each stored turn is stamped with the surface the BEARER
        resolves to, which is what lets a restricted device read its own uploads back.
        Nothing in the body can set or influence that stamp.
        """
        if not _machine_authorized(request):
            return unauthorized()

        from starlette.concurrency import run_in_threadpool

        try:
            body = await request.json()
        except Exception:
            return err("invalid JSON body", 400)

        records = body.get("records")
        if not isinstance(records, list):
            return err("body must contain a 'records' list", 400)
        source_label = body.get("source") or "hook"
        # The client resolves the label (marker file, git toplevel, folder name); without
        # one the parser labels from the transcript's cwd. Either way, never a path.
        project_override = clean_label(body.get("project"))
        # A batch spanning several projects (a session that moved between repositories)
        # carries each cwd's label instead; every turn is then labelled from its own cwd.
        raw_by_cwd = body.get("cwd_projects")
        project_by_cwd = {
            c: lb
            for c, v in (raw_by_cwd.items() if isinstance(raw_by_cwd, dict) else ())
            if isinstance(c, str) and (lb := clean_label(v))
        }
        record_format = body.get("format") or "claude_code"
        session_id_hint = body.get("session_id")
        if record_format not in ("claude_code", "codex", "messages", *EXPORT_FORMATS):
            return err(f"unknown format {record_format!r}", 400)
        client = body.get("client")
        if record_format == "messages":
            from ingestion.messages_client import CLIENT_PATTERN, RESERVED_CLIENTS, valid_client

            if not valid_client(client):
                if isinstance(client, str) and client in RESERVED_CLIENTS:
                    return err(f"client {client!r} is reserved for a built-in parser", 400)
                return err(f"format 'messages' needs a 'client' matching {CLIENT_PATTERN}", 400)
            if not isinstance(session_id_hint, str) or not session_id_hint.strip():
                return err("format 'messages' needs a non-empty 'session_id' string", 400)

        def _work() -> tuple[int, int]:
            import psycopg

            from ingestion.contamination import is_harness_call, is_transcript_contamination
            from ingestion.db import Database
            from ingestion.jsonl_client import JSONLParser
            from ingestion.models import ExtractionItem
            from ingestion.private_sessions import PrivateSessions
            from ingestion.scratch_projects import is_scratch_turn

            if record_format == "codex":
                from ingestion.codex_client import CodexRolloutParser

                episodes = CodexRolloutParser().parse_records(
                    records, source_label, project_override, session_id_hint=session_id_hint
                )
            elif record_format == "messages":
                from ingestion.messages_client import MessagesParser

                episodes = MessagesParser().parse_records(
                    records,
                    source_label,
                    project_override,
                    session_id=session_id_hint,
                    client=client,
                    cwd=body.get("cwd"),
                    model=body.get("model"),
                )
            elif record_format in EXPORT_FORMATS:
                episodes = _export_episodes(record_format, records, source_label)
            else:
                episodes = JSONLParser().parse_records(
                    records, source_label, project_override, project_by_cwd=project_by_cwd or None
                )
            if not episodes:
                return 0, 0
            # Resolved from the credential only. Assigned unconditionally so nothing a
            # parser might ever lift out of the records can survive as a stamp.
            stamp = _request_trust(request).stamp_surface_id if _request_trust else None
            for ep in episodes:
                ep.surface_id = stamp
            db = Database(db_url())
            private = PrivateSessions(db)  # per-batch memo; schema/050
            try:
                # The hook ships a bounded TAIL of the transcript, so the parser's
                # positional sequence is meaningless here — turn 50 arrives numbered 1
                # and would collide with the real turn 1. Identity is the span_id (a
                # turn's last record uuid), stable across full and tail parses. Per
                # session, load the stored span_ids ONCE, then:
                #   * span_id already stored -> skip wholesale. Idempotent no-op; also
                #     stops a tail's truncated leading fragment (same span_id as the
                #     full turn it tails) from overwriting that turn.
                #   * new span_id            -> append (the store takes the next sequence
                #     number inside the INSERT, so a row another writer added to the
                #     session since that load is never overwritten) and enqueue for KG.
                # Backward compatible with a full-transcript POST (old hook): every old
                # turn skips, only genuinely-new tail turns append — same final state,
                # minus the O(turns^2) re-upsert/re-enqueue churn the full re-ship used
                # to cause.
                index: dict[str, set[str]] = {}
                written = 0
                dropped = 0
                private_dropped = 0
                content_dups = 0
                span_collisions: list[tuple[str, str]] = []
                for ep in episodes:
                    # Reject transcribe_ai deposition payloads before they ever land — third-party
                    # PII must not enter memory. Dev conversations about the domain still flow in.
                    # Likewise reject Synapse's own extraction/judge calls (the eval must not
                    # eat itself — see contamination.is_harness_call).
                    if is_transcript_contamination(ep.content) or is_harness_call(ep.content):
                        dropped += 1
                        continue
                    # Throwaway smoke-test workspaces are not a memory source. The KG
                    # extractor cannot tell a story prompt from biography — see
                    # scratch_projects for the fiction that reached the personal graph.
                    if is_scratch_turn(ep.project, ep.metadata):
                        dropped += 1
                        continue
                    # Private mode (schema/050): the user took this session off the record.
                    # The plugin's hook already stops posting while its local marker exists;
                    # this is the durable half, so a catch-up sweep or a backfill months
                    # later can't ingest what the hook skipped.
                    if private.is_private(ep.session_id):
                        private_dropped += 1
                        continue
                    if ep.session_id not in index:
                        index[ep.session_id] = db.get_session_span_index(ep.session_id)
                    seen = index[ep.session_id]
                    if not ep.span_id or ep.span_id in seen:
                        continue  # no identity key, or already stored — skip
                    # Cross-session replay guard (schema 036): a retried session ships the
                    # same turns under a new session id + new span ids, so the span index
                    # above can't see them. SYNAPSE_CONTENT_DEDUP=0 is the kill switch.
                    if os.environ.get(
                        "SYNAPSE_CONTENT_DEDUP", "1"
                    ) != "0" and db.content_dup_exists(
                        ep.project, ep.content, (ep.metadata or {}).get("cwd")
                    ):
                        content_dups += 1
                        continue
                    # span_id is unique across ALL sessions (episodes_span_id_idx), but the
                    # index above is this session's only: a turn another session already
                    # holds (a resumed or forked transcript keeps the records' uuids) would
                    # raise on the INSERT and 500 the batch, and the hook never advances
                    # its cursor past a failed POST. It is the same turn: skip it, as the
                    # backfill does. The except leg covers the span landing between this
                    # probe and the INSERT, so a race can't fail the batch either.
                    if db.span_id_exists(ep.span_id):
                        span_collisions.append((ep.session_id, ep.span_id))
                        continue
                    try:
                        eid, _ = db.append_episode(ep)
                    except psycopg.errors.UniqueViolation as exc:
                        if exc.diag.constraint_name != "episodes_span_id_idx":
                            raise
                        span_collisions.append((ep.session_id, ep.span_id))
                        continue
                    seen.add(ep.span_id)
                    if ep.content and ep.content.strip():
                        db.enqueue_extraction(
                            ExtractionItem(
                                episode_id=eid,
                                session_id=ep.session_id,
                                content=ep.content,
                                content_type="episode",
                                project=ep.project,
                            )
                        )
                    written += 1
                if dropped:
                    logger.info(
                        "ingest dropped %d transcribe_ai transcript-payload turn(s)", dropped
                    )
                if private_dropped:
                    logger.info("ingest dropped %d private-session turn(s)", private_dropped)
                if content_dups:
                    logger.info(
                        "ingest skipped %d cross-session content-duplicate turn(s)", content_dups
                    )
                if span_collisions:
                    # Bounded: with SYNAPSE_CONTENT_DEDUP=0 a whole replayed history lands here.
                    shown = ", ".join(f"{s}:{sp}" for s, sp in span_collisions[:5])
                    more = len(span_collisions) - 5
                    logger.warning(
                        "ingest skipped %d turn(s) whose span_id is already stored under "
                        "another session (incoming session:span_id): %s%s",
                        len(span_collisions),
                        shown,
                        f" and {more} more" if more > 0 else "",
                    )
                return written, len(span_collisions)
            finally:
                db.close()

        try:
            n, collided = await run_in_threadpool(_work)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("ingest failed")
            return err(str(exc)[:200], 500)
        return JSONResponse({"status": "ok", "ingested": n, "span_collisions": collided})

    return ingest_turns
