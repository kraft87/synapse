"""Maintenance loop — builds chunks, embeds pending docs, and drains the
extraction queue to populate the Postgres KG.

Episodes arrive via the ``/ingest`` push hook (``mcp_server.server``), not a
Logfire poll. This process owns the post-ingest work: chunk construction,
embeddings, and KG extraction (facts are extracted from chunks)."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from ingestion.db import Database
from ingestion.models import ExtractionItem

if TYPE_CHECKING:
    from ingestion.extractor import ExtractionPipeline

logger = logging.getLogger(__name__)


def _drain_concurrency() -> int:
    """In-worker drain concurrency (issue #13). Per-item extraction time is ~all
    network wait (3-6 dependent LLM calls), so running the claimed batch
    concurrently is ~batch_limit-fold throughput per worker at the same RAM. Default 4;
    SYNAPSE_DRAIN_CONCURRENCY=1 is the serial kill switch."""
    try:
        return max(1, int(os.environ.get("SYNAPSE_DRAIN_CONCURRENCY", "4") or "1"))
    except ValueError:
        return 1


# Daily, on the master replica's full cycle: entities with no edges are deleted once a day
# old (KGPostgresWriter.delete_orphan_entities). Drain-only replicas never sweep.
_ORPHAN_SWEEP_INTERVAL_S = 24 * 3600
_ORPHAN_MIN_AGE_H = 24


def _web_audience_batch() -> int:
    """Unlabelled web artifacts classified per full cycle (schema 063). Small on purpose:
    each costs up to SYNAPSE_WEB_AUDIENCE_VOTES calls, and new research arrives a few
    pages at a time; the pre-063 backlog is scripts/web_audience_backfill.py's job."""
    try:
        return max(1, int(os.environ.get("SYNAPSE_WEB_AUDIENCE_BATCH", "10") or "10"))
    except ValueError:
        return 10


# After a stop (a usage limit, or classifier calls that keep failing) the fact-audience stage
# sits out this long: the extraction drain has its own backoff (run_loop) and draws on the
# same quota and backend.
_FACT_AUDIENCE_PAUSE_S = 1800

# The web-documents stage's contextualize step: after a transport error (provider down, a
# usage limit) it sits out this long, as the fact-audience stage does; chunking and
# embedding keep running, so new documents are still served, embedded bare.
_WEB_CONTEXT_PAUSE_S = 1800
# Contextualize attempts per artifact before this process gives up on it. Its chunks stay
# embedded bare with a NULL prefix; a restart (or the script) tries it again.
_WEB_CONTEXT_MAX_FAILURES = 3


class Poller:
    def __init__(
        self,
        db: Database,
        extraction_pipeline: ExtractionPipeline | None = None,
        worker_factory: Callable[[], tuple[Database, ExtractionPipeline]] | None = None,
        audience_llm: Any | None = None,
        web_embedder: Any | None = None,
        web_llm: Any | None = None,
    ) -> None:
        self._db = db
        # Embedder and LLM client for the web-documents stage (ingestion/web_documents.py).
        # No embedder skips the stage; no LLM client embeds chunks without a context prefix.
        self._web_embedder = web_embedder
        self._web_llm = web_llm
        # Per artifact id: contextualize failures this process has seen, and artifacts that
        # chunk to nothing. Both keep a stuck artifact from taking a batch slot every cycle.
        self._web_context_failures: dict[int, int] = {}
        self._web_unchunkable: set[int] = set()
        self._web_context_paused_until = 0.0
        # LLM client for the web-audience classifier (ingestion/web_audience.py). None
        # (tests, callers that don't wire it) skips the stage.
        self._audience_llm = audience_llm
        # time.monotonic() before which the fact-audience stage stays idle (a usage-limit stop).
        self._fact_audience_paused_until = 0.0
        # Likewise for the episode, timeline and preference label stages (schema 072).
        self._episode_audience_paused_until = 0.0
        self._item_audience_paused_until = 0.0
        self._note_audience_paused_until = 0.0
        self._extraction = extraction_pipeline
        # Per-THREAD (db, pipeline) builder for the concurrent drain path: Database
        # holds one non-autocommit connection whose commit/rollback would entangle
        # transactions if shared across threads, so each drain worker thread gets its
        # own stack (lazily, on its first item). None -> drain always runs serial.
        self._worker_factory = worker_factory
        self._worker_local = threading.local()
        self._drain_pool: ThreadPoolExecutor | None = None
        # SIGTERM/SIGINT set this (see run_loop): the drain finishes its
        # in-flight item, releases the rest of the claimed batch back to
        # pending, and run_loop exits instead of sleeping — so `docker stop`
        # doesn't force-kill a worker mid-item.
        self._stop_requested = threading.Event()

    def request_stop(self) -> None:
        """Ask the loop to exit at the next item boundary."""
        self._stop_requested.set()

    def sweep_orphan_entities(self) -> int:
        """Delete KG entities no edge references (see KGPostgresWriter.delete_orphan_entities)."""
        if self._extraction is None:
            return 0
        return int(self._extraction._kg.delete_orphan_entities(_ORPHAN_MIN_AGE_H))

    def label_web_audience(self) -> int:
        """Classify a bounded batch of unlabelled web artifacts so restricted surfaces can
        be served the work-safe ones (schema 063). A no-op before 063, without an LLM
        client, or with ``SYNAPSE_WEB_AUDIENCE=0``. Returns the number labelled."""
        from ingestion import web_audience

        if self._audience_llm is None or not web_audience.enabled():
            return 0
        stats = web_audience.label_pending(
            self._db._conn, self._audience_llm, limit=_web_audience_batch()
        )
        n = sum(stats.labelled.values())
        if n:
            logger.info(stats.line())
        return n

    def process_web_documents(self) -> int:
        """Chunk, contextualize and embed a bounded batch of web artifacts of a served
        kind (:data:`ingestion.web_documents.SERVED_KINDS`), so recall serves them with no
        client cron. A no-op without an embedder or with ``SYNAPSE_WEB_DOCUMENTS=0``.

        Contextualizing is skipped without an LLM client, for an artifact that failed
        :data:`_WEB_CONTEXT_MAX_FAILURES` times, and for :data:`_WEB_CONTEXT_PAUSE_S`
        after a transport error; the chunks are then embedded bare (prefix NULL) and a
        later cycle can contextualize and re-embed them. Returns chunks embedded."""
        from ingestion import web_documents
        from ingestion.llm_client import stage_model

        if self._web_embedder is None or not web_documents.enabled():
            return 0
        llm = self._web_llm
        if llm is not None and time.monotonic() < self._web_context_paused_until:
            llm = None
        given_up = [
            aid for aid, n in self._web_context_failures.items() if n >= _WEB_CONTEXT_MAX_FAILURES
        ]
        with self._db._conn() as conn:
            stats = web_documents.process_pending(
                conn,
                self._web_embedder,
                llm,
                limit=web_documents.batch_from_env(),
                model=stage_model(web_documents.STAGE) if llm is not None else None,
                skip_chunk=sorted(self._web_unchunkable),
                skip_context=given_up,
            )
        self._web_unchunkable.update(stats.unchunkable)
        for aid in stats.failed:
            n = self._web_context_failures.get(aid, 0) + 1
            self._web_context_failures[aid] = n
            if n == _WEB_CONTEXT_MAX_FAILURES:
                logger.warning(
                    "web documents: giving up contextualizing artifact %d after %d failures; "
                    "its chunks stay embedded without a prefix",
                    aid,
                    n,
                )
        if stats.stopped:
            self._web_context_paused_until = time.monotonic() + _WEB_CONTEXT_PAUSE_S
            logger.warning("%s; pausing contextualize %ds", stats.line(), _WEB_CONTEXT_PAUSE_S)
        elif stats.worked():
            logger.info(stats.line())
        return stats.embedded

    def label_episode_audience(self) -> int:
        """Label a bounded batch of unlabelled episodes work-safe or personal, newest
        first, so the label rule can serve a work-safe credential the work-safe ones
        (schema 072). A no-op before 072, while no such credential has a project scope,
        without an LLM client, with ``SYNAPSE_EPISODE_AUDIENCE=0``, or for a while after a
        stop (a usage limit, or classifier calls that keep failing). Returns the number
        labelled."""
        from ingestion import episode_audience
        from ingestion.llm_client import create_llm_client

        if self._audience_llm is None or not episode_audience.enabled():
            return 0
        if time.monotonic() < self._episode_audience_paused_until:
            return 0
        stats = episode_audience.label_pending(
            self._db._conn,
            self._audience_llm,
            batch=episode_audience.batch_from_env(),
            calls=episode_audience.calls_from_env(),
            workers=episode_audience.workers_from_env(),
            make_llm=create_llm_client,
        )
        if stats.stopped:
            self._episode_audience_paused_until = time.monotonic() + _FACT_AUDIENCE_PAUSE_S
            logger.warning("%s; pausing the stage %ds", stats.line(), _FACT_AUDIENCE_PAUSE_S)
        n = sum(stats.labelled.values())
        if n and not stats.stopped:
            logger.info(stats.line())
        return n

    def label_note_audience(self) -> int:
        """Give a bounded batch of notes a content label (schema 074): what the note's
        text says, which the label rule serves a note by when its audience was not
        stated. The same no-op conditions as the episode stage (before 074 instead of
        072), with ``SYNAPSE_NOTE_AUDIENCE=0`` as its switch. Returns the number
        labelled."""
        from ingestion import episode_audience, note_audience

        if self._audience_llm is None or not note_audience.enabled():
            return 0
        if time.monotonic() < self._note_audience_paused_until:
            return 0
        stats = note_audience.label_pending(
            self._db._conn,
            self._audience_llm,
            batch=episode_audience.batch_from_env(),
            calls=episode_audience.calls_from_env(),
        )
        if stats.stopped:
            self._note_audience_paused_until = time.monotonic() + _FACT_AUDIENCE_PAUSE_S
            logger.warning("%s; pausing the stage %ds", stats.line(), _FACT_AUDIENCE_PAUSE_S)
        n = sum(stats.labelled.values())
        if n and not stats.stopped:
            logger.info(stats.line())
        return n

    def label_item_audience(self) -> int:
        """Label a bounded batch of unlabelled timeline events and preferences (schema
        072): an event takes its source episode's label where it has one, the rest are
        classified from their own text. The same no-op conditions as the episode stage,
        with ``SYNAPSE_ITEM_AUDIENCE=0`` as its switch. Returns the number labelled."""
        from ingestion import fact_audience, item_audience

        if self._audience_llm is None or not item_audience.enabled():
            return 0
        if time.monotonic() < self._item_audience_paused_until:
            return 0
        n = 0
        for kind in item_audience.KINDS:
            stats = item_audience.label_pending(
                self._db._conn,
                self._audience_llm,
                kind,
                batch=fact_audience.batch_from_env(),
                calls=fact_audience.calls_from_env(),
            )
            if stats.stopped:
                self._item_audience_paused_until = time.monotonic() + _FACT_AUDIENCE_PAUSE_S
                logger.warning("%s; pausing the stage %ds", stats.line(), _FACT_AUDIENCE_PAUSE_S)
                break
            labelled = sum(stats.labelled.values())
            if labelled:
                logger.info(stats.line())
            n += labelled
        return n

    def label_fact_audience(self) -> int:
        """Label a bounded batch of unlabelled KG facts work-safe or personal, so restricted
        surfaces can be served the work-safe ones (schema 066). A no-op before 066, while no
        restricted device can be served facts, without an LLM client, with
        ``SYNAPSE_FACT_AUDIENCE=0``, or for a while after a stop (a usage limit, or classifier
        calls that keep failing). Returns the number labelled."""
        from ingestion import fact_audience

        if self._audience_llm is None or not fact_audience.enabled():
            return 0
        if time.monotonic() < self._fact_audience_paused_until:
            return 0
        stats = fact_audience.label_pending(
            self._db._conn,
            self._audience_llm,
            batch=fact_audience.batch_from_env(),
            calls=fact_audience.calls_from_env(),
        )
        if stats.stopped:
            self._fact_audience_paused_until = time.monotonic() + _FACT_AUDIENCE_PAUSE_S
            logger.warning("%s; pausing the stage %ds", stats.line(), _FACT_AUDIENCE_PAUSE_S)
        n = sum(stats.labelled.values())
        if n and not stats.stopped:
            logger.info(stats.line())
        return n

    def embed_pending(self, batch_size: int = 96) -> int:
        """Embed unembedded episodes and chunks.

        Returns total items embedded.
        """
        if self._extraction is None:
            return 0

        embedder = self._extraction._embedder
        total = 0

        episodes = self._db.get_unembedded_episodes(limit=batch_size)
        if episodes:
            texts = [e["content"] for e in episodes]
            embeddings = embedder.embed(texts, task="document")
            for ep, emb in zip(episodes, embeddings, strict=True):
                self._db.set_episode_embedding(ep["id"], emb)
            total += len(episodes)
            logger.info("Embedded %d episodes", len(episodes))

        # Chunks are ~4x longer than episodes — use smaller batch to stay under token limit
        chunk_batch = max(1, batch_size // 4)
        chunks = self._db.get_unembedded_chunks(limit=chunk_batch)
        if chunks:
            texts = [c["content"] for c in chunks]
            embeddings = embedder.embed(texts, task="document")
            for chunk, emb in zip(chunks, embeddings, strict=True):
                self._db.set_chunk_embedding(chunk["id"], emb)
            total += len(chunks)
            logger.info("Embedded %d chunks", len(chunks))

        synth_docs = self._db.get_unembedded_synth_docs(limit=chunk_batch)
        if synth_docs:
            texts = [d["content"] for d in synth_docs]
            embeddings = embedder.embed(texts, task="document")
            for doc, emb in zip(synth_docs, embeddings, strict=True):
                self._db.set_synth_doc_embedding(doc["id"], emb)
            total += len(synth_docs)
            logger.info("Embedded %d synth documents", len(synth_docs))

        return total

    def rebuild_pending_chunks(self, sessions: set[str] | None = None) -> int:
        """(Re)build chunks for sessions whose episodes outgrew their chunks.

        A cheap pre-filter (``sessions_with_pending_chunks``) avoids re-scanning
        every session each cycle. Chunk creation used to be coupled to the
        now-removed Logfire poll path; restoring it here keeps the chunk retrieval
        layer current for /ingest-hook episodes. Embedding is handled separately by
        ``embed_pending``.
        """
        from ingestion.chunks import rebuild_chunks

        pending = sessions if sessions is not None else set(self._db.sessions_with_pending_chunks())
        if not pending:
            return 0

        # Chunks are the KG fact substrate (task #63): enqueue each freshly-built
        # chunk for extraction exactly once, at birth. rebuild_chunks only fires
        # on_new for genuinely-new complete windows, so no re-enqueue churn. Not
        # flag-gated — this is the architecture; summaries no longer extract facts.
        enqueued = 0

        def on_new(chunk: dict[str, Any]) -> None:
            nonlocal enqueued
            self._db.enqueue_extraction(
                ExtractionItem(
                    session_id=chunk["session_id"],
                    content=chunk["content"],
                    content_type="chunk",
                    project=chunk["project"],
                )
            )
            enqueued += 1

        total = 0
        for session_id in pending:
            try:
                total += rebuild_chunks(self._db, session_id, on_new=on_new)
            except Exception as e:
                logger.warning("Chunk rebuild failed for %s: %s", session_id[:12], e)
        if total:
            logger.info(
                "Rebuilt %d chunk(s) across %d session(s); enqueued %d for extraction",
                total,
                len(pending),
                enqueued,
            )
        return total

    def drain_extraction_queue(self, batch_limit: int = 30) -> int:
        """Process pending extraction queue items. Returns number processed.

        Uses ``claim_pending_extractions`` so multiple poller replicas can
        run concurrently without racing: each replica gets a distinct slice
        of pending items via ``FOR UPDATE SKIP LOCKED`` and the rows flip
        to ``status='processing'`` for the duration.

        The claimed batch itself runs concurrently when a ``worker_factory``
        was provided and SYNAPSE_DRAIN_CONCURRENCY > 1 (issue #13): per-item
        work is ~all LLM network wait, so a thread per in-flight item is
        ~batch_limit-fold throughput at the same RAM. Failure stays item-isolated —
        one bad item marks failed without touching the rest of the batch.

        On UsageLimitError (Claude usage cap hit) the offending item and
        every still-claimed item in the current batch are released back to
        ``pending`` so another replica (or this one on the next cycle) can
        retry once the cap resets.
        """
        if self._extraction is None:
            return 0

        items = self._db.claim_pending_extractions(limit=batch_limit)
        if not items:
            return 0

        concurrency = _drain_concurrency() if self._worker_factory is not None else 1
        if concurrency > 1 and len(items) > 1:
            processed = self._drain_concurrent(items, concurrency)
        else:
            processed = self._drain_serial(items)

        if processed:
            logger.info("Drained %d extraction items", processed)
        return processed

    def _drain_serial(self, items: list[dict[str, Any]]) -> int:
        """The original strictly-serial batch path (SYNAPSE_DRAIN_CONCURRENCY=1)."""
        import logfire

        from ingestion.llm_client import UsageLimitError

        assert self._extraction is not None
        unfinished: list[int] = [int(item["id"]) for item in items]
        processed = 0
        for item in items:
            if self._stop_requested.is_set():
                logger.info(
                    "Stop requested — releasing %d unstarted claim(s) back to pending",
                    len(unfinished),
                )
                self._db.release_claims(unfinished)
                break
            queue_id = int(item["id"])
            try:
                with logfire.span(
                    "process_item qid={qid} {ct}",
                    qid=queue_id,
                    ct=item.get("content_type"),
                    project=item.get("project"),
                ):
                    self._extraction.process_item(dict(item))
                self._db.mark_extraction_done(queue_id)
                unfinished.remove(queue_id)
                processed += 1
                logger.debug("Extraction done for queue_id=%d", queue_id)
            except UsageLimitError as e:
                logger.warning(
                    "Usage limit hit at queue_id=%d (%s). Releasing %d "
                    "still-claimed items back to pending for retry.",
                    queue_id,
                    str(e)[:200],
                    len(unfinished),
                )
                self._db.release_claims(unfinished)
                unfinished = []
                raise  # signal run_loop to back off until the quota window resets
            except Exception as e:
                logger.error("Extraction failed for queue_id=%d: %s", queue_id, e, exc_info=True)
                self._db.mark_extraction_failed(queue_id, str(e)[:500])
                unfinished.remove(queue_id)
        return processed

    def _thread_worker(self) -> tuple[Database, ExtractionPipeline]:
        """This thread's own (db, pipeline), built lazily on first use. The pool's
        threads persist across drain cycles, so connections are reused, not churned."""
        assert self._worker_factory is not None
        stack = getattr(self._worker_local, "stack", None)
        if stack is None:
            stack = self._worker_factory()
            self._worker_local.stack = stack
        return stack

    def _drain_concurrent(self, items: list[dict[str, Any]], concurrency: int) -> int:
        """Run the claimed batch through the persistent drain pool.

        Per-item failure isolation: an ordinary failure marks THAT item failed and
        never releases the rest of the batch. A UsageLimitError marks the batch's
        quota_hit event so queued-but-unstarted items skip their LLM attempt; every
        quota-hit item is released back to ``pending`` and UsageLimitError is
        re-raised so run_loop backs off — the same contract as the serial path.
        """
        import logfire

        from ingestion.llm_client import UsageLimitError

        if self._drain_pool is None:
            self._drain_pool = ThreadPoolExecutor(
                max_workers=concurrency, thread_name_prefix="drain"
            )
        quota_hit = threading.Event()

        def _one(item: dict[str, Any]) -> tuple[int, str]:
            queue_id = int(item["id"])
            if self._stop_requested.is_set():
                return queue_id, "stopped"  # release below; exit at the batch boundary
            if quota_hit.is_set():
                return queue_id, "quota"  # don't burn an attempt on a known-dead window
            db, pipeline = self._thread_worker()
            try:
                with logfire.span(
                    "process_item qid={qid} {ct}",
                    qid=queue_id,
                    ct=item.get("content_type"),
                    project=item.get("project"),
                ):
                    pipeline.process_item(dict(item))
                db.mark_extraction_done(queue_id)
                logger.debug("Extraction done for queue_id=%d", queue_id)
                return queue_id, "done"
            except UsageLimitError as e:
                quota_hit.set()
                logger.warning("Usage limit hit at queue_id=%d (%s)", queue_id, str(e)[:200])
                return queue_id, "quota"
            except Exception as e:
                logger.error("Extraction failed for queue_id=%d: %s", queue_id, e, exc_info=True)
                try:
                    db.mark_extraction_failed(queue_id, str(e)[:500])
                except Exception:
                    logger.exception("Could not mark queue_id=%d failed", queue_id)
                return queue_id, "failed"

        results = list(self._drain_pool.map(_one, items))
        stopped_ids = [qid for qid, status in results if status == "stopped"]
        if stopped_ids:
            logger.info(
                "Stop requested — releasing %d unstarted claim(s) back to pending",
                len(stopped_ids),
            )
            self._db.release_claims(stopped_ids)
        quota_ids = [qid for qid, status in results if status == "quota"]
        if quota_ids:
            logger.warning(
                "Releasing %d quota-hit item(s) back to pending for retry", len(quota_ids)
            )
            self._db.release_claims(quota_ids)
            raise UsageLimitError(f"usage limit hit on {len(quota_ids)} item(s) in batch")
        return sum(1 for _, status in results if status == "done")

    def run_loop(self, interval_seconds: int = 300, project: str | None = None) -> None:
        """Run continuously.

        Summaries + embed run every ``interval_seconds`` on the master
        replica. Extraction drain runs more aggressively: a short pause (3s)
        when the previous drain returned a full batch (more backlog likely),
        a longer pause (60s) otherwise — eats through extraction backlog
        without idle time.

        When ``SYNAPSE_DRAIN_ONLY=1`` is set in the environment, the full
        cycle (chunk rebuild + embed) is skipped entirely and this replica
        becomes a pure extraction-queue worker. Use this for scaled-out drain
        replicas alongside a single master. (``project`` is unused now that
        episodes arrive pre-projected via the /ingest hook; kept for call
        compatibility.)
        """
        import os as _os
        import random as _random
        import signal as _signal

        from ingestion.llm_client import UsageLimitError

        def _on_signal(signum: int, _frame: Any) -> None:
            logger.info(
                "Signal %d received — finishing the in-flight item, then exiting cleanly",
                signum,
            )
            self.request_stop()

        try:
            _signal.signal(_signal.SIGTERM, _on_signal)
            _signal.signal(_signal.SIGINT, _on_signal)
        except ValueError:
            # Signal registration only works on the main thread; callers that
            # run the loop elsewhere (tests) drive request_stop() directly.
            pass

        drain_only = _os.environ.get("SYNAPSE_DRAIN_ONLY", "").strip() in ("1", "true", "yes")
        logger.info(
            "Starting maintenance loop (full-cycle-interval=%ds, fast-drain enabled, drain_only=%s)",
            interval_seconds,
            drain_only,
        )
        # Release any extraction-queue items left in `processing` by a
        # previous run that crashed or was killed mid-extraction. Safe to
        # run on every startup, including concurrent peer starts — Postgres
        # serializes the UPDATE so all replicas converge to the same state.
        released = self._db.release_stale_claims()
        if released:
            logger.info("Released %d stale 'processing' claims back to pending", released)
        # -inf, not 0.0: time.monotonic() counts from boot, so 0.0 skipped the first full
        # cycle (and the first orphan sweep) on a host up less than one interval (one day).
        last_full_cycle = float("-inf")
        last_stale_sweep = time.monotonic()  # just swept above; next sweep one interval out
        last_orphan_sweep = float("-inf")  # first full cycle sweeps, then daily
        # Small batches on purpose: a worker holds claimed rows in 'processing' for the
        # whole batch (~per-item time each, serial), so a LARGE batch (a) makes the priority
        # lane laggy — a worker won't re-check for new high-priority ingest until its batch
        # drains — and (b) keeps legit in-progress rows 'processing' long enough that the
        # stale-claim sweep would wrongly release them. 8 items x ~3-4 min ~= a ~30 min batch:
        # new ingest preempts within one batch, and the 45 min stale threshold stays safe.
        # In-worker concurrency (issue #13) only shortens the batch wall-clock — both
        # properties get strictly safer, so the limit stays sized for the serial worst case.
        drain_batch_limit = 8
        prev_drained = 0
        quota_backoff = 0  # seconds; grows while the Max quota window is exhausted, 0 when healthy
        while True:
            if self._stop_requested.is_set():
                logger.info("Maintenance loop stopped cleanly")
                return
            drained = 0
            now_mono = time.monotonic()
            if not drain_only:
                ready_for_full = now_mono - last_full_cycle >= interval_seconds
                # Don't let the periodic chunk-rebuild/embed cycle starve a large
                # EXTRACTION backlog (the #29 case): if the previous drain filled
                # its batch, defer the full cycle so extraction runs uninterrupted
                # — bounded to 2*interval so chunk-rebuild/embed still fire periodically.
                if (
                    prev_drained >= drain_batch_limit
                    and now_mono - last_full_cycle < 2 * interval_seconds
                ):
                    ready_for_full = False
                if ready_for_full:
                    # Each stage in its own try block: one failing stage must not
                    # abort the others (embed must run even if chunk rebuild fails,
                    # or the unembedded backlog grows unbounded). (2026-05-18.)
                    try:
                        self.rebuild_pending_chunks()
                    except Exception as e:
                        logger.error("Chunk rebuild failed: %s", e, exc_info=True)
                    try:
                        self.embed_pending()
                    except Exception as e:
                        logger.error("Embed pending failed: %s", e, exc_info=True)
                    try:
                        self.process_web_documents()
                    except Exception as e:
                        # An embedder or database failure: the work already committed
                        # stays, the rest stays pending and the next cycle retries it.
                        logger.error("Web documents processing failed: %s", e, exc_info=True)
                    try:
                        self.label_web_audience()
                    except Exception as e:
                        # Includes provider/transport errors: the batch's remaining
                        # rows stay unlabelled (never served restricted) and the next
                        # cycle retries them.
                        logger.error("Web audience labelling failed: %s", e, exc_info=True)
                    try:
                        self.label_fact_audience()
                    except Exception as e:
                        # Same as above: a transport failure leaves the facts unlabelled
                        # (restricted callers are served only labelled ones, plus the facts
                        # older than 066) and the next cycle retries them.
                        logger.error("Fact audience labelling failed: %s", e, exc_info=True)
                    try:
                        self.label_episode_audience()
                    except Exception as e:
                        # The episodes stay unlabelled (the label rule serves only
                        # labelled ones) and the next cycle retries them.
                        logger.error("Episode audience labelling failed: %s", e, exc_info=True)
                    try:
                        self.label_item_audience()
                    except Exception as e:
                        logger.error("Item audience labelling failed: %s", e, exc_info=True)
                    try:
                        self.label_note_audience()
                    except Exception as e:
                        logger.error("Note audience labelling failed: %s", e, exc_info=True)
                    if now_mono - last_orphan_sweep >= _ORPHAN_SWEEP_INTERVAL_S:
                        try:
                            n_orphans = self.sweep_orphan_entities()
                            if n_orphans:
                                logger.info("Deleted %d orphan KG entities", n_orphans)
                        except Exception as e:
                            logger.error("Orphan entity sweep failed: %s", e, exc_info=True)
                        last_orphan_sweep = now_mono
                    last_full_cycle = now_mono
            try:
                drained = self.drain_extraction_queue(batch_limit=drain_batch_limit)
                quota_backoff = 0  # a successful drain means the quota window is open again
            except UsageLimitError as e:
                # Max-subscription window exhausted. Claims were already released back to
                # pending by drain(), so nothing is lost. Back off exponentially (5→10→…→30 min,
                # jittered to avoid a thundering herd of 30+ workers) instead of hammering the
                # dead quota every 60s; resume automatically when a drain next succeeds.
                quota_backoff = min((quota_backoff or 150) * 2, 1800)
                logger.warning(
                    "Quota exhausted; backing off %ds before retry (%s)",
                    quota_backoff,
                    str(e)[:120],
                )
                self._stop_requested.wait(quota_backoff + _random.uniform(0, 30))
                continue
            except Exception as e:
                logger.error("Extraction drain failed: %s", e, exc_info=True)
            prev_drained = drained
            # Periodically recover orphaned claims (crashed / scaled-down worker left
            # rows stuck in 'processing'). Time-bounded so live peer claims are untouched.
            if now_mono - last_stale_sweep >= interval_seconds:
                try:
                    swept = self._db.release_stale_claims()
                    if swept:
                        logger.info("Periodic sweep released %d stale claim(s)", swept)
                except Exception as e:
                    logger.error("Stale-claim sweep failed: %s", e, exc_info=True)
                last_stale_sweep = now_mono
            # Fast loop when extraction has likely-more-pending, slow loop
            # otherwise. Event.wait so a stop request interrupts the sleep.
            self._stop_requested.wait(3 if drained >= drain_batch_limit else 60)


def make_poller(
    db_url: str,
    voyage_api_key: str,
    llm_model: str | None = None,
) -> Poller:
    from ingestion.embedding import create_embedder
    from ingestion.extractor import ExtractionPipeline
    from ingestion.kg_client import KGClient
    from ingestion.llm_client import create_llm_client

    db = Database(db_url)
    llm = create_llm_client()
    embedder = create_embedder(voyage_api_key=voyage_api_key, db_url=db_url)
    pipeline = ExtractionPipeline(
        db=db,
        llm_client=llm,
        embedder=embedder,
        kg_client=KGClient(),
        llm_model=llm_model,
    )

    def _worker() -> tuple[Database, ExtractionPipeline]:
        # A drain worker THREAD's own stack (issue #13): Database is single-
        # connection/non-autocommit and the pipeline writes through it, so neither
        # can be shared across concurrently-running items. All constructors are
        # cheap (lazy PG connects, HTTP clients) — built once per pool thread.
        wdb = Database(db_url)
        wpipe = ExtractionPipeline(
            db=wdb,
            llm_client=create_llm_client(),
            embedder=create_embedder(voyage_api_key=voyage_api_key, db_url=db_url),
            kg_client=KGClient(),
            llm_model=llm_model,
        )
        return wdb, wpipe

    return Poller(
        db=db,
        extraction_pipeline=pipeline,
        worker_factory=_worker,
        audience_llm=llm,
        web_embedder=embedder,
        web_llm=llm,
    )
