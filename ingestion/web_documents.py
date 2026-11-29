"""Web documents: chunk, contextualize and embed ``web_artifacts`` into ``web_chunks``.

``web_chunks`` is the table recall's web bucket reads (``mcp_server/recall_web.py``). A
web artifact of a served kind (:data:`SERVED_KINDS`) becomes recallable in three steps,
each idempotent:

1. **chunk** — ``chunk_markdown`` over ``content_markdown``; one ``web_chunks`` row per
   chunk (``context_prefix`` NULL, ``is_embedded`` false). Only artifacts with no chunks.
2. **contextualize** — Contextual Retrieval: one LLM call per batch of an artifact's
   chunks writes a short ``context_prefix`` per chunk and sets ``is_embedded`` false, so
   the chunk is embedded again with its prefix. A single-chunk document gets ``''`` with
   no call. NULL means "not contextualized yet".
3. **embed** — ``context_prefix + "\\n\\n" + content`` (or the bare content while the
   prefix is NULL or empty) through the configured embedder.

The poller runs all three on a bounded batch every full cycle (:func:`process_pending`),
so an install needs no client cron. ``scripts/backfill_web_chunks.py`` and
``scripts/contextualize_web_chunks.py`` are thin CLI wrappers over the same functions,
for backfills and for clients that still run them; the two writers can run side by side:
the chunk insert holds the artifact row lock and ignores conflicts, and the embed write
only lands when the prefix it embedded is still the stored one.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from psycopg.rows import tuple_row
from pydantic import BaseModel, Field, ValidationError

from ingestion.web_chunker import chunk_markdown

logger = logging.getLogger(__name__)

#: The ``web_artifacts.kind`` values that are chunked, contextualized and embedded in
#: process, and that recall's web bucket serves (``mcp_server.recall_web`` binds this
#: tuple). A research brief is a synthesis written for reuse. A raw scraped page or a
#: search result list (``web_scrape``, ``search_result_set``) stays stored and is not
#: processed or served: in rated recalls, scraped page chunks were 10 helpful against
#: 159 noise.
SERVED_KINDS: tuple[str, ...] = ("research_brief",)

#: Pipeline stage name for :func:`ingestion.llm_client.stage_model`
#: (``SYNAPSE_WEB_CONTEXT_MODEL`` beats ``SYNAPSE_LLM_MODEL``).
STAGE = "WEB_CONTEXT"

#: Artifacts per step per poller cycle (``SYNAPSE_WEB_DOCUMENTS_BATCH``). New research
#: arrives a few documents at a time; a large backlog is the scripts' job.
DEFAULT_BATCH = 5

#: Chunks per embedder call, and the cap on chunks embedded in one poller cycle.
EMBED_BATCH = 64
EMBED_CAP = 256


# ---------------------------------------------------------------------------
# Contextualize: prompt, schema, response parsing
# ---------------------------------------------------------------------------


class _ContextItem(BaseModel):
    idx: int
    context: str = Field(min_length=1)


class _ContextsResponse(BaseModel):
    contexts: list[_ContextItem]


# JSON schema for the clients' structured-output mode (the legacy ``response_format``
# shape): the response matches this shape or fails the call.
CONTEXTS_SCHEMA: dict[str, Any] = {
    "type": "json",
    "schema": {
        "type": "object",
        "properties": {
            "contexts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "idx": {"type": "integer"},
                        "context": {"type": "string"},
                    },
                    "required": ["idx", "context"],
                },
            }
        },
        "required": ["contexts"],
    },
}

# Chunks per LLM call. Above this the artifact is split into batches so the prompt
# stays well inside the model's window on oversized pages: 30 chunks * 1500 chars plus
# the 30k-char document cap is a ~75k-char prompt.
MAX_CHUNKS_PER_CALL = 30

# Minimum coverage to accept a batch (the missing chunks get an empty prefix). Healthy
# responses drop 0-1 entries; 30%+ missing is a degenerate response, so it is retried.
MIN_COVERAGE = 0.7

# The document is capped; the chunker's overlap keeps a truncated document useful
# context for every chunk.
DOC_CHARS = 30_000

PROMPT = """<document>
{document}
</document>

Below are {n_chunks} chunks taken from the document. For each chunk, write a brief context (50-100 tokens) describing where this chunk fits in the document, what specific topic/section it covers, and any disambiguating information (e.g. "this is the pricing section for voyage-4-large" rather than "this discusses pricing").

The context will be prepended to the chunk for embedding-based retrieval. The goal: when someone searches "voyage embeddings pricing", the contextualized chunk should match more reliably than the bare chunk.

<chunks>
{chunks_section}
</chunks>"""


def parse_contexts(text: str, expected_n: int) -> tuple[list[str] | None, str | None]:
    """Parse and validate one response. Returns (``expected_n`` strings, None) or
    (None, a short reason to quote back to the LLM on retry).

    A response below :data:`MIN_COVERAGE` is rejected so the caller can re-prompt; up
    to one missing entry (or the coverage slack) is padded with ``''``."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        return None, f"response was not valid JSON: {e}"
    if not isinstance(obj, dict):
        return None, f"response was a {type(obj).__name__}, expected object"

    # Schema-echo failure mode: the model returned the schema definition itself.
    if "contexts" not in obj and "properties" in obj:
        return None, (
            "you returned the JSON schema shape ({type, properties, ...}) instead of "
            "data matching it. The response should look like "
            '{"contexts": [{"idx": 0, "context": "..."}, ...]}'
        )

    try:
        parsed = _ContextsResponse.model_validate(obj)
    except ValidationError as e:
        return None, f"response did not validate: {e.errors(include_url=False)[:3]}"

    indexed = {item.idx: item.context.strip() for item in parsed.contexts if item.context.strip()}
    if not indexed:
        return None, "contexts array was empty"

    missing = [i for i in range(expected_n) if i not in indexed]
    if len(missing) > max(1, int(expected_n * (1 - MIN_COVERAGE))):
        sample = missing[:10]
        return None, (
            f"you only returned contexts for {len(indexed)}/{expected_n} chunks. "
            f"Missing indices: {sample}{'...' if len(missing) > 10 else ''}. "
            f"Every chunk needs a context — return exactly {expected_n} items."
        )
    return [indexed.get(i, "") for i in range(expected_n)], None


def _transport_errors() -> tuple[type[BaseException], ...]:
    from ingestion.llm_client import LLM_TRANSPORT_ERRORS

    return LLM_TRANSPORT_ERRORS


def generate_contexts(
    llm: Any,
    chunks: Sequence[str],
    content: str | None,
    *,
    model: str | None = None,
) -> tuple[list[str] | None, str | None]:
    """The LLM half of contextualizing one artifact: a prefix for every chunk in
    ``chunks`` (in order). No database access. Returns (contexts, None) or (None, reason).

    Each batch of :data:`MAX_CHUNKS_PER_CALL` gets up to three attempts, a failed one
    quoted back on the next. A transport failure (``LLM_TRANSPORT_ERRORS``: provider
    down, HTTP error, usage limit) is raised at once: retrying cannot help, and the
    caller decides whether to stop. ``model`` None uses the client's default model."""
    transport = _transport_errors()
    doc = (content or "")[:DOC_CHARS]
    contexts: list[str] = []
    for batch_start in range(0, len(chunks), MAX_CHUNKS_PER_CALL):
        batch = chunks[batch_start : batch_start + MAX_CHUNKS_PER_CALL]
        # Batch-local indices keep the response's idx in step with parse_contexts.
        chunks_section = "\n\n".join(f"[{i}]\n{c}" for i, c in enumerate(batch))
        prompt = PROMPT.format(document=doc, n_chunks=len(batch), chunks_section=chunks_section)
        kwargs: dict[str, Any] = {"model": model} if model else {}

        batch_contexts: list[str] | None = None
        last_text = ""
        last_err: str | None = None
        current_prompt = prompt
        for _ in range(3):
            try:
                resp = llm.messages.create(
                    messages=[{"role": "user", "content": current_prompt}],
                    max_tokens=min(8192, 250 * len(batch) + 500),
                    response_format=CONTEXTS_SCHEMA,
                    **kwargs,
                )
                last_text = resp.content[0].text if resp.content else ""
            except transport:
                raise
            except Exception as e:
                last_err = f"llm: {e}"
                continue
            batch_contexts, reason = parse_contexts(last_text, len(batch))
            if batch_contexts is not None:
                break
            last_err = reason
            current_prompt = (
                f"{prompt}\n\n"
                f"Your previous response failed validation: {reason}\n\n"
                f"Previous response (truncated):\n{last_text[:1500]}\n\n"
                f"Return ONLY a JSON object matching the schema — no schema echo, "
                f'no markdown. Shape: {{"contexts": [{{"idx": <int>, "context": <string>}}, ...]}}'
            )

        if batch_contexts is None:
            return (
                None,
                f"batch {batch_start} after retries: {last_err}; last_text={last_text[:200]}",
            )
        contexts.extend(batch_contexts)
    return contexts, None


def artifact_chunks(conn: Any, artifact_id: int) -> list[tuple[int, int, str]]:
    """``(id, idx, content)`` of an artifact's chunks, in ``idx`` order."""
    return list(
        conn.cursor(row_factory=tuple_row).execute(
            "SELECT id, idx, content FROM web_chunks WHERE web_artifact_id = %s ORDER BY idx",
            (artifact_id,),
        )
    )


def write_contexts(conn: Any, chunk_ids: Sequence[int], contexts: Sequence[str]) -> None:
    """Store a prefix per chunk and mark each for re-embedding. A chunk deleted meanwhile
    (a re-ingested brief gets new chunk ids) is simply not updated. No commit."""
    with conn.cursor() as cur:
        cur.executemany(
            "UPDATE web_chunks SET context_prefix = %s, is_embedded = false WHERE id = %s",
            list(zip(contexts, chunk_ids, strict=True)),
        )


def contextualize_artifact(
    conn: Any, llm: Any, artifact_id: int, content: str | None, *, model: str | None = None
) -> tuple[int, str | None]:
    """Generate a ``context_prefix`` for every chunk of one artifact, in ``conn``'s
    transaction (the caller commits). Returns (chunks updated, error or None).

    Transport errors propagate (see :func:`generate_contexts`). The script calls this
    directly; the poller uses the three parts so no transaction stays open across the
    LLM call."""
    chunks = artifact_chunks(conn, artifact_id)
    if not chunks:
        return 0, None
    if len(chunks) == 1:
        # Single chunk == whole doc. Context is trivial; skip the LLM call.
        write_contexts(conn, [chunks[0][0]], [""])
        return 1, None
    contexts, err = generate_contexts(llm, [c[2] for c in chunks], content, model=model)
    if contexts is None:
        return 0, err
    write_contexts(conn, [c[0] for c in chunks], contexts)
    return len(chunks), None


# ---------------------------------------------------------------------------
# Chunk
# ---------------------------------------------------------------------------

_PENDING_CHUNK_SQL = """
SELECT a.id, a.content_markdown, a.fetched_at, a.kind, a.tool_use_id
FROM web_artifacts a
WHERE a.kind = ANY(%s)
  AND a.content_markdown IS NOT NULL
  AND LENGTH(a.content_markdown) > 0
  AND NOT EXISTS (SELECT 1 FROM web_chunks c WHERE c.web_artifact_id = a.id)
  AND a.id <> ALL(%s::bigint[])
ORDER BY a.id
LIMIT %s
"""


def pending_chunk(
    conn: Any, kinds: Sequence[str], limit: int | None = None, exclude: Sequence[int] = ()
) -> list[tuple[Any, ...]]:
    """``(id, content_markdown, fetched_at, kind, tool_use_id)`` of artifacts of
    ``kinds`` that have content and no chunks, oldest first. ``limit`` None is all."""
    return list(
        conn.cursor(row_factory=tuple_row).execute(
            _PENDING_CHUNK_SQL, (list(kinds), list(exclude), limit)
        )
    )


def chunk_artifact(conn: Any, artifact_id: int) -> int | None:
    """Chunk one artifact if it still has no chunks. Returns the chunks written: 0 when
    the content chunks to nothing, None when there was nothing to do (the artifact is
    gone, has no content, or another writer chunked it first).

    Runs in its own transaction block on ``conn`` (a savepoint if a transaction is
    already open, so the caller's commit makes it durable). The artifact row is locked
    and its content re-read inside it: a re-ingest that changes the content updates
    the row and then deletes its chunks, so it either waits for this insert and then
    deletes the chunks, or commits first and this reads the new content. Without the
    lock, chunks of the old text could be inserted after the re-ingest's delete and
    never rebuilt."""
    with conn.transaction():
        cur = conn.cursor(row_factory=tuple_row)
        row = cur.execute(
            "SELECT content_markdown, fetched_at FROM web_artifacts WHERE id = %s FOR UPDATE",
            (artifact_id,),
        ).fetchone()
        if row is None or not row[0]:
            return None
        # A fresh statement, so it sees a delete committed while the lock was awaited.
        if cur.execute(
            "SELECT 1 FROM web_chunks WHERE web_artifact_id = %s LIMIT 1", (artifact_id,)
        ).fetchone():
            return None
        content: str = row[0]
        fetched_at: datetime | None = row[1]
        chunks = chunk_markdown(content)
        if not chunks:
            return 0
        cur.executemany(
            """
            INSERT INTO web_chunks
                (web_artifact_id, idx, content, char_start, char_end, content_ts)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (web_artifact_id, idx) DO NOTHING
            """,
            [(artifact_id, c.idx, c.content, c.char_start, c.char_end, fetched_at) for c in chunks],
        )
        return len(chunks)


# ---------------------------------------------------------------------------
# Embed
# ---------------------------------------------------------------------------

_PENDING_EMBED_SQL = """
SELECT id, content, context_prefix
FROM web_chunks WHERE is_embedded = false
ORDER BY id LIMIT %s
"""

_PENDING_EMBED_KINDS_SQL = """
SELECT c.id, c.content, c.context_prefix
FROM web_chunks c
JOIN web_artifacts a ON a.id = c.web_artifact_id
WHERE c.is_embedded = false AND a.kind = ANY(%s)
ORDER BY c.id LIMIT %s
"""

# Lands only if the prefix embedded is still the stored one: another writer that
# contextualized the chunk meanwhile set is_embedded false for its own prefix, and this
# vector must not mark that prefix embedded. The chunk stays pending for the next pass.
_SET_EMBEDDING_SQL = """
UPDATE web_chunks SET embedding = %s::vector, is_embedded = true
WHERE id = %s AND context_prefix IS NOT DISTINCT FROM %s
"""


def pending_embed(
    conn: Any, limit: int, kinds: Sequence[str] | None = None
) -> list[tuple[int, str, str | None]]:
    """``(id, content, context_prefix)`` of unembedded chunks, oldest first; of artifacts
    of ``kinds`` only, or of any kind when ``kinds`` is None."""
    cur = conn.cursor(row_factory=tuple_row)
    if kinds is None:
        return list(cur.execute(_PENDING_EMBED_SQL, (limit,)))
    return list(cur.execute(_PENDING_EMBED_KINDS_SQL, (list(kinds), limit)))


def embed_text(content: str, context_prefix: str | None) -> str:
    """What a chunk is embedded as: its prefix and content, or the bare content."""
    return f"{context_prefix}\n\n{content}" if context_prefix else content


def embed_rows(embedder: Any, rows: Sequence[tuple[int, str, str | None]]) -> list[Any]:
    """Embed :func:`pending_embed` rows. No database access."""
    return list(embedder.embed([embed_text(r[1], r[2]) for r in rows], task="document"))


def write_embeddings(
    conn: Any, rows: Sequence[tuple[int, str, str | None]], embeddings: Sequence[Any]
) -> int:
    """Store the vectors from :func:`embed_rows` (guarded, see ``_SET_EMBEDDING_SQL``).
    Returns the rows updated. No commit."""
    with conn.cursor() as cur:
        cur.executemany(
            _SET_EMBEDDING_SQL,
            [(emb, r[0], r[2]) for r, emb in zip(rows, embeddings, strict=True)],
        )
        return max(0, int(cur.rowcount))


# ---------------------------------------------------------------------------
# The poller's entry point
# ---------------------------------------------------------------------------

_PENDING_CONTEXT_SQL = """
SELECT a.id, a.content_markdown
FROM web_artifacts a
WHERE a.kind = ANY(%s)
  AND a.content_markdown IS NOT NULL
  AND a.id <> ALL(%s::bigint[])
  AND EXISTS (
      SELECT 1 FROM web_chunks c WHERE c.web_artifact_id = a.id AND c.context_prefix IS NULL
  )
ORDER BY a.id
LIMIT %s
"""


def pending_context(
    conn: Any, kinds: Sequence[str], limit: int, exclude: Sequence[int] = ()
) -> list[tuple[int, str | None]]:
    """``(id, content_markdown)`` of artifacts of ``kinds`` with a chunk not yet
    contextualized, oldest first, leaving out ``exclude``."""
    return list(
        conn.cursor(row_factory=tuple_row).execute(
            _PENDING_CONTEXT_SQL, (list(kinds), list(exclude), limit)
        )
    )


def enabled() -> bool:
    """Kill switch for the poller stage: ``SYNAPSE_WEB_DOCUMENTS=0``."""
    return os.environ.get("SYNAPSE_WEB_DOCUMENTS", "1").strip() not in ("0", "false", "no")


def batch_from_env() -> int:
    """``SYNAPSE_WEB_DOCUMENTS_BATCH`` (default :data:`DEFAULT_BATCH`, at least 1)."""
    try:
        return max(1, int(os.environ.get("SYNAPSE_WEB_DOCUMENTS_BATCH", DEFAULT_BATCH)))
    except ValueError:
        return DEFAULT_BATCH


@dataclass
class ProcessStats:
    chunked: int = 0  # artifacts chunked
    chunks: int = 0  # chunks written
    contextualized: int = 0  # artifacts given prefixes
    embedded: int = 0  # chunks embedded
    #: Artifacts selected for chunking that produced no chunks (nothing to retry).
    unchunkable: list[int] = field(default_factory=list)
    #: Artifacts whose contextualize call failed this cycle (their chunks embed bare).
    failed: list[int] = field(default_factory=list)
    #: Why contextualizing stopped early (a transport error), or "".
    stopped: str = ""

    def worked(self) -> bool:
        return bool(self.chunked or self.contextualized or self.embedded or self.failed)

    def line(self) -> str:
        s = (
            f"web documents: chunked {self.chunked} ({self.chunks} chunks), "
            f"contextualized {self.contextualized}, embedded {self.embedded} chunks"
        )
        if self.failed:
            s += f"; contextualize failed for {len(self.failed)} (embedded bare)"
        if self.stopped:
            s += f"; contextualize stopped: {self.stopped}"
        return s


def process_pending(
    conn: Any,
    embedder: Any,
    llm: Any | None,
    *,
    limit: int = DEFAULT_BATCH,
    kinds: Sequence[str] = SERVED_KINDS,
    model: str | None = None,
    skip_chunk: Sequence[int] = (),
    skip_context: Sequence[int] = (),
    embed_cap: int = EMBED_CAP,
) -> ProcessStats:
    """One bounded pass for the poller: chunk up to ``limit`` artifacts of ``kinds``,
    contextualize up to ``limit``, then embed up to ``embed_cap`` of their unembedded
    chunks. In that order a new chunk is normally embedded once, with its prefix.

    ``conn`` is a non-autocommit connection the caller owns; every unit of work is
    committed on its own and nothing is held open across an LLM or embedder call.
    ``llm`` None skips contextualizing: chunks are embedded bare and their prefix stays
    NULL, so a later pass with a client contextualizes and re-embeds them. A failed
    contextualize (``stats.failed``) leaves the same state. Embedding always runs.

    Transport errors follow the fact-audience stage's rule: a usage limit stops
    contextualizing at once (``stats.stopped``). Any other transport error (a 4xx can be
    one request's fault, e.g. a prompt the provider rejects) makes the artifact a suspect
    and the pass moves on; a suspect followed by a success in the same pass is counted
    as failed, so one bad artifact cannot block the queue. Two transport errors in a
    row, or suspects with no success after them, stop the pass with nothing counted:
    the provider is down, not the artifact.
    ``skip_chunk`` / ``skip_context`` are artifact ids the caller has given up on."""
    stats = ProcessStats()
    transport = _transport_errors()

    rows = pending_chunk(conn, kinds, limit, exclude=skip_chunk)
    conn.commit()
    for r in rows:
        n = chunk_artifact(conn, int(r[0]))
        conn.commit()
        if n:
            stats.chunked += 1
            stats.chunks += n
        elif n == 0:
            stats.unchunkable.append(int(r[0]))

    if llm is not None:
        from ingestion.llm_client import UsageLimitError

        suspects: list[int] = []  # transport errors not yet known to be the artifact's
        run = 0  # transport errors in a row
        last_transport = ""
        todo = pending_context(conn, kinds, limit, exclude=skip_context)
        conn.commit()
        for artifact_id, content in todo:
            chunks = artifact_chunks(conn, artifact_id)
            conn.commit()
            if not chunks:
                continue
            contexts: list[str] | None = [""]  # single chunk == whole doc: no call
            err: str | None = None
            if len(chunks) > 1:
                try:
                    contexts, err = generate_contexts(
                        llm, [c[2] for c in chunks], content, model=model
                    )
                except UsageLimitError as e:
                    stats.stopped = f"{type(e).__name__}: {e}"[:200]
                    break
                except transport as e:
                    suspects.append(artifact_id)
                    last_transport = f"{type(e).__name__}: {e}"[:200]
                    run += 1
                    if run >= 2:
                        stats.stopped = last_transport
                        break
                    continue
            if contexts is None:
                logger.warning(
                    "web documents: contextualize failed for artifact %d: %s",
                    artifact_id,
                    (err or "")[:300],
                )
                stats.failed.append(artifact_id)
                continue
            write_contexts(conn, [c[0] for c in chunks], contexts)
            conn.commit()
            stats.contextualized += 1
            # The provider answered after the suspects failed: they failed on their own.
            stats.failed.extend(suspects)
            suspects, run = [], 0
        if suspects and not stats.stopped:
            stats.stopped = last_transport

    tried = 0  # chunks sent to the embedder: the bound, whatever the guarded writes kept
    while tried < embed_cap:
        batch = pending_embed(conn, min(EMBED_BATCH, embed_cap - tried), kinds)
        conn.commit()
        if not batch:
            break
        embeddings = embed_rows(embedder, batch)
        stats.embedded += write_embeddings(conn, batch, embeddings)
        conn.commit()
        tried += len(batch)
    return stats
