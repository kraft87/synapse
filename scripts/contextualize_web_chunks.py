#!/usr/bin/env python3
"""
Contextual Retrieval for web_chunks: prepend an LLM-generated context blurb
to each chunk before re-embedding.

Anthropic's recipe (https://www.anthropic.com/news/contextual-retrieval):
  - For each chunk, generate 50-100 tokens of context that situate it in
    the parent doc
  - Embed (and BM25-index) `context + content` instead of `content` alone
  - Reported: 49% recall failure reduction alone, 67% with rerank

This implementation batches all chunks of one doc into a single Haiku call
to amortize the document tokens. ~$3 total for the full 311-doc corpus
(311 calls, doc tokens not paid 4000x3898 times).

After contextualizing, chunks must be re-embedded (is_embedded=false flips
to true after embedding completes). Run scripts/backfill_web_chunks.py
--embed-only afterwards.

The poller contextualizes new artifacts of the served kinds itself, with the
same prompt and parsing (ingestion/web_documents.py, where they live); this
script is their CLI, for backfills, --reset and the wider kind selection.

Usage:
    uv run python scripts/contextualize_web_chunks.py [--limit N] [--reset]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.llm_client import LLM_TRANSPORT_ERRORS, ClaudeCLIClient
from ingestion.web_documents import (
    PROMPT,
    contextualize_artifact,
    parse_contexts,
)

__all__ = ["PROMPT", "contextualize_artifact", "main", "parse_contexts"]


def load_env():
    db_url = os.environ.get("SYNAPSE_DB_URL")
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists() and not db_url:
        for line in env_path.read_text().splitlines():
            if line.startswith("SYNAPSE_DB_URL="):
                db_url = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not db_url:
        print("error: SYNAPSE_DB_URL not set", file=sys.stderr)
        sys.exit(2)
    return db_url


def _contextualize(conn, llm, aid, content) -> tuple[int, str | None]:
    """contextualize_artifact, with a transport failure (provider down, usage limit)
    reported as this artifact's error, as before: the run goes on to the next one."""
    try:
        return contextualize_artifact(conn, llm, aid, content)
    except LLM_TRANSPORT_ERRORS as e:
        return 0, f"llm: {e}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Process at most N artifacts.")
    parser.add_argument(
        "--reset", action="store_true", help="NULL out all existing context_prefix values first."
    )
    parser.add_argument(
        "--artifact-ids", nargs="+", type=int, help="Limit to specific artifact IDs."
    )
    args = parser.parse_args()

    db_url = load_env()
    llm = ClaudeCLIClient(model="claude-haiku-4-5")

    with psycopg.connect(db_url, autocommit=False) as conn:
        if args.reset:
            n = conn.execute(
                "UPDATE web_chunks SET context_prefix = NULL, is_embedded = false "
                "WHERE context_prefix IS NOT NULL"
            ).rowcount
            conn.commit()
            print(f"[+] reset: cleared {n} context_prefix rows", file=sys.stderr)

        if args.artifact_ids:
            rows = conn.execute(
                "SELECT id, content_markdown FROM web_artifacts WHERE id = ANY(%s)",
                (args.artifact_ids,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT DISTINCT a.id, a.content_markdown
                FROM web_artifacts a
                JOIN web_chunks c ON c.web_artifact_id = a.id
                WHERE a.kind IN ('web_scrape', 'research_brief')
                  AND a.content_markdown IS NOT NULL
                  AND c.context_prefix IS NULL
                ORDER BY a.id
                """
            ).fetchall()
        if args.limit:
            rows = rows[: args.limit]

        print(f"[+] processing {len(rows)} artifacts", file=sys.stderr)
        t0 = time.time()
        ok = 0
        errors = 0
        total_chunks = 0
        for i, (aid, content) in enumerate(rows, 1):
            n, err = _contextualize(conn, llm, aid, content)
            if err:
                errors += 1
                print(f"  [{i}/{len(rows)}] artifact={aid} ERROR: {err}", file=sys.stderr)
            else:
                ok += 1
                total_chunks += n
                if i % 5 == 0 or i == len(rows):
                    elapsed = time.time() - t0
                    print(
                        f"  [{i}/{len(rows)}] ok={ok} err={errors} chunks={total_chunks} ({elapsed:.1f}s)",
                        file=sys.stderr,
                    )
            conn.commit()

        print(
            f"\nContextualized {ok} artifacts ({total_chunks} chunks) in {time.time() - t0:.1f}s. "
            f"{errors} errors."
        )
        print("Next step: rerun `scripts/backfill_web_chunks.py --embed-only` to re-embed.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
