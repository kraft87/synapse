"""Label coverage and the backfill loop, for every kind of item that carries an audience.

The label rule (``ingestion.surfaces.serve_labelled``) serves a work-safe credential only
what is labelled ``work-safe``, so an unlabelled item is invisible to it. Before the rule
is turned on, the store has to be labelled: :func:`coverage` says how far that is
(counts by label, and how many rows are still pending), and :func:`run` is the poller's
labelling stages in a loop, for working through an existing store faster than the
maintenance cycle does. ``synapse-admin labels`` prints the first and ``--run`` does the
second.

Web research is counted but not run here: its labeller is per document, with its own
review script (``scripts/web_audience_backfill.py``). A note is counted under the label
the rule serves it by (:data:`ingestion.surfaces.NOTE_LABEL_SQL`): its stated audience,
else the verdict on its text, else pending. A label from an older prompt version counts
as pending for the kinds whose labeller relabels them.

**How long the backfill takes.** The episodes are nearly all of the work. One classifier
call carries ``batch`` windows (40) and one worker makes one call at a time, so the time
is about ``windows / 40 * seconds per call / workers``. The poller's defaults (one
worker, three calls per maintenance cycle) are sized to keep up with new turns, not to
label an existing store: use ``synapse-admin labels --run --workers 8`` for that. It
uses the episode stage's model (``SYNAPSE_EPISODE_AUDIENCE_MODEL``, else
``SYNAPSE_LLM_MODEL``, else the client's default) for episodes and notes and the fact
stage's model for the rest, and it is safe to stop and start again.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from psycopg.rows import dict_row

from ingestion import episode_audience, fact_audience, item_audience, note_audience
from ingestion.surfaces import EXPLICIT_SOURCE, NOTE_LABEL_SQL
from ingestion.web_audience import SERVED_KINDS


@dataclass(frozen=True)
class Coverage:
    kind: str
    work_safe: int = 0
    personal: int = 0
    pending: int = 0
    #: Why the kind could not be counted (its label column is not there yet), else "".
    missing: str = ""

    @property
    def total(self) -> int:
        return self.work_safe + self.personal + self.pending

    def line(self) -> str:
        if self.missing:
            return f"{self.kind:<12} not available ({self.missing})"
        done = 100.0 * (self.total - self.pending) / self.total if self.total else 100.0
        return (
            f"{self.kind:<12} work-safe={self.work_safe} personal={self.personal} "
            f"pending={self.pending} labelled={done:.1f}%"
        )


#: Classifier calls per worker per round of :func:`run` on the episodes (the poller's
#: cycle uses ``SYNAPSE_EPISODE_AUDIENCE_CALLS``).
RUN_CALLS = 10


def _stale(version: int, column: str = "label_version") -> str:
    return f"{column} BETWEEN 1 AND {int(version) - 1}"


def _counted() -> tuple[tuple[str, str, str, str, str], ...]:
    """kind -> (table, the rows that are served and so need a label, the label they are
    served by, when that label is waiting to be replaced). Built from constants only."""
    return (
        ("episodes", "episodes", "TRUE", "audience", _stale(episode_audience.LABEL_VERSION)),
        ("timeline", "timeline_events", "TRUE", "audience", _stale(fact_audience.LABEL_VERSION)),
        (
            "preferences",
            "preferences",
            "t_invalid IS NULL",
            "audience",
            _stale(fact_audience.LABEL_VERSION),
        ),
        (
            "facts",
            "kg_relationships",
            "web_artifact_id IS NULL AND fact IS NOT NULL AND fact <> ''",
            "audience",
            "FALSE",
        ),
        (
            "notes",
            "notes",
            "superseded_by IS NULL",
            NOTE_LABEL_SQL,
            f"audience_source IS DISTINCT FROM '{EXPLICIT_SOURCE}' AND "
            + _stale(episode_audience.LABEL_VERSION),
        ),
        (
            "web",
            "web_artifacts",
            "content_markdown IS NOT NULL AND kind IN ("
            + ", ".join(f"'{k}'" for k in SERVED_KINDS)
            + ")",
            "audience",
            "FALSE",
        ),
    )


def coverage(conn: Any) -> list[Coverage]:
    """Label counts for each kind of item, in serving order. A kind whose table or label
    column is missing on this database is reported as such, never as zero pending."""
    out: list[Coverage] = []
    cur = conn.cursor(row_factory=dict_row)
    for kind, table, where, label, stale in _counted():
        try:
            with conn.transaction():
                rows = cur.execute(
                    f"SELECT CASE WHEN {stale} THEN NULL ELSE {label} END AS audience, "  # nosec B608 — every part is a constant of this module
                    f"count(*) AS n FROM {table} WHERE {where} GROUP BY 1"
                ).fetchall()
        except Exception as e:
            out.append(Coverage(kind, missing=str(e).splitlines()[0][:120]))
            continue
        by = {r["audience"]: int(r["n"]) for r in rows}
        out.append(
            Coverage(
                kind,
                work_safe=by.get("work-safe", 0),
                personal=by.get("personal", 0),
                pending=by.get(None, 0),
            )
        )
    return out


def complete(rows: list[Coverage]) -> bool:
    """True when nothing is pending and every kind could be counted."""
    return all(not r.missing and r.pending == 0 for r in rows)


def _clamp(n: int | None, default: int, top: int) -> int:
    return min(top, max(1, n if n is not None else default))


def run(
    connect: fact_audience.Connect,
    make_llm: Callable[[], Any],
    *,
    workers: int = 4,
    batch: int | None = None,
    max_rounds: int | None = None,
    report: Callable[[str], None] = print,
    key: str = "",
) -> bool:
    """Label episodes, then notes, timeline events, preferences and KG facts, in rounds,
    until nothing is pending, a stage stops on a usage limit, the classifier keeps
    failing, or ``max_rounds`` is reached. Each round is one cycle of each stage, with
    ``workers`` classifier calls at a time on the episodes. ``workers`` and ``batch`` are
    held to each stage's limits. Safe to stop and start again: every label is committed
    as it is made. Returns True when the round loop ran dry with no stage skipped.

    A "classifier failing" stop does not end the run at once: a text that breaks calls
    needs :data:`episode_audience.STRIKE_LIMIT` cycles before it is tried alone, so the
    run goes on for that many rounds and one more. A backend that is down fails them
    all and the run ends."""
    llm = make_llm()
    workers = _clamp(workers, 4, episode_audience.MAX_WORKERS)
    ep_batch = _clamp(batch, episode_audience.DEFAULT_BATCH, episode_audience.MAX_BATCH)
    item_batch = _clamp(batch, fact_audience.DEFAULT_BATCH, fact_audience.MAX_BATCH)
    rounds = 0
    failing = 0
    while max_rounds is None or rounds < max_rounds:
        rounds += 1
        stats: list[Any] = [
            episode_audience.label_pending(
                connect,
                llm,
                batch=ep_batch,
                calls=RUN_CALLS,
                workers=workers,
                make_llm=make_llm,
                key=key,
                force=True,
            ),
            note_audience.label_pending(
                connect, llm, batch=ep_batch, calls=RUN_CALLS, key=key, force=True
            ),
        ]
        for kind in item_audience.KINDS:
            stats.append(
                item_audience.label_pending(
                    connect, llm, kind, batch=item_batch, calls=4, key=key, force=True
                )
            )
        stats.append(
            fact_audience.label_pending(
                connect, llm, batch=item_batch, calls=4, key=key, force=True
            )
        )
        lines = [s.line() for s in stats]
        report(f"round {rounds}: " + "; ".join(lines))
        skipped = [s for s in stats if s.skipped]
        if len(skipped) == len(stats) or any(s.stopped == "usage limit" for s in stats):
            return False
        if any(s.stopped for s in stats):
            failing += 1
            if failing > episode_audience.STRIKE_LIMIT + 1:
                return False
            continue
        failing = 0
        if not any(sum(s.labelled.values()) for s in stats):
            return not skipped
    return False
