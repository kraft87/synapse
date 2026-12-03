"""Label coverage and the backfill loop, for every kind of item that carries an audience.

The label rule (``ingestion.surfaces.serve_labelled``) serves a work-safe credential only
what is labelled ``work-safe``, so an unlabelled item is invisible to it. Before the rule
is turned on, the store has to be labelled: :func:`coverage` says how far that is
(counts by label, and how many rows are still pending), and :func:`run` is the poller's
labelling stages in a loop, for working through an existing store faster than the
maintenance cycle does. ``synapse-admin labels`` prints the first and ``--run`` does the
second.

Web research is counted but not run here: its labeller is per document, with its own
review script (``scripts/web_audience_backfill.py``). Notes always carry a label
(``notes.audience`` is NOT NULL), so they have no pending count.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from psycopg.rows import dict_row

from ingestion import episode_audience, fact_audience, item_audience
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


# kind -> (table, the rows that are served and so need a label). Constants of this module.
_COUNTED: tuple[tuple[str, str, str], ...] = (
    ("episodes", "episodes", "TRUE"),
    ("timeline", "timeline_events", "TRUE"),
    ("preferences", "preferences", "t_invalid IS NULL"),
    ("facts", "kg_relationships", "web_artifact_id IS NULL AND fact IS NOT NULL AND fact <> ''"),
    ("notes", "notes", "superseded_by IS NULL"),
    (
        "web",
        "web_artifacts",
        "content_markdown IS NOT NULL AND kind IN ("
        + ", ".join(f"'{k}'" for k in SERVED_KINDS)
        + ")",
    ),
)


def coverage(conn: Any) -> list[Coverage]:
    """Label counts for each kind of item, in serving order. A kind whose table or label
    column is missing on this database is reported as such, never as zero pending."""
    out: list[Coverage] = []
    cur = conn.cursor(row_factory=dict_row)
    for kind, table, where in _COUNTED:
        try:
            with conn.transaction():
                rows = cur.execute(
                    f"SELECT audience, count(*) AS n FROM {table} WHERE {where} GROUP BY 1"  # nosec B608 — table and predicate are constants of this module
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
    """Label episodes, then timeline events, preferences and KG facts, in rounds, until
    nothing is pending, a stage stops (a usage limit, a failing backend), or
    ``max_rounds`` is reached. Each round is one cycle of each stage, with ``workers``
    classifier calls at a time on the episodes. Safe to stop and start again: every label
    is committed as it is made. Returns True when the round loop ran dry."""
    llm = make_llm()
    ep_batch = batch or episode_audience.DEFAULT_BATCH
    item_batch = batch or fact_audience.DEFAULT_BATCH
    rounds = 0
    while max_rounds is None or rounds < max_rounds:
        rounds += 1
        stats: list[Any] = [
            episode_audience.label_pending(
                connect,
                llm,
                batch=ep_batch,
                calls=episode_audience.DEFAULT_CALLS,
                workers=workers,
                make_llm=make_llm,
                key=key,
                force=True,
            )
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
        if any(s.skipped or s.stopped for s in stats):
            return False
        if not any(sum(s.labelled.values()) for s in stats):
            return True
    return False
