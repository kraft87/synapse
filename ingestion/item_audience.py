"""Who may read a timeline event or a preference: their audience labels (schema 072).

Under the label rule (``ingestion.surfaces.serve_labelled``) a work-safe credential is
served a timeline event or a standing preference only when it is labelled ``work-safe``
and its project is in the credential's scope. Both are one sentence of text, like a KG
fact, so they are labelled the way facts are: :func:`ingestion.fact_audience.classify_batch`
with the fact prompt, on the fact stage's model, stamped with the fact prompt's version.

* **A timeline event takes its source episode's label when it has one.** A chat event
  carries ``source_ref`` ``ep:<id>`` (or ``ep:<id>#k``): it was written from that one
  turn, so the turn's label is the event's (``label_version`` 0, ``label_model``
  ``episode``). Only a label a classifier verdict stands behind is copied; an episode
  labelled by a fallback (``error:``, ``oversize:``, ``empty``) proves nothing about the
  sentence, and neither does a missing episode, so those events are labelled from their
  own text. An event whose episode is not labelled yet waits for it.
* **Everything else is labelled from its own text**: events from other feeders (git),
  and every live preference. A preference's text is rewritten by merges, with no record
  of which turn each part came from, so its own text is the only thing to judge; schema
  072's trigger clears the label on every rewrite.

NULL means "not labelled yet" and is never served under the label rule. A write never
replaces a current label and applies only to the text that was read (an md5 travels with
it). A label from an older prompt version (``label_version`` from 1 up to the fact
prompt's version) is pending again and stays served as it is until relabelled; a
timeline label copied from an episode follows that episode's label when it changes.
The stage runs while an approved work-safe credential with a project scope exists, as
the fact labeller does; ``synapse-admin labels --run`` labels regardless.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from psycopg.rows import dict_row

from ingestion import fact_audience as fa
from ingestion.episode_audience import STRIKE_LIMIT, open_sql, probe, strikes
from ingestion.llm_client import UsageLimitError, stage_model
from ingestion.surfaces import DEFAULT_AUDIENCE, LABELS_PROBE

logger = logging.getLogger(__name__)

#: ``label_model`` of a timeline label copied from its source episode (``label_version`` 0).
EPISODE_MODEL = "episode"

# A chat event's source_ref: the episode it was written from. The capture is capped so
# the cast cannot overflow on a malformed ref.
_EP_REF = "'^ep:[0-9]{1,18}(#[0-9]+)?$'"
_EP_ID = "substring(t.source_ref from '^ep:([0-9]{1,18})')::bigint"


@dataclass(frozen=True)
class Kind:
    """One table of one-sentence items. Every field is a constant of this module: the
    statements below are built from them and nothing else."""

    name: str
    table: str
    text: str
    #: Which unlabelled rows are this stage's to label from their own text.
    pending_where: str


TIMELINE = Kind(
    "timeline",
    "timeline_events",
    "fact",
    # Not an event that is waiting for its source episode's label.
    "NOT (t.source_ref ~ " + _EP_REF + " AND EXISTS ("
    "SELECT 1 FROM episodes e WHERE e.id = " + _EP_ID + " AND e.audience IS NULL))"
    # Nor one whose label is a copy of its episode's: that follows the episode.
    " AND t.label_model IS DISTINCT FROM '" + EPISODE_MODEL + "'",
)
PREFERENCES = Kind("preference", "preferences", "pref", "t.t_invalid IS NULL")
KINDS = (TIMELINE, PREFERENCES)

# Copies a classifier-backed episode label onto the events written from that episode.
# Run with no parameters, so the LIKE patterns keep single percent signs.
_FROM_EPISODE_SQL = (
    "UPDATE timeline_events t "
    "   SET audience = e.audience, label_version = 0, label_model = '" + EPISODE_MODEL + "' "
    "  FROM episodes e "
    " WHERE t.audience IS NULL AND t.source_ref ~ " + _EP_REF + " AND e.id = " + _EP_ID + " "
    "   AND e.audience IS NOT NULL AND e.label_model IS NOT NULL "
    "   AND e.label_model NOT LIKE 'error:%' AND e.label_model NOT LIKE 'oversize:%' "
    "   AND e.label_model <> 'empty'"
)

# An episode that was relabelled (a new prompt version) takes its events with it.
_RESYNC_SQL = (
    "UPDATE timeline_events t SET audience = e.audience "
    "  FROM episodes e "
    " WHERE t.label_model = '" + EPISODE_MODEL + "' AND t.source_ref ~ " + _EP_REF + " "
    "   AND e.id = " + _EP_ID + " AND e.audience IS NOT NULL "
    "   AND e.audience IS DISTINCT FROM t.audience "
    "   AND e.label_model NOT LIKE 'error:%' AND e.label_model NOT LIKE 'oversize:%' "
    "   AND e.label_model <> 'empty'"
)


def _open() -> str:
    # No label, or one from an older version of the fact prompt.
    return open_sql("t.audience", fa.LABEL_VERSION).replace("label_version", "t.label_version")


def _pending_sql(kind: Kind) -> str:
    return (
        f"SELECT t.id, t.{kind.text} AS fact, md5(t.{kind.text}) AS digest, t.label_model "  # nosec B608 — Kind fields are module constants
        f"FROM {kind.table} t WHERE {_open()} AND {kind.pending_where} "
        "ORDER BY t.id DESC LIMIT %s"
    )


def _set_sql(kind: Kind) -> str:
    # Never replaces a current label, and never labels a text other than the one read.
    # The statement does not set the text column, so 072's reset trigger does not fire.
    return (
        f"UPDATE {kind.table} t "  # nosec B608 — Kind fields are module constants
        "   SET audience = v.audience, label_version = %s, label_model = v.model "
        "  FROM unnest(%s::bigint[], %s::text[], %s::text[], %s::text[]) "
        "       AS v(id, audience, model, digest) "
        f" WHERE t.id = v.id AND {_open()} AND md5(t.{kind.text}) = v.digest"
    )


def _strike_sql(kind: Kind) -> str:
    # One more strike at the end of label_model (ingestion.episode_audience.strikes).
    return (
        f"UPDATE {kind.table} t SET label_model = "  # nosec B608 — Kind fields are module constants
        "regexp_replace(coalesce(t.label_model, ''), '\\|failed:[0-9]+$', '') || '|failed:' || "
        "(coalesce(substring(t.label_model from '\\|failed:([0-9]{1,4})$')::int, 0) + 1) "
        f"WHERE t.id = ANY(%s) AND {_open()}"
    )


@dataclass
class LabelStats:
    kind: str
    skipped: str = ""
    stopped: str = ""
    labelled: dict[str, int] = field(default_factory=dict)

    def count(self, key: str, n: int = 1) -> None:
        if n:
            self.labelled[key] = self.labelled.get(key, 0) + n

    def add(self, v: fa.FactVerdict) -> None:
        self.count(v.audience if v.source == "model" else f"{v.audience}/{v.source}")

    def line(self) -> str:
        n = sum(self.labelled.values())
        if self.skipped:
            return f"{self.kind} audience: skipped ({self.skipped})"
        parts = ", ".join(f"{k}={v}" for k, v in sorted(self.labelled.items()))
        if self.stopped:
            return f"{self.kind} audience: stopped: {self.stopped} after {n} ({parts or 'none'})"
        return f"{self.kind} audience: labelled {n} ({parts or 'none pending'})"


def enabled() -> bool:
    """Kill switch for the poller stage: ``SYNAPSE_ITEM_AUDIENCE=0``."""
    return os.environ.get("SYNAPSE_ITEM_AUDIENCE", "1").strip() not in ("0", "false", "no")


def from_episodes(conn: Any) -> int:
    """Give every unlabelled chat event the label of its source episode, where that
    episode has a classifier-backed label. Returns the events labelled."""
    n = int(conn.execute(_FROM_EPISODE_SQL).rowcount)
    return n + int(conn.execute(_RESYNC_SQL).rowcount)


def pending(conn: Any, kind: Kind, limit: int) -> list[dict[str, Any]]:
    """Up to ``limit`` unlabelled rows of ``kind`` to label from their own text, newest
    first: ``id``, ``fact`` (the text) and ``digest``."""
    return list(conn.cursor(row_factory=dict_row).execute(_pending_sql(kind), (max(1, limit),)))


def write_labels(
    connect: fa.Connect,
    kind: Kind,
    verdicts: dict[int, fa.FactVerdict],
    digests: dict[int, str],
    stamp: str,
) -> None:
    """Commit ``verdicts`` (row id to verdict) in one statement. A model verdict carries
    ``stamp`` as its ``label_model``; an ``error`` fallback carries ``error:<stamp>``."""
    if not verdicts:
        return
    ids = list(verdicts)
    with connect() as conn:
        conn.execute(
            _set_sql(kind),
            (
                fa.LABEL_VERSION,
                ids,
                [verdicts[i].audience for i in ids],
                [
                    stamp if verdicts[i].source == "model" else fa.ERROR_MODEL_PREFIX + stamp
                    for i in ids
                ],
                [digests[i] for i in ids],
            ),
        )


def label_pending(
    connect: fa.Connect,
    llm: Any,
    kind: Kind,
    *,
    batch: int = fa.DEFAULT_BATCH,
    calls: int = fa.DEFAULT_CALLS,
    model: str | None = None,
    key: str = "",
    force: bool = False,
) -> LabelStats:
    """Label up to ``batch * calls`` unlabelled rows of ``kind``, ``batch`` per classifier
    call, after copying episode labels onto timeline events. Each call runs with no
    connection held, and each call's labels are committed together. Stops, fallbacks and
    the failing-backend rule are :func:`ingestion.fact_audience.label_pending`'s.

    A row that was in a failing run of calls gets a strike, as an episode does
    (:mod:`ingestion.episode_audience`). At ``STRIKE_LIMIT`` strikes it is tried alone at
    the end of the cycle, between two probe calls: ``personal`` (``error:<model>``) when
    it fails and both probes succeed, nothing when a probe fails."""
    stats = LabelStats(kind.name)
    with connect() as conn:
        if not LABELS_PROBE.ready(conn, key):
            stats.skipped = "schema 072 not applied"
            return stats
        if not force and not fa.restricted_projects(conn):
            stats.skipped = "no work-safe credential has a project scope"
            return stats
        if kind is TIMELINE:
            stats.count("from episode", from_episodes(conn))
        found = pending(conn, kind, batch * calls)
    digests = {r["id"]: r["digest"] for r in found}
    rows = [r for r in found if strikes(r["label_model"]) < STRIKE_LIMIT]
    suspects = [r for r in found if strikes(r["label_model"]) >= STRIKE_LIMIT]
    stamp = model or stage_model(fa.STAGE)
    health = fa.CycleHealth(limit=fa._fail_limit(batch))
    fallbacks: dict[int, fa.FactVerdict] = {}
    for i in range(0, len(rows), batch):
        try:
            verdicts = fa.classify_batch(llm, rows[i : i + batch], model=stamp, health=health)
        except UsageLimitError:
            stats.stopped = "usage limit"
            return stats
        except fa.ClassifierDown as e:
            logger.warning("%s audience: %s", kind.name, e)
            stats.stopped = "classifier failing"
            _strike(connect, kind, [r["id"] for r in rows[i : i + batch]])
            break
        answered = {k: v for k, v in verdicts.items() if v.source == "model"}
        fallbacks.update({k: v for k, v in verdicts.items() if v.source != "model"})
        write_labels(connect, kind, answered, digests, stamp)
        for v in answered.values():
            stats.add(v)
    trusted = {k: v for k, v in fallbacks.items() if health.answered > health.failed_at[k]}
    write_labels(connect, kind, trusted, digests, stamp)
    for v in trusted.values():
        stats.add(v)
    if len(trusted) < len(fallbacks):
        stats.stopped = "classifier failing"
        _strike(connect, kind, [k for k in fallbacks if k not in trusted])
    if suspects:
        _label_suspects(connect, llm, kind, suspects, digests, stamp, stats)
    return stats


def _strike(connect: fa.Connect, kind: Kind, ids: list[int]) -> None:
    if ids:
        with connect() as conn:
            conn.execute(_strike_sql(kind), (sorted(ids),))


def _label_suspects(
    connect: fa.Connect,
    llm: Any,
    kind: Kind,
    suspects: list[dict[str, Any]],
    digests: dict[int, str],
    stamp: str,
    stats: LabelStats,
) -> None:
    """Each suspect row in a call of its own, between probe calls."""
    try:
        if not probe(llm, stamp, fa.PROMPT):
            stats.stopped = "classifier failing"
            return
        for row in suspects:
            try:
                got = fa.classify_batch(llm, [row], model=stamp, health=fa.CycleHealth(limit=1))
            except fa.ClassifierDown:
                if not probe(llm, stamp, fa.PROMPT):
                    stats.stopped = "classifier failing"
                    return
                logger.warning("%s %s fails alone on a working backend", kind.name, row["id"])
                got = {row["id"]: fa.FactVerdict(DEFAULT_AUDIENCE, "error")}
            write_labels(connect, kind, got, digests, stamp)
            for v in got.values():
                stats.add(v)
    except UsageLimitError:
        stats.stopped = "usage limit"
