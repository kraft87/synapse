"""What a note's text says: the content label on ``notes`` (schema 074).

``notes.audience`` was filled three ways: stated on ``remember()``, derived from the
writing device, derived from the note's project. Only the first is a decision about the
text. Under the label rule (``ingestion.surfaces.serve_labelled``) a work-safe credential
is served a note by :data:`ingestion.surfaces.NOTE_LABEL_SQL`: the stored audience when it
was stated (``audience_source = 'explicit'``), otherwise ``content_audience``, the verdict
this stage writes. With the rule off nothing reads the verdict.

The labeller is the episode one (:mod:`ingestion.episode_audience`) on another table:

* The text is the hook and the body. It is cut into the same windows, each led by the
  hook (``[note: ...]``), and judged with the same prompt, model and version. One private
  window makes the note ``personal``.
* Live notes whose audience was not stated, newest first. A stated audience wins over any
  verdict, so those notes are not sent. A retired note is not sent either: without a
  verdict the rule never serves it.
* The same fail-closed handling: no verdict is never served, a note that cannot be
  classified is ``personal`` (``error:<model>``), a failing backend writes nothing, a
  note that keeps breaking calls is tried alone after :data:`episode_audience.STRIKE_LIMIT`
  cycles, and a verdict from an older prompt version is pending again.
* Schema 074's trigger clears the verdict when the hook or the body is rewritten. Writing
  a verdict changes no column that ``notes_history`` records, so it adds no history row.
"""

from __future__ import annotations

import os
from typing import Any

from ingestion import episode_audience as ea
from ingestion import fact_audience as fa
from ingestion.surfaces import EXPLICIT_SOURCE, NOTE_LABEL_PROBE

NOTES = ea.Target(
    "note",
    "notes",
    "(coalesce(hook, '') || E'\\n' || coalesce(body, ''))",
    "hook",
    "note",
    "content_audience",
    f"superseded_by IS NULL AND audience_source IS DISTINCT FROM '{EXPLICIT_SOURCE}'",
    NOTE_LABEL_PROBE,
    "schema 074 not applied",
)


def enabled() -> bool:
    """Kill switch for the poller stage: ``SYNAPSE_NOTE_AUDIENCE=0``."""
    return os.environ.get("SYNAPSE_NOTE_AUDIENCE", "1").strip() not in ("0", "false", "no")


def label_pending(
    connect: fa.Connect,
    llm: Any,
    *,
    batch: int = ea.DEFAULT_BATCH,
    calls: int = ea.DEFAULT_CALLS,
    model: str | None = None,
    key: str = "",
    force: bool = False,
) -> ea.LabelStats:
    """Label pending notes: :func:`ingestion.episode_audience.label_pending` on
    :data:`NOTES`, one worker."""
    return ea.label_pending(
        connect, llm, batch=batch, calls=calls, model=model, key=key, force=force, target=NOTES
    )
