"""Who may read an episode: the audience label on ``episodes`` (schema 072).

Under the label rule (``ingestion.surfaces.serve_labelled``) a work-safe credential is
served an episode only when it is labelled ``work-safe`` and its project is in the
credential's scope (``ingestion.surfaces.episode_scope_sql``). Full trust never looks at
the label, and neither does anything while the rule is off. The vocabulary is the notes,
web and fact one (:data:`ingestion.surfaces.AUDIENCES`).

An episode is a whole conversation turn: the user's words, the reply, and every tool call
and tool result quoted in it. A memory search made in a work project puts whatever it
returned into that project's turn, so the project a turn belongs to says nothing about
what the turn holds. The label is therefore decided from the text, all of it:

* **Windows.** The turn's text is folded to one line and cut into overlapping windows of
  :data:`WINDOW_CHARS`. Each window is one line of a classifier call, and the calls are
  :func:`ingestion.fact_audience.classify_batch` with this module's prompt, so a reply
  that does not line up is split and retried the same way, and a backend that keeps
  failing ends the cycle the same way.
* **One private window makes the turn personal.** ``work-safe`` needs every window to be
  work-safe. A window no call could label counts as private.
* **The rules are the fact labeller's** (P1 to P6 and W, taken from its prompt, so the two
  cannot drift), with an introduction that says what an excerpt is. P3 is what keeps job
  searching, interviews, recruiters, offers, pay and career moves out.
* **Every episode, newest first.** The scope of a credential can be widened later (up to
  every project), so no project is skipped. Like the fact labeller, the poller stage runs
  only while an approved work-safe credential with a project scope exists; an install
  with none pays nothing. ``synapse-admin labels --run`` labels regardless.
* **Throughput.** A cycle takes ``batch * calls`` windows per worker
  (``SYNAPSE_EPISODE_AUDIENCE_BATCH`` / ``_CALLS``), and ``_WORKERS`` classifier calls run
  at a time, each on its own LLM client. Raise them to work through a backlog; the
  backfill of an existing store is the same code in a loop (``synapse-admin labels --run``).
* **Bounded.** A turn longer than :data:`MAX_WINDOWS` windows is not sent: it is written
  ``personal`` with ``label_model`` ``oversize:<model>``. A turn with no text is
  ``work-safe`` (``empty``): there is nothing in it to withhold.

NULL means "not labelled yet" and is never served under the label rule. The write never
replaces a label, and it applies only while the turn's text is the text that was read (an
md5 of the content travels with the verdict). Schema 072's trigger clears the label when a
turn's content is rewritten, so a turn that grew comes back through here.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from psycopg.rows import dict_row

from ingestion import fact_audience as fa
from ingestion.llm_client import UsageLimitError, stage_model
from ingestion.surfaces import DEFAULT_AUDIENCE, LABELS_PROBE, RESTRICTED_AUDIENCE

logger = logging.getLogger(__name__)

#: Pipeline stage name for :func:`ingestion.llm_client.stage_model`
#: (``SYNAPSE_EPISODE_AUDIENCE_MODEL`` beats ``SYNAPSE_LLM_MODEL``).
STAGE = "EPISODE_AUDIENCE"

#: Stamped into ``label_version`` with every label. Tied to :data:`PROMPT`, which includes
#: the fact labeller's rules: bump it when either wording changes.
LABEL_VERSION = 1

#: One window of a turn's folded text, and how much of the previous window each repeats,
#: so a mention cut by a window edge is whole in one of the two. A window is one prompt
#: line, which :func:`ingestion.fact_audience.render` caps at ``FACT_CHARS``.
WINDOW_CHARS = 900
WINDOW_OVERLAP = 100

#: A turn of more windows than this is written ``personal`` unread (about 48,000
#: characters): the cost of one huge tool dump is bounded, and withheld is the safe side.
MAX_WINDOWS = 60

#: Windows per classifier call (``SYNAPSE_EPISODE_AUDIENCE_BATCH``, 1..:data:`MAX_BATCH`).
DEFAULT_BATCH = 40
MAX_BATCH = 100

#: Classifier calls per worker per maintenance cycle (``SYNAPSE_EPISODE_AUDIENCE_CALLS``, at
#: least 1). A cycle takes whole turns up to ``batch * calls`` windows per worker, so one
#: long turn can add a call or two. Raise it to work through a backlog faster.
DEFAULT_CALLS = 3

#: Classifier calls in flight at a time (``SYNAPSE_EPISODE_AUDIENCE_WORKERS``,
#: 1..:data:`MAX_WORKERS`). Each worker has its own LLM client and its own failure count.
DEFAULT_WORKERS = 1
MAX_WORKERS = 16

#: ``label_model`` prefixes for a label no classifier verdict stands behind.
ERROR_MODEL_PREFIX = "error:"
OVERSIZE_MODEL_PREFIX = "oversize:"
EMPTY_MODEL = "empty"

_RULES_START = "Check rules P1 to P6 in order."
_RULES_END = "\n\nFacts, one per line as <n>|<text>:"


def _rules() -> str:
    """The fact labeller's rules P1 to P6 and W, cut out of its prompt. Raises at import
    when the markers are gone, so a reworded fact prompt cannot leave this one without
    its rules."""
    start = fa.PROMPT.index(_RULES_START)
    end = fa.PROMPT.index(_RULES_END, start)
    return fa.PROMPT[start:end]


# The introduction is this module's; the rules are fact_audience's; the reply shape is
# fact_audience's too (the same reply model reads it). ``{facts}`` is replaced, never
# ``str.format``-ed. Any wording change is a new LABEL_VERSION.
PROMPT = (
    """You label excerpts of conversations stored in a personal AI assistant's long-term \
memory. Each numbered line is one excerpt of a conversation turn between ONE user and \
their assistant. "The user" may appear as "User", "the user", or a first name. An excerpt \
can hold the user's words, the assistant's reply, tool calls, and tool output quoted in \
the turn: search results from the user's memory, notes, emails, files, web pages, logs. \
You see each excerpt with no other context: judge only what the line says.

Give every excerpt exactly ONE label on ONE axis, "sensitivity". It answers one question: \
may this excerpt be shown where people and systems outside the user's private life can \
read it?

- sensitivity:private = some part of the excerpt is private by the rules below.
- sensitivity:work-safe = no part of it is.

The rules below were written for single facts. Read "fact" as "excerpt", and apply them to \
EVERY part of the excerpt: one private sentence, one private search result, one private \
line of a quoted note makes the whole excerpt private, however technical the rest is. A \
search of the user's memory whose query asks about a private subject is private even when \
no result is shown. Text the user or a tool quoted is judged like the user's own.

"""
    + _rules()
    + """

Excerpts, one per line as <n>|<text>:
{facts}

Reply with ONLY a JSON object {"facts": [...]}, one entry per excerpt, in input order, \
nothing else:
{"facts": [{"n": 1, "labels": ["sensitivity:private"]}, {"n": 2, "labels": \
["sensitivity:work-safe"]}, ...]}"""
)

# Newest first, off the partial index of schema 072 (episodes_audience_pending_idx).
_PENDING_SQL = """
SELECT id, content, md5(coalesce(content, '')) AS digest FROM episodes
WHERE audience IS NULL
ORDER BY id DESC
LIMIT %s
"""

# Never replaces a label, and never labels a text other than the one that was read. The
# statement does not set content, so 072's reset trigger does not fire.
_SET_SQL = """
UPDATE episodes e
   SET audience = v.audience, label_version = %s, label_model = v.model
  FROM unnest(%s::bigint[], %s::text[], %s::text[], %s::text[])
       AS v(id, audience, model, digest)
 WHERE e.id = v.id AND e.audience IS NULL AND md5(coalesce(e.content, '')) = v.digest
"""


@dataclass(frozen=True)
class EpisodeVerdict:
    audience: str
    #: model | error | oversize | empty
    source: str = "model"


@dataclass
class LabelStats:
    skipped: str = ""
    stopped: str = ""
    labelled: dict[str, int] = field(default_factory=dict)

    def add(self, v: EpisodeVerdict) -> None:
        k = v.audience if v.source == "model" else f"{v.audience}/{v.source}"
        self.labelled[k] = self.labelled.get(k, 0) + 1

    def merge(self, other: LabelStats) -> None:
        for k, n in other.labelled.items():
            self.labelled[k] = self.labelled.get(k, 0) + n
        self.stopped = self.stopped or other.stopped

    def line(self) -> str:
        n = sum(self.labelled.values())
        if self.skipped:
            return f"episode audience: skipped ({self.skipped})"
        parts = ", ".join(f"{k}={v}" for k, v in sorted(self.labelled.items()))
        if self.stopped:
            return f"episode audience: stopped: {self.stopped} after {n} ({parts or 'none'})"
        return f"episode audience: labelled {n} ({parts or 'none pending'})"


def enabled() -> bool:
    """Kill switch for the poller stage: ``SYNAPSE_EPISODE_AUDIENCE=0``."""
    return os.environ.get("SYNAPSE_EPISODE_AUDIENCE", "1").strip() not in ("0", "false", "no")


def batch_from_env() -> int:
    """``SYNAPSE_EPISODE_AUDIENCE_BATCH`` (default :data:`DEFAULT_BATCH`, 1..:data:`MAX_BATCH`)."""
    try:
        n = int(os.environ.get("SYNAPSE_EPISODE_AUDIENCE_BATCH", DEFAULT_BATCH))
    except ValueError:
        return DEFAULT_BATCH
    return min(MAX_BATCH, max(1, n))


def calls_from_env() -> int:
    """``SYNAPSE_EPISODE_AUDIENCE_CALLS`` (default :data:`DEFAULT_CALLS`, at least 1)."""
    try:
        return max(1, int(os.environ.get("SYNAPSE_EPISODE_AUDIENCE_CALLS", DEFAULT_CALLS)))
    except ValueError:
        return DEFAULT_CALLS


def workers_from_env() -> int:
    """``SYNAPSE_EPISODE_AUDIENCE_WORKERS`` (default :data:`DEFAULT_WORKERS`,
    1..:data:`MAX_WORKERS`)."""
    try:
        n = int(os.environ.get("SYNAPSE_EPISODE_AUDIENCE_WORKERS", DEFAULT_WORKERS))
    except ValueError:
        return DEFAULT_WORKERS
    return min(MAX_WORKERS, max(1, n))


def windows(content: str | None) -> list[str]:
    """``content`` folded to one line and cut into windows of :data:`WINDOW_CHARS`, each
    starting :data:`WINDOW_OVERLAP` before the previous one ended. ``[]`` for no text."""
    text = " ".join((content or "").split())
    if not text:
        return []
    step = WINDOW_CHARS - WINDOW_OVERLAP
    return [text[i : i + WINDOW_CHARS] for i in range(0, max(1, len(text) - WINDOW_OVERLAP), step)]


def digest(content: str | None) -> str:
    """Postgres ``md5(coalesce(content, ''))`` for ``content``."""
    return hashlib.md5((content or "").encode(), usedforsecurity=False).hexdigest()


def pending(conn: Any, budget: int) -> list[dict[str, Any]]:
    """Unlabelled episodes, newest first: whole turns until their windows reach ``budget``
    (always at least one turn). Each row is ``id``, ``digest`` and ``windows``; a turn over
    :data:`MAX_WINDOWS` or with no text carries no windows to send and costs nothing
    against the budget."""
    cur = conn.cursor(row_factory=dict_row)
    out: list[dict[str, Any]] = []
    used = 0
    for r in cur.execute(_PENDING_SQL, (max(1, budget),)):
        w = windows(r["content"])
        cost = len(w) if len(w) <= MAX_WINDOWS else 0
        if out and used + cost > budget:
            break
        out.append({"id": r["id"], "digest": r["digest"], "windows": w})
        used += cost
    return out


def write_labels(
    connect: fa.Connect, rows: dict[int, tuple[EpisodeVerdict, str]], stamp: str
) -> None:  # rows: episode id -> (verdict, content digest)
    """Commit ``rows`` (episode id to verdict and content digest) in one statement."""
    if not rows:
        return

    def _model(v: EpisodeVerdict) -> str:
        if v.source == "model":
            return stamp
        if v.source == "empty":
            return EMPTY_MODEL
        prefix = OVERSIZE_MODEL_PREFIX if v.source == "oversize" else ERROR_MODEL_PREFIX
        return prefix + stamp

    ids = list(rows)
    with connect() as conn:
        conn.execute(
            _SET_SQL,
            (
                LABEL_VERSION,
                ids,
                [rows[i][0].audience for i in ids],
                [_model(rows[i][0]) for i in ids],
                [rows[i][1] for i in ids],
            ),
        )


Rows = dict[int, tuple[EpisodeVerdict, str]]


def _label_group(
    llm: Any,
    episodes: list[dict[str, Any]],
    write: Callable[[Rows], None],
    batch: int,
    stamp: str,
) -> LabelStats:
    """Label ``episodes`` (rows of :func:`pending`) with ``llm``, one worker's share of a
    cycle. ``write`` commits a set of labels."""
    stats = LabelStats()

    # Turns that need no call.
    direct: Rows = {}
    lines: list[dict[str, Any]] = []  # one per window: synthetic id, text, its episode
    for ep in episodes:
        n = len(ep["windows"])
        if n == 0:
            direct[ep["id"]] = (EpisodeVerdict(RESTRICTED_AUDIENCE, "empty"), ep["digest"])
        elif n > MAX_WINDOWS:
            direct[ep["id"]] = (EpisodeVerdict(DEFAULT_AUDIENCE, "oversize"), ep["digest"])
        else:
            first = len(lines)
            lines += [
                {"id": first + i, "fact": w, "ep": ep["id"]} for i, w in enumerate(ep["windows"])
            ]
    write(direct)
    for v, _d in direct.values():
        stats.add(v)

    digests = {ep["id"]: ep["digest"] for ep in episodes}
    left = {ep["id"]: len(ep["windows"]) for ep in episodes if ep["id"] not in direct}
    private: set[int] = set()  # turns with a window a call named private
    failed: dict[int, int] = {}  # turn -> health.answered needed to trust its failed window
    health = fa.CycleHealth(limit=fa._fail_limit(batch))
    held: Rows = {}

    def _settle(done: list[int]) -> None:
        ready: Rows = {}
        for ep_id in done:
            if ep_id in failed:
                held[ep_id] = (EpisodeVerdict(DEFAULT_AUDIENCE, "error"), digests[ep_id])
            else:
                audience = DEFAULT_AUDIENCE if ep_id in private else RESTRICTED_AUDIENCE
                ready[ep_id] = (EpisodeVerdict(audience), digests[ep_id])
        write(ready)
        for v, _d in ready.values():
            stats.add(v)

    for i in range(0, len(lines), batch):
        chunk = lines[i : i + batch]
        try:
            verdicts = fa.classify_batch(llm, chunk, model=stamp, health=health, prompt=PROMPT)
        except UsageLimitError:
            stats.stopped = "usage limit"
            return stats
        except fa.ClassifierDown as e:
            logger.warning("episode audience: %s", e)
            stats.stopped = "classifier failing"
            return stats
        done: list[int] = []
        for line in chunk:
            got = verdicts[line["id"]]
            ep_id = line["ep"]
            if got.source != "model":
                failed[ep_id] = max(failed.get(ep_id, 0), health.failed_at[line["id"]])
            elif got.audience != RESTRICTED_AUDIENCE:
                private.add(ep_id)
            left[ep_id] -= 1
            if left[ep_id] == 0:
                done.append(ep_id)
        _settle(done)

    trusted = {k: v for k, v in held.items() if health.answered > failed[k]}
    write(trusted)
    for v, _d in trusted.values():
        stats.add(v)
    if len(trusted) < len(held):
        stats.stopped = "classifier failing"
    return stats


def label_pending(
    connect: fa.Connect,
    llm: Any,
    *,
    batch: int = DEFAULT_BATCH,
    calls: int = DEFAULT_CALLS,
    workers: int = DEFAULT_WORKERS,
    make_llm: Callable[[], Any] | None = None,
    model: str | None = None,
    key: str = "",
    force: bool = False,
) -> LabelStats:
    """Label whole unlabelled turns, newest first: up to ``batch * calls`` windows per
    worker, ``batch`` windows per classifier call. Calls run with no connection held;
    labels are committed per call for every turn whose windows are all answered by then.

    ``workers`` above 1 needs ``make_llm``: each worker thread builds its own client and
    takes every ``workers``-th turn, and the writes share ``connect`` one at a time.
    Without ``make_llm`` there is one worker, on ``llm``. ``force`` labels even when no
    work-safe credential has a project scope (the operator's backfill).

    A usage limit, or a backend that fails call after call, ends a worker's cycle with
    what was written kept and the rest NULL (``stats.stopped``). A turn with a window no
    call could label is held to the cycle's end and written ``personal`` only if a call
    succeeded after that window failed: one text that breaks calls must not block the
    queue, and a backend that went away must not label anything."""
    stats = LabelStats()
    n_workers = max(1, workers) if make_llm is not None else 1
    with connect() as conn:
        if not LABELS_PROBE.ready(conn, key):
            stats.skipped = "schema 072 not applied"
            return stats
        if not force and not fa.restricted_projects(conn):
            stats.skipped = "no work-safe credential has a project scope"
            return stats
        episodes = pending(conn, batch * calls * n_workers)
    stamp = model or stage_model(STAGE)
    lock = threading.Lock()

    def _write(rows: Rows) -> None:
        with lock:
            write_labels(connect, rows, stamp)

    groups = [g for g in (episodes[i::n_workers] for i in range(n_workers)) if g]
    if len(groups) <= 1 or make_llm is None:
        stats.merge(_label_group(llm, episodes, _write, batch, stamp))
        return stats

    def _run(group: list[dict[str, Any]]) -> LabelStats:
        return _label_group(make_llm(), group, _write, batch, stamp)

    with ThreadPoolExecutor(max_workers=len(groups), thread_name_prefix="ep-audience") as ex:
        for part in ex.map(_run, groups):
            stats.merge(part)
    return stats
