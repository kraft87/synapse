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
  :data:`WINDOW_CHARS`. Every window starts with the request the turn answers
  (``[user asked: ...]``, the first :data:`LEAD_CHARS` of ``human_turn``), so a window
  from the middle of a long tool result is not judged with no idea what it belongs to.
  Each window is one line of a classifier call, and the calls are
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

* **A turn that keeps breaking calls.** A turn whose windows fail a whole run of calls
  ends that cycle (the backend may be down, so nothing is written), and it is the newest
  pending turn again next cycle. Each such cycle adds a strike to the turns that were in
  the failing call (``label_model`` ends in ``|failed:<n>``). At :data:`STRIKE_LIMIT`
  strikes a turn is a suspect: it is taken out of the shared calls and tried alone, after
  the others, and only when a one-line probe call succeeds. If it fails alone and the
  probe still succeeds afterwards, the turn is the cause and is written ``personal``
  (``error:<model>``). If the probe fails, the backend is the cause and nothing is
  written. So one text cannot stall the queue, and an outage cannot label anything.
* **A new rubric relabels.** A label whose ``label_version`` is below
  :data:`LABEL_VERSION` (and at least 1) is pending again. Until it is relabelled it is
  served under the old label.

NULL means "not labelled yet" and is never served under the label rule. The write never
replaces a current label, and it applies only while the turn's text is the text that was
read (an md5 of the content travels with the verdict). Schema 072's trigger clears the
label when a turn's content is rewritten, so a turn that grew comes back through here.

The same code labels notes (:mod:`ingestion.note_audience`): a :class:`Target` names the
table, the text and the column the verdict goes to.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from psycopg.rows import dict_row

from ingestion import fact_audience as fa
from ingestion.llm_client import UsageLimitError, stage_model
from ingestion.schema_check import ColumnProbe
from ingestion.surfaces import DEFAULT_AUDIENCE, LABELS_PROBE, RESTRICTED_AUDIENCE

logger = logging.getLogger(__name__)

#: Pipeline stage name for :func:`ingestion.llm_client.stage_model`
#: (``SYNAPSE_EPISODE_AUDIENCE_MODEL`` beats ``SYNAPSE_LLM_MODEL``).
STAGE = "EPISODE_AUDIENCE"

#: Stamped into ``label_version`` with every label. Tied to :data:`PROMPT`, which includes
#: the fact labeller's rules: bump it when either wording changes.
LABEL_VERSION = 1

#: One window of a turn's folded text, and how much of the previous window each repeats,
#: so a mention cut by a window edge is whole in one of the two. A window and its lead are
#: one prompt line, which :func:`ingestion.fact_audience.render` caps at ``FACT_CHARS``.
WINDOW_CHARS = 700
WINDOW_OVERLAP = 100

#: How much of the turn's request leads every window.
LEAD_CHARS = 220

#: A turn of more windows than this is written ``personal`` unread (about 48,000
#: characters): the cost of one huge tool dump is bounded, and withheld is the safe side.
MAX_WINDOWS = 80

#: Cycles in which a turn was part of a failing run of calls before it is tried alone.
STRIKE_LIMIT = 3

#: The line of the probe call that tells a broken backend from a text that breaks calls.
PROBE_LINE = "The build finished and all unit tests passed."

#: Windows per classifier call (``SYNAPSE_EPISODE_AUDIENCE_BATCH``, 1..:data:`MAX_BATCH`).
#: Kept short on purpose. A window is mostly technical text, and in a long call the model
#: gives one short private clause less weight: on a sample of real turns a known private
#: clause deep in a technical turn was missed in 3 of 5 runs at 40 windows per call and in
#: 0 of 8 at 10. A call of 10 costs about 4 times the calls and 1.7 times the input text.
DEFAULT_BATCH = 10
MAX_BATCH = 100

#: Classifier calls per worker per maintenance cycle (``SYNAPSE_EPISODE_AUDIENCE_CALLS``, at
#: least 1). A cycle takes whole turns up to ``batch * calls`` windows per worker, so one
#: long turn can add a call or two. Raise it to work through a backlog faster.
DEFAULT_CALLS = 12

#: Classifier calls in flight at a time (``SYNAPSE_EPISODE_AUDIENCE_WORKERS``,
#: 1..:data:`MAX_WORKERS`). Each worker has its own LLM client and its own failure count.
DEFAULT_WORKERS = 1
MAX_WORKERS = 16

#: ``label_model`` prefixes for a label no classifier verdict stands behind.
ERROR_MODEL_PREFIX = "error:"
OVERSIZE_MODEL_PREFIX = "oversize:"
EMPTY_MODEL = "empty"

# The strike count at the end of ``label_model``.
_STRIKES = re.compile(r"\|failed:(\d{1,4})$")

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
An excerpt can start with a bracket: "[user asked: ...]" repeats the request the turn \
answers, "[note: ...]" repeats the title of the stored note the excerpt is cut from. Use \
it to understand what the rest is about. It is part of the excerpt and is judged with it. \
You see no other context: judge only what the line says.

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

A tool call that searches the user's memory (a name with recall or search in it) carries \
a QUERY: a list of topics, separated by commas or semicolons, that the turn is about. \
Judge each topic on its own, as something the turn touched. A topic about the user's \
health, their relationships or family, their money, or their job and career (a job search, \
an interview, a named prospective employer, whether a project helps the user's career or \
job prospects) is private, even as a few words inside an otherwise technical query, and \
even truncated.

Technical text that is prepared for a job interview is career text: a design or an \
explanation with an "interview version", an "interview story" or an "interview answer", \
or said to help in an interview, is private, however technical the rest is.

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


@dataclass(frozen=True)
class Target:
    """One table of long texts to label. Every field is a constant of the module that
    defines the target: the statements below are built from them and nothing else."""

    name: str
    table: str
    #: SQL for the classified text, and for the line that leads every window of it.
    text: str
    lead: str
    lead_tag: str
    #: The column the verdict goes to.
    label: str
    #: Which rows this stage labels.
    where: str
    probe: ColumnProbe
    missing: str


EPISODES = Target(
    "episode",
    "episodes",
    "coalesce(content, '')",
    "human_turn",
    "user asked",
    "audience",
    "TRUE",
    LABELS_PROBE,
    "schema 072 not applied",
)


def open_sql(label: str, version: int) -> str:
    """The rows a labeller may write: no label, or one from an older rubric (version 0 is
    a label taken from somewhere else, never stale)."""
    return f"({label} IS NULL OR label_version BETWEEN 1 AND {int(version) - 1})"


def _pending_sql(t: Target) -> str:
    # Newest first, down the primary key: no index holds a label column, so the labelling
    # UPDATE can be a HOT update.
    return (
        f"SELECT id, {t.text} AS content, {t.lead} AS lead, md5({t.text}) AS digest, "  # nosec B608 — Target fields are module constants
        f"label_model FROM {t.table} "
        f"WHERE {t.where} AND {open_sql(t.label, LABEL_VERSION)} ORDER BY id DESC LIMIT %s"
    )


def _set_sql(t: Target) -> str:
    # Never replaces a current label, and never labels a text other than the one that was
    # read. The statement does not set the text, so the reset trigger does not fire.
    return (
        f"UPDATE {t.table} SET {t.label} = v.vaud, label_version = {LABEL_VERSION}, "  # nosec B608 — Target fields are module constants
        "label_model = v.vmodel "
        "FROM unnest(%s::bigint[], %s::text[], %s::text[], %s::text[]) "
        "AS v(vid, vaud, vmodel, vdigest) "
        f"WHERE id = v.vid AND {open_sql(t.label, LABEL_VERSION)} AND md5({t.text}) = v.vdigest"
    )


def _strike_sql(t: Target) -> str:
    # One more strike at the end of label_model. A label that is being replaced stays.
    return (
        f"UPDATE {t.table} SET label_model = "  # nosec B608 — Target fields are module constants
        "regexp_replace(coalesce(label_model, ''), '\\|failed:[0-9]+$', '') || '|failed:' || "
        "(coalesce(substring(label_model from '\\|failed:([0-9]{1,4})$')::int, 0) + 1) "
        f"WHERE id = ANY(%s) AND {open_sql(t.label, LABEL_VERSION)}"
    )


@dataclass(frozen=True)
class EpisodeVerdict:
    audience: str
    #: model | error | oversize | empty
    source: str = "model"


Rows = dict[int, tuple[EpisodeVerdict, str]]  # id -> (verdict, content digest)


@dataclass
class LabelStats:
    skipped: str = ""
    stopped: str = ""
    labelled: dict[str, int] = field(default_factory=dict)
    kind: str = "episode"
    #: Turns that were in a run of failing calls: one strike each.
    struck: set[int] = field(default_factory=set)
    #: Turns with a failure nothing in the cycle told apart from a backend failure.
    unconfirmed: Rows = field(default_factory=dict)

    def add(self, v: EpisodeVerdict) -> None:
        k = v.audience if v.source == "model" else f"{v.audience}/{v.source}"
        self.labelled[k] = self.labelled.get(k, 0) + 1

    def merge(self, other: LabelStats) -> None:
        for k, n in other.labelled.items():
            self.labelled[k] = self.labelled.get(k, 0) + n
        self.stopped = self.stopped or other.stopped
        self.struck |= other.struck
        self.unconfirmed.update(other.unconfirmed)

    def line(self) -> str:
        n = sum(self.labelled.values())
        if self.skipped:
            return f"{self.kind} audience: skipped ({self.skipped})"
        parts = ", ".join(f"{k}={v}" for k, v in sorted(self.labelled.items()))
        if self.stopped:
            return f"{self.kind} audience: stopped: {self.stopped} after {n} ({parts or 'none'})"
        return f"{self.kind} audience: labelled {n} ({parts or 'none pending'})"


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


def windows(content: str | None, lead: str | None = None, tag: str = "user asked") -> list[str]:
    """``content`` folded to one line and cut into windows of :data:`WINDOW_CHARS`, each
    starting :data:`WINDOW_OVERLAP` before the previous one ended, and each led by
    ``[<tag>: <first LEAD_CHARS of lead>]``. ``[]`` for no text."""
    text = " ".join((content or "").split())
    if not text:
        return []
    head = " ".join((lead or "").split())[:LEAD_CHARS]
    prefix = f"[{tag}: {head}] " if head else ""
    step = WINDOW_CHARS - WINDOW_OVERLAP
    return [
        prefix + text[i : i + WINDOW_CHARS]
        for i in range(0, max(1, len(text) - WINDOW_OVERLAP), step)
    ]


def digest(content: str | None) -> str:
    """Postgres ``md5(coalesce(content, ''))`` for ``content``."""
    return hashlib.md5((content or "").encode(), usedforsecurity=False).hexdigest()


def strikes(label_model: str | None) -> int:
    """The strike count at the end of a ``label_model``."""
    m = _STRIKES.search(label_model or "")
    return int(m.group(1)) if m else 0


def pending(conn: Any, budget: int, target: Target = EPISODES) -> list[dict[str, Any]]:
    """Rows of ``target`` to label, newest first: whole turns until their windows reach
    ``budget`` (always at least one turn). Each row is ``id``, ``digest``, ``windows`` and
    ``strikes``; a turn over :data:`MAX_WINDOWS` or with no text carries no windows to
    send and costs nothing against the budget."""
    cur = conn.cursor(row_factory=dict_row)
    out: list[dict[str, Any]] = []
    used = 0
    for r in cur.execute(_pending_sql(target), (max(1, budget),)):
        w = windows(r["content"], r["lead"], target.lead_tag)
        cost = len(w) if len(w) <= MAX_WINDOWS else 0
        if out and used + cost > budget:
            break
        out.append(
            {
                "id": r["id"],
                "digest": r["digest"],
                "windows": w,
                "strikes": strikes(r["label_model"]),
            }
        )
        used += cost
    return out


def label_model(v: EpisodeVerdict, stamp: str) -> str:
    """The ``label_model`` stored with verdict ``v`` from model ``stamp``."""
    if v.source == "model":
        return stamp
    if v.source == "empty":
        return EMPTY_MODEL
    prefix = OVERSIZE_MODEL_PREFIX if v.source == "oversize" else ERROR_MODEL_PREFIX
    return prefix + stamp


def write_labels(connect: fa.Connect, rows: Rows, stamp: str, target: Target = EPISODES) -> None:
    """Commit ``rows`` (id to verdict and content digest) in one statement."""
    if not rows:
        return
    ids = list(rows)
    with connect() as conn:
        conn.execute(
            _set_sql(target),
            (
                ids,
                [rows[i][0].audience for i in ids],
                [label_model(rows[i][0], stamp) for i in ids],
                [rows[i][1] for i in ids],
            ),
        )


def write_strikes(connect: fa.Connect, ids: set[int], target: Target = EPISODES) -> None:
    """Add one strike to each of ``ids`` that is still pending."""
    if not ids:
        return
    with connect() as conn:
        conn.execute(_strike_sql(target), (sorted(ids),))


def _label_group(
    llm: Any,
    episodes: list[dict[str, Any]],
    write: Callable[[Rows], None],
    batch: int,
    stamp: str,
    *,
    alone: bool = False,
    kind: str = "episode",
) -> LabelStats:
    """Label ``episodes`` (rows of :func:`pending`) with ``llm``, one worker's share of a
    cycle. ``write`` commits a set of labels, and is the only effect.

    A turn with a window no call could label is held to the end and written ``personal``
    only if a call succeeded after that window failed. Otherwise it is returned in
    ``unconfirmed``. A run of failing calls ends the group with the turns of the call in
    hand in ``struck``.

    ``alone`` is for one suspect turn: the first failure of any kind ends the group with
    the turn in ``unconfirmed`` and nothing written for it. The caller decides, with a
    probe call, whether the turn or the backend failed."""
    stats = LabelStats(kind=kind)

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

    def _error(ep_id: int) -> tuple[EpisodeVerdict, str]:
        return (EpisodeVerdict(DEFAULT_AUDIENCE, "error"), digests[ep_id])

    def _settle(done: list[int]) -> None:
        ready: Rows = {}
        for ep_id in done:
            if ep_id in failed:
                held[ep_id] = _error(ep_id)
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
            logger.warning("%s audience: %s", kind, e)
            in_hand = {line["ep"] for line in chunk}
            if alone:
                stats.unconfirmed.update({ep_id: _error(ep_id) for ep_id in in_hand})
            else:
                stats.struck |= in_hand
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
        if alone and failed:
            stats.unconfirmed.update({ep_id: _error(ep_id) for ep_id in failed})
            return stats
        _settle(done)

    trusted = {k: v for k, v in held.items() if health.answered > failed[k]}
    write(trusted)
    for v, _d in trusted.values():
        stats.add(v)
    if len(trusted) < len(held):
        stats.unconfirmed.update({k: v for k, v in held.items() if k not in trusted})
        stats.stopped = "classifier failing"
    return stats


def probe(llm: Any, stamp: str, prompt: str | None = None) -> bool:
    """True when a one-line call on a harmless text is answered: the backend works.
    ``prompt`` is the stage's (this module's by default)."""
    try:
        got = fa.classify_batch(
            llm,
            [{"id": 0, "fact": PROBE_LINE}],
            model=stamp,
            health=fa.CycleHealth(limit=1),
            prompt=prompt or PROMPT,
        )
    except fa.ClassifierDown:
        return False
    return got[0].source == "model"


def _label_suspects(
    llm: Any,
    suspects: list[dict[str, Any]],
    write: Callable[[Rows], None],
    batch: int,
    stamp: str,
    kind: str = "episode",
) -> LabelStats:
    """Each suspect turn alone, between probe calls. A turn that fails while the probe
    before and after it succeeds is written ``personal`` (``error``). When a probe fails
    nothing more is written."""
    stats = LabelStats(kind=kind)
    try:
        if not probe(llm, stamp):
            stats.stopped = "classifier failing"
            return stats
        for ep in suspects:
            part = _label_group(llm, [ep], write, batch, stamp, alone=True, kind=kind)
            doubt, part.unconfirmed = part.unconfirmed, {}
            stats.merge(part)
            if part.stopped:
                return stats
            if doubt:
                if not probe(llm, stamp):
                    stats.stopped = "classifier failing"
                    return stats
                logger.warning("%s %s fails alone on a working backend: personal", kind, ep["id"])
                write(doubt)
                for v, _d in doubt.values():
                    stats.add(v)
    except UsageLimitError:
        stats.stopped = "usage limit"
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
    target: Target = EPISODES,
) -> LabelStats:
    """Label whole pending turns, newest first: up to ``batch * calls`` windows per
    worker, ``batch`` windows per classifier call. Calls run with no connection held;
    labels are committed per call for every turn whose windows are all answered by then.

    ``workers`` above 1 needs ``make_llm``: each worker thread builds its own client and
    takes every ``workers``-th turn, and the writes share ``connect`` one at a time.
    Without ``make_llm`` there is one worker, on ``llm``. ``force`` labels even when no
    work-safe credential has a project scope (the operator's backfill).

    A usage limit, or a backend that fails call after call, ends a worker's cycle with
    what was written kept and the rest pending (``stats.stopped``). The turns of a failing
    run of calls get a strike; turns at :data:`STRIKE_LIMIT` strikes are tried alone at
    the end of the cycle (see the module docstring)."""
    stats = LabelStats(kind=target.name)
    batch = min(MAX_BATCH, max(1, batch))
    n_workers = min(MAX_WORKERS, max(1, workers)) if make_llm is not None else 1
    with connect() as conn:
        if not target.probe.ready(conn, key):
            stats.skipped = target.missing
            return stats
        if not force and not fa.restricted_projects(conn):
            stats.skipped = "no work-safe credential has a project scope"
            return stats
        found = pending(conn, batch * max(1, calls) * n_workers, target)
    episodes = [r for r in found if r["strikes"] < STRIKE_LIMIT]
    suspects = [r for r in found if r["strikes"] >= STRIKE_LIMIT]
    stamp = model or stage_model(STAGE)
    lock = threading.Lock()

    def _write(rows: Rows) -> None:
        with lock:
            write_labels(connect, rows, stamp, target)

    groups = [g for g in (episodes[i::n_workers] for i in range(n_workers)) if g]
    if len(groups) <= 1 or make_llm is None:
        stats.merge(_label_group(llm, episodes, _write, batch, stamp, kind=target.name))
    else:

        def _run(group: list[dict[str, Any]]) -> LabelStats:
            return _label_group(make_llm(), group, _write, batch, stamp, kind=target.name)

        with ThreadPoolExecutor(max_workers=len(groups), thread_name_prefix="audience") as ex:
            for part in ex.map(_run, groups):
                stats.merge(part)
    write_strikes(connect, stats.struck | set(stats.unconfirmed), target)
    stats.unconfirmed = {}
    if suspects and stats.stopped != "usage limit":
        stats.merge(_label_suspects(llm, suspects, _write, batch, stamp, target.name))
    return stats
