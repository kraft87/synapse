"""DB source for the dream->skills lanes: reconstruct per-session views from the
# mypy: ignore-errors
Synapse `episodes` table instead of globbing raw JSONL transcripts.

Why: the episodes table already holds what gap-finding needs as parseable markers
in `content` ([user]/[tool:NAME]/[result]/[assistant]) plus the `human_turn` column
(full user text, up to 3000 chars). One indexed query by created_at/platform beats
globbing 75k+ JSONL files, gives richer user phrasings, and is the single canonical
source.

KNOWN LOSS vs JSONL: ingestion drops `<command-name>` slash-command records as
machinery, so SLASH-invoked skill fires are NOT visible here (only Skill-*tool*
invocations survive, as `[tool:Skill] {'skill': 'name'}`). Fine for DERIVE (the
guard is the catalog comparison, not fire-detection); matters for RETUNE counting —
fix later with a `[skill:]` ingest marker or a tiny JSONL fire-scan. Thinking blocks
are also not stored. Pass source="jsonl" to skill-derive when you need either.

Returns the SAME dict shape as skill-measure.parse_session, so it's a drop-in:
    {session, first_user, user_turns, user_msgs, tools(dict), bash_heads, fired}
plus `date`, the session's first-episode day (YYYY-MM-DD).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

import psycopg
from psycopg.rows import class_row

from . import config
from .skill_doc import body_text

_MARKER = re.compile(r"^\[tool:([\w-]+)\]\s*(.*)$")
# ':' is part of a plugin skill's name ('document-skills:docx'); cutting there filed every
# plugin fire under its namespace ('document-skills', 'synapse').
_SKILL_IN = re.compile(r"skill'?\s*[:=]\s*'?([\w:-]+)")


def _dsn() -> str:
    dsn = config.db_url()
    if not dsn:
        raise RuntimeError(f"SYNAPSE_DB_URL not configured (env or {config.ENV_FILE})")
    return dsn


def _connect(dsn: str):
    return psycopg.connect(dsn, connect_timeout=8)


# A session view's sample of shell commands. The first 25, cut at 80 characters, showed how a
# long session began and the shape of each command, not what it was run against: the sample
# is spread over the whole session and keeps enough of each command to name its target.
BASH_HEADS = 25
BASH_HEAD_CHARS = 160


def _spread(items: list[str], cap: int) -> list[str]:
    """`cap` items evenly spaced over the list, in order (all of them when there are fewer)."""
    if len(items) <= cap:
        return items
    step = len(items) / cap
    return [items[int(i * step)] for i in range(cap)]


@dataclass(frozen=True, slots=True)
class _SessionTurnRow:
    """One episode of the window, as the session views read it."""

    session_id: str
    sequence: int
    human_turn: str | None
    content: str
    created_at: datetime


def db_session_views(
    days: float,
    max_sessions: int,
    platform: str = "claude_code",
    exclude_projects: tuple[str, ...] = config.EXCLUDE_PROJECTS,
) -> list[dict]:
    """One query for the window, grouped into session views in Python.

    exclude_projects: drop sessions from foreign skill-environments (e.g. transcribe_ai
    has its own ~/.claude/skills, so its procedures aren't gaps in this catalog).
    """
    conn = _connect(_dsn())
    cur = conn.cursor(row_factory=class_row(_SessionTurnRow))
    cur.execute(
        """
        SELECT session_id, sequence, human_turn, content, created_at
        FROM episodes
        WHERE platform = %s
          AND created_at > now() - (%s || ' days')::interval
          AND (project IS NULL OR project <> ALL(%s))
        ORDER BY session_id, sequence
        """,
        (platform, str(days), list(exclude_projects)),
    )
    sessions: dict[str, dict] = {}
    for r in cur.fetchall():
        sid = str(r.session_id)
        s = sessions.get(sid)
        if s is None:
            s = sessions[sid] = {
                "session": sid,
                "first_user": "",
                "user_turns": 0,
                "user_msgs": [],
                "tools": Counter(),
                "bash_heads": [],
                "fired": set(),
                "started": r.created_at,
            }
        if r.created_at is not None and (s["started"] is None or r.created_at < s["started"]):
            s["started"] = r.created_at
        if r.human_turn:
            h = r.human_turn.strip()
            if h:
                s["user_turns"] += 1
                if not s["first_user"]:
                    s["first_user"] = h[:600]
                s["user_msgs"].append(h[:200])
        for line in (r.content or "").splitlines():
            m = _MARKER.match(line)
            if not m:
                continue
            name, detail = m.group(1), m.group(2)
            s["tools"][name] += 1
            if name == "Bash" and detail:
                s["bash_heads"].append(detail[:BASH_HEAD_CHARS])
            elif name == "Skill":
                sk = _SKILL_IN.search(detail)
                if sk:
                    s["fired"].add(sk.group(1))
    conn.close()

    views = []
    for s in sessions.values():
        s["tools"] = dict(s["tools"])
        s["bash_heads"] = _spread(s["bash_heads"], BASH_HEADS)
        s["fired"] = sorted(s["fired"])
        started = s.pop("started")
        # the session's first-episode day: the `date` its evidence carries (the ledger's
        # derive recurrence gate counts these)
        s["date"] = started.date().isoformat() if started is not None else None
        views.append(s)
    views.sort(key=lambda s: s["user_turns"], reverse=True)
    return views[: max_sessions * 4]  # caller re-filters to substantive + caps


# DISMISSAL = a fire immediately followed by a SHORT, STRONG, leading negation. Strict on purpose:
# this is a GROUNDED signal that gates apply, so precision >> recall (the loose version mislabeled 73%).
_CORRECTION = re.compile(
    r"^\s*(no\b|nope\b|wrong\b|stop\b|undo\b|revert\b|that'?s not right|that'?s wrong|"
    r"not what i (wanted|asked|meant)|actually,? no|don'?t do that)\b",
    re.I,
)
_DISMISS_MAX_WORDS = 12  # a real "no, that's wrong" correction is short, not a fresh long request
# explicit "make this a skill" — must literally invoke a skill in a make/create/save context
_EXPLICIT_SKILL = re.compile(
    r"\b(make (this|that|it) (in)?to a skill|turn (this|that) into a skill|"
    r"save (this|that) as a skill|create a skill (for|to)|should be a skill|"
    r"add a skill (for|to)|write a skill (for|to))\b",
    re.I,
)
# transcript machinery / banners that must never count as a user request
_BANNER = re.compile(
    r"^\s*(<document|<summary|<command|<system-reminder|this session is being continued|caveat:)",
    re.I,
)

_SKILL_MARK = re.compile(r"^\[tool:Skill\]\s*(.*)$")
_SKILL_NAME = re.compile(r"skill'?\s*[:=]\s*'?([\w:-]+)")

# The skill LOADER's output. Claude Code answers a Skill tool call with a user-role message
# that opens "Base directory for this skill: <the skill's folder>" and then carries the skill
# body, and ingestion stores that message as its own episode directly after the
# [tool:Skill] one (94 of the 102 fires in the 60 days to 2026-11-06). Built-in and plugin
# skills often send the body with no banner. Read as a real turn, it ended every post-fire
# window before it began and stood in for the user's reply in dismissal detection.
_LOADER_BANNER = re.compile(
    r"^\s*(?:\[[\w:-]+\]\s*)?base directory for this skill:\s*(.*?)\s*$", re.IGNORECASE
)
_LOADER_BODY_CHARS = 120  # banner-less loader: the body prefix compared (whitespace-squashed)
_LOADER_BODY_MIN = 40  # a body shorter than this is too generic to tell from a user turn


def banner_skill(line: str) -> str | None:
    """The folder a loader banner line names (its last path part, lowercased), or None
    when `line` is not a banner. Either separator: Windows clients send C:\\...\\<skill>."""
    m = _LOADER_BANNER.match(line or "")
    if not m:
        return None
    return re.split(r"[\\/]", m.group(1).rstrip("\\/"))[-1].lower()


def skill_folder(skill: str) -> str:
    """The folder a skill loads from: its name without a plugin namespace, lowercased."""
    return skill.rsplit(":", 1)[-1].lower()


def _squash(text: str) -> str:
    return " ".join((text or "").split())


def is_loader_episode(content: str, human_turn: str, skill: str, body: str | None = None) -> bool:
    """True when this episode is the loader's output for `skill`: its opening user line is a
    banner naming the skill's folder, or, with no banner, the turn starts with the skill's
    own `body` (the registry SKILL.md; its frontmatter is not part of what loads)."""
    text = (human_turn or "").strip()
    if not text:
        # no human_turn column (or an empty one): the opening [user] line of the content
        for line in (content or "").splitlines():
            if line.startswith("[user]"):
                text = line[len("[user]") :].strip()
                break
    first = text.splitlines()[0] if text else ""
    named = banner_skill(first)
    if named is not None:
        return named == skill_folder(skill)
    want = _squash(body_text(body or ""))[:_LOADER_BODY_CHARS]
    return len(want) >= _LOADER_BODY_MIN and _squash(text).startswith(want)


def _registry_bodies(cur) -> dict[str, str]:
    """name -> registry body, so a banner-less loader can be recognised by its body."""
    cur.execute(
        "SELECT name, COALESCE(body, '') FROM skills_lane.skill_registry WHERE status <> 'retired'"
    )
    return dict(cur.fetchall())


def _event_time(meta_ts, created_at):
    """The episode's event time: the transcript's own timestamp when the parser recorded one
    (metadata.ts), else created_at. Guards fired_at against ingest-wall-clock stamping."""
    if meta_ts:
        try:
            return datetime.fromisoformat(str(meta_ts).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            pass
    return created_at


def sessions_since(
    last_scan_at,
    max_sessions: int = 80,
    platform: str = "claude_code",
    exclude_projects: tuple[str, ...] = config.EXCLUDE_PROJECTS,
) -> list[dict]:
    """Whole-session views for any session TOUCHED since last_scan_at (Oracle Q2: scan unit =
    whole session, not raw new turns). Pulls each touched session's FULL episode set so the
    signature_key is stable across runs. last_scan_at None -> behaves like a 30d window."""
    conn = _connect(_dsn())
    cur = conn.cursor()
    if last_scan_at is None:
        cur.execute(
            "SELECT DISTINCT session_id FROM episodes WHERE platform=%s "
            "AND created_at > now() - interval '30 days' AND (project IS NULL OR project <> ALL(%s))",
            (platform, list(exclude_projects)),
        )
    else:
        cur.execute(
            "SELECT session_id FROM episodes WHERE platform=%s AND (project IS NULL OR project <> ALL(%s)) "
            "GROUP BY session_id HAVING max(created_at) > %s",
            (platform, list(exclude_projects), last_scan_at),
        )
    sids = [str(r[0]) for r in cur.fetchall()]
    conn.close()
    if not sids:
        return []
    # reuse the full-window builder, then keep only touched sessions (cheap at our scale)
    allv = {s["session"]: s for s in db_session_views(3650, 100000, platform, exclude_projects)}
    out = [allv[s] for s in sids if s in allv]
    out.sort(key=lambda s: s["user_turns"], reverse=True)
    return out[:max_sessions]


@dataclass(frozen=True, slots=True)
class _FireEpisodeRow:
    """One episode scanned for skill fires; meta_ts is the transcript's own timestamp."""

    session_id: str
    sequence: int
    created_at: datetime
    human_turn: str | None
    content: str
    meta_ts: str | None


def fire_events(
    last_scan_at=None,
    days: float = 30,
    platform: str = "claude_code",
    exclude_projects: tuple[str, ...] = config.EXCLUDE_PROJECTS,
) -> list[dict]:
    """Skill-fire events from episode [tool:Skill] markers, with dismissal detection from the
    NEXT user turn: the first one after the fire that is not the skill loader's output (see
    is_loader_episode). Returns [{skill, session_id, fired_at, via, dismissed}]. Powers
    skill_usage.

    fired_at is the fire-position episode's EVENT time: the transcript's own timestamp
    (metadata->>'ts', stamped by the JSONL parser on the episode carrying the skill-invocation
    marker), falling back to created_at. created_at alone lied for backfilled sessions — it was
    the ingest wall clock, which stamped week-old fires with import day."""
    conn = _connect(_dsn())
    bodies = _registry_bodies(conn.cursor())
    cur = conn.cursor(row_factory=class_row(_FireEpisodeRow))
    if last_scan_at is not None:
        cur.execute(
            "SELECT session_id, sequence, created_at, human_turn, content, "
            "metadata->>'ts' AS meta_ts "
            "FROM episodes "
            "WHERE platform=%s AND created_at > %s AND (project IS NULL OR project <> ALL(%s)) "
            "ORDER BY session_id, sequence",
            (platform, last_scan_at, list(exclude_projects)),
        )
    else:
        cur.execute(
            "SELECT session_id, sequence, created_at, human_turn, content, "
            "metadata->>'ts' AS meta_ts "
            "FROM episodes "
            "WHERE platform=%s AND created_at > now() - (%s||' days')::interval "
            "AND (project IS NULL OR project <> ALL(%s)) ORDER BY session_id, sequence",
            (platform, str(days), list(exclude_projects)),
        )
    rows = cur.fetchall()
    conn.close()
    events = []
    for i, r in enumerate(rows):
        ts = _event_time(r.meta_ts, r.created_at)
        for line in (r.content or "").splitlines():
            m = _SKILL_MARK.match(line)
            if not m:
                continue
            nm = _SKILL_NAME.search(m.group(1))
            if not nm:
                continue
            # dismissal: next turn is a SHORT, strong, leading negation (precision over recall)
            dismissed = False
            j = i + 1
            if (
                j < len(rows)
                and str(rows[j].session_id) == str(r.session_id)
                and is_loader_episode(
                    rows[j].content, rows[j].human_turn, nm.group(1), bodies.get(nm.group(1))
                )
            ):
                j += 1  # the loader's output, not the user's reply
            if j < len(rows) and str(rows[j].session_id) == str(r.session_id):
                nxt = (rows[j].human_turn or "").strip()
                dismissed = bool(
                    nxt and len(nxt.split()) <= _DISMISS_MAX_WORDS and _CORRECTION.search(nxt)
                )
            events.append(
                {
                    "skill": nm.group(1),
                    "session_id": str(r.session_id),
                    "fired_at": ts,
                    "via": "tool",
                    "dismissed": dismissed,
                }
            )
    return events


@dataclass(frozen=True, slots=True)
class _SkillAskRow:
    """One user turn that may ask for a skill."""

    session_id: str
    created_at: datetime
    human_turn: str


def explicit_skill_requests(
    last_scan_at=None,
    days: float = 30,
    platform: str = "claude_code",
    exclude_projects: tuple[str, ...] = config.EXCLUDE_PROJECTS,
) -> list[dict]:
    """User turns that explicitly ask for a skill — a strong GROUNDED derive signal.
    Returns [{session_id, ts, phrasing}]."""
    conn = _connect(_dsn())
    cur = conn.cursor(row_factory=class_row(_SkillAskRow))
    cur.execute(
        "SELECT session_id, created_at, human_turn FROM episodes "
        "WHERE platform=%s AND human_turn IS NOT NULL "
        + (
            "AND created_at > %s "
            if last_scan_at is not None
            else "AND created_at > now() - (%s||' days')::interval "
        )
        + "AND (project IS NULL OR project <> ALL(%s)) ORDER BY created_at",
        (platform, last_scan_at if last_scan_at is not None else str(days), list(exclude_projects)),
    )
    out = []
    for r in cur.fetchall():
        human = r.human_turn
        if human and not _BANNER.match(human) and _EXPLICIT_SKILL.search(human):
            out.append(
                {"session_id": str(r.session_id), "ts": r.created_at, "phrasing": human[:200]}
            )
    conn.close()
    return out
