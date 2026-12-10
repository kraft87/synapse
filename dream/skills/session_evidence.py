# mypy: ignore-errors
"""dream->skills: what the sessions behind a new-skill (derive) candidate actually show.

A derive row's evidence is a list of sightings: session ids, plus a quote when a detector
recorded one. A gap-scan sighting carries no text at all, so the drafter wrote a whole
SKILL.md from the row's one-line summary and signature, inventing every command, and the
autopilot's reviewer and verifier (who saw the same bare "gap_scan" lines) rejected each
draft as ungrounded: 6 of the 6 gap-scan drafts reviewed up to 2026-12-09.

derive_excerpts() reads the evidence sessions' episodes and returns the lines that bear on
the candidate: the user's requests and the tool calls the agent ran, verbatim. The drafter
writes from it (skill_draft.draft_derive) and the reviewer and verifier check the draft
against it (autoreview), so both see the same material.

A line bears on the candidate when it shares a word with the row's name, summary, signature
or trigger phrasings: sessions are long and mixed, and one session's commands are mostly
about something else. A row with nothing to match on (an explicit "make this a skill"
request has no summary of the procedure) gets the work that led up to the request instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from psycopg.rows import class_row

from . import skill_ledger as L
from .skill_db_source import _BANNER, banner_skill

MAX_SESSIONS = 4  # evidence sessions read, newest first
MAX_COMMANDS = 10  # tool calls kept per session
MAX_REQUESTS = 3  # user requests kept per session
COMMAND_CHARS = 320
REQUEST_CHARS = 240
TOTAL_CHARS = 7000  # the whole block, as the drafter and the reviewers read it

_TOOL_LINE = re.compile(r"^\[tool:([\w:-]+)\]\s*(.*)$")
# Harness calls that are never a step of a procedure.
_SKIP_TOOLS = frozenset(
    {"ToolSearch", "TodoWrite", "Skill", "Agent", "AskUserQuestion", "ScheduleWakeup"}
)
# The agent's own memory calls (Synapse recall / fetch / remember, under any server name).
# They run in every session whatever the task, and their queries share words with any
# topic: three of the first eight grounded drafts (2026-12-10) made "recall, then
# recall_feedback" a step of the procedure.
_MEMORY_TOOL = re.compile(
    r"^mcp__[\w-]*synapse[\w-]*__(?:recall|recall_feedback|recall_full_turns|fetch|"
    r"fetch_session|remember)$",
    re.IGNORECASE,
)
# Words every candidate shares: matching on them would pull in any line.
_GENERIC = frozenset(
    {
        "skill", "skills", "create", "update", "should", "make", "procedure", "then",
        "check", "user", "agent", "session", "file", "files", "new", "fix", "issue",
        "state", "apply", "over", "such", "them", "its", "when", "what", "how",
    }
)  # fmt: skip
_SECRET = re.compile(
    r"(?i)\b([\w-]*(?:token|password|passwd|secret|api[_-]?key|authorization)[\w-]*)"
    r"(\s*[=:]\s*|\s+)(?:bearer\s+)?['\"]?[^\s'\"]{6,}['\"]?"
)


@dataclass(frozen=True, slots=True)
class _EpisodeRow:
    """One episode of an evidence session."""

    session_id: str
    sequence: int
    human_turn: str | None
    content: str | None
    created_at: datetime | None


def topic_tokens(row: dict) -> set[str]:
    """The words that say what the candidate is about."""
    phr = " ".join(str(p) for p in row.get("trigger_phrasings") or [])
    name = str(row.get("name") or "")
    if name.startswith("explicit:"):  # 'explicit:<session prefix>' names nothing
        name = ""
    toks = L._tokens(
        name.replace("-", " "), str(row.get("summary") or ""), str(row.get("signature") or ""), phr
    )
    return toks - _GENERIC


def redact(text: str) -> str:
    """Blank the value after a credential-looking name: an excerpt is copied into a prompt
    and can end up in a skill file."""
    return _SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}<redacted>", text)


def _clip(text: str, cap: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= cap else text[:cap] + " …"


def _tool_calls(content: str) -> list[str]:
    """The episode's tool calls, one line each: a shell command as `$ ...`, any other tool
    as `[Name] detail`."""
    out = []
    for line in (content or "").splitlines():
        m = _TOOL_LINE.match(line)
        if not m or m.group(1) in _SKIP_TOOLS or not m.group(2).strip():
            continue
        if _MEMORY_TOOL.match(m.group(1)):
            continue
        name, detail = m.group(1), m.group(2).strip()
        out.append(f"$ {detail}" if name == "Bash" else f"[{name}] {detail}")
    return out


def _request(ep: _EpisodeRow) -> str:
    """The user's own words in this episode, or '' (no turn, a banner, a skill loader)."""
    text = (ep.human_turn or "").strip()
    if not text or _BANNER.match(text) or banner_skill(text.splitlines()[0]) is not None:
        return ""
    return text


def _score(text: str, topic: set[str]) -> int:
    return len(L._tokens(text) & topic)


def _pick(items: list[tuple[int, str]], topic: set[str], cap: int) -> list[str]:
    """The `cap` items that share the most words with the topic, back in session order.
    Near-identical lines (same first 60 characters) count once."""
    scored, seen = [], set()
    for pos, text in items:
        key = text[:60]
        s = _score(text, topic)
        if s and key not in seen:
            seen.add(key)
            scored.append((s, pos, text))
    best = sorted(scored, key=lambda t: (-t[0], t[1]))[:cap]
    return [text for _s, _pos, text in sorted(best, key=lambda t: t[1])]


def _before_request(eps: list[_EpisodeRow], phrasing: str) -> tuple[list[str], list[str]]:
    """For a row with nothing to match on: the requests and tool calls that led up to the
    user's explicit request (the episode whose turn contains `phrasing`)."""
    want = " ".join(phrasing.lower().split())[:80]
    end = next(
        (
            i
            for i, ep in enumerate(eps)
            if want and want in " ".join((ep.human_turn or "").lower().split())
        ),
        len(eps),
    )
    upto = eps[:end]
    requests = [r for r in (_request(ep) for ep in upto) if r][-MAX_REQUESTS:]
    calls = [c for ep in upto for c in _tool_calls(ep.content or "")][-MAX_COMMANDS:]
    return requests, calls


def session_block(sid: str, eps: list[_EpisodeRow], topic: set[str], phrasing: str = "") -> str:
    """One session's excerpt, or '' when nothing in it bears on the candidate."""
    if topic:
        requests = _pick(
            [(i, r) for i, ep in enumerate(eps) if (r := _request(ep))], topic, MAX_REQUESTS
        )
        calls = _pick(
            [(i, c) for i, ep in enumerate(eps) for c in _tool_calls(ep.content or "")],
            topic,
            MAX_COMMANDS,
        )
    else:
        requests, calls = _before_request(eps, phrasing)
    if not calls:
        return ""  # requests alone show a wish, not a procedure
    days = [ep.created_at for ep in eps if ep.created_at is not None]
    day = min(days).date().isoformat() if days else "undated"
    lines = [f"SESSION {sid[:8]} ({day})"]
    if requests:
        lines.append("  the user asked:")
        lines += [f"    - {redact(_clip(r, REQUEST_CHARS))}" for r in requests]
    lines.append("  the agent ran:")
    lines += [f"    {redact(_clip(c, COMMAND_CHARS))}" for c in calls]
    return "\n".join(lines)


def evidence_sessions(evidence) -> list[tuple[str, str]]:
    """(session_id, phrasing) per distinct evidence session, newest first, capped."""
    seen: dict[str, tuple[str, str]] = {}
    for e in evidence or []:
        if not isinstance(e, dict) or not e.get("session_id"):
            continue
        sid = str(e["session_id"])
        day, phr = seen.get(sid, ("", ""))
        seen[sid] = (max(day, str(e.get("date") or "")), phr or str(e.get("phrasing") or ""))
    ordered = sorted(seen.items(), key=lambda kv: kv[1][0], reverse=True)
    return [(sid, phr) for sid, (_day, phr) in ordered[:MAX_SESSIONS]]


def derive_excerpts(conn, row: dict) -> str:
    """The excerpt block for a derive row, or '' (no session evidence, the episodes are
    gone, or nothing in them bears on the candidate). Never raises: a failed read is an
    empty block, and the caller decides what an empty block means."""
    sessions = evidence_sessions(row.get("evidence"))
    if not sessions:
        return ""
    try:
        rows = (
            conn.cursor(row_factory=class_row(_EpisodeRow))
            .execute(
                "SELECT session_id, sequence, human_turn, content, created_at FROM episodes "
                "WHERE session_id = ANY(%s) ORDER BY session_id, sequence",
                ([sid for sid, _ in sessions],),
            )
            .fetchall()
        )
        conn.commit()
    except Exception as e:
        print(f"  excerpts failed for cand#{row.get('id')}: {e}")
        conn.rollback()
        return ""
    by_session: dict[str, list[_EpisodeRow]] = {}
    for r in rows:
        by_session.setdefault(str(r.session_id), []).append(r)
    topic = topic_tokens(row)
    blocks, used = [], 0
    for sid, phrasing in sessions:
        block = session_block(sid, by_session.get(sid, []), topic, phrasing)
        if not block or used + len(block) > TOTAL_CHARS:
            continue
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)
