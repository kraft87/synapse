#!/usr/bin/env python3
# mypy: ignore-errors
"""Claude Code `Stop` hook → push the session transcript to Synapse /ingest.

Memory-only, Logfire-free. On every turn completion Claude Code runs this with
the hook payload on stdin ({transcript_path, session_id, cwd, ...}). We ship the
transcript records past a durable per-file CURSOR to the Synapse `/ingest`
endpoint, which parses them with the same JSONLParser the bulk backfill uses and
dedups by span_id — so every path converges idempotently.

The cursor (DATA_DIR/ingest_cursors.json) advances only after a successful POST,
so a failed POST self-heals: the next Stop hook — or the SessionStart catch-up
sweep — re-ships from the same byte offset. The jsonl on disk is the durable
store; the cursor is the only extra state. This replaces the never-deployed
"disk-sweep backstop on a timer": there is no timer, the plugin's own hook
lifecycle is the scheduler.

Cursor semantics:
  * offset = byte position of the START of the last shipped turn, never EOF —
    the last turn may still be mid-flight at Stop time, so it is re-shipped on
    the next run and lands as a span_id no-op once complete;
  * size   = file EOF at the last FULLY successful run; when the current EOF
    matches, there is nothing new and the file is skipped without being opened;
  * sids   = the session ids the file's records carry, as far as it was read.
    A file with a cursor is read from the cursor on, not from its start, so
    the ids before it are kept here: a record whose id is in private mode
    holds back the whole file, wherever in it the record is;
  * a cursor pointing past EOF means the transcript was truncated/rewritten —
    reset to 0 and re-ship (the server skips every already-stored turn).

SessionStart runs `--catchup`: a detached sweep over the projects dir that ships
any recently-modified transcript whose cursor lags its size — sessions that died
without a Stop hook, or turns dropped while the server was unreachable.

Failed uploads are retried however old they are. A POST that fails (server
down, 401/403 from a revoked token or a proxy/WAF, timeout) marks the file's
cursor entry `pending`, with the time and a short reason; the next successful
POST for that file clears it. The sweep takes every lagging file modified
within SYNAPSE_INGEST_CATCHUP_DAYS, plus every pending or half-shipped file
regardless of age, and pending entries are exempt from the cursor TTL. An
outage longer than the window therefore no longer loses the history it
covered. A file the hook never attempted that is older than the window
(history from before the plugin was installed) is still left alone: importing
that is `synapse-import`'s job.

The sweep visits the least recently touched file first (its last failed
attempt, else its mtime), so repeated capped sweeps make oldest-first progress
and a file that keeps failing goes to the back of the queue instead of holding
a slot.

The cursor file also keeps one `_health` record of the upload streak. After
_WARN_AFTER_FAILS failed POSTs in a row, or _WARN_AFTER_HOURS of failure, with
no success since, the SessionStart parent prints one line, shown to the user
and to the model: "Synapse uploads have been failing since <date> (<reason>);
transcripts will be retried automatically." Reasons come from a short fixed
vocabulary (HTTP status, timeout, connection refused, ...) and never carry the
token. That failure bookkeeping lives in synapse_ingest_retry.py, which the
Codex Stop hook (plugin-codex/hooks/synapse_stop_hook.py) shares, so both
hosts retry and warn the same way.

Design constraints:
  * NEVER block or fail the turn. Claude waits for Stop hooks to exit, so the
    actual HTTP work is done in a DETACHED child (start_new_session) and the
    parent returns instantly. The parent always exits 0.
  * No third-party deps — uses urllib so it runs under whatever Python the CLI
    environment provides.
  * POSTs are chunked at turn boundaries (TAIL_RECORDS records per chunk) so a
    large backlog never ships a fragment that would mint a bogus span_id for a
    turn a later chunk completes.

The endpoint and bearer token resolve through scripts/config.py, same as every
other hook: explicit env var → plugin userConfig → the `/plugin install` answers
persisted in settings.json → default (http://localhost:8765/ingest). The legacy
SYNAPSE_INGEST_URL / SYNAPSE_INGEST_TOKEN env vars still win when set, per
config.py's precedence. The detached child re-imports config, so the same
resolution applies there.

Env (all optional):
  SYNAPSE_INGEST_LOG           default /tmp/synapse-ingest-hook.log (Windows: the temp directory)
  SYNAPSE_INGEST_TIMEOUT       default 30 (seconds per POST)
  SYNAPSE_INGEST_TAIL          default 400 (records per POST chunk; also the
                               first-run seed window on the Stop path)
  SYNAPSE_INGEST_CATCHUP_DAYS  default 3 (the sweep picks up any lagging file
                               modified this recently; a file whose upload
                               failed is retried regardless of age)
  SYNAPSE_INGEST_ACTIVE_GRACE  default 300 (skip files modified this recently —
                               a live session's own Stop hooks handle them)
  SYNAPSE_INGEST_CATCHUP_MAX   default 20 (files per sweep; the rest defer to
                               the next SessionStart, logged, never silent)
  SYNAPSE_ONESHOT              default 0: the transcript of a one-shot `claude -p`
                               call is not uploaded (oneshot.py); 1 uploads it
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import oneshot
import synapse_ingest_retry as retry
import synapse_project
from synapse_filelock import lock_exclusive

# The client core, reached the way synapse_project.py reaches it: plugin/ first on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synapse_client import private

# What sends a request is imported where one is sent (_post_records): the process Claude
# Code waits for only starts the detached worker.


def _env_number(name: str, default: str, kind: type = float) -> Any:
    """``kind`` of the environment variable ``name``, or of ``default`` when it is unset
    or does not parse: one mistyped setting must not stop the hook at import."""
    try:
        return kind(os.environ.get(name, default))
    except ValueError:
        return kind(default)


INGEST_URL = config.INGEST_URL
INGEST_TOKEN = config.INGEST_TOKEN  # bearer for hosted/central endpoints


def _default_log(name: str) -> str:
    """/tmp/<name> on Linux and macOS, as always; the temp directory on Windows,
    which has no /tmp (a path starting with / there names a folder that is not there)."""
    if os.name != "nt":
        return "/tmp/" + name
    # The environment, not tempfile: a hook the user waits for imports as little as it can.
    folder = os.environ.get("TEMP") or os.environ.get("TMP") or os.path.expanduser("~")
    return os.path.join(folder, name)


LOG_PATH = os.environ.get("SYNAPSE_INGEST_LOG", _default_log("synapse-ingest-hook.log"))
TIMEOUT = _env_number("SYNAPSE_INGEST_TIMEOUT", "30")
TAIL_RECORDS = _env_number("SYNAPSE_INGEST_TAIL", "400", int)
CATCHUP_DAYS = _env_number("SYNAPSE_INGEST_CATCHUP_DAYS", "3")
ACTIVE_GRACE = _env_number("SYNAPSE_INGEST_ACTIVE_GRACE", "300")
CATCHUP_MAX_FILES = _env_number("SYNAPSE_INGEST_CATCHUP_MAX", "20", int)
CURSOR_PATH = config.DATA_DIR / "ingest_cursors.json"
_CURSOR_TTL_DAYS = 45  # drop state for transcripts idle this long (or deleted); pending ones stay
_SIDS_KEPT = 64  # session ids kept in a cursor entry; a file with more is read whole each run
_HEALTH_KEY = retry.HEALTH_KEY  # the upload-streak record in the cursor file
_WARN_AFTER_FAILS = retry.WARN_AFTER_FAILS
_WARN_AFTER_HOURS = retry.WARN_AFTER_HOURS
PRIVATE_DIR = config.PRIVATE_DIR  # marker file per off-the-record session (private mode)

# Mirror of ingestion.jsonl_client._MACHINERY_PREFIXES — kept inline so the hook
# stays dependency-free (it runs under the CLI's bare Python, off the repo path).
_MACHINERY_PREFIXES = (
    "<command-name>",
    "<command-message>",
    "<command-args>",
    "<local-command-stdout>",
    "<local-command-stderr>",
    "<local-command-caveat>",
    "<system-reminder>",
)


def _log(msg: str) -> None:
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now(UTC).isoformat()} {msg}\n")
    except Exception:
        pass


def _is_turn_start(rec: dict[str, Any]) -> bool:
    """True if rec is a fresh human turn — a safe place to begin a slice.

    Mirrors ingestion.jsonl_client._is_user_turn. A slice must start at a turn
    boundary; otherwise its leading records are a fragment of an already-ingested
    turn (the server skips it by span_id, but trimming keeps the POST clean).
    """
    if rec.get("type") != "user":
        return False
    content = (rec.get("message") or {}).get("content")
    if isinstance(content, str):
        t = content.strip()
        return bool(t) and not t.startswith(_MACHINERY_PREFIXES)
    if isinstance(content, list):
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                t = str(b.get("text") or b.get("content") or "").strip()
                if t and not t.startswith(_MACHINERY_PREFIXES):
                    return True
    return False


def _parse_lines(lines: list[bytes]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in lines:
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Cursor planning (pure) + cursor store (flocked)
# ---------------------------------------------------------------------------


def _read_offset_records(path: str, start: int = 0) -> tuple[list[tuple[int, dict[str, Any]]], int]:
    """Read a transcript from byte `start` as [(byte_offset, record), ...] plus the
    EOF offset. Nothing before `start` is read, so a long session costs what it added.

    Offsets are line starts, so any offset this returns is a valid cursor. A `start`
    inside a line (the file was rewritten under its cursor) begins at the next line, and
    one past the end reads nothing: the records a whole read keeps when it drops every
    line that starts before `start`, and the same EOF.
    Unparseable/blank lines are skipped (their bytes still count toward EOF).
    """
    out: list[tuple[int, dict[str, Any]]] = []
    eof = 0
    with open(path, "rb") as f:
        if start > 0:
            # One byte back: at a line start that byte is a newline. Never past the end.
            f.seek(max(0, min(start, f.seek(0, os.SEEK_END)) - 1))
            if f.read(1) != b"\n":
                f.readline()
        while True:
            off = f.tell()
            line = f.readline()
            if not line:
                eof = off
                break
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                continue
            if isinstance(rec, dict):
                out.append((off, rec))
    return out, eof


def _plan_from_cursor(
    offset_recs: list[tuple[int, dict[str, Any]]],
    cursor: int,
    chunk_records: int,
) -> list[tuple[list[dict[str, Any]], int]]:
    """Slice (byte_offset, record) pairs at/after `cursor` into POST chunks.

    Returns [(records, cursor_after), ...]; cursor_after is safe to persist once
    that chunk's POST succeeds. Invariants:
      * chunks split only at turn boundaries — a chunk never ends mid-turn,
        which would mint a bogus span_id for a turn a later chunk completes;
      * the FINAL chunk's cursor_after is the offset of the last turn-start:
        that turn may still be growing, so it re-ships next run (span_id no-op
        once complete) instead of leaving a half-turn stranded behind EOF;
      * no turn boundary at/after the cursor → one chunk, cursor_after stays at
        `cursor`, and the mega-turn keeps re-shipping until a boundary appears
        (the server dedups every repeat).

    Pure (no I/O) so it's unit-testable without a live server.
    """
    recs = [(o, r) for o, r in offset_recs if o >= cursor]
    if not recs:
        return []
    starts = [i for i, (_, r) in enumerate(recs) if _is_turn_start(r)]
    if not starts:
        return [([r for _, r in recs], cursor)]

    plans: list[tuple[list[dict[str, Any]], int]] = []
    chunk: list[dict[str, Any]] = []
    for i, s in enumerate(starts):
        lo = 0 if i == 0 else s  # glue any pre-boundary prefix onto the first turn
        hi = starts[i + 1] if i + 1 < len(starts) else len(recs)
        seg = recs[lo:hi]
        if chunk and len(chunk) + len(seg) > chunk_records:
            plans.append((chunk, recs[s][0]))  # next chunk begins at this turn
            chunk = []
        chunk.extend(r for _, r in seg)
    plans.append((chunk, recs[starts[-1]][0]))
    return plans


def _load_state() -> dict[str, Any]:
    return retry.load_state(CURSOR_PATH)


_needs_retry = retry.needs_retry  # attempted and not completed: swept at any age, never pruned


def _update_state(path: str, apply: Callable[[dict[str, Any], float], None]) -> None:
    """Locked load → `apply(state, now)` → prune → atomic rewrite of the cursor
    file. Pruning drops deleted transcripts and ones idle past _CURSOR_TTL_DAYS,
    except a file still owed a retry (synapse_ingest_retry.update_state)."""
    retry.update_state(CURSOR_PATH, path, apply, ttl_days=_CURSOR_TTL_DAYS)


def _advance_cursor(
    path: str,
    offset: int,
    size: int,
    *,
    force: bool = False,
    sids: Iterable[str] | None = None,
) -> None:
    """Persist a cursor under an exclusive flock, monotonic per file unless
    `force` (truncation reset). Concurrent shippers (a Stop child racing the
    catch-up sweep) serialize here and can't rewind each other; both re-shipping
    the same span is a server-side no-op, so the worst race costs one dup POST.

    `size` is the EOF of a FULLY shipped file; pass -1 for intermediate chunks
    so a crash mid-backlog can't fake the everything-shipped skip condition.

    `sids` are the session ids the file's records carry, as far as it has been read
    (_ship). They are kept with the cursor so the next run can start reading at it and
    still know every id the file holds. None, or more than _SIDS_KEPT of them, keeps
    none: the next run then reads the whole file to find them.

    Only ever called after a successful POST, so it also ends the upload-failure
    streak, and rewriting the entry clears the file's `pending` marker.
    """
    kept = sorted(set(sids)) if sids is not None else None

    def apply(state: dict[str, Any], now: float) -> None:
        retry.mark_ok(state, now)
        ent = state.get(path)
        if not force and isinstance(ent, dict) and int(ent.get("offset", -1)) > offset:
            return  # a racer already got further (and cleared any marker)
        state[path] = {"offset": offset, "size": size, "ts": now}
        if kept is not None and len(kept) <= _SIDS_KEPT:
            state[path]["sids"] = kept

    _update_state(path, apply)


def _mark_oneshot(path: str, size: int) -> None:
    """Record that the file at ``size`` bytes is a one-shot `claude -p` call that was not
    uploaded. The entry reads as "nothing new" while the file keeps that size, so the
    catch-up sweep does not come back to it; if the file grows, its offset 0 has the
    whole of it read and judged again. Not a successful upload, so the failure streak is
    left as it is."""

    def apply(state: dict[str, Any], now: float) -> None:
        state[path] = {"offset": 0, "size": size, "ts": now, "oneshot": True}

    _update_state(path, apply)


def _oneshot_guard() -> bool:
    """True unless SYNAPSE_ONESHOT=1 asks for one-shot calls to be uploaded."""
    try:
        return oneshot.guard_on(config.live_settings())
    except Exception:
        return True


def _entry_sids(ent: dict[str, Any]) -> set[str] | None:
    """The session ids a cursor entry holds for its file (_advance_cursor), or None when
    it holds none it can be trusted on: an entry written before they were kept, or by a
    failed first upload."""
    sids = ent.get("sids")
    if not isinstance(sids, list) or not all(isinstance(sid, str) for sid in sids):
        return None
    return set(sids)


def _record_failure(path: str, reason: str, offset: int) -> None:
    """Mark `path` pending after a failed POST and extend the upload-failure
    streak. The cursor never moves here; a file with no entry yet gets one at
    `offset` (where this run started). See synapse_ingest_retry.mark_failed."""
    retry.record_failure(
        CURSOR_PATH, path, reason, offset, token=INGEST_TOKEN, ttl_days=_CURSOR_TTL_DAYS
    )


# ---------------------------------------------------------------------------
# Upload-failure reasons + the session-start warning (synapse_ingest_retry)
# ---------------------------------------------------------------------------


def _scrub(text: str) -> str:
    return retry.scrub(text, INGEST_TOKEN)


_short_reason = retry.short_reason  # fixed vocabulary, never message text


def _failure_warning(state: dict[str, Any], now: float) -> str | None:
    return retry.failure_warning(state, now, INGEST_TOKEN)


def _emit_failure_warning() -> None:
    """Print the sustained-failure line at SessionStart: `systemMessage` shows it
    to the user, `additionalContext` to the model. Reads local state only (no
    network), prints nothing while uploads are healthy, and never raises."""
    try:
        line = _failure_warning(_load_state(), time.time())
        if line:
            print(
                json.dumps(
                    {
                        "systemMessage": line,
                        "hookSpecificOutput": {
                            "hookEventName": "SessionStart",
                            "additionalContext": line,
                        },
                    }
                )
            )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Shipping
# ---------------------------------------------------------------------------


def _private_settings() -> Any:
    """The client core's settings for the private check: this hook's marker folder, and
    the TTL read from the environment only, as this hook always has."""
    settings = config.SETTINGS.with_sources(environ=os.environ, config={}, extra_candidates=())
    return settings.replace(private_dir=Path(PRIVATE_DIR))


def _is_private(session_id: str) -> bool:
    """True if `session_id` is in private mode → ship NOTHING for it.

    Private mode is a marker file at PRIVATE_DIR/<session_id>, written by
    private_mode.py (which also sets the durable server-side flag). This local check
    is the fast half: it keeps the turns from ever leaving the machine, and it works
    while the server is unreachable. The check is the client core's
    (synapse_client.private.is_private), the one every harness runs:

      * STALE markers (older than SYNAPSE_PRIVATE_TTL_HOURS, default 12) are ignored
        AND deleted. A marker outlives its session — a crashed SessionEnd hook leaves
        one behind, and Claude Code reuses no session id, so an orphan would otherwise
        sit there forever. The server-side row is the durable record; the marker is a
        live flag.
      * UNREADABLE marker dir → treated as PRIVATE. If we can't prove a session is not
        private, silently capturing it is the unacceptable failure; a deferred turn is
        not (the cursor doesn't advance, so nothing is lost if the skip was wrong).
      * An id that is not one plain file name (``../x``, ``a/b``) names no marker
        private_mode.py could have written: it reads as not private, and nothing outside
        PRIVATE_DIR is touched.

    _post_records runs the same rule again on the batch it is about to send
    (private.check_payload), so a caller that left this check out still sends nothing.
    """
    return private.is_private(_private_settings(), session_id, _log)


def _cwd_labels(records: list[dict[str, Any]]) -> dict[str, str]:
    """Each cwd the records carry, with its project label, resolved the way every client
    labels a project (synapse_project: marker file, git toplevel, folder).

    The records, not the hook payload, because the catch-up sweep and the history import
    have no payload, and a swept transcript's session ran somewhere other than this one."""
    cwds = {c for r in records if isinstance(r, dict) and isinstance(c := r.get("cwd"), str) and c}
    return {c: lb for c in cwds if (lb := synapse_project.project_label(c))}


def _records_project(records: list[dict[str, Any]]) -> str | None:
    """The batch's one project label, or None when no record carries a cwd or the cwds
    resolve to different projects (then the body carries ``cwd_projects`` instead)."""
    labels = set(_cwd_labels(records).values())
    return labels.pop() if len(labels) == 1 else None


def _post_records(records: list[dict[str, Any]], source: str = "hook") -> str:
    """POST a batch of raw transcript records to /ingest; returns the (truncated)
    response body. Shared by the Stop-hook shipper, the catch-up sweep, and the
    bulk history import (import_history.py), so all resolve URL/token identically
    through config.py, and all send the batch's project label (_records_project).
    Raises on transport/HTTP errors — callers decide how to fail-soft.

    RAISES private.PrivateSession, before any request, when a record of the batch
    belongs to a session in private mode (or one whose marker cannot be read). The rule
    sits here, where a batch leaves, so no caller can leave it out."""
    payload: dict[str, Any] = {"records": records, "source": source}
    private.check_payload(_private_settings(), payload, (), _log)
    by_cwd = _cwd_labels(records)
    if len(set(by_cwd.values())) == 1:
        payload["project"] = next(iter(by_cwd.values()))
    elif by_cwd:
        # A session that moved between repositories: each turn is labelled from its own
        # cwd (an older server ignores this and labels each turn from the cwd's basename).
        payload["cwd_projects"] = by_cwd
    body = json.dumps(payload).encode()
    # Through the core's Transport, as config.post_json: a real User-Agent (Cloudflare in
    # front of a hosted server 403s urllib's default "Python-urllib/x", "error code:
    # 1010", and this hook fails soft, so without it every ingest is silently dropped),
    # and a bearer that does not follow a redirect to another origin. The Transport holds
    # its URL without trailing slashes; they go back on as the path, so the POST goes to
    # INGEST_URL exactly as configured.
    from synapse_client.http import Transport

    url = str(INGEST_URL)
    base = url.rstrip("/")
    transport = Transport(base, INGEST_TOKEN, config.USER_AGENT, TIMEOUT)
    headers = {"Content-Type": "application/json"}
    with transport.open("POST", url[len(base) :], body, headers) as resp:
        return resp.read().decode()[:200]


def _ship(transcript_path: str, *, mode: str = "stop") -> tuple[int, int]:
    """Ship everything past the file's cursor to /ingest; returns (posts, records).

    stop mode seeds a missing cursor from the bounded tail (the pre-cursor hook
    already shipped that session turn-by-turn); catchup mode ships from byte 0 —
    recovering never-shipped files is its entire point. A failed POST leaves the
    cursor at the failure point, so the next Stop or sweep resumes there.

    A one-shot `claude -p` call is never shipped, on either path (oneshot.py).

    Private mode short-circuits everything: a session with a live marker file posts
    nothing, on either path (the catch-up sweep calls this per file, so it inherits
    the same check per session). The cursor is left alone, so if the marker later
    expires the turns are still shippable — the server's private_sessions row, not
    this cursor, is what keeps them out of memory for good.
    """
    # Cheap check first: the transcript's own name is the session id.
    session_id = os.path.splitext(os.path.basename(transcript_path))[0]
    if _is_private(session_id):
        _log(f"PRIVATE skip {mode} {os.path.basename(transcript_path)}")
        return (0, 0)
    try:
        # The size and the cursor first: a file with nothing new is not opened, and one
        # with a cursor is read from it. A session's transcript only grows, and it was
        # parsed whole after every turn.
        size = os.path.getsize(transcript_path)
        ent = _load_state().get(transcript_path)
        cursor: int | None = None
        force = False
        before: set[str] | None = None  # the session ids of the records before the cursor
        if isinstance(ent, dict):
            cursor = int(ent.get("offset", 0))
            if cursor > size:  # transcript truncated/rewritten — start over
                cursor, force = None, True
            elif int(ent.get("size", -1)) == size:
                return (0, 0)  # nothing new since the last fully-shipped run
            else:
                before = _entry_sids(ent)
        # With no cursor, or no record of the ids before it, the whole file is read.
        start = cursor if cursor is not None and before is not None else 0
        offset_recs, eof = _read_offset_records(transcript_path, start)
        if not offset_recs:
            return (0, 0)

        # Belt and braces: a resumed/compacted transcript can carry records whose
        # sessionId differs from the filename, and it's the record's id that the
        # server stores (and that private_mode.py marked). Every id the file holds
        # counts, the ones before the cursor too (kept in its entry).
        sids = {str(r.get("sessionId") or "") for _, r in offset_recs} | (before or set())
        sids -= {"", session_id}
        for sid in sids:
            if _is_private(sid):
                _log(f"PRIVATE skip {mode} {os.path.basename(transcript_path)} (record sid)")
                return (0, 0)

        # A one-shot `claude -p` call is a script's request, not a session: nothing of it
        # is uploaded (oneshot.py). Judged only on a whole read, which is every file's
        # first; a file that is a session by then was judged so on that read.
        if (
            start == 0
            and _oneshot_guard()
            and oneshot.transcript_is_oneshot(r for _, r in offset_recs)
        ):
            _mark_oneshot(transcript_path, eof)
            _log(f"ONESHOT skip {mode} {os.path.basename(transcript_path)}")
            return (0, 0)

        if cursor is None:
            if mode == "stop":
                tail = offset_recs[-TAIL_RECORDS:]
                i = next((j for j, (_, r) in enumerate(tail) if _is_turn_start(r)), None)
                cursor = tail[i][0] if i is not None else 0
            else:
                cursor = 0

        plans = _plan_from_cursor(offset_recs, cursor, TAIL_RECORDS)
    except Exception as e:
        _log(f"ERR {mode} {transcript_path}: {type(e).__name__}: {str(e)[:160]}")
        return (0, 0)

    posts = shipped = 0
    chunk_start = cursor
    for n, (records, cursor_after) in enumerate(plans):
        if not records:
            continue
        try:
            payload = _post_records(records, source="hook" if mode == "stop" else "sweep")
        except private.PrivateSession:
            # Taken off the record since the checks above. Not a failed upload: the
            # cursor stays where it is and nothing is marked pending.
            _log(f"PRIVATE skip {mode} {os.path.basename(transcript_path)} (at the request)")
            break
        except Exception as e:
            # Cursor stays at the failure point — the next Stop or the
            # SessionStart sweep resumes exactly there. Earlier chunks stand.
            # The pending marker is what lets the sweep retry this file after
            # it ages out of the catch-up window.
            _log(f"ERR {mode} {transcript_path}: {type(e).__name__}: {str(e)[:160]}")
            try:
                _record_failure(transcript_path, _short_reason(e), chunk_start)
            except Exception as e2:
                _log(f"ERR {mode} record-failure: {type(e2).__name__}: {str(e2)[:160]}")
            break
        try:
            final = n == len(plans) - 1
            _advance_cursor(
                transcript_path, cursor_after, eof if final else -1, force=force, sids=sids
            )
        except Exception as e:
            _log(f"ERR {mode} {transcript_path}: {type(e).__name__}: {str(e)[:160]}")
            break
        force = False
        chunk_start = cursor_after
        posts += 1
        shipped += len(records)
        _log(
            f"OK {os.path.basename(transcript_path)} {mode} {len(records)} recs "
            f"cur={cursor_after} -> {payload}"
        )
    return (posts, shipped)


# ---------------------------------------------------------------------------
# SessionStart catch-up sweep
# ---------------------------------------------------------------------------


def _catchup_candidates(
    projects_root: str,
    skip_path: str,
    state: dict[str, Any],
    now: float,
) -> list[str]:
    """Transcripts worth sweeping: not the live session, not mid-write
    (ACTIVE_GRACE — an active session's own Stop hooks own it), with bytes past
    their cursor, and either modified within CATCHUP_DAYS or owed a retry (a
    failed or half-finished upload, _needs_retry) however old.

    A file older than the window that the hook never attempted is NOT a
    candidate: that is history from before the plugin was installed (or from
    before failures were recorded), and `synapse-import` is the tool for it.

    Least recently touched first — the last failed attempt, else the mtime — so
    repeated capped sweeps make oldest-first progress and a file that keeps
    failing rotates to the back instead of starving the rest. Pure given
    os.stat results — patchable in tests. The rules are
    synapse_ingest_retry.sweep_candidates, shared with the Codex hook."""
    return retry.sweep_candidates(
        glob.glob(os.path.join(projects_root, "*", "*.jsonl")),
        state,
        now,
        window_days=CATCHUP_DAYS,
        active_grace=ACTIVE_GRACE,
        # fully shipped and unchanged: `size` is the EOF of the last complete run
        shipped=lambda ent, st: int(ent.get("size", -1)) == st.st_size,
        skip_path=skip_path,
    )


def _catchup(projects_root: str, skip_path: str) -> None:
    """Sweep the projects dir and ship every lagging transcript. Runs detached;
    a non-blocking flock makes concurrent session starts collapse to one sweep."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.DATA_DIR / "ingest_catchup.lock", "w") as lf:
        try:
            lock_exclusive(lf, blocking=False)
        except OSError:
            _log("CATCHUP skipped: another sweep is running")
            return
        candidates = _catchup_candidates(projects_root, skip_path, _load_state(), time.time())
        deferred = max(0, len(candidates) - CATCHUP_MAX_FILES)
        files = posts = recs = 0
        for path in candidates[:CATCHUP_MAX_FILES]:
            p, r = _ship(path, mode="catchup")
            files += 1 if r else 0
            posts += p
            recs += r
        _log(
            f"CATCHUP {projects_root}: {len(candidates[:CATCHUP_MAX_FILES])} checked, "
            f"{files} shipped ({recs} recs, {posts} posts)"
            + (f", {deferred} deferred to next session start" if deferred else "")
        )


def _projects_root_from(transcript_path: str) -> str:
    """~/.claude/projects/<flattened-cwd>/<session>.jsonl → ~/.claude/projects"""
    return os.path.dirname(os.path.dirname(os.path.abspath(transcript_path)))


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------


def _spawn_detached(args: list[str]) -> None:
    subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), *args],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> None:
    # Detached children do the actual work.
    if len(sys.argv) >= 3 and sys.argv[1] == "--ship":
        _ship(sys.argv[2], mode="stop")
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--catchup-run":
        _catchup(sys.argv[2], sys.argv[3] if len(sys.argv) >= 4 else "")
        return

    # Parent (invoked by Claude): read the hook payload, spawn a detached
    # worker, and return immediately so the turn/session isn't delayed.
    try:
        payload = json.load(sys.stdin)
    except Exception:
        return
    transcript_path = payload.get("transcript_path") or ""

    if len(sys.argv) >= 2 and sys.argv[1] == "--catchup":
        if oneshot.skip_hook():
            return  # a one-shot `claude -p` call: the next session runs the sweep
        # Say so when uploads keep failing. Before the sweep runs, so the line
        # reflects the streak as it stood; a sweep that succeeds ends the streak.
        _emit_failure_warning()
        root = (
            _projects_root_from(transcript_path)
            if transcript_path
            else os.path.join(
                os.path.expanduser(os.environ.get("CLAUDE_CONFIG_DIR", "~/.claude")), "projects"
            )
        )
        if not os.path.isdir(root):
            return
        try:
            _spawn_detached(["--catchup-run", root, transcript_path])
        except Exception as e:
            _log(f"SPAWN-ERR catchup: {type(e).__name__}: {str(e)[:160]}")
        return

    # Default: the Stop-hook shipper.
    if not transcript_path or not os.path.exists(transcript_path):
        return
    try:
        _spawn_detached(["--ship", transcript_path])
    except Exception as e:
        _log(f"SPAWN-ERR: {type(e).__name__}: {str(e)[:160]}")


if __name__ == "__main__":
    try:
        main()
    finally:
        # A Stop/SessionStart hook must never fail the turn.
        sys.exit(0)
