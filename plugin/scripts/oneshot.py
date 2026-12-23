#!/usr/bin/env python3
# mypy: ignore-errors
"""Tell a one-shot ``claude -p`` call from a session, for the hooks that serve memory.

A script that calls ``claude -p`` once per item (a scraper, a classifier, a batch
extractor) runs every plugin hook on every call. Each call then fetched a board it never
read and was uploaded as a one-turn episode, so a batch of a few thousand calls put a few
thousand episodes of scraped text into memory. A launcher can switch the hooks off
itself, but the next script that forgets to repeats the problem; the guard is here so
that it holds for every launcher.

Two tests, because the two hooks see different things:

- ``process_is_oneshot``: for SessionStart, when no transcript exists yet. It reads the
  command line of the Claude Code process: print mode (``-p`` / ``--print``) that takes
  its prompt as text is one prompt and one answer by construction. Print mode with
  ``--input-format stream-json`` is how the Agent SDK, Remote Control and the desktop
  bridge hold a conversation, and ``--resume`` / ``--continue`` continue one: neither is
  one-shot. The environment cannot tell them apart (``CLAUDE_CODE_ENTRYPOINT`` is
  ``sdk-cli`` for all of them).
- ``transcript_is_oneshot``: for the upload, which also runs later from the catch-up
  sweep, in a process that is not the session's. It reads the transcript's own records:
  written by print mode (``entrypoint: sdk-cli``), exactly one prompt, and that prompt
  came from the caller's input (``turnOrigin: sdk``), not from a person
  (``human``) or anything else.

The other SessionStart hooks (skills sync, config sync, the git feeder, the catch-up sweep
and the remember spool) use the first test through ``skip_hook``: a script call that
publishes the machine's skills and settings and sweeps old transcripts, once per item, is
load on the server and time on every call for nothing. A session started later does that
work.

Both FAIL OPEN: a command line that cannot be read, or a transcript written by a Claude
Code that does not stamp these fields, is treated as a session, so the worst outcome of
a wrong guess is the behaviour from before the guard.

``SYNAPSE_ONESHOT=1`` (environment or ``synapse config``) switches the guard off, for a
user who wants their ``claude -p`` calls in memory.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterable
from typing import Any

_PRINT_FLAGS = frozenset({"-p", "--print"})
_CONTINUE_FLAGS = frozenset({"-c", "--continue", "-r", "--resume"})
#: How far up the process tree to look for Claude Code when CLAUDE_PID is not set: the
#: hook is run by a shell that Claude Code started, sometimes through one more wrapper.
_MAX_ANCESTORS = 6


def guard_on(settings: Any) -> bool:
    """False when the user asked for one-shot calls to be treated as sessions."""
    try:
        return settings.flag("SYNAPSE_ONESHOT", "0") != "1"
    except Exception:
        return True


def argv_is_oneshot(argv: Iterable[str]) -> bool:
    """True for a Claude Code command line that is one prompt and one answer: print mode,
    with the prompt as text, starting a new conversation."""
    args = list(argv)
    if not any(a in _PRINT_FLAGS for a in args):
        return False
    for i, a in enumerate(args):
        if a in _CONTINUE_FLAGS or a.startswith(("--resume=", "--continue=")):
            return False
        if a == "--input-format" and args[i + 1 : i + 2] == ["stream-json"]:
            return False
        if a == "--input-format=stream-json":
            return False
    return True


def _argv(pid: int) -> list[str]:
    """The command line of ``pid``; [] when it cannot be read."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return [a.decode("utf-8", "replace") for a in f.read().split(b"\0") if a]
    except OSError:
        pass
    if sys.platform == "win32":
        return []
    try:  # no /proc (macOS, BSD): split on spaces, which is enough to find the flags
        out = subprocess.run(
            ["/bin/ps", "-o", "args=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return out.stdout.split()
    except Exception:
        return []


def _parent(pid: int) -> int:
    """The parent of ``pid``; 0 when it cannot be read."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            # "pid (comm) state ppid ...": comm may hold spaces and parentheses.
            return int(f.read().rsplit(b")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        pass
    if sys.platform == "win32":
        return 0
    try:
        out = subprocess.run(
            ["/bin/ps", "-o", "ppid=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        return int(out.stdout.strip() or 0)
    except Exception:
        return 0


def _is_claude(argv: list[str]) -> bool:
    """True when the command line is Claude Code's: the binary, or node running it."""
    return any("claude" in os.path.basename(a).lower() or "/claude/" in a for a in argv[:2])


def _claude_argv() -> list[str]:
    """The command line of the Claude Code process this hook runs under: the process
    Claude Code names in ``CLAUDE_PID``, else the nearest ancestor that is Claude Code.
    [] when there is none to be found."""
    try:
        named = int(os.environ.get("CLAUDE_PID") or 0)
    except ValueError:
        named = 0
    if named > 0:
        return _argv(named)
    pid = os.getppid()
    for _ in range(_MAX_ANCESTORS):
        if pid <= 1:
            break
        argv = _argv(pid)
        if argv and _is_claude(argv):
            return argv
        pid = _parent(pid)
    return []


def process_is_oneshot() -> bool:
    """True when this hook runs under a one-shot ``claude -p`` call. Never raises."""
    try:
        return argv_is_oneshot(_claude_argv())
    except Exception:
        return False


def skip_hook() -> bool:
    """True when a SessionStart hook runs under a one-shot ``claude -p`` call and the guard
    is on: the hook then does nothing. The setting is read first, so with the guard off no
    process is looked at. Never raises."""
    try:
        import config

        return guard_on(config.live_settings()) and process_is_oneshot()
    except Exception:
        return False


def _is_tool_result(rec: dict[str, Any]) -> bool:
    content = (rec.get("message") or {}).get("content")
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") == "tool_result" for b in content
    )


def transcript_is_oneshot(records: Iterable[dict[str, Any]]) -> bool:
    """True when ``records`` (a WHOLE transcript) are a one-shot ``claude -p`` call:
    every record that names its entrypoint says print mode, and the prompts are one
    prompt from the caller's input and none from anywhere else.

    A user record with no ``turnOrigin`` is what Claude Code adds inside a turn (a retry
    notice, a tool result), not a prompt, so it does not count either way. Never raises."""
    try:
        entrypoints: set[str] = set()
        sdk_prompts: set[str] = set()
        for rec in records:
            if not isinstance(rec, dict):
                continue
            entry = rec.get("entrypoint")
            if entry:
                entrypoints.add(str(entry))
            if rec.get("type") != "user" or rec.get("isSidechain") or _is_tool_result(rec):
                continue
            origin = rec.get("turnOrigin")
            if origin is None:
                continue
            if origin != "sdk":
                return False
            sdk_prompts.add(str(rec.get("promptId") or rec.get("uuid") or ""))
        return entrypoints == {"sdk-cli"} and len(sdk_prompts) == 1
    except Exception:
        return False
