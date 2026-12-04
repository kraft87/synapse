"""A Kimi Code session's ``wire.jsonl`` as ``messages`` records (synapse_client.messages).

Kimi keeps each session as an append-only event log,
``$KIMI_CODE_HOME/sessions/<workspace>/<session id>/agents/main/wire.jsonl`` (protocol
1.5 as of CLI 2.8). What becomes a record:

- ``context.append_message`` with a user message whose ``origin.kind`` is ``user``: a
  user row, by the message's id. Every other origin is the harness writing in the
  user's place (``injection``: the date reminder, AGENTS.md notices, the interruption
  note) and is dropped.
- ``context.append_loop_event``:
  - ``content.part`` of type ``text``: the assistant's text for that model step.
    Thinking parts (``think``) are dropped.
  - ``tool.call``: a tool call on that step's assistant row.
  - ``tool.result``: a tool row, by its call id.

One assistant row per model step (``stepUuid``), holding the step's text and its tool
calls, followed by the tool rows of its results. A step that only thought leaves no row.
Row ids are Kimi's own (message id, step uuid, tool call id), so they are stable across
reads: the core ships each row once by them.

Pure functions over lines: nothing here reads a credential or sends anything.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

Record = dict[str, Any]

TOOL_RESULT_CAP = 2000
TOOL_ARGUMENTS_CAP = 1000


def _text(content: Any) -> str:
    """The text parts of a message's content, joined; a plain string as it is."""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts = [
        str(part.get("text") or "").strip()
        for part in content
        if isinstance(part, Mapping) and part.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part)


def _seconds(ms: Any) -> float | None:
    if isinstance(ms, int | float) and not isinstance(ms, bool) and ms > 0:
        return ms / 1000.0
    return None


def _arguments(event: Mapping[str, Any]) -> str:
    raw = event.get("argsRaw")
    if not isinstance(raw, str) or not raw:
        try:
            raw = json.dumps(event.get("args") or {}, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            raw = str(event.get("args"))
    return raw[:TOOL_ARGUMENTS_CAP]


def _result(result: Any) -> str:
    if isinstance(result, Mapping):
        for key in ("output", "error", "message"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:TOOL_RESULT_CAP]
        try:
            return json.dumps(result, ensure_ascii=False, sort_keys=True)[:TOOL_RESULT_CAP]
        except (TypeError, ValueError):
            return str(result)[:TOOL_RESULT_CAP]
    return str(result or "")[:TOOL_RESULT_CAP]


def convert(lines: Iterable[str]) -> tuple[list[Record], str | None]:
    """The records of a wire log's ``lines``, oldest first, and the model that last
    answered (None when the log names none). A line that is not a JSON object, or an
    event of a shape not known here, is skipped."""
    out: list[Record] = []
    steps: dict[str, Record] = {}  # step uuid -> its assistant row (in ``out`` or not yet)
    placed: set[str] = set()
    calls: dict[str, str] = {}  # tool call id -> tool name
    model: str | None = None

    def step_row(event: Mapping[str, Any], when: float | None) -> Record | None:
        uuid = event.get("stepUuid")
        if not isinstance(uuid, str) or not uuid:
            return None
        row = steps.get(uuid)
        if row is None:
            row = steps[uuid] = {"role": "assistant", "content": "", "id": uuid}
            if when is not None:
                row["ts"] = when
        if uuid not in placed:
            placed.add(uuid)
            out.append(row)
        return row

    for line in lines:
        try:
            entry = json.loads(line)
        except (TypeError, ValueError):
            continue
        if not isinstance(entry, Mapping):
            continue
        kind = entry.get("type")
        when = _seconds(entry.get("time"))
        if kind == "context.append_message":
            message = entry.get("message")
            if not isinstance(message, Mapping) or message.get("role") != "user":
                continue
            origin = message.get("origin")
            if not isinstance(origin, Mapping) or origin.get("kind") != "user":
                continue
            text = _text(message.get("content"))
            if not text:
                continue
            row: Record = {"role": "user", "content": text}
            if isinstance(message.get("id"), str) and message["id"]:
                row["id"] = message["id"]
            if when is not None:
                row["ts"] = when
            out.append(row)
        elif kind == "context.append_loop_event":
            event = entry.get("event")
            if not isinstance(event, Mapping):
                continue
            what = event.get("type")
            if what == "content.part":
                part = event.get("part")
                if not isinstance(part, Mapping) or part.get("type") != "text":
                    continue  # thinking, and anything that is not the reply's text
                text = str(part.get("text") or "").strip()
                assistant = step_row(event, when) if text else None
                if assistant is not None:
                    assistant["content"] = "\n\n".join(filter(None, (assistant["content"], text)))
            elif what == "tool.call":
                name = event.get("name")
                name = name if isinstance(name, str) and name else "tool"
                call_id = event.get("toolCallId")
                if isinstance(call_id, str) and call_id:
                    calls[call_id] = name
                assistant = step_row(event, when)
                if assistant is not None:
                    assistant.setdefault("tool_calls", []).append(
                        {"name": name, "arguments": _arguments(event)}
                    )
            elif what == "tool.result":
                call_id = event.get("toolCallId")
                tool: Record = {
                    "role": "tool",
                    "content": _result(event.get("result")),
                    "name": calls.get(call_id, "tool") if isinstance(call_id, str) else "tool",
                }
                if isinstance(call_id, str) and call_id:
                    tool["id"] = call_id
                if when is not None:
                    tool["ts"] = when
                out.append(tool)
        elif kind == "usage.record":
            if isinstance(entry.get("model"), str) and entry["model"]:
                model = entry["model"]
        elif kind == "turn.ended":
            steps_run = entry.get("modelSteps")
            last = steps_run[-1] if isinstance(steps_run, list) and steps_run else None
            if isinstance(last, Mapping) and isinstance(last.get("model"), str) and last["model"]:
                model = last["model"]
    return out, model


def session_dir(kimi_home: str | os.PathLike[str], session_id: str) -> Path | None:
    """The folder of ``session_id`` under ``kimi_home``: as ``session_index.jsonl``
    names it (the last line for the id wins), else found under ``sessions/``. None when
    there is none, or the id is not a plain folder name."""
    if not session_id or session_id != os.path.basename(session_id) or session_id in (".", ".."):
        return None
    home = Path(kimi_home)
    names = {session_id, f"session_{session_id}"}
    found: Path | None = None
    try:
        with open(home / "session_index.jsonl", encoding="utf-8") as index:
            for line in index:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if (
                    isinstance(row, Mapping)
                    and row.get("sessionId") in names
                    and isinstance(row.get("sessionDir"), str)
                ):
                    found = Path(row["sessionDir"])
    except OSError:
        pass
    if found is not None and found.is_dir():
        return found
    for name in sorted(names):
        for candidate in sorted((home / "sessions").glob(f"*/{name}")):
            if candidate.is_dir():
                return candidate
    return None


def read(kimi_home: str | os.PathLike[str], session_id: str) -> tuple[list[Record], str | None]:
    """``convert`` over the main agent's wire log of ``session_id``; ``([], None)`` when
    the session or its log cannot be found or read."""
    folder = session_dir(kimi_home, session_id)
    if folder is None:
        return [], None
    try:
        with open(folder / "agents" / "main" / "wire.jsonl", encoding="utf-8") as log:
            return convert(log)
    except OSError:
        return [], None
