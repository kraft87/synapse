"""Convert Antigravity ``transcript.jsonl`` steps into ``synapse_client.messages`` records.

Antigravity writes one JSON object per execution step under
``<brain>/<conversationId>/.system_generated/logs/transcript.jsonl``.

Mapping to ``synapse_client.messages.Record``:
  - ``source == "USER_EXPLICIT"`` & ``type == "USER_INPUT"`` -> ``role: "user"``,
    extracting the text inside ``<USER_REQUEST>...</USER_REQUEST>`` when present.
  - ``source == "MODEL"`` & ``type == "PLANNER_RESPONSE"`` -> ``role: "assistant"``
    with ``content`` (excluding ``thinking``) and optional ``tool_calls``
    (``{"name", "arguments"}`` each).
  - ``source == "MODEL"`` & ``type != "PLANNER_RESPONSE"`` -> ``role: "tool"``
    carrying the step's output text.
  - ``source == "SYSTEM_SDK"`` / ``"SYSTEM"`` -> skipped (injected hooks and notices).

Every emitted record carries a deterministic row id ``agy:<session_id>:<step_index>`` so
``TurnUploader`` + ``Ledger`` ship each finished turn once across Stop hooks and
SessionStart catch-up sweeps.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ...messages import Record

_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_DEFAULT_BRAIN_SUFFIXES = (
    (".gemini", "antigravity-cli", "brain"),
    (".gemini", "antigravity", "brain"),
    (".gemini", "antigravity-ide", "brain"),
)


def extract_user_text(raw: str) -> str:
    """Pull the user's message out of ``<USER_REQUEST>...</USER_REQUEST>`` if wrapped."""
    match = _USER_REQUEST_RE.search(raw)
    if match:
        return match.group(1).strip()
    return raw.strip()


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
    if not isinstance(raw_args, Mapping):
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in raw_args.items():
        if isinstance(value, str) and len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            try:
                value = json.loads(value)
            except ValueError:
                pass
        cleaned[str(key)] = value
    return cleaned


def convert_steps(
    steps: Sequence[Mapping[str, Any]],
    session_id: str,
) -> tuple[list[Record], str | None]:
    """Turn parsed Antigravity transcript steps into ``(messages_records, last_model)``."""
    out: list[Record] = []
    last_model: str | None = None

    for idx, step in enumerate(steps):
        if not isinstance(step, Mapping):
            continue
        source = step.get("source")
        rtype = step.get("type")
        step_idx = step.get("step_index", idx)
        ts = step.get("created_at")
        row_id = f"agy:{session_id}:{step_idx}" if session_id else f"agy:{step_idx}"

        if source == "USER_EXPLICIT" and rtype == "USER_INPUT":
            text = extract_user_text(str(step.get("content") or ""))
            if not text:
                continue
            rec: Record = {"role": "user", "content": text, "id": row_id}
            if ts:
                rec["ts"] = ts
            out.append(rec)
            continue

        if source == "MODEL" and rtype == "PLANNER_RESPONSE":
            model = step.get("model")
            if isinstance(model, str) and model.strip():
                last_model = model.strip()
            tool_calls: list[dict[str, Any]] = []
            for tc in step.get("tool_calls") or ():
                if isinstance(tc, Mapping) and tc.get("name"):
                    tool_calls.append(
                        {
                            "name": str(tc["name"]),
                            "arguments": _parse_tool_args(tc.get("args")),
                        }
                    )
            content = str(step.get("content") or "").strip()
            if not content and not tool_calls:
                continue
            rec = {"role": "assistant", "content": content, "id": row_id}
            if tool_calls:
                rec["tool_calls"] = tool_calls
            if ts:
                rec["ts"] = ts
            out.append(rec)
            continue

        if source == "MODEL" and rtype != "PLANNER_RESPONSE":
            content = str(step.get("content") or "").strip()
            if not content:
                continue
            name = str(rtype or "tool").lower()
            rec = {"role": "tool", "content": content, "name": name, "id": row_id}
            if ts:
                rec["ts"] = ts
            out.append(rec)

    return out, last_model


def read_transcript(path: Path, session_id: str) -> tuple[list[Record], str | None]:
    """Read an Antigravity ``transcript.jsonl`` file into ``(records, model)``.

    Ignores blank or malformed trailing lines so a file still being written never raises.
    """
    steps: list[dict[str, Any]] = []
    try:
        raw = path.read_bytes()
    except OSError:
        return [], None
    end = len(raw)
    if raw and not raw.endswith(b"\n"):
        end = raw.rfind(b"\n") + 1
    for line in raw[:end].splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            steps.append(item)
    return convert_steps(steps, session_id)


def default_brain_roots(env: Mapping[str, str] | None = None) -> list[Path]:
    """Brain directories to sweep for Antigravity ``transcript.jsonl`` files."""
    environ = os.environ if env is None else env
    override = (environ.get("SYNAPSE_AGY_BRAIN_DIRS") or "").strip()
    if override:
        sep = os.pathsep
        return [Path(os.path.expanduser(p)) for p in override.split(sep) if p.strip()]
    home = Path(os.path.expanduser("~"))
    return [home.joinpath(*parts) for parts in _DEFAULT_BRAIN_SUFFIXES]


def discover_transcripts(
    roots: Iterable[Path] | None = None,
    *,
    skip_path: str = "",
) -> list[Path]:
    """Return unique ``transcript.jsonl`` paths across Antigravity brain directories."""
    scan = list(roots) if roots is not None else default_brain_roots()
    if skip_path:
        try:
            p = Path(skip_path).resolve()
            # .../<brain>/<conversationId>/.system_generated/logs/transcript.jsonl
            if len(p.parents) >= 4:
                brain = p.parents[3]
                if brain not in scan:
                    scan.append(brain)
        except OSError:
            pass

    found: list[Path] = []
    seen: set[str] = set()
    for root in scan:
        if not root.is_dir():
            continue
        for transcript in root.glob("*/.system_generated/logs/transcript.jsonl"):
            key = os.path.realpath(str(transcript))
            if key not in seen:
                seen.add(key)
                found.append(transcript)
    return found


def conversation_id_from_path(path: Path) -> str:
    """Extract ``<conversationId>`` from ``<brain>/<cid>/.system_generated/logs/transcript.jsonl``."""
    try:
        return path.parents[2].name
    except IndexError:
        return ""
