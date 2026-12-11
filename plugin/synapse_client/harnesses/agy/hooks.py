"""Antigravity lifecycle hook handlers built on ``synapse_client``.

Five Antigravity hook events map onto the shared client core:
  - ``SessionStart`` -> board + preferences (``context.server_parts``), credential
    notice (``context.notice_part``), sustained upload-failure warning
    (``outbox.failure_warning``), and a detached catch-up sweep.
  - ``PreInvocation`` -> per-prompt timestamp + recall/remember nudge
    (``context.prompt_nudge``), deduplicated per ``(conversationId, lastUserInput)``,
    plus optional post-recall feedback nudge when ``SYNAPSE_RECALL_FEEDBACK_NUDGE=1``.
  - ``PreToolUse`` -> injects ``conversationId`` into ``self_session`` or
    ``session_id`` (``tools.SESSION_FIELD``) on Synapse MCP tool calls.
  - ``PostToolUse`` -> arms the feedback nudge marker after successful rateable
    ``recall`` / ``recall_full_turns`` calls.
  - ``Stop`` -> detaches a background worker that drains the outbox and uploads
    finished turns via ``turn_upload.TurnUploader`` (``format: "messages"``,
    ``client: "antigravity"``) with a durable ``Ledger`` and ``Outbox``.

Every hook is fail-open: errors never block Antigravity and stdout is always valid JSON.
Nothing is resolved at import time.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ... import __version__, context, messages, outbox, project, tools
from ...api import Client
from ...outbox import Outbox
from ...settings import Settings
from ...shipped import Ledger
from ...turn_upload import TurnUploader
from ...upload import Uploader
from . import transcript

CLIENT = "antigravity"
SOURCE = "agy-stop-hook"
USER_AGENT = f"synapse-client/{__version__} agy"

BOARD_TIMEOUT = 10.0
UPLOAD_TIMEOUT = 20.0
SETTLE_SECONDS = 0.5
ACTIVE_GRACE = 300.0
DEFAULT_CATCHUP_DAYS = 3.0
DEFAULT_CATCHUP_MAX = 20
_MAX_TRACKED_CONVERSATIONS = 200

_SYNAPSE_TOOL = re.compile(
    r"^(?:mcp_+)?.*synapse.*_+(recall|recall_full_turns|recall_feedback|fetch_session|remember)$"
)
_RATEABLE_TOOL = re.compile(r"^(?:mcp_+)?.*synapse.*_+(recall|recall_full_turns)$")


def state_dir(settings: Settings) -> Path:
    """Persistent state directory for Antigravity hooks (``~/.synapse/agy``)."""
    return settings.home / "agy"


def _log(settings: Settings, msg: str) -> None:
    log_override = settings.flag("SYNAPSE_AGY_HOOK_LOG")
    log_path = (
        Path(os.path.expanduser(log_override)) if log_override else state_dir(settings) / "agy.log"
    )
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    except OSError:
        pass


def _read_stdin_json() -> dict[str, Any]:
    try:
        raw = sys.stdin.read()
        data = json.loads(raw or "{}")
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_json(payload: Mapping[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _payload_cwd(payload: Mapping[str, Any]) -> str | None:
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd.strip():
        return cwd.strip()
    workspaces = payload.get("workspacePaths")
    if isinstance(workspaces, list):
        for item in workspaces:
            if isinstance(item, str) and item.strip():
                return item.strip()
    return None


def _float_flag(settings: Settings, name: str, default: float) -> float:
    raw = settings.flag(name)
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _int_flag(settings: Settings, name: str, default: int) -> int:
    raw = settings.flag(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _safe_id(raw: str) -> str:
    return "".join(c for c in raw if c.isalnum() or c in "-_")[:128]


# ---------------------------------------------------------------------------
# SessionStart
# ---------------------------------------------------------------------------


def build_session_start(
    payload: Mapping[str, Any],
    settings: Settings,
    *,
    client: Client | None = None,
    box: Outbox | None = None,
    timeout: float = BOARD_TIMEOUT,
) -> dict[str, Any]:
    """Build the Antigravity ``SessionStart`` hook response."""
    root = state_dir(settings)
    box = box if box is not None else Outbox(root / "outbox", log=lambda m: _log(settings, m))
    warning = outbox.failure_warning(box) or ""

    notice = context.notice_part(
        settings,
        env_location="your shell profile or wherever Antigravity inherits it",
    )

    board, prefs = "", ""
    if settings.base_url:
        api = client if client is not None else Client(settings, USER_AGENT)
        cwd = _payload_cwd(payload) or os.getcwd()
        proj = project.project_label(cwd)
        session_id = str(payload.get("conversationId") or payload.get("session_id") or "") or None
        board, prefs = context.server_parts(
            api,
            proj,
            settings,
            timeout=timeout,
            session_id=session_id,
        )

    combined = context.assemble((notice, warning, prefs, board))
    if not combined:
        return {}

    steps: list[dict[str, Any]] = [{"systemMessage": {"systemMessage": combined}}]
    if warning:
        steps.append(
            {
                "systemMessage": {
                    "systemMessage": "",
                    "metadata": {"user_markdown": f"> {warning}"},
                }
            }
        )
    return {"injectSteps": steps}


def _spawn_catchup(stop_script: Path | None, skip_path: str, settings: Settings) -> None:
    if stop_script is None or not stop_script.is_file():
        return
    if settings.flag("SYNAPSE_AGY_CATCHUP", "1") == "0":
        return
    if (
        settings.flag("SYNAPSE_INGEST", "1") == "0"
        or settings.flag("SYNAPSE_AGY_INGEST", "1") == "0"
    ):
        return
    try:
        subprocess.Popen(
            [sys.executable, str(stop_script), "--catchup", skip_path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    except Exception as err:
        _log(settings, f"session_start: catchup spawn failed: {type(err).__name__}: {err}")


def run_session_start(stop_script: Path | None = None) -> int:
    try:
        payload = _read_stdin_json()
        settings = Settings.load()
        _spawn_catchup(stop_script, str(payload.get("transcriptPath") or ""), settings)
        _write_json(build_session_start(payload, settings))
    except Exception:
        _write_json({})
    return 0


# ---------------------------------------------------------------------------
# PreInvocation
# ---------------------------------------------------------------------------


def _should_fire_nudge(
    settings: Settings,
    conversation_id: str,
    last_user_input: str,
    invocation_num: int,
) -> bool:
    if not conversation_id:
        return invocation_num <= 1
    digest = hashlib.sha256(last_user_input.encode("utf-8", errors="replace")).hexdigest()[:16]
    state_path = state_dir(settings) / "nudge_state.json"
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                state = {}
        except (OSError, ValueError):
            state = {}

        prev = state.get(conversation_id)
        if isinstance(prev, dict) and prev.get("digest") == digest:
            return False

        state[conversation_id] = {"digest": digest, "ts": time.time()}
        if len(state) > _MAX_TRACKED_CONVERSATIONS:
            ordered = sorted(
                state.items(),
                key=lambda kv: float(kv[1].get("ts", 0)) if isinstance(kv[1], dict) else 0.0,
            )
            state = dict(ordered[-_MAX_TRACKED_CONVERSATIONS:])
        tmp = state_path.with_name(f".{state_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        os.replace(tmp, state_path)
        return True
    except OSError:
        return invocation_num <= 1


def _consume_feedback_marker(settings: Settings, conversation_id: str) -> bool:
    if settings.flag("SYNAPSE_RECALL_FEEDBACK_NUDGE", "0") != "1":
        return False
    safe = _safe_id(conversation_id)
    if not safe:
        return False
    marker = state_dir(settings) / "feedback_pending" / safe
    try:
        if marker.exists():
            marker.unlink(missing_ok=True)
            return True
    except OSError:
        pass
    return False


def build_pre_invocation(
    payload: Mapping[str, Any],
    settings: Settings,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Build the Antigravity ``PreInvocation`` hook response."""
    conversation_id = str(payload.get("conversationId") or "")
    last_user_input = str(payload.get("lastUserInput") or "")
    try:
        invocation_num = int(payload.get("invocationNum") or 1)
    except (TypeError, ValueError):
        invocation_num = 1

    parts: list[str] = []
    if _should_fire_nudge(settings, conversation_id, last_user_input, invocation_num):
        nudge = context.prompt_nudge(
            settings,
            recall="synapse recall",
            remember="synapse remember",
            now=now,
        )
        if nudge:
            parts.append(nudge)
    if _consume_feedback_marker(settings, conversation_id):
        parts.append(context.recall_feedback_nudge(recall_feedback="recall_feedback"))

    text = context.assemble(parts)
    if not text:
        return {}
    return {"injectSteps": [{"systemMessage": {"systemMessage": text}}]}


def run_pre_invocation() -> int:
    try:
        payload = _read_stdin_json()
        settings = Settings.load()
        _write_json(build_pre_invocation(payload, settings))
    except Exception:
        _write_json({})
    return 0


# ---------------------------------------------------------------------------
# PreToolUse & PostToolUse
# ---------------------------------------------------------------------------


def build_pre_tool_use(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Inject ``conversationId`` into Synapse MCP tool arguments when absent."""
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, Mapping):
        return {}
    tool_name = str(tool_call.get("name") or "")
    match = _SYNAPSE_TOOL.match(tool_name)
    if not match:
        return {}
    base = match.group(1)
    field = tools.SESSION_FIELD.get(base)
    if not field:
        return {"decision": "allow"}
    conversation_id = str(payload.get("conversationId") or "")
    if not conversation_id:
        return {"decision": "allow"}
    args = tool_call.get("args")
    if isinstance(args, Mapping) and args.get(field):
        return {"decision": "allow"}
    return {"decision": "allow", "overwrite": {field: conversation_id}}


def run_pre_tool_use() -> int:
    try:
        _write_json(build_pre_tool_use(_read_stdin_json()))
    except Exception:
        _write_json({})
    return 0


def handle_post_tool_use(payload: Mapping[str, Any], settings: Settings) -> dict[str, Any]:
    """Arm feedback reminder marker after successful rateable recall calls."""
    if settings.flag("SYNAPSE_RECALL_FEEDBACK_NUDGE", "0") != "1":
        return {}
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, Mapping):
        return {}
    tool_name = str(tool_call.get("name") or "")
    if not _RATEABLE_TOOL.match(tool_name) or payload.get("error"):
        return {}
    safe = _safe_id(str(payload.get("conversationId") or ""))
    if not safe:
        return {}
    marker = state_dir(settings) / "feedback_pending" / safe
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("1", encoding="utf-8")
    except OSError:
        pass
    return {}


def run_post_tool_use() -> int:
    try:
        payload = _read_stdin_json()
        settings = Settings.load()
        _write_json(handle_post_tool_use(payload, settings))
    except Exception:
        _write_json({})
    return 0


# ---------------------------------------------------------------------------
# Stop (transcript upload + catch-up sweep)
# ---------------------------------------------------------------------------


def _make_turn_uploader(
    settings: Settings,
    *,
    client: Client | None = None,
) -> tuple[Uploader, TurnUploader]:
    root = state_dir(settings)
    log = lambda msg: _log(settings, msg)  # noqa: E731
    api = client if client is not None else Client(settings, USER_AGENT)
    uploader = Uploader(api, Outbox(root / "outbox", log=log), log=log)
    turns = TurnUploader(
        uploader,
        client=CLIENT,
        source=SOURCE,
        ledger=Ledger(root / "shipped", log=log),
    )
    return uploader, turns


def upload_session(
    payload: Mapping[str, Any],
    settings: Settings,
    *,
    client: Client | None = None,
    settle: float = SETTLE_SECONDS,
    finished: bool = True,
) -> bool:
    """Drain the outbox and upload finished turns for one Antigravity conversation."""
    if not settings.base_url:
        return False
    session_id = str(payload.get("conversationId") or payload.get("session_id") or "")
    transcript_raw = payload.get("transcriptPath") or payload.get("transcript_path")
    if not session_id or not transcript_raw:
        return False
    path = Path(str(transcript_raw))
    if not path.is_file():
        return False

    uploader, turns = _make_turn_uploader(settings, client=client)
    uploader.drain(UPLOAD_TIMEOUT)

    records: list[dict[str, Any]] = []
    model: str | None = None
    attempts = 2 if settle > 0 else 1
    for attempt in range(attempts):
        if attempt > 0 or settle > 0:
            time.sleep(settle)
        records, model = transcript.read_transcript(path, session_id)
        cut = messages.turns(records)
        if cut and messages.complete(cut[-1]):
            break
    if not records:
        return False

    cwd = _payload_cwd(payload)
    return turns.upload(
        records,
        session_id,
        timeout=UPLOAD_TIMEOUT,
        project=project.project_label(cwd),
        cwd=cwd,
        model=model,
        finished=finished,
    )


def catchup(
    settings: Settings,
    *,
    skip_path: str = "",
    roots: list[Path] | None = None,
    client: Client | None = None,
    now: float | None = None,
) -> int:
    """Drain the outbox and sweep recent Antigravity transcripts for unshipped turns."""
    if not settings.base_url:
        return 0
    uploader, turns = _make_turn_uploader(settings, client=client)
    uploader.drain(UPLOAD_TIMEOUT)

    window_days = _float_flag(settings, "SYNAPSE_AGY_CATCHUP_DAYS", DEFAULT_CATCHUP_DAYS)
    max_files = _int_flag(settings, "SYNAPSE_AGY_CATCHUP_MAX", DEFAULT_CATCHUP_MAX)
    current = time.time() if now is None else now
    cutoff = current - window_days * 86400.0
    skip_real = os.path.realpath(skip_path) if skip_path else ""

    candidates: list[tuple[float, Path]] = []
    for path in transcript.discover_transcripts(roots, skip_path=skip_path):
        try:
            if skip_real and os.path.realpath(str(path)) == skip_real:
                continue
            st = path.stat()
        except OSError:
            continue
        if st.st_size <= 0 or st.st_mtime < cutoff:
            continue
        if (current - st.st_mtime) < ACTIVE_GRACE:
            continue
        candidates.append((st.st_mtime, path))

    candidates.sort(key=lambda item: item[0])
    shipped_files = 0
    for _mtime, path in candidates[:max_files]:
        cid = transcript.conversation_id_from_path(path)
        if not cid:
            continue
        records, model = transcript.read_transcript(path, cid)
        if not records:
            continue
        if turns.upload(
            records,
            cid,
            timeout=UPLOAD_TIMEOUT,
            model=model,
            finished=False,
        ):
            shipped_files += 1
    return shipped_files


def _spawn_worker(stop_script: Path, payload: Mapping[str, Any]) -> None:
    worker = subprocess.Popen(
        [sys.executable, str(stop_script), "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    if worker.stdin is not None:
        worker.stdin.write(json.dumps(payload).encode("utf-8"))
        worker.stdin.close()


def run_stop(stop_script: Path, argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        settings = Settings.load()
        if (
            settings.flag("SYNAPSE_INGEST", "1") == "0"
            or settings.flag("SYNAPSE_AGY_INGEST", "1") == "0"
        ):
            if "--worker" not in args and "--catchup" not in args:
                _write_json({})
            return 0
        if "--catchup" in args:
            idx = args.index("--catchup")
            skip = args[idx + 1] if idx + 1 < len(args) else ""
            catchup(settings, skip_path=skip)
            return 0
        if "--worker" in args:
            upload_session(_read_stdin_json(), settings)
            return 0

        payload = _read_stdin_json()
        if payload.get("conversationId") or payload.get("session_id"):
            _spawn_worker(stop_script, payload)
        _write_json({})
    except Exception as err:
        try:
            _log(Settings.load(), f"stop failed: {type(err).__name__}: {str(err)[:200]}")
        except Exception:
            pass
        if "--worker" not in args and "--catchup" not in args:
            _write_json({})
    return 0
