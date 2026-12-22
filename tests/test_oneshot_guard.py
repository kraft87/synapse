"""A one-shot ``claude -p`` call is served no board and is not uploaded.

The guard (plugin/scripts/oneshot.py) has two tests, one per hook: the command line of
the Claude Code process for SessionStart, where no transcript exists yet, and the
transcript's own records for the upload, which the catch-up sweep also runs from another
process. Both fail open, and ``SYNAPSE_ONESHOT=1`` switches the guard off.

The record shapes below are cut from real transcripts (Claude Code 2.1.3xx): a batch
script's ``claude -p`` call, the same call after a retry notice, and a Remote Control
session, which is print mode too and must stay a session.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tests.helpers.client_core import fake_urlopen, requested

_SCRIPTS = Path(__file__).resolve().parents[1] / "plugin" / "scripts"
_HOOK_MODULES = ("config", "enroll", "oneshot", "board_block")


def _load(name: str, alias: str | None = None) -> ModuleType:
    """A fresh copy of a plugin script, with ``config`` re-resolved from this test's
    environment."""
    for mod in _HOOK_MODULES:
        sys.modules.pop(mod, None)
    sys.path.insert(0, str(_SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(alias or name, _SCRIPTS / f"{name}.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(_SCRIPTS))
    return mod


@pytest.fixture()
def guard(monkeypatch) -> ModuleType:
    monkeypatch.delenv("SYNAPSE_ONESHOT", raising=False)
    return _load("oneshot", "oneshot_under_test")


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

_CLAUDE = "/home/u/.local/share/claude/versions/2.1.355"


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["claude", "-p", "--model", "haiku", "--output-format", "json"], True),
        ([_CLAUDE, "--print", "--system-prompt", "x", "classify this"], True),
        # Remote Control, the desktop bridge and the Agent SDK: print mode that holds a
        # conversation over stream-json.
        ([_CLAUDE, "--print", "--input-format", "stream-json", "--output-format", "x"], False),
        ([_CLAUDE, "--print", "--input-format=stream-json"], False),
        # A script that continues a conversation is not one prompt and one answer.
        (["claude", "-p", "--resume", "abc", "and then?"], False),
        (["claude", "-p", "--resume=abc"], False),
        (["claude", "-c", "-p", "and then?"], False),
        (["claude"], False),  # the interactive terminal
        (["claude", "remote-control", "--permission-mode", "auto"], False),
        ([], False),  # the process could not be read
    ],
)
def test_one_shot_is_print_mode_with_a_text_prompt_and_no_conversation(guard, argv, expected):
    assert guard.argv_is_oneshot(argv) is expected


def test_the_process_named_by_claude_pid_is_the_one_read(guard, monkeypatch):
    seen: list[int] = []

    def argv(pid: int) -> list[str]:
        seen.append(pid)
        return ["claude", "-p"]

    monkeypatch.setattr(guard, "_argv", argv)
    monkeypatch.setenv("CLAUDE_PID", "4242")
    assert guard.process_is_oneshot() is True
    assert seen == [4242]


def test_without_claude_pid_the_nearest_claude_ancestor_is_read(guard, monkeypatch):
    tree = {10: (["sh", "-c", "exec python3 hook.py"], 9), 9: ([_CLAUDE, "-p"], 1)}
    monkeypatch.delenv("CLAUDE_PID", raising=False)
    monkeypatch.setattr(guard.os, "getppid", lambda: 10)
    monkeypatch.setattr(guard, "_argv", lambda pid: tree[pid][0])
    monkeypatch.setattr(guard, "_parent", lambda pid: tree[pid][1])
    assert guard.process_is_oneshot() is True

    tree[9] = (["bash", "-p"], 1)  # a `-p` that is not Claude Code's
    assert guard.process_is_oneshot() is False


def test_a_process_that_cannot_be_read_is_a_session(guard, monkeypatch):
    def boom(pid: int) -> list[str]:
        raise PermissionError(pid)

    monkeypatch.setenv("CLAUDE_PID", "4242")
    monkeypatch.setattr(guard, "_argv", boom)
    assert guard.process_is_oneshot() is False
    monkeypatch.setenv("CLAUDE_PID", "not-a-pid")
    monkeypatch.setattr(guard.os, "getppid", lambda: 1)
    assert guard.process_is_oneshot() is False


def test_this_test_process_reads_its_own_command_line(guard):
    import os

    assert guard._argv(os.getpid())  # /proc, or ps where there is none
    assert guard._argv(2**30) == []


# ---------------------------------------------------------------------------
# The transcript
# ---------------------------------------------------------------------------


def _prompt(origin: str | None, prompt_id: str = "p1", entry: str = "sdk-cli", **more) -> dict:
    rec = {
        "type": "user",
        "uuid": f"u-{prompt_id}-{origin}",
        "promptId": prompt_id,
        "sessionId": "s1",
        "entrypoint": entry,
        "message": {"content": "classify this article"},
        **more,
    }
    if origin is not None:
        rec["turnOrigin"] = origin
    return rec


def _answer(entry: str = "sdk-cli") -> dict:
    return {
        "type": "assistant",
        "uuid": "a1",
        "sessionId": "s1",
        "entrypoint": entry,
        "message": {"content": [{"type": "text", "text": '{"cardable":false}'}]},
    }


_HEAD = [{"type": "session-owner"}, {"type": "queue-operation", "operation": "enqueue"}]
_RETRY = _prompt(None, isMeta=True)  # "Your response above was stopped by ..."
_TOOL_RESULT = {
    "type": "user",
    "entrypoint": "sdk-cli",
    "turnOrigin": "tool",
    "message": {"content": [{"type": "tool_result", "content": "ok"}]},
}

_TRANSCRIPTS = {
    "batch-call": ([*_HEAD, _prompt("sdk"), _answer()], True),
    "batch-call-with-a-retry-notice": ([*_HEAD, _prompt("sdk"), _RETRY, _answer()], True),
    "batch-call-that-used-a-tool": ([_prompt("sdk"), _answer(), _TOOL_RESULT, _answer()], True),
    "remote-control-first-turn": (
        [_prompt("human", entry="remote-control"), _answer("remote-control")],
        False,
    ),
    "bridge-session-in-print-mode": ([_prompt("human"), _answer()], False),
    "two-prompts-over-stream-json": (
        [_prompt("sdk"), _answer(), _prompt("sdk", "p2"), _answer()],
        False,
    ),
    "a-person-joined": ([_prompt("sdk"), _answer(), _prompt("human", "p2")], False),
    "a-scheduled-turn": ([_prompt("scheduled"), _answer()], False),
    "agent-sdk": ([_prompt("sdk", entry="sdk-py"), _answer("sdk-py")], False),
    "interactive": ([_prompt("human", entry="cli"), _answer("cli")], False),
    "no-origin-stamped": ([_prompt(None), _answer()], False),  # an older Claude Code
    "no-entrypoint-stamped": ([{"type": "user", "turnOrigin": "sdk", "promptId": "p"}], False),
    "empty": ([], False),
    "not-records": (["x", 3, None], False),
}


@pytest.mark.parametrize("case", sorted(_TRANSCRIPTS))
def test_one_shot_is_one_prompt_from_the_callers_input_in_print_mode(guard, case):
    records, expected = _TRANSCRIPTS[case]
    assert guard.transcript_is_oneshot(records) is expected


# ---------------------------------------------------------------------------
# The upload (ingest_hook._ship)
# ---------------------------------------------------------------------------


@pytest.fixture()
def hook(monkeypatch, tmp_path) -> ModuleType:
    cfg_dir = tmp_path / "claude"
    cfg_dir.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("SYNAPSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SYNAPSE_INGEST_LOG", str(tmp_path / "hook.log"))
    monkeypatch.delenv("SYNAPSE_ONESHOT", raising=False)
    monkeypatch.chdir(tmp_path)
    return _load("ingest_hook", "ingest_hook_oneshot_test")


def _write(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _posts(hook: ModuleType, monkeypatch) -> list[list[dict]]:
    posted: list[list[dict]] = []
    monkeypatch.setattr(
        hook, "_post_records", lambda recs, source="hook": posted.append(recs) or "ok"
    )
    return posted


@pytest.mark.parametrize("mode", ["stop", "catchup"])
def test_a_one_shot_call_is_not_uploaded_and_is_not_swept_again(hook, tmp_path, monkeypatch, mode):
    path = tmp_path / "call.jsonl"
    _write(path, _TRANSCRIPTS["batch-call"][0])
    posted = _posts(hook, monkeypatch)

    assert hook._ship(str(path), mode=mode) == (0, 0)
    assert posted == []
    entry = hook._load_state()[str(path)]
    assert entry["oneshot"] is True and entry["size"] == path.stat().st_size
    assert not hook._needs_retry(entry)  # nothing is owed: no warning, no sweep
    assert "ONESHOT skip" in (tmp_path / "hook.log").read_text()

    # The same size is "nothing new": the file is not read again.
    monkeypatch.setattr(hook, "_read_offset_records", lambda *a: pytest.fail("read again"))
    assert hook._ship(str(path), mode="catchup") == (0, 0)


def test_a_call_that_becomes_a_conversation_is_uploaded_from_its_start(hook, tmp_path, monkeypatch):
    path = tmp_path / "s.jsonl"
    first = _TRANSCRIPTS["batch-call"][0]
    _write(path, first)
    posted = _posts(hook, monkeypatch)
    assert hook._ship(str(path)) == (0, 0)

    _write(path, [*first, _prompt("sdk", "p2"), _answer()])
    posts, shipped = hook._ship(str(path))
    assert posts == 1 and shipped == len(first) + 2
    assert posted[0][2]["promptId"] == "p1"  # the first turn went with it
    assert "oneshot" not in hook._load_state()[str(path)]


def test_a_session_is_uploaded_as_before(hook, tmp_path, monkeypatch):
    path = tmp_path / "s.jsonl"
    _write(path, _TRANSCRIPTS["bridge-session-in-print-mode"][0])
    posted = _posts(hook, monkeypatch)
    assert hook._ship(str(path), mode="catchup") == (1, 2)
    assert len(posted) == 1


def test_the_setting_uploads_one_shot_calls(hook, tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPSE_ONESHOT", "1")
    path = tmp_path / "call.jsonl"
    _write(path, _TRANSCRIPTS["batch-call"][0])
    posted = _posts(hook, monkeypatch)
    assert hook._ship(str(path), mode="catchup")[0] == 1
    assert len(posted) == 1


# ---------------------------------------------------------------------------
# The board (board_block.main)
# ---------------------------------------------------------------------------

_BOARD = {"status": "ok", "text": "[Synapse board: all]"}


def _board_hook(monkeypatch, tmp_path, argv: list[str]) -> ModuleType:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("SYNAPSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SYNAPSE_URL", "http://synapse.test")
    monkeypatch.setenv("CLAUDE_PID", "4242")
    monkeypatch.setenv("SYNAPSE_PREFS_BLOCK", "0")  # the board alone: one request
    monkeypatch.chdir(tmp_path)
    mod = _load("board_block")
    monkeypatch.setattr(mod.oneshot, "_argv", lambda pid: argv)
    return mod


def _start(monkeypatch, mod: ModuleType) -> list[tuple[str, dict[str, str]]]:
    seen = fake_urlopen(monkeypatch, _BOARD)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"cwd": "/tmp/x", "session_id": "s"})))
    mod.main()
    return [requested(req) for req in seen]


def test_a_one_shot_call_gets_no_board_and_makes_no_request(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("SYNAPSE_ONESHOT", raising=False)
    mod = _board_hook(monkeypatch, tmp_path, ["claude", "-p", "--model", "haiku"])
    assert _start(monkeypatch, mod) == []
    assert capsys.readouterr().out == ""


def test_a_print_mode_session_still_gets_its_board(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("SYNAPSE_ONESHOT", raising=False)
    argv = ["claude", "--print", "--input-format", "stream-json"]
    mod = _board_hook(monkeypatch, tmp_path, argv)
    assert [path for path, _ in _start(monkeypatch, mod)] == ["/context"]
    assert _BOARD["text"] in capsys.readouterr().out


def test_the_setting_serves_a_one_shot_call_its_board(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SYNAPSE_ONESHOT", "1")
    mod = _board_hook(monkeypatch, tmp_path, ["claude", "-p"])
    monkeypatch.setattr(mod.oneshot, "_argv", lambda pid: pytest.fail("process read"))
    assert [path for path, _ in _start(monkeypatch, mod)] == ["/context"]
    assert _BOARD["text"] in capsys.readouterr().out
