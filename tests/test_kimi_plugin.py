"""The Kimi Code plugin (plugin-kimi): the wire-log converter, the one-credential rule,
the first-prompt board and the upload, each hook run the way Kimi runs it (a fresh
python3 with the event on stdin and KIMI_PLUGIN_ROOT set) against a local stand-in
server. HOME and KIMI_CODE_HOME are under a temp dir: no real credential or session is
read, and the wire logs are synthetic.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
KIMI = REPO / "plugin-kimi"
KIMI_TOKEN = "tkKIMIonly4Zq8Lm2"
#: The full-trust credential of the machine's other clients. It must never be sent.
OTHER_TOKEN = "tkFULLTRUSTneverSend9"
SESSION = "session_11111111-2222-4333-8444-555555555555"
BOARD = "[Synapse board — project: demo]\n- a note hook (n:7)"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wire = _load("kimi_wire", KIMI / "hooks" / "wire.py")
build = _load("kimi_build", KIMI / "build.py")


# ---------------------------------------------------------------------------
# A synthetic wire log
# ---------------------------------------------------------------------------


def _loop(event: dict[str, Any], time: int) -> dict[str, Any]:
    return {"type": "context.append_loop_event", "agentId": "main", "event": event, "time": time}


def _user(text: str, msg_id: str, time: int, kind: str = "user") -> dict[str, Any]:
    return {
        "type": "context.append_message",
        "agentId": "main",
        "message": {
            "role": "user",
            "content": [{"type": "text", "text": text}],
            "toolCalls": [],
            "id": msg_id,
            "origin": {"kind": kind},
        },
        "time": time,
    }


def _part(step: str, kind: str, text: str, time: int) -> dict[str, Any]:
    key = "think" if kind == "think" else "text"
    return _loop(
        {"type": "content.part", "stepUuid": step, "part": {"type": kind, key: text}}, time
    )


def wire_lines(second_turn: bool = False) -> list[str]:
    entries: list[dict[str, Any]] = [
        {"type": "metadata", "protocol_version": "1.5"},
        {"type": "turn.prompt", "input": [{"type": "text", "text": "where is the config?"}]},
        _user("where is the config?", "msg_1", 1_000_000),
        _user(
            "<system-reminder>Today's date is SECRETDATE</system-reminder>",
            "",
            1_000_100,
            "injection",
        ),
        _part("step-1", "think", "PRIVATE-THINKING about the config", 1_001_000),
        _part("step-1", "text", "I will look for it.", 1_002_000),
        _loop(
            {
                "type": "tool.call",
                "stepUuid": "step-1",
                "toolCallId": "call_1",
                "name": "Grep",
                "args": {"pattern": "config"},
                "argsRaw": '{"pattern": "config"}',
            },
            1_003_000,
        ),
        _loop(
            {
                "type": "tool.result",
                "toolCallId": "call_1",
                "result": {"output": "app/config.toml"},
            },
            1_004_000,
        ),
        _part("step-2", "think", "PRIVATE-THINKING again", 1_005_000),
        _part("step-2", "text", "It is in app/config.toml.", 1_006_000),
        {"type": "usage.record", "model": "k3.1-pro", "time": 1_006_500},
        {"type": "turn.ended", "modelSteps": [{"model": "k3.1-pro", "step": 2}], "time": 1_007_000},
        "not json at all",  # type: ignore[list-item]
    ]
    if second_turn:
        entries += [
            _user("and the port?", "msg_2", 2_000_000),
            _part("step-3", "text", "Port 8765.", 2_001_000),
        ]
    return [e if isinstance(e, str) else json.dumps(e) for e in entries]


# ---------------------------------------------------------------------------
# The converter
# ---------------------------------------------------------------------------


def test_convert_keeps_the_conversation_and_drops_thinking_and_injections() -> None:
    records, model = wire.convert(wire_lines())
    assert model == "k3.1-pro"
    assert [r["role"] for r in records] == ["user", "assistant", "tool", "assistant"]
    user, first, tool, last = records
    assert user == {"role": "user", "content": "where is the config?", "id": "msg_1", "ts": 1000.0}
    assert first["id"] == "step-1" and first["content"] == "I will look for it."
    assert first["tool_calls"] == [{"name": "Grep", "arguments": '{"pattern": "config"}'}]
    assert tool == {
        "role": "tool",
        "content": "app/config.toml",
        "name": "Grep",
        "id": "call_1",
        "ts": 1004.0,
    }
    assert last["id"] == "step-2" and "tool_calls" not in last
    everything = json.dumps(records)
    assert "PRIVATE-THINKING" not in everything
    assert "SECRETDATE" not in everything


def test_converted_turns_read_as_finished_to_the_core() -> None:
    sys.path.append(str(REPO / "plugin"))
    from synapse_client import messages

    records, _ = wire.convert(wire_lines(second_turn=True))
    turns = messages.turns(records)
    assert len(turns) == 2 and all(messages.complete(t) for t in turns)
    # a turn whose last step called a tool is still running
    running, _ = wire.convert(wire_lines()[:8])
    assert not messages.complete(messages.turns(running)[-1])


def test_tool_output_and_arguments_are_capped() -> None:
    lines = [
        json.dumps(_user("go", "m", 1)),
        json.dumps(
            _loop(
                {
                    "type": "tool.call",
                    "stepUuid": "s",
                    "toolCallId": "c",
                    "name": "Bash",
                    "argsRaw": "x" * 5000,
                },
                2,
            )
        ),
        json.dumps(
            _loop({"type": "tool.result", "toolCallId": "c", "result": {"output": "y" * 9000}}, 3)
        ),
    ]
    records, _ = wire.convert(lines)
    assert len(records[1]["tool_calls"][0]["arguments"]) == wire.TOOL_ARGUMENTS_CAP
    assert len(records[2]["content"]) == wire.TOOL_RESULT_CAP


def test_session_dir_from_the_index_and_from_the_tree(tmp_path: Path) -> None:
    home = tmp_path / ".kimi-code"
    folder = home / "sessions" / "wd_demo_abc" / SESSION
    (folder / "agents" / "main").mkdir(parents=True)
    assert wire.session_dir(home, SESSION) == folder  # no index: found under sessions/
    (home / "session_index.jsonl").write_text(
        json.dumps({"sessionId": SESSION, "sessionDir": str(folder)}) + "\n", encoding="utf-8"
    )
    assert wire.session_dir(home, SESSION) == folder
    assert wire.session_dir(home, "../" + SESSION) is None
    assert wire.session_dir(home, "session_unknown") is None


# ---------------------------------------------------------------------------
# A stand-in server and a scratch machine
# ---------------------------------------------------------------------------


class _Server:
    def __init__(self) -> None:
        self.requests: list[tuple[str, str, str, Any]] = []  # method, path, bearer, body
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _answer(self, body: Any) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                sent = json.loads(self.rfile.read(length)) if length else None
                outer.requests.append(
                    (self.command, self.path, self.headers.get("Authorization", ""), sent)
                )
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path.startswith("/context"):
                    self._answer(
                        {"status": "ok", "trust": "restricted", "text": BOARD, "preferences": ""}
                    )
                else:
                    self._answer({"private": False})

            def do_POST(self) -> None:
                self._answer({"status": "ok", "ingested": 1})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def paths(self, prefix: str) -> list[tuple[str, str, str, Any]]:
        return [r for r in self.requests if r[1].startswith(prefix)]


@pytest.fixture
def server() -> Iterator[_Server]:
    srv = _Server()
    yield srv
    srv.httpd.shutdown()
    srv.httpd.server_close()


@pytest.fixture
def machine(tmp_path: Path, server: _Server) -> dict[str, Any]:
    """A home that holds another client's full-trust credential everywhere the core's
    own resolution looks, an assembled plugin for ``server``, and one Kimi session."""
    home = tmp_path / "home"
    (home / ".synapse").mkdir(parents=True)
    (home / ".synapse" / "config.json").write_text(
        json.dumps(
            {
                "url": server.url,
                "token": OTHER_TOKEN,
                "device": {"surface_id": "dev-full", "server": server.url},
            }
        ),
        encoding="utf-8",
    )
    (home / ".claude").mkdir()
    (home / ".claude" / "settings.json").write_text(
        json.dumps({"env": {"SYNAPSE_INGEST_TOKEN": OTHER_TOKEN, "SYNAPSE_URL": server.url}}),
        encoding="utf-8",
    )
    kimi_home = home / ".kimi-code"
    session = kimi_home / "sessions" / "wd_demo_abc" / SESSION / "agents" / "main"
    session.mkdir(parents=True)
    (session / "wire.jsonl").write_text("\n".join(wire_lines()) + "\n", encoding="utf-8")
    (kimi_home / "session_index.jsonl").write_text(
        json.dumps({"sessionId": SESSION, "sessionDir": str(session.parents[1])}) + "\n",
        encoding="utf-8",
    )
    root = build.build(server.url, tmp_path / "built")
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "KIMI_CODE_HOME": str(kimi_home),
        "KIMI_PLUGIN_ROOT": str(root),
        # what a shell on such a machine exports for its other clients
        "SYNAPSE_INGEST_TOKEN": OTHER_TOKEN,
        "SYNAPSE_URL": server.url,
        "SYNAPSE_PROMPT_TIMESTAMP": "0",
    }
    return {"env": env, "root": root, "kimi_home": kimi_home, "wire": session / "wire.jsonl"}


def run_hook(machine: dict[str, Any], script: str, *args: str, **env: str) -> str:
    event = {
        "hook_event_name": "x",
        "session_id": SESSION,
        "cwd": str(machine["kimi_home"].parent),
    }
    done = subprocess.run(
        [sys.executable, str(machine["root"] / "hooks" / script), *args],
        input=json.dumps(event),
        capture_output=True,
        text=True,
        cwd=machine["root"],
        env={**machine["env"], **env},
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stderr == ""
    return done.stdout


# ---------------------------------------------------------------------------
# The assembled plugin
# ---------------------------------------------------------------------------


def test_build_writes_the_url_the_core_and_no_token(
    machine: dict[str, Any], server: _Server
) -> None:
    root = machine["root"]
    manifest = json.loads((root / "kimi.plugin.json").read_text(encoding="utf-8"))
    mcp = manifest["mcpServers"]["synapse"]
    assert mcp["url"] == server.url + "/mcp"
    assert mcp["bearerTokenEnvVar"] == "SYNAPSE_KIMI_TOKEN" and "headers" not in mcp
    assert mcp["enabledTools"] == ["recall", "fetch", "recall_full_turns"]
    assert {h["event"] for h in manifest["hooks"]} == {"UserPromptSubmit", "Stop", "PostCompact"}
    assert all(set(h) <= {"event", "matcher", "command", "timeout"} for h in manifest["hooks"])
    assert (root / "synapse_client" / "turn_upload.py").is_file()
    assert json.loads((root / "synapse.json").read_text(encoding="utf-8")) == {"url": server.url}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".md", ".py"):
            text = path.read_text(encoding="utf-8")
            assert OTHER_TOKEN not in text and KIMI_TOKEN not in text
    with pytest.raises(ValueError):
        build.build("not a url", root.parent / "bad")


# ---------------------------------------------------------------------------
# The one-credential rule
# ---------------------------------------------------------------------------


def test_without_a_kimi_token_every_hook_is_silent_and_sends_nothing(
    machine: dict[str, Any], server: _Server
) -> None:
    assert run_hook(machine, "user_prompt_submit.py") == ""
    assert run_hook(machine, "stop.py", "--worker") == ""
    assert run_hook(machine, "post_compact.py") == ""
    assert server.requests == []


def test_only_the_kimi_token_is_ever_sent(machine: dict[str, Any], server: _Server) -> None:
    run_hook(machine, "user_prompt_submit.py", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN)
    run_hook(machine, "stop.py", "--worker", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN)
    assert server.paths("/context") and server.paths("/ingest")
    assert {bearer for _, _, bearer, _ in server.requests} == {f"Bearer {KIMI_TOKEN}"}


def test_the_token_file_is_read_when_the_environment_has_none(
    machine: dict[str, Any], server: _Server
) -> None:
    (machine["kimi_home"] / "synapse.env").write_text(
        f"# kimi\nexport SYNAPSE_KIMI_TOKEN='{KIMI_TOKEN}'\n", encoding="utf-8"
    )
    assert BOARD in run_hook(machine, "user_prompt_submit.py")
    assert {bearer for _, _, bearer, _ in server.requests} == {f"Bearer {KIMI_TOKEN}"}


def test_the_token_goes_only_to_the_server_the_plugin_was_built_for(
    machine: dict[str, Any], server: _Server
) -> None:
    other = _Server()
    try:
        run_hook(
            machine,
            "user_prompt_submit.py",
            SYNAPSE_KIMI_TOKEN=KIMI_TOKEN,
            SYNAPSE_URL=other.url,
            SYNAPSE_INGEST_URL=other.url + "/ingest",
        )
        run_hook(
            machine,
            "stop.py",
            "--worker",
            SYNAPSE_KIMI_TOKEN=KIMI_TOKEN,
            SYNAPSE_URL=other.url,
            SYNAPSE_INGEST_URL=other.url + "/ingest",
        )
        assert other.requests == []
        assert server.paths("/context") and server.paths("/ingest")
    finally:
        other.httpd.shutdown()
        other.httpd.server_close()


# ---------------------------------------------------------------------------
# The first-prompt board
# ---------------------------------------------------------------------------


def test_the_board_comes_with_the_first_prompt_only(
    machine: dict[str, Any], server: _Server
) -> None:
    first = run_hook(machine, "user_prompt_submit.py", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN)
    second = run_hook(machine, "user_prompt_submit.py", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN)
    assert BOARD in first and BOARD not in second
    for out in (first, second):
        assert "mcp__synapse__recall" in out
        assert "remember" not in out and "About to say" not in out
    assert len(server.paths("/context")) == 1
    asked = server.paths("/context")[0][1]
    assert "parts=board%2Cpreferences" in asked and SESSION in asked
    # a compaction takes the board out of the context: it comes back once
    run_hook(machine, "post_compact.py", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN)
    assert BOARD in run_hook(machine, "user_prompt_submit.py", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN)
    assert BOARD not in run_hook(machine, "user_prompt_submit.py", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN)


def test_a_server_that_is_down_is_asked_again_a_few_times_then_left(
    machine: dict[str, Any], server: _Server
) -> None:
    server.httpd.shutdown()
    server.httpd.server_close()
    for _ in range(5):
        out = run_hook(machine, "user_prompt_submit.py", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN)
        assert BOARD not in out and "mcp__synapse__recall" in out
    marker = next((machine["kimi_home"] / "synapse" / "board").iterdir())
    assert marker.read_text(encoding="utf-8") == "3"


# ---------------------------------------------------------------------------
# The upload
# ---------------------------------------------------------------------------


def test_a_finished_turn_is_uploaded_once_as_kimi_code(
    machine: dict[str, Any], server: _Server
) -> None:
    run_hook(machine, "stop.py", "--worker", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN)
    (sent,) = server.paths("/ingest")
    body = sent[3]
    assert body["format"] == "messages" and body["client"] == "kimi_code"
    assert body["session_id"] == SESSION and body["model"] == "k3.1-pro"
    assert [r["role"] for r in body["records"]] == ["user", "assistant", "tool", "assistant"]
    text = json.dumps(body)
    assert "PRIVATE-THINKING" not in text and "SECRETDATE" not in text
    # the same log again: nothing new to send
    run_hook(machine, "stop.py", "--worker", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN)
    assert len(server.paths("/ingest")) == 1
    # a second turn: only that turn's rows are new
    machine["wire"].write_text("\n".join(wire_lines(second_turn=True)) + "\n", encoding="utf-8")
    run_hook(machine, "stop.py", "--worker", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN)
    assert len(server.paths("/ingest")) == 2
    new_ids = [r.get("id") for r in server.paths("/ingest")[1][3]["records"]]
    assert "msg_2" in new_ids and "step-3" in new_ids


def test_upload_can_be_switched_off(machine: dict[str, Any], server: _Server) -> None:
    run_hook(machine, "stop.py", "--worker", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN, SYNAPSE_INGEST="0")
    assert server.requests == []


def test_the_stop_hook_returns_at_once_and_its_worker_uploads(
    machine: dict[str, Any], server: _Server
) -> None:
    import time

    assert run_hook(machine, "stop.py", SYNAPSE_KIMI_TOKEN=KIMI_TOKEN) == ""
    deadline = time.monotonic() + 20
    while not server.paths("/ingest") and time.monotonic() < deadline:
        time.sleep(0.1)
    assert len(server.paths("/ingest")) == 1
