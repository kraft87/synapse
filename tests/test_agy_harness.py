"""Tests for the Antigravity (`agy`) harness adapter (`plugin/synapse_client/harnesses/agy/`)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "plugin"
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from synapse_client import __version__, harnesses  # noqa: E402
from synapse_client.harnesses.agy import hooks, mcp_bridge, transcript  # noqa: E402
from synapse_client.harnesses.agy import install as agy_install  # noqa: E402
from synapse_client.outbox import Outbox  # noqa: E402
from synapse_client.settings import Settings  # noqa: E402


def _make_settings(tmp_path: Path, **extra_env: str) -> Settings:
    home = tmp_path / "synapse-home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.json").write_text(
        json.dumps({"url": "http://synapse.test:8765", "token": "tok-test-123"}),
        encoding="utf-8",
    )
    env = {"HOME": str(tmp_path), "SYNAPSE_HOME": str(home), **extra_env}
    return Settings.load(env=env, home=home)


# ---------------------------------------------------------------------------
# Registry & Harness installer
# ---------------------------------------------------------------------------


def test_registry_includes_agy():
    by_name = {h.name: h for h in harnesses.registry()}
    assert "agy" in by_name
    agy = by_name["agy"]
    assert (agy.name, agy.label) == ("agy", "Antigravity")
    assert isinstance(agy, agy_install.AgyHarness)


def test_install_assembles_self_contained_plugin_and_excludes_hermes(tmp_path: Path):
    cfg_dir = tmp_path / "agy-config"
    cfg_dir.mkdir()
    harness = agy_install.AgyHarness(which=lambda _n: None, env={"AGY_CONFIG_DIR": str(cfg_dir)})

    assert harness.detect() is True
    assert harness.wired() is False
    assert harness.status() == "found, not wired"

    dry = harness.install("http://synapse.test:8765", dry_run=True)
    assert "would install plugin" in dry
    assert harness.wired() is False

    report = harness.install("http://synapse.test:8765")
    assert __version__ in report
    assert harness.wired() is True
    assert harness.status() == "wired"

    plugin_root = cfg_dir / "plugins" / "synapse"
    manifest = json.loads((plugin_root / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "synapse"
    assert manifest["version"] == __version__
    assert "disabled" not in manifest

    hooks_cfg = json.loads((plugin_root / "hooks.json").read_text(encoding="utf-8"))
    assert set(hooks_cfg["synapse"].keys()) >= {
        "enabled",
        "SessionStart",
        "PreInvocation",
        "PreToolUse",
        "PostToolUse",
        "Stop",
    }

    mcp_cfg = json.loads((plugin_root / "mcp_config.json").read_text(encoding="utf-8"))
    server = mcp_cfg["mcpServers"]["synapse"]
    assert "command" in server
    assert server["args"] == [(plugin_root / "scripts" / "mcp_bridge.py").resolve().as_posix()]
    assert "variables" not in server
    assert "tok-test" not in json.dumps(mcp_cfg)

    assert (plugin_root / "assets" / "logo.svg").is_file()
    assert (plugin_root / "rules" / "AGENTS.md").is_file()
    assert (plugin_root / "synapse_client" / "harnesses" / "agy" / "hooks.py").is_file()
    assert not (plugin_root / "synapse_client" / "harnesses" / "hermes").exists()


def test_install_enables_disabled_plugin_via_agy_cli(tmp_path: Path):
    cfg_dir = tmp_path / "agy-config"
    cfg_dir.mkdir()
    calls: list[list[str]] = []
    enabled_state = {"enabled": False}

    def fake_runner(cmd, **_kwargs):
        calls.append(list(cmd))
        if cmd[1:] == ["plugin", "list", "--json"]:
            out = json.dumps([{"name": "synapse", "enabled": enabled_state["enabled"]}])
            return subprocess.CompletedProcess(cmd, 0, out, "")
        if cmd[1:] == ["plugin", "enable", "synapse"]:
            enabled_state["enabled"] = True
            return subprocess.CompletedProcess(cmd, 0, "Enabled synapse\n", "")
        return subprocess.CompletedProcess(cmd, 1, "", "unexpected")

    harness = agy_install.AgyHarness(
        runner=fake_runner,
        which=lambda name: "/usr/bin/agy" if name == "agy" else None,
        env={"AGY_CONFIG_DIR": str(cfg_dir)},
    )
    report = harness.install("http://synapse.test:8765")
    assert "enabled" in report
    assert ["/usr/bin/agy", "plugin", "enable", "synapse"] in calls
    assert harness.status() == "wired"


def test_status_reports_disabled_plugin(tmp_path: Path):
    cfg_dir = tmp_path / "agy-config"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps({"plugins": {"synapse": {"enabled": False}}}), encoding="utf-8"
    )
    harness = agy_install.AgyHarness(which=lambda _n: None, env={"AGY_CONFIG_DIR": str(cfg_dir)})
    harness.install("http://synapse.test:8765")
    assert "disabled" in harness.status()
    assert "agy plugin enable synapse" in harness.status()


def test_update_skips_when_current_and_rebuilds_when_stale(tmp_path: Path):
    cfg_dir = tmp_path / "agy-config"
    cfg_dir.mkdir()
    harness = agy_install.AgyHarness(which=lambda _n: None, env={"AGY_CONFIG_DIR": str(cfg_dir)})
    assert harness.update() is None

    harness.install("http://synapse.test:8765")
    assert f"already at {__version__}" in (harness.update() or "")

    manifest_path = cfg_dir / "plugins" / "synapse" / "plugin.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["version"] = "0.19.5"
    manifest_path.write_text(json.dumps(data), encoding="utf-8")

    updated = harness.update() or ""
    assert f"updated to {__version__}" in updated
    assert agy_install.installed_version(cfg_dir) == __version__


# ---------------------------------------------------------------------------
# Transcript conversion
# ---------------------------------------------------------------------------


def test_convert_steps_maps_agy_transcript_to_messages_records():
    steps = [
        {
            "step_index": 0,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "created_at": "2026-12-11T13:00:00Z",
            "content": "<USER_REQUEST>\nWhy is synapse status missing agy?\n</USER_REQUEST>",
        },
        {
            "step_index": 1,
            "source": "SYSTEM_SDK",
            "type": "SYSTEM_MESSAGE",
            "content": "[Synapse] board",
        },
        {
            "step_index": 2,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4-neon-high",
            "thinking": "secret chain of thought",
            "tool_calls": [{"name": "read_file", "args": {"Path": '"/tmp/a.py"'}}],
            "content": "",
            "created_at": "2026-12-11T13:00:01Z",
        },
        {
            "step_index": 3,
            "source": "MODEL",
            "type": "GENERIC",
            "content": "file contents here",
            "created_at": "2026-12-11T13:00:02Z",
        },
        {
            "step_index": 4,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4-neon-high",
            "thinking": "more thought",
            "content": "Because it was not registered in harnesses.",
            "created_at": "2026-12-11T13:00:03Z",
        },
    ]
    records, model = transcript.convert_steps(steps, "conv-1")
    assert model == "gemini-4-neon-high"
    assert len(records) == 4
    assert records[0] == {
        "role": "user",
        "content": "Why is synapse status missing agy?",
        "id": "agy:conv-1:0",
        "ts": "2026-12-11T13:00:00Z",
    }
    assert records[1]["role"] == "assistant"
    assert records[1]["tool_calls"] == [{"name": "read_file", "arguments": {"Path": "/tmp/a.py"}}]
    assert "secret chain of thought" not in json.dumps(records)
    assert records[2]["role"] == "tool"
    assert records[2]["content"] == "file contents here"
    assert records[3]["role"] == "assistant"
    assert records[3]["content"] == "Because it was not registered in harnesses."


def test_read_transcript_ignores_truncated_trailing_line(tmp_path: Path):
    path = tmp_path / "transcript.jsonl"
    valid = json.dumps(
        {"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "hi"}
    )
    path.write_text(valid + "\n" + '{"step_index": 1, "incomplete', encoding="utf-8")
    records, _ = transcript.read_transcript(path, "cid-1")
    assert len(records) == 1
    assert records[0]["content"] == "hi"


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------


def test_pre_tool_use_injects_session_fields():
    recall = hooks.build_pre_tool_use(
        {
            "conversationId": "conv-abc",
            "toolCall": {"name": "mcp_synapse_recall", "args": {"query": "kobo"}},
        }
    )
    assert recall == {"decision": "allow", "overwrite": {"self_session": "conv-abc"}}

    remember = hooks.build_pre_tool_use(
        {
            "conversationId": "conv-abc",
            "toolCall": {"name": "synapse__remember", "args": {"content": "note"}},
        }
    )
    assert remember == {"decision": "allow", "overwrite": {"session_id": "conv-abc"}}

    existing = hooks.build_pre_tool_use(
        {
            "conversationId": "conv-abc",
            "toolCall": {
                "name": "synapse__recall",
                "args": {"query": "x", "self_session": "explicit"},
            },
        }
    )
    assert existing == {"decision": "allow"}

    other = hooks.build_pre_tool_use(
        {"conversationId": "conv-abc", "toolCall": {"name": "run_command", "args": {}}}
    )
    assert other == {}


def test_pre_invocation_dedups_per_prompt_and_delivers_feedback_nudge(tmp_path: Path):
    settings = _make_settings(tmp_path, SYNAPSE_RECALL_FEEDBACK_NUDGE="1")
    payload = {
        "conversationId": "conv-1",
        "lastUserInput": "what happened yesterday?",
        "invocationNum": 1,
    }
    first = hooks.build_pre_invocation(payload, settings, now=1700000000.0)
    assert "injectSteps" in first
    assert "synapse recall" in first["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Same prompt, second tool loop step -> deduplicated
    second = hooks.build_pre_invocation({**payload, "invocationNum": 2}, settings, now=1700000001.0)
    assert second == {}

    # PostToolUse arms feedback -> next PreInvocation delivers feedback nudge
    hooks.handle_post_tool_use(
        {"conversationId": "conv-1", "toolCall": {"name": "synapse__recall", "args": {}}},
        settings,
    )
    third = hooks.build_pre_invocation({**payload, "invocationNum": 3}, settings, now=1700000002.0)
    assert "recall_feedback" in third["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Next prompt fires recall nudge again
    fourth = hooks.build_pre_invocation(
        {**payload, "lastUserInput": "new prompt", "invocationNum": 4}, settings, now=1700000003.0
    )
    assert "synapse recall" in fourth["injectSteps"][0]["systemMessage"]["systemMessage"]


def test_session_start_renders_board_and_preferences(tmp_path: Path):
    settings = _make_settings(tmp_path)

    class _FakeClient:
        def context(self, project=None, timeout=10, *, parts=(), session=None):
            return {
                "status": "ok",
                "text": "[Synapse board — project: synapse]",
                "preferences": "[Synapse preferences]\n  - (rule) terse",
            }

    out = hooks.build_session_start(
        {"conversationId": "conv-1", "cwd": str(tmp_path / "synapse")},
        settings,
        client=_FakeClient(),
        box=Outbox(tmp_path / "outbox"),
    )
    text = out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "[Synapse preferences]" in text
    assert "[Synapse board — project: synapse]" in text


def test_upload_session_ships_turns_once_and_respects_private_mode(tmp_path: Path):
    settings = _make_settings(tmp_path)
    tpath = tmp_path / "brain" / "conv-42" / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)
    lines = [
        {
            "step_index": 0,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "content": "<USER_REQUEST>hello</USER_REQUEST>",
        },
        {
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4",
            "content": "world",
        },
    ]
    tpath.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    posted: list[dict[str, Any]] = []

    class _FakeClient:
        def __init__(self, s):
            self.settings = s

        def ingest(self, payload, timeout=30, **_kw):
            posted.append(dict(payload))
            return {"ingested": 1}

    payload = {"conversationId": "conv-42", "transcriptPath": str(tpath), "cwd": "/work/synapse"}
    assert hooks.upload_session(payload, settings, client=_FakeClient(settings), settle=0) is True
    assert len(posted) == 1
    assert posted[0]["format"] == "messages"
    assert posted[0]["client"] == "antigravity"
    assert posted[0]["session_id"] == "conv-42"
    assert posted[0]["project"] == "synapse"
    assert posted[0]["model"] == "gemini-4"

    # Second run ships nothing (ledger deduplicates)
    assert hooks.upload_session(payload, settings, client=_FakeClient(settings), settle=0) is False
    assert len(posted) == 1

    # Private session is refused
    priv_dir = settings.private_dir
    priv_dir.mkdir(parents=True, exist_ok=True)
    (priv_dir / "conv-priv").write_text(str(time.time()), encoding="utf-8")
    priv_path = tmp_path / "brain" / "conv-priv" / ".system_generated" / "logs" / "transcript.jsonl"
    priv_path.parent.mkdir(parents=True)
    priv_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    assert (
        hooks.upload_session(
            {"conversationId": "conv-priv", "transcriptPath": str(priv_path)},
            settings,
            client=_FakeClient(settings),
            settle=0,
        )
        is False
    )
    assert len(posted) == 1


# ---------------------------------------------------------------------------
# MCP stdio bridge
# ---------------------------------------------------------------------------


def test_mcp_bridge_handles_ping_notifications_and_fallbacks(tmp_path: Path):
    empty_home = tmp_path / "empty-home"
    empty_home.mkdir()
    unconfigured = Settings.load(env={"HOME": str(tmp_path)}, home=empty_home)

    # Notification produces no reply
    reply, _ = mcp_bridge.handle_message(
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        load_settings=lambda: unconfigured,
    )
    assert reply is None

    # Ping succeeds
    reply, _ = mcp_bridge.handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        load_settings=lambda: unconfigured,
    )
    assert reply == {"jsonrpc": "2.0", "id": 1, "result": {}}

    # Initialize falls back cleanly when unconfigured
    reply, proto = mcp_bridge.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        },
        load_settings=lambda: unconfigured,
    )
    assert proto == "2025-06-18"
    assert reply is not None
    assert reply["result"]["serverInfo"]["name"] == "synapse"

    # tools/list falls back to snapshot schemas
    reply, _ = mcp_bridge.handle_message(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        load_settings=lambda: unconfigured,
    )
    assert reply is not None
    names = {t["name"] for t in reply["result"]["tools"]}
    assert "recall" in names and "remember" in names

    # tools/call reports helpful error when unconfigured
    reply, _ = mcp_bridge.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "recall", "arguments": {}},
        },
        load_settings=lambda: unconfigured,
    )
    assert reply is not None
    assert reply["result"]["isError"] is True
    assert "synapse login" in reply["result"]["content"][0]["text"]


def test_assembled_plugin_wrappers_execute_and_validate(tmp_path: Path):
    cfg_dir = tmp_path / "agy-config"
    cfg_dir.mkdir()
    harness = agy_install.AgyHarness(which=lambda _n: None, env={"AGY_CONFIG_DIR": str(cfg_dir)})
    harness.install("http://synapse.test:8765")
    plugin_root = cfg_dir / "plugins" / "synapse"

    # Run the generated pre_tool_use.py wrapper as a real subprocess
    proc = subprocess.run(
        [sys.executable, str(plugin_root / "scripts" / "pre_tool_use.py")],
        input=json.dumps(
            {
                "conversationId": "conv-sub",
                "toolCall": {"name": "synapse__recall", "args": {"query": "test"}},
            }
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == {
        "decision": "allow",
        "overwrite": {"self_session": "conv-sub"},
    }

    # If `agy` is installed on this host, validate the assembled plugin strictly
    if shutil.which("agy"):
        val = subprocess.run(
            ["agy", "plugin", "validate", "--strict", str(plugin_root)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert val.returncode == 0, f"agy plugin validate failed:\n{val.stdout}\n{val.stderr}"
