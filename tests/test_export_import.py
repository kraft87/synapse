"""``synapse import claude-ai`` and ``synapse import chatgpt``: a data export's
conversations (plugin/synapse_client/exports.py, plugin/scripts/import_export.py) and
the ``/ingest`` formats that take them (mcp_server/ingest_route.py).

The fake server cuts each body with the parsers the route and the server-side backfills
use, so what the command imports is compared with the backfill's own span ids.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import urllib.error
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from ingestion.claude_ai_client import ClaudeAIParser
from ingestion.claude_ai_client import parse_export as backfill_claude
from ingestion.openai_client import OpenAIChatParser
from ingestion.openai_client import parse_export as backfill_chatgpt
from tests.helpers.client_core import PLUGIN, use_core

use_core()
from synapse_client import exports  # noqa: E402
from synapse_client.settings import Settings  # noqa: E402

# -- exports as the vendors write them -------------------------------------------------


def claude_convo(uuid: str, turns: int = 2, day: int = 1, **extra: Any) -> dict[str, Any]:
    messages = []
    for i in range(turns):
        stamp = f"2026-03-{day:02d}T10:{i:02d}"
        messages.append(
            {
                "uuid": f"{uuid}-h{i}",
                "sender": "human",
                "text": f"question {i} of {uuid}",
                "content": [{"type": "text", "text": f"question {i} of {uuid}"}],
                "created_at": f"{stamp}:00Z",
                "attachments": [{"file_name": "notes.txt", "extracted_content": "x" * 50}],
            }
        )
        messages.append(
            {
                "uuid": f"{uuid}-a{i}",
                "sender": "assistant",
                "text": f"answer {i} of {uuid}",
                "created_at": f"{stamp}:30Z",
            }
        )
    return {
        "uuid": uuid,
        "name": f"About {uuid}",
        "created_at": f"2026-03-{day:02d}T10:00:00Z",
        "updated_at": f"2026-03-{day:02d}T11:00:00Z",
        "chat_messages": messages,
        **extra,
    }


def chatgpt_convo(cid: str, turns: int = 2, at: float = 1_770_000_000.0, **extra: Any) -> dict:
    """A message tree: a root, then ``turns`` exchanges, and a reply that was
    regenerated (an abandoned sibling of the first answer)."""
    mapping: dict[str, Any] = {"root": {"id": "root", "message": None, "parent": None}}
    parent = "root"
    for i in range(turns):
        for role in ("user", "assistant"):
            nid = f"{cid}-{role[0]}{i}"
            mapping[nid] = {
                "id": nid,
                "parent": parent,
                "message": {
                    "id": nid,
                    "author": {"role": role},
                    "create_time": at + i * 60 + (role == "assistant"),
                    "content": {"content_type": "text", "parts": [f"{role} {i} of {cid}"]},
                    "metadata": {"model_slug": "gpt-x"},
                },
            }
            parent = nid
    mapping[f"{cid}-draft"] = {
        "id": f"{cid}-draft",
        "parent": f"{cid}-u0",
        "message": {
            "id": f"{cid}-draft",
            "author": {"role": "user"},
            "create_time": at,
            "content": {"content_type": "text", "parts": ["a reply that was replaced"]},
        },
    }
    return {
        "conversation_id": cid,
        "title": f"About {cid}",
        "create_time": at,
        "update_time": at + turns * 60,
        "current_node": parent,
        "mapping": mapping,
        **extra,
    }


def write(path: Path, conversations: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(conversations))
    return path


# -- reading an export -----------------------------------------------------------------


def test_a_claude_export_is_read_from_the_file_the_folder_and_the_zip(tmp_path: Path) -> None:
    convos = [claude_convo("c-new", 3, day=9), claude_convo("c-old", 1, day=2)]
    file = write(tmp_path / "export" / "conversations.json", convos)
    (tmp_path / "export" / "projects.json").write_text("[]")
    (tmp_path / "export" / "memories.json").write_text('[{"not": "read"}]')
    archive = tmp_path / "data-2026-03-10.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(file, "conversations.json")
        z.writestr("users.json", "[]")
    for path in (file, file.parent, archive):
        found, skipped = exports.read(path, exports.CLAUDE_AI)
        assert [(c.id, c.turns, c.title) for c in found] == [
            ("c-old", 1, "About c-old"),
            ("c-new", 3, "About c-new"),
        ]
        assert not skipped
        assert found[0].record == convos[1]  # the conversation as exported, whole
        assert found[0].last_at < found[1].last_at


def test_chatgpt_shards_are_all_read_and_temporary_chats_are_left_out(tmp_path: Path) -> None:
    write(tmp_path / "conversations-000.json", [chatgpt_convo("g1", 2)])
    write(
        tmp_path / "conversations-001.json",
        [
            chatgpt_convo("g2", 1, at=1_771_000_000.0),
            chatgpt_convo("g3", is_do_not_remember=True),
            chatgpt_convo("g1"),  # the same conversation in a second shard
        ],
    )
    write(tmp_path / "shared_conversations.json", [{"id": "not-read"}])
    found, skipped = exports.read(tmp_path, exports.CHATGPT)
    # The replaced reply is not on the branch the conversation ended on: not counted.
    assert [(c.id, c.turns) for c in found] == [("g1", 2), ("g2", 1)]
    assert skipped == {exports.TEMPORARY: 1, exports.REPEATED: 1}


def test_conversations_with_nothing_to_import_are_counted(tmp_path: Path) -> None:
    empty = claude_convo("c-empty", 0)
    no_id = claude_convo("x", 1)
    del no_id["uuid"]
    only_reply = claude_convo("c-reply", 1)
    only_reply["chat_messages"] = only_reply["chat_messages"][1:]
    file = write(tmp_path / "conversations.json", [empty, no_id, only_reply, "junk"])
    found, skipped = exports.read(file, exports.CLAUDE_AI)
    # A reply with no question before it is still a turn on the server: it is kept.
    assert [(c.id, c.turns) for c in found] == [("c-reply", 1)]
    assert skipped == {exports.NO_TURNS: 1, exports.NO_ID: 1}


def test_the_other_vendor_s_export_is_named(tmp_path: Path) -> None:
    claude = write(tmp_path / "a" / "conversations.json", [claude_convo("c1")])
    chatgpt = write(tmp_path / "b" / "conversations.json", [chatgpt_convo("g1")])
    with pytest.raises(exports.NotAnExport, match="synapse import chatgpt"):
        exports.read(chatgpt, exports.CLAUDE_AI)
    with pytest.raises(exports.NotAnExport, match="synapse import claude-ai"):
        exports.read(claude, exports.CHATGPT)


def test_what_is_not_an_export(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        exports.read(tmp_path / "missing", exports.CLAUDE_AI)
    (tmp_path / "empty").mkdir()
    with pytest.raises(exports.NotAnExport, match=r"no conversations\.json"):
        exports.read(tmp_path / "empty", exports.CLAUDE_AI)
    not_a_list = tmp_path / "conversations.json"
    not_a_list.write_text('{"conversations": []}')
    with pytest.raises(exports.NotAnExport, match="not a list"):
        exports.read(not_a_list, exports.CLAUDE_AI)
    not_a_list.write_text("not json")
    with pytest.raises(exports.NotAnExport, match="not JSON"):
        exports.read(not_a_list, exports.CLAUDE_AI)


def test_batches_never_cut_a_conversation(tmp_path: Path) -> None:
    file = write(
        tmp_path / "conversations.json", [claude_convo(f"c{i}", 2, i + 1) for i in range(5)]
    )
    found, _ = exports.read(file, exports.CLAUDE_AI)
    by_count = exports.batches(found, max_conversations=2)
    assert [[c.id for c in b] for b in by_count] == [["c0", "c1"], ["c2", "c3"], ["c4"]]
    by_size = exports.batches(found, max_bytes=found[0].size + 1)
    assert [len(b) for b in by_size] == [1, 1, 1, 1, 1]  # each larger than what is left
    body = exports.payload(exports.CLAUDE_AI, by_count[0])
    assert body == {
        "format": "claude_ai",
        "source": "claude-ai-import",
        "records": [found[0].record, found[1].record],
    }


# -- the command -------------------------------------------------------------------------


class FakeServer:
    """The ingest route for the export formats: the backfills' parsers, and one episode
    per span id."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.spans: set[str] = set()
        self.bodies: list[dict[str, Any]] = []
        self.fail_after: int | None = None
        self.old = False

    def ingest(self, payload: Any, timeout: float = 30, **kw: Any) -> dict[str, Any]:
        from synapse_client import private

        private.check_payload(self.settings, payload, kw.get("sessions", ()))
        if self.old:
            detail = json.dumps({"status": "error", "detail": "unknown format 'claude_ai'"})
            raise urllib.error.HTTPError(
                "http://synapse.test/ingest", 400, "Bad Request", None, io.BytesIO(detail.encode())
            )
        if self.fail_after is not None and len(self.bodies) >= self.fail_after:
            raise KeyboardInterrupt
        self.bodies.append(dict(payload))
        parse = {
            "claude_ai": ClaudeAIParser.parse_conversation,
            "chatgpt": OpenAIChatParser.parse_conversation,
        }[payload["format"]]
        new = 0
        for convo in payload["records"]:
            for episode in parse(convo):
                if episode.span_id not in self.spans:
                    self.spans.add(episode.span_id)
                    new += 1
        return {"ingested": new}


@pytest.fixture()
def command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(PLUGIN / "scripts"))
    path = PLUGIN / "scripts" / "import_export.py"
    spec = importlib.util.spec_from_file_location("import_export_under_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = Settings.load(
        env={"SYNAPSE_URL": "http://synapse.test", "SYNAPSE_PRIVATE_DIR": str(tmp_path / "pd")},
        home=tmp_path / "synapse-home",
    )
    server = FakeServer(settings)
    monkeypatch.setattr(module.Settings, "load", classmethod(lambda cls: settings))
    monkeypatch.setattr(module, "Client", lambda _settings, _agent: server)
    return module, server


def test_a_claude_import_stores_the_backfill_s_turns_once(tmp_path, command, capsys) -> None:
    module, server = command
    file = write(
        tmp_path / "conversations.json",
        [claude_convo("c1", 2, day=1), claude_convo("c2", 3, day=2), claude_convo("c3", 0)],
    )
    assert module.main(["claude-ai", str(file), "--yes"]) == 0
    out = capsys.readouterr().out
    assert "2 conversation(s), about 5 turn(s)" in out
    assert "Done: 5 new turn(s) ingested from 2/2 conversation(s)." in out
    assert [body["format"] for body in server.bodies] == ["claude_ai"]
    # The same turns, under the same ids, as `python -m ingestion.claude_ai_backfill`.
    assert server.spans == {episode.span_id for episode in backfill_claude(file)}
    assert module.main(["claude-ai", str(file), "--yes"]) == 0
    assert "Done: 0 new turn(s)" in capsys.readouterr().out


def test_a_chatgpt_import_stores_the_backfill_s_turns_once(tmp_path, command, capsys) -> None:
    module, server = command
    write(tmp_path / "conversations-000.json", [chatgpt_convo("g1", 2)])
    write(
        tmp_path / "conversations-001.json",
        [chatgpt_convo("g2", 1), chatgpt_convo("g3", is_do_not_remember=True)],
    )
    assert module.main(["chatgpt", str(tmp_path), "--yes"]) == 0
    out = capsys.readouterr().out
    assert "2 conversation(s), about 3 turn(s)" in out
    assert "temporary chat" in out
    assert "Done: 3 new turn(s)" in out
    assert [body["format"] for body in server.bodies] == ["chatgpt"]
    sent = {record["conversation_id"] for body in server.bodies for record in body["records"]}
    assert sent == {"g1", "g2"}  # the temporary chat never leaves the machine
    backfilled, _ = backfill_chatgpt(tmp_path)
    assert server.spans == {episode.span_id for episode in backfilled}


def test_dry_run_and_declining_send_nothing(tmp_path, command, monkeypatch, capsys) -> None:
    module, server = command
    file = write(tmp_path / "conversations.json", [claude_convo("c1", 2)])
    assert module.main(["claude-ai", str(file), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "2 turn(s)  About c1" in out
    answers = iter(["", "", "n"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert module.main(["claude-ai", str(file)]) == 1
    assert "Nothing was sent" in capsys.readouterr().out
    assert server.bodies == []


def test_a_date_range_bounds_the_import(tmp_path, command, monkeypatch, capsys) -> None:
    module, server = command
    undated = claude_convo("c-undated", 1)
    for key in ("created_at", "updated_at"):
        del undated[key]
    for message in undated["chat_messages"]:
        del message["created_at"]
    file = write(
        tmp_path / "conversations.json",
        [claude_convo("c-old", 1, day=2), claude_convo("c-new", 1, day=20), undated],
    )
    answers = iter(["2026-03-10", "", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert module.main(["claude-ai", str(file)]) == 0
    out = capsys.readouterr().out
    assert "1 conversation(s) with no date are left out" in out
    assert "out of range     2 conversation(s)" in out
    assert [r["uuid"] for body in server.bodies for r in body["records"]] == ["c-new"]


def test_an_interrupted_import_resumes(tmp_path, command, monkeypatch, capsys) -> None:
    module, server = command
    monkeypatch.setattr(
        module.exports, "batches", lambda chosen: [[conversation] for conversation in chosen]
    )
    file = write(
        tmp_path / "conversations.json", [claude_convo(f"c{i}", 1, day=i + 1) for i in range(3)]
    )
    server.fail_after = 1
    assert module.main(["claude-ai", str(file), "--yes"]) == 130
    assert "re-run to resume" in capsys.readouterr().out
    assert len(server.spans) == 1
    server.fail_after = None
    assert module.main(["claude-ai", str(file), "--yes"]) == 0
    assert "Done: 2 new turn(s)" in capsys.readouterr().out
    assert len(server.spans) == 3


def test_a_server_from_before_the_formats_is_named(tmp_path, command, capsys) -> None:
    module, server = command
    server.old = True
    file = write(tmp_path / "conversations.json", [claude_convo("c1", 1)])
    assert module.main(["claude-ai", str(file), "--yes"]) == 1
    assert "Update the server" in capsys.readouterr().err


def test_a_private_marker_keeps_a_conversation_out(tmp_path, command, capsys) -> None:
    module, server = command
    (tmp_path / "pd").mkdir()
    (tmp_path / "pd" / "c1").write_text("")
    file = write(tmp_path / "conversations.json", [claude_convo("c1", 1)])
    assert module.main(["claude-ai", str(file), "--yes"]) == 0
    assert server.bodies == []
    assert "private" in capsys.readouterr().out


def test_bad_paths_send_nothing(tmp_path, command, capsys) -> None:
    module, server = command
    assert module.main(["claude-ai", str(tmp_path / "missing"), "--yes"]) == 1
    assert "no such file or folder" in capsys.readouterr().err
    chatgpt = write(tmp_path / "conversations.json", [chatgpt_convo("g1")])
    assert module.main(["claude-ai", str(chatgpt), "--yes"]) == 1
    assert "synapse import chatgpt" in capsys.readouterr().err
    assert module.main(["gemini", "x"]) == 2
    assert server.bodies == []


@pytest.mark.parametrize("name", ["claude-ai", "chatgpt"])
def test_the_exports_are_subcommands_of_import(monkeypatch, tmp_path, name) -> None:
    from tests.test_import_history import _isolated_plugin_env

    _isolated_plugin_env(monkeypatch, tmp_path)
    monkeypatch.syspath_prepend(str(PLUGIN / "scripts"))
    called: list[list[str]] = []
    fake = ModuleType("import_export")
    fake.main = lambda argv: called.append(argv) or 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "import_export", fake)
    spec = importlib.util.spec_from_file_location(
        "import_history_under_test", PLUGIN / "scripts" / "import_history.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main([name, "/x/export.zip", "--dry-run"]) == 0
    assert called == [[name, "/x/export.zip", "--dry-run"]]


# -- POST /ingest: the export formats, without a database --------------------------------


def _no_db() -> str:
    raise AssertionError("the request reached the database")


@pytest.fixture()
def ingest():
    from fastmcp import FastMCP
    from starlette.testclient import TestClient

    from mcp_server.ingest_route import register

    m = FastMCP("test-export-ingest")
    register(m, _no_db, lambda r: True)
    client = TestClient(m.http_app())
    return lambda body: client.post("/ingest", json=body)


@pytest.mark.parametrize(
    ("fmt", "parser", "convo"),
    [
        ("claude_ai", ClaudeAIParser, claude_convo("c1", 1)),
        ("chatgpt", OpenAIChatParser, chatgpt_convo("g1", 1)),
    ],
)
def test_an_export_format_reaches_its_backfill_parser(ingest, monkeypatch, fmt, parser, convo):
    seen: list[Any] = []

    def parse_conversation(record, *_args):
        seen.append(record)
        return []

    monkeypatch.setattr(parser, "parse_conversation", staticmethod(parse_conversation))
    # No client and no session_id: a body holds many conversations, each with its own id.
    r = ingest({"format": fmt, "source": "import", "records": [convo, "not a conversation"]})
    assert r.status_code == 200, r.text
    assert r.json() == {"status": "ok", "ingested": 0, "span_collisions": 0}
    assert seen == [convo]


def test_export_episodes_are_the_backfill_s() -> None:
    from mcp_server.ingest_route import _export_episodes

    claude, chatgpt = claude_convo("c1", 2), chatgpt_convo("g1", 2)
    got = _export_episodes("claude_ai", [claude], "import")
    assert [e.span_id for e in got] == ["claude_ai:c1:c1-a0", "claude_ai:c1:c1-a1"]
    assert {e.platform for e in got} == {"claude_ai"}
    got = _export_episodes("chatgpt", [chatgpt], "import")
    assert [e.span_id for e in got] == ["chatgpt:g1-a0", "chatgpt:g1-a1"]
    assert {e.platform for e in got} == {"chatgpt"}
