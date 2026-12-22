"""Conversations of a vendor's data export, for ``synapse import claude-ai`` and
``synapse import chatgpt``.

claude.ai and ChatGPT both let a user download their history: a zip that holds the
conversations as JSON (``conversations.json``, or for newer ChatGPT exports the shards
``conversations-NNN.json``). This module finds those files, in the zip as downloaded, in
the folder it was extracted to, or as one file named directly, and says per conversation
whether it has anything to import. ``plugin/scripts/import_export.py`` asks and sends.

A conversation goes to the server as the export holds it, whole, in an ``/ingest`` body
of the export's own format (``Kind.format``). The server cuts it into turns with the
parser its backfill uses (ingestion/claude_ai_client.py, ingestion/openai_client.py), so
this module does not decide what a turn is or what its id is: a conversation imported
here and one backfilled on the server are the same turns under the same span ids. What
is read here is only what the summary and the date range need: the id, the title, the
last activity and a count of the user's messages with text. The count follows the server's rules
closely and is an estimate all the same.

Every other file of an export (projects, memories, users, shared conversations, the
files of a ChatGPT export) is not read.
"""

from __future__ import annotations

import json
import re
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

NO_ID = "no conversation id"
NO_TURNS = "no message with text"
TEMPORARY = "a temporary chat (do not remember)"
REPEATED = "the same conversation again"

_NAMES = re.compile(r"conversations(-\d+)?\.json")


class Kind(NamedTuple):
    """One vendor's export. ``name`` is the subcommand, ``format`` the ``/ingest`` format
    and the platform its turns are stored under, ``title`` how the vendor is written,
    ``marker`` the key every conversation of this export has and the other's has not."""

    name: str
    format: str
    title: str
    marker: str


CLAUDE_AI = "claude-ai"
CHATGPT = "chatgpt"
#: The subcommands: one per vendor whose export is read.
NAMES = (CLAUDE_AI, CHATGPT)


def by_name(name: str) -> Kind:
    """The export the subcommand ``name`` reads. RAISES KeyError for a name not in NAMES."""
    if name == CLAUDE_AI:
        return Kind(CLAUDE_AI, "claude_ai", "claude.ai", "chat_messages")
    if name == CHATGPT:
        return Kind(CHATGPT, "chatgpt", "ChatGPT", "mapping")
    raise KeyError(name)


class Conversation(NamedTuple):
    """One conversation of an export. ``last_at`` is its last activity in epoch seconds,
    0.0 when the export gives none; ``turns`` an estimate of the turns the server will
    cut; ``size`` the bytes it takes in a request; ``record`` the conversation itself."""

    id: str
    title: str
    last_at: float
    turns: int
    size: int
    record: dict[str, Any]


class NotAnExport(ValueError):
    """The path holds no conversations of the kind asked for. ``str(err)`` says why."""


# -- the files -----------------------------------------------------------------------


def _documents(path: Path) -> list[tuple[str, Callable[[], bytes]]]:
    """The conversation files at ``path``, each as its name and a reader: the file
    itself, the files of a folder, or those of a zip. ``conversations.json`` alone when
    it is there, else the shards in order. RAISES FileNotFoundError, NotAnExport,
    OSError and zipfile.BadZipFile."""
    if path.is_dir():
        found = sorted(p for p in path.iterdir() if p.is_file() and _NAMES.fullmatch(p.name))
        single = [p for p in found if p.name == "conversations.json"]
        return [(str(p), p.read_bytes) for p in single or found]
    if not path.is_file():
        raise FileNotFoundError(str(path))
    if not zipfile.is_zipfile(path):
        return [(str(path), path.read_bytes)]
    with zipfile.ZipFile(path) as archive:
        names = sorted(n for n in archive.namelist() if _NAMES.fullmatch(n.rsplit("/", 1)[-1]))
    whole = [n for n in names if n.rsplit("/", 1)[-1] == "conversations.json"]

    def member(name: str) -> Callable[[], bytes]:
        def read() -> bytes:
            with zipfile.ZipFile(path) as archive:
                return archive.read(name)

        return read

    return [(f"{path}:{name}", member(name)) for name in whole or names]


# -- one conversation ------------------------------------------------------------------


def _epoch(value: Any) -> float:
    """A timestamp of either export as epoch seconds: a number, or an ISO-8601 string.
    0.0 for anything else."""
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, int | float):
        return float(value) if value == value and value > 0 else 0.0
    if isinstance(value, str) and value.strip():
        try:
            return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).timestamp()
        except (ValueError, OverflowError, OSError):
            return 0.0
    return 0.0


def _claude_text(message: Mapping[str, Any]) -> bool:
    content = message.get("content")
    for block in content if isinstance(content, list) else ():
        if isinstance(block, dict) and block.get("type") == "text":
            if str(block.get("text") or "").strip():
                return True
    return bool(str(message.get("text") or "").strip())


def _claude(convo: Mapping[str, Any]) -> tuple[str, str, float, int]:
    messages = [m for m in convo.get("chat_messages") or [] if isinstance(m, dict)]
    spoken = [m for m in messages if _claude_text(m)]
    # An exchange opens at each message of the user's; replies with none before them are one.
    turns = sum(1 for m in spoken if m.get("sender") == "human") or min(len(spoken), 1)
    last = max([_epoch(convo.get("updated_at")), *(_epoch(m.get("created_at")) for m in messages)])
    sid = convo.get("uuid")
    return (
        sid if isinstance(sid, str) else "",
        str(convo.get("name") or "").strip(),
        last or _epoch(convo.get("created_at")),
        turns,
    )


def _chatgpt_text(message: Mapping[str, Any]) -> bool:
    content = message.get("content")
    if not isinstance(content, dict):
        return False
    if content.get("content_type") not in ("text", "multimodal_text"):
        return False
    parts = content.get("parts")
    return any(
        isinstance(part, dict) or (isinstance(part, str) and part.strip())
        for part in (parts if isinstance(parts, list) else ())
    )


def _chatgpt_branch(convo: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The messages of the branch the conversation ended on: ``current_node`` up to the
    root. Every message when that chain is not there."""
    mapping = convo.get("mapping")
    if not isinstance(mapping, dict):
        return []
    chain: list[dict[str, Any]] = []
    seen: set[Any] = set()
    node_id = convo.get("current_node")
    while isinstance(node_id, str) and node_id in mapping and node_id not in seen:
        seen.add(node_id)
        node = mapping[node_id]
        if not isinstance(node, dict):
            break
        if isinstance(node.get("message"), dict):
            chain.append(node["message"])
        node_id = node.get("parent")
    if chain:
        return chain
    return [
        n["message"]
        for n in mapping.values()
        if isinstance(n, dict) and isinstance(n.get("message"), dict)
    ]


def _chatgpt(convo: Mapping[str, Any]) -> tuple[str, str, float, int]:
    branch = _chatgpt_branch(convo)
    roles = [
        author.get("role") if isinstance(author := m.get("author"), dict) else None
        for m in branch
        if _chatgpt_text(m)
    ]
    turns = roles.count("user") or min(roles.count("assistant"), 1)
    last = max([_epoch(convo.get("update_time")), *(_epoch(m.get("create_time")) for m in branch)])
    sid = convo.get("conversation_id") or convo.get("id")
    return (
        str(sid) if sid else "",
        str(convo.get("title") or "").strip(),
        last or _epoch(convo.get("create_time")),
        turns,
    )


def _size(record: Any) -> int:
    return len(json.dumps(record, ensure_ascii=False, default=str).encode("utf-8", "replace"))


# -- an export -------------------------------------------------------------------------


def read(path: str | Path, kind: Kind) -> tuple[list[Conversation], Counter[str]]:
    """The conversations at ``path`` that have something to import, oldest first by last
    activity, and how many were left out, by reason. RAISES FileNotFoundError when the
    path is not there, NotAnExport when it holds no conversations of ``kind`` (no
    conversation file, a file that is not a list of conversations, or the other
    vendor's export), and OSError, zipfile.BadZipFile for a file that cannot be read."""
    path = Path(path)
    documents = _documents(path)
    if not documents:
        raise NotAnExport(
            f"no conversations.json in {path}: give the export's zip, the folder it was "
            "extracted to, or the conversations file"
        )
    other = by_name(CHATGPT if kind.name == CLAUDE_AI else CLAUDE_AI)
    summarize = _claude if kind.name == CLAUDE_AI else _chatgpt
    out: list[Conversation] = []
    skipped: Counter[str] = Counter()
    seen: set[str] = set()
    ours = theirs = 0
    for name, load in documents:
        try:
            data = json.loads(load())
        except ValueError as err:
            raise NotAnExport(f"{name} is not JSON ({err})") from None
        if not isinstance(data, list):
            raise NotAnExport(f"{name} is not a list of conversations")
        for convo in data:
            if not isinstance(convo, dict):
                continue
            ours += kind.marker in convo
            theirs += other.marker in convo and kind.marker not in convo
            if kind.name == CHATGPT and convo.get("is_do_not_remember"):
                skipped[TEMPORARY] += 1
                continue
            sid, title, last_at, turns = summarize(convo)
            if not sid:
                skipped[NO_ID] += 1
            elif sid in seen:
                skipped[REPEATED] += 1
            elif not turns:
                skipped[NO_TURNS] += 1
            else:
                seen.add(sid)
                out.append(Conversation(sid, title, last_at, turns, _size(convo), convo))
    if theirs and not ours:
        raise NotAnExport(
            f"{path} looks like a {other.title} export: use `synapse import {other.name}`"
        )
    out.sort(key=lambda c: c.last_at)
    return out, skipped


def batches(
    conversations: Sequence[Conversation],
    *,
    max_conversations: int = 20,
    max_bytes: int = 1_000_000,
) -> list[list[Conversation]]:
    """``conversations`` in upload batches of at most ``max_conversations`` and roughly
    ``max_bytes``. A conversation is never cut: the server reads it whole. One larger
    than ``max_bytes`` still goes, alone."""
    out: list[list[Conversation]] = []
    batch: list[Conversation] = []
    size = 0
    for conversation in conversations:
        if batch and (len(batch) >= max_conversations or size + conversation.size > max_bytes):
            out.append(batch)
            batch, size = [], 0
        batch.append(conversation)
        size += conversation.size
    if batch:
        out.append(batch)
    return out


def payload(kind: Kind, batch: Sequence[Conversation]) -> dict[str, Any]:
    """The ``/ingest`` body for ``batch``."""
    return {
        "format": kind.format,
        "source": f"{kind.name}-import",
        "records": [conversation.record for conversation in batch],
    }
