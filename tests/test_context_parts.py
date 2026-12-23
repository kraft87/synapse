"""What a ``GET /context`` reply holds (mcp_server/board.py): the parts a request names.

The board comes as ``text``. A client that names the ``preferences`` part gets it as an
empty string: the block was removed, and the key keeps the client from reading
``/preferences/top`` and rendering the block itself. A client from before the parameter
sends none and gets the board alone, as it always did.

No database: the board's builder is replaced, so these are the route's own rules. What
it renders is in tests/test_board.py.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastmcp import FastMCP
from starlette.testclient import TestClient

from ingestion.surfaces import FULL_TRUST, UNKNOWN_SURFACE
from mcp_server import board, board_serves

_TOKEN = "test-parts-token"
_AUTH = {"Authorization": f"Bearer {_TOKEN}"}
_BOARD = "[Synapse board]\n3 episodes"


@pytest.mark.parametrize(
    ("raw", "parts"),
    [
        (None, {"board"}),  # a client from before the parameter
        ("board", {"board"}),
        ("preferences", {"preferences"}),
        ("board,preferences", {"board", "preferences"}),
        (" preferences , board ", {"board", "preferences"}),
        ("board,later", {"board"}),  # a name this server does not know is not an error
        ("later", set()),
        ("", set()),
    ],
)
def test_the_parts_a_request_asks_for(raw, parts):
    assert board.wanted_parts(raw) == parts


class _Built:
    """A stand-in for the board's builder, recording what it was asked, and the serves."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.boards: list[tuple[Any, ...]] = []
        self.board_error: Exception | None = None
        self.served: list[board_serves.Serve] = []
        monkeypatch.setattr(board, "build_board", self._board)
        monkeypatch.setattr(board_serves, "record", self._record)

    def _board(self, db_url, project, surface, trust, notice) -> dict[str, Any]:
        self.boards.append((project, trust))
        if self.board_error is not None:
            raise self.board_error
        # The two id lists are the server's own (popped before the reply).
        return {
            "status": "ok",
            "trust": trust.reported,
            "text": _BOARD,
            "note_ids": [2, 1],
            "shown_note_ids": [1, 2],
        }

    def _record(self, db_url, serve) -> None:
        self.served.append(serve)


@pytest.fixture()
def built(monkeypatch) -> _Built:
    return _Built(monkeypatch)


def _client(resolve_trust=None) -> TestClient:
    def authorized(request):
        return request.headers.get("authorization", "") == f"Bearer {_TOKEN}"

    app = FastMCP("test-parts")
    board.register(app, "postgresql://unused", authorized, resolve_trust=resolve_trust)
    return TestClient(app.http_app())


def test_without_the_parameter_the_reply_is_the_board_alone(built):
    with _client() as client:
        body = client.get("/context?project=alpha", headers=_AUTH).json()
    assert body == {"status": "ok", "trust": "restricted", "text": _BOARD}
    assert built.boards == [("alpha", UNKNOWN_SURFACE)]


def test_the_board_comes_with_an_empty_preferences_part(built):
    with _client(lambda _request: FULL_TRUST) as client:
        body = client.get("/context?project=alpha&parts=board,preferences", headers=_AUTH).json()
    assert body == {"status": "ok", "trust": "full", "text": _BOARD, "preferences": ""}
    # Built for the verdict the credential resolved to.
    assert built.boards == [("alpha", FULL_TRUST)]


def test_the_preferences_alone_are_empty_and_build_no_board(built):
    with _client() as client:
        body = client.get("/context?parts=preferences", headers=_AUTH).json()
    assert body == {"status": "ok", "trust": "restricted", "preferences": ""}
    assert built.boards == []


def test_no_known_part_builds_nothing(built):
    with _client() as client:
        body = client.get("/context?parts=later", headers=_AUTH).json()
    assert body == {"status": "ok", "trust": "restricted"}
    assert built.boards == []


def test_a_board_that_cannot_be_built_is_an_error_whatever_else_was_asked(built):
    built.board_error = RuntimeError("no such table")
    with _client() as client:
        reply = client.get("/context?parts=board,preferences", headers=_AUTH)
    assert reply.status_code == 500


def test_no_part_is_served_without_the_token(built):
    with _client() as client:
        assert client.get("/context?parts=preferences").status_code == 401
    assert built.boards == []
    assert built.served == []


# ---------------------------------------------------------------------------
# What each reply showed is recorded (schema 071, mcp_server/board_serves.py)
# ---------------------------------------------------------------------------


def test_a_reply_is_recorded_with_its_ids_in_shown_order(built):
    url = "/context?project=alpha&parts=board,preferences&session=sess-1"
    headers = {**_AUTH, "User-Agent": "synapse-client/0.24.21 claude-code"}
    with _client(lambda _request: FULL_TRUST) as client:
        body = client.get(url, headers=headers).json()
    # The reply is what it was: no id list reaches the client.
    assert body == {"status": "ok", "trust": "full", "text": _BOARD, "preferences": ""}
    (serve,) = built.served
    assert (serve.session_id, serve.project, serve.trust) == ("sess-1", "alpha", FULL_TRUST)
    assert serve.parts == ["board"]  # the empty preferences part is not a serve
    assert (serve.note_ids, serve.event_ids, serve.pref_ids) == ([1, 2], [], [])
    assert (serve.board_text, serve.prefs_text, serve.notes_dropped) == (_BOARD, None, 0)
    assert serve.client == "synapse-client/0.24.21 claude-code"
    assert serve.ms_build is not None and serve.ms_build >= 0


@pytest.mark.parametrize(
    "query",
    ["", "&session=", "&session=" + "x" * 201, "&session=a%0Ab"],
    ids=["absent", "empty", "too-long", "control-char"],
)
def test_a_serve_without_a_usable_session_id_is_recorded_without_one(built, query):
    with _client() as client:
        assert client.get(f"/context?project=alpha{query}", headers=_AUTH).status_code == 200
    (serve,) = built.served
    assert serve.session_id is None and serve.parts == ["board"]


@pytest.mark.parametrize(
    ("query", "error"),
    [
        ("?parts=later", None),
        ("?parts=preferences&session=s", None),
        ("?parts=board", RuntimeError("no such table")),
    ],
    ids=["nothing-built", "preferences-alone", "board-failed"],
)
def test_no_reply_that_served_nothing_is_recorded(built, query, error):
    built.board_error = error
    with _client() as client:
        client.get(f"/context{query}", headers=_AUTH)
    assert built.served == []
