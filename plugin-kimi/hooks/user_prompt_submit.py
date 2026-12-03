#!/usr/bin/env python3
"""UserPromptSubmit: the recall reminder, and on a session's first prompt the board.

Kimi appends this hook's stdout to the model's context. Its ``SessionStart`` hook is
observation-only, so the session-start block (the board and the preferences) rides on
the first prompt instead: once per session, marked by a file under the plugin's state
dir. ``PostCompact`` removes the marker (post_compact.py), so the board comes back on
the first prompt after a compaction took it out of the context.

The wording is the core's (synapse_client.context). This client has no ``remember``
tool, so the reminder's sentence about it is left out.

Fail-open: no token, an unreachable server or any error prints less, never an error,
and the exit code is always 0 (2 would block the user's prompt).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
from synapse_client import context

#: Seconds for the one ``/context`` request; the manifest gives the hook 12.
BOARD_TIMEOUT = 6.0
#: A session's board is asked for at most this many times when no answer came.
BOARD_TRIES = 3
# Where the core's reminder turns to `remember`, which this client does not have.
_REMEMBER_SENTENCE = " About to say "


def nudge(conf: common.Settings) -> str:
    """The core's per-prompt lines, without the sentence about ``remember``."""
    text = context.prompt_nudge(conf, recall=common.RECALL_TOOL, remember="")
    head, sep, _ = text.partition(_REMEMBER_SENTENCE)
    return head if sep else text


def _tries(marker: Path) -> int | None:
    """How often the board was asked for without an answer; None once it was shown."""
    try:
        text = marker.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return 0
    except (OSError, ValueError):
        return None  # unreadable: do not ask again at every prompt
    return int(text) if text.isdigit() else None


def _mark(marker: Path, value: str) -> None:
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(value, encoding="utf-8")
    except OSError:
        pass


def board(conf: common.Settings, session_id: str, cwd: str | None) -> str:
    """The session-start block for a session not shown one yet, else ""."""
    if not session_id:
        return ""
    marker = common.session_file("board", session_id)
    tries = _tries(marker)
    if tries is None or tries >= BOARD_TRIES:
        return ""
    from synapse_client import project

    parts = context.server_parts(
        common.client(conf),
        project.project_label(cwd),
        conf,
        timeout=BOARD_TIMEOUT,
        session_id=session_id,
        # This client's credential is restricted on purpose; never tell its model to
        # sign the machine in.
        not_enrolled="",
        restricted="",
    )
    text = context.assemble(parts)
    _mark(marker, "shown" if text else str(tries + 1))
    return text


def main() -> int:
    try:
        conf = common.settings()
        if conf is None:
            return 0
        event = common.read_event()
        session_id = event.get("session_id")
        cwd = event.get("cwd")
        out = context.assemble(
            (
                board(
                    conf,
                    session_id if isinstance(session_id, str) else "",
                    cwd if isinstance(cwd, str) and cwd else None,
                ),
                nudge(conf),
            )
        )
        if out:
            sys.stdout.write(out + "\n")
    except Exception as err:
        common.log(f"user_prompt_submit failed: {type(err).__name__}: {str(err)[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
