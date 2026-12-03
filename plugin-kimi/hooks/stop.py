#!/usr/bin/env python3
"""Stop: upload the session's finished turns to Synapse.

Kimi waits for a ``Stop`` hook, so the hook only starts a detached worker (this file
with ``--worker``) and returns. The worker reads the session's wire log (wire.py),
turns it into ``messages`` records and hands them to the core's
``turn_upload.TurnUploader``, which sends each finished turn once (a ledger on disk,
by row id), refuses a session in private mode, and queues what fails in an outbox that
the next run drains. Nothing here posts to the ingest route itself.

Turns go up with the Kimi device token only (common.py) and the ``client`` label
``kimi_code``; the server stamps them with the device that token belongs to.

Fail-open: prints nothing, exits 0. ``SYNAPSE_INGEST=0`` turns the upload off.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

#: Seconds per request in the worker (nothing waits for it).
UPLOAD_TIMEOUT = 20.0
#: The log's last lines of a turn are written as the hook fires: the worker waits this
#: long, and once more when the last turn does not read as finished yet.
SETTLE_SECONDS = 0.5


def spawn(event: dict[str, Any]) -> None:
    """Start the worker in a session of its own (Kimi ends a hook's process group at
    its timeout) and hand it the event on stdin."""
    worker = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    assert worker.stdin is not None
    worker.stdin.write(json.dumps(event).encode("utf-8"))
    worker.stdin.close()


def upload(event: dict[str, Any], conf: common.Settings, *, settle: float = SETTLE_SECONDS) -> bool:
    """Upload what ``event``'s session has finished. True when a batch reached the
    server."""
    import wire
    from synapse_client import messages, project
    from synapse_client.outbox import Outbox
    from synapse_client.shipped import Ledger
    from synapse_client.turn_upload import TurnUploader
    from synapse_client.upload import Uploader

    session_id = event.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        return False
    cwd = event.get("cwd")
    cwd = cwd if isinstance(cwd, str) and cwd else None
    home = Path(conf.home)
    uploader = Uploader(
        common.client(conf), Outbox(home / "outbox", log=common.log), log=common.log
    )
    uploader.drain(UPLOAD_TIMEOUT)
    turns = TurnUploader(
        uploader,
        client=common.CLIENT,
        source="kimi-stop-hook",
        # No look-back: every finished turn not shipped yet goes, the ledger says which.
        ledger=Ledger(home / "shipped", log=common.log),
    )
    records: list[dict[str, Any]] = []
    model = None
    for _ in range(2):
        time.sleep(settle)
        records, model = wire.read(common.kimi_home(), session_id)
        cut = messages.turns(records)
        if cut and messages.complete(cut[-1]):
            break
    if not records:
        common.log(f"stop: no wire log found for session {session_id}")
        return False
    return turns.upload(
        records,
        session_id,
        timeout=UPLOAD_TIMEOUT,
        project=project.project_label(cwd),
        cwd=cwd,
        model=model,
        finished=True,
    )


def main(argv: list[str]) -> int:
    try:
        conf = common.settings()
        if conf is None or conf.flag("SYNAPSE_INGEST", "1") == "0":
            return 0
        event = common.read_event()
        if "--worker" in argv:
            upload(event, conf)
        elif event.get("session_id"):
            spawn(event)
    except Exception as err:
        common.log(f"stop failed: {type(err).__name__}: {str(err)[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
