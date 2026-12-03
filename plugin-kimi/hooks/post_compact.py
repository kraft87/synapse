#!/usr/bin/env python3
"""PostCompact: a compaction took the board out of the context, so forget that this
session was shown one. The next prompt brings it back (user_prompt_submit.py).
Observation-only and fail-open: prints nothing, exits 0."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common


def main() -> int:
    try:
        session_id = common.read_event().get("session_id")
        if isinstance(session_id, str) and session_id:
            common.session_file("board", session_id).unlink(missing_ok=True)
    except Exception as err:
        common.log(f"post_compact failed: {type(err).__name__}: {str(err)[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
