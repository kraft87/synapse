#!/usr/bin/env python3
# mypy: ignore-errors
"""synapse import claude-ai | chatgpt: import a data export's conversations into Synapse.

    synapse import claude-ai PATH             # interactive: optional date range, summary, y/N
    synapse import chatgpt PATH --yes         # scripted: no prompts, import everything
    synapse import claude-ai PATH --dry-run   # the summary and one line per conversation

PATH is the export as downloaded (the zip), the folder it was extracted to, or the
conversations file itself (``conversations.json``; a newer ChatGPT export holds shards,
``conversations-NNN.json``, and all of them are read). Nothing else in the export is
read: projects, memories, users and attached files are not imported.

Each conversation is sent whole to the ``/ingest`` route, in the export's own format
(synapse_client/exports.py), and the server cuts it into turns with the parser its
server-side backfill uses. A turn already in Synapse, from an earlier import or from
that backfill, is the same span id and is skipped: interrupting and re-running is safe.
A ChatGPT temporary chat (do not remember) is not sent. Of an attachment only the file
name is stored, and tool calls are not: the exports hold the text of each turn.

Each imported turn runs KG extraction on the server's LLM, so the interactive run asks
for an optional date range (by each conversation's last activity) and for a confirmation
before anything is sent. The settings (URL, token) are the client's:
~/.synapse/config.json and the environment.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from import_hermes import _day, _short, prompt_date_range
from synapse_client import __version__, exports, private
from synapse_client.api import Client
from synapse_client.settings import Settings

#: Seconds per ingest request: a batch is up to twenty conversations of any length.
TIMEOUT = 180.0


class ServerTooOld(Exception):
    """The server answered that it does not know the export's format."""


def _when(conversation: exports.Conversation) -> str:
    return _day(conversation.last_at) if conversation.last_at else "no date   "


def narrow(conversations: list[exports.Conversation]) -> list[exports.Conversation]:
    """Ask for an optional date range and filter by it. A conversation with no date is
    kept only when no range is given."""
    dated = [c for c in conversations if c.last_at]
    kept = prompt_date_range(dated)
    if kept is dated:
        return conversations
    undated = len(conversations) - len(dated)
    if undated:
        print(f"  {undated} conversation(s) with no date are left out of a date range.")
        print()
    return kept


def send(client: Client, kind: exports.Kind, batch: list[exports.Conversation]) -> int:
    """POST one batch; returns how many turns the server took as new. RAISES
    ServerTooOld, private.PrivateSession, and what a failed request raises."""
    try:
        reply = client.ingest(
            exports.payload(kind, batch), timeout=TIMEOUT, sessions=[c.id for c in batch]
        )
    except urllib.error.HTTPError as err:
        if err.code == 400:
            try:
                detail = err.read().decode("utf-8", "replace")
            except Exception:
                detail = ""
            if "unknown format" in detail:
                raise ServerTooOld from None
        raise
    try:
        return int(reply.get("ingested", 0))
    except (AttributeError, TypeError, ValueError):
        return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in exports.NAMES:
        names = " | ".join(exports.NAMES)
        print(f"usage: synapse import {{{names}}} PATH [--yes] [--dry-run]", file=sys.stderr)
        return 2
    kind = exports.by_name(argv[0])
    program = f"synapse import {kind.name}"
    ap = argparse.ArgumentParser(
        prog=program,
        description=f"Import the conversations of a {kind.title} data export into Synapse "
        "(the server-side backfill's parser and span ids; re-runs are safe).",
    )
    ap.add_argument(
        "path",
        metavar="PATH",
        help="the export's zip, the folder it was extracted to, or its conversations file",
    )
    ap.add_argument("--yes", "-y", action="store_true", help="skip the prompts")
    ap.add_argument(
        "--dry-run", action="store_true", help="show what would be imported; send nothing"
    )
    args = ap.parse_args(argv[1:])

    path = os.path.expanduser(args.path)
    try:
        conversations, skipped = exports.read(path, kind)
    except FileNotFoundError:
        print(f"{program}: no such file or folder: {path}", file=sys.stderr)
        return 1
    except exports.NotAnExport as err:
        print(f"{program}: {err}. Nothing was sent.", file=sys.stderr)
        return 1
    except (OSError, zipfile.BadZipFile) as err:
        print(f"{program}: could not read {path} ({err}). Nothing was sent.", file=sys.stderr)
        return 1
    found = len(conversations) + sum(skipped.values())
    if not conversations:
        print(f"No conversation to import in {path} ({found} found).")
        for reason, n in skipped.most_common():
            print(f"  {n:>4}  {reason}")
        return 0

    chosen = conversations
    if not args.yes and not args.dry_run:
        chosen = narrow(conversations)
        if not chosen:
            print("No conversations in that date range. Nothing to import.")
            return 0

    settings = Settings.load()
    turns = sum(c.turns for c in chosen)
    token = "configured" if settings.token else "none"
    print(f"{kind.title} export {path}: {found} conversation(s)")
    print(f"  to import        {len(chosen)} conversation(s), about {turns} turn(s)")
    if len(chosen) < len(conversations):
        print(f"  out of range     {len(conversations) - len(chosen)} conversation(s)")
    if skipped:
        print(f"  skipped          {sum(skipped.values())} conversation(s):")
        for reason, n in skipped.most_common():
            print(f"    {n:>4}  {reason}")
    print(f"  target           {settings.ingest_url} (auth token: {token})")
    print()
    if args.dry_run:
        for c in chosen:
            print(f"  {_when(c)}  {_short(c.id):<24}  {c.turns:>4} turn(s)  {c.title[:60]}")
        return 0
    print("Importing runs KG extraction on the server's configured LLM for every NEW")
    print("turn. That consumes subscription usage or API credits, roughly in proportion")
    print("to the turn count above. Turns already in Synapse (from an earlier import or")
    print("a server-side backfill) are skipped by the server, so interrupting with Ctrl-C")
    print("and re-running is safe: the import resumes where it left off.")
    print()
    if not args.yes:
        try:
            answer = input("Proceed? [y/N] ")
        except EOFError:
            print("No interactive terminal for the confirmation. Re-run with --yes.")
            return 1
        if answer.strip().lower() not in ("y", "yes"):
            print("Aborted. Nothing was sent.")
            return 1

    client = Client(settings, f"synapse-client/{__version__} {kind.name}-import")
    try:
        return _ship(client, kind, chosen)
    except KeyboardInterrupt:
        print("\nInterrupted. Turns already sent are kept (dedup by span_id): re-run to resume.")
        return 130
    except ServerTooOld:
        print(
            f"{program}: the server does not take {kind.title} exports yet. Update the "
            "server, then run this again. Nothing was imported.",
            file=sys.stderr,
        )
        return 1


def _ship(client: Client, kind: exports.Kind, chosen: list[exports.Conversation]) -> int:
    groups = exports.batches(chosen)
    ok = failed = refused = ingested_total = done = 0
    for group in groups:
        done += len(group)
        label = f"[{done}/{len(chosen)}] {len(group)} conversation(s)"
        try:
            n = send(client, kind, group)
        except private.PrivateSession:
            refused += len(group)
            print(f"{label} -> skipped (private mode)", flush=True)
            continue
        except ServerTooOld:
            raise
        except Exception as err:
            failed += len(group)
            print(f"{label} -> FAILED ({type(err).__name__}: {str(err)[:120]})", flush=True)
            continue
        ok += len(group)
        ingested_total += n
        print(f"{label} -> ingested {n}", flush=True)
    print()
    print(f"Done: {ingested_total} new turn(s) ingested from {ok}/{len(chosen)} conversation(s).")
    if refused:
        print(f"{refused} conversation(s) were in a batch with a private session: not sent.")
    if failed:
        print(f"{failed} conversation(s) failed. Re-run to retry; turns already in are skipped.")
    return 1 if failed and ok == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
