#!/usr/bin/env python3
"""Surface admin — the first device's bootstrap, and the break-glass recovery path.

Installed as the ``synapse-admin`` console script, so it is on PATH inside the image::

    docker compose exec mcp-server synapse-admin bootstrap "<label>"
    docker compose exec mcp-server synapse-admin list
    docker compose exec mcp-server synapse-admin mint <label> [--full] [--projects a,b | --projects '*']
    docker compose exec mcp-server synapse-admin revoke <surface_id>
    docker compose exec mcp-server synapse-admin owner list
    docker compose exec mcp-server synapse-admin owner set <entity-uuid> [--apply]
    docker compose exec mcp-server synapse-admin owner clear <entity-uuid> [--apply]
    docker compose exec poller synapse-admin labels [--run] [--workers N] [--batch N] [--rounds N]

It lives in the package (not ``scripts/``) precisely so it ships in the runtime image:
the Dockerfile copies ingestion/, mcp_server/, dream/ and schema/, and nothing else.
``scripts/surface_admin.py`` is a thin shim over this module for host-side use.

**Owner** flags the install owner's own KG entity (schema 066), which recall never uses as a
hop seed (:mod:`ingestion.kg_owner`). It is here because this is the one admin CLI that ships
in the image, and the flag is set by uuid only: ``owner list`` shows the flagged rows and the
highest-degree entities (the owner's node is the one with thousands of edges), and
``set`` and ``clear`` are dry runs until ``--apply``. There is no way to name or search for an
entity, on purpose.

**Bootstrap** is the ordinary first step of a fresh install. Every other path to a
device credential needs something already working: enrollment needs an identity provider
(``POST /surfaces/enroll`` polls it and enforces the login allowlist), and the HTTP admin
routes need a full-trust device token, which the root machine token deliberately cannot
substitute for. A brand-new local instance has neither, so it starts here.

The same command is the break-glass path for the situations where nothing works:

  * **No IdP** — a bearer-only deployment with no GitHub/OIDC configured, so there is no
    identity to anchor an enrollment to.
  * **IdP down or locked out** — Authelia is unreachable, or the account is locked.
  * **No trusted device left** — the only full-trust device was revoked, lost or wiped.

That path is deliberately NOT a token: it is a Postgres connection, which means shell
access on the database host (or ``docker compose exec``, which is the same authority).
That is a strictly higher bar than holding a bearer, and it is the right shape for a
recovery tool — hard to reach casually, always available to whoever owns the box.

**Labels** prints how much of the store carries an audience label, by kind (work-safe,
personal, pending). The label rule (``SYNAPSE_SERVE_LABELLED``) serves a work-safe
credential nothing that is still pending, so this is the number to read before turning it
on. ``--run`` works through the backlog with the poller's own labelling stages
(:mod:`ingestion.audience_labels`); it needs the LLM provider settings the poller has, so
run it in the poller's container. It can be stopped and started again at any point.

DSN from ``--db-url``, else ``SYNAPSE_DB_URL`` (already set in every container's env).
``mint`` defaults to work-safe, inheriting the project scope other approved work-safe
devices already have; a recovery tool that over-grants by omission is worse than no
tool. ``--projects '*'`` is every project (it counts only under the label rule).
``bootstrap`` is the one exception and says so.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import psycopg
from psycopg.rows import dict_row

from ingestion import kg_owner
from ingestion.surfaces import (
    WORK_SAFE_TRUST,
    list_surfaces,
    mint_surface,
    revoke_surface,
    serve_labelled,
)


def _grant(args: argparse.Namespace) -> tuple[str, list[str] | None]:
    """(trust, projects). ``None`` projects means "unstated", which lets a work-safe
    surface inherit the scope other work-safe surfaces already have — the usual intent
    for a second work machine, and never wider than what already exists. Under the label
    rule (``SYNAPSE_SERVE_LABELLED`` in this process) nothing is inherited: unstated is
    an empty scope."""
    projects = [p.strip() for p in (args.projects or "").split(",") if p.strip()]
    return ("full" if args.full else WORK_SAFE_TRUST), (projects or None)


def _labels(args: argparse.Namespace) -> int:
    """``labels``: the coverage readout, after an optional backfill run. Exit 0 when
    nothing is pending, 1 while something is, 2 when a kind cannot be counted."""
    from ingestion import audience_labels

    def _connect() -> Any:
        return psycopg.connect(args.db_url)

    if args.run:
        from ingestion.llm_client import create_llm_client

        dry = audience_labels.run(
            _connect,
            create_llm_client,
            workers=args.workers,
            batch=args.batch,
            max_rounds=args.rounds,
            key=args.db_url,
        )
        print("backlog done" if dry else "stopped before the backlog was done")
    with psycopg.connect(args.db_url, autocommit=True) as conn:
        rows = audience_labels.coverage(conn)
    for r in rows:
        print(r.line())
    state = "on" if serve_labelled() else "off"
    print(f"label rule (SYNAPSE_SERVE_LABELLED) in this process: {state}")
    if any(r.missing for r in rows):
        return 2
    return 0 if audience_labels.complete(rows) else 1


def _print_token(out: dict[str, Any], *, bootstrap: bool = False) -> None:
    s = out["surface"]
    print(f"minted {s['surface_id']} trust={s['trust']} label={s.get('label') or '-'}")
    print(f"token: {out['token']}")
    # ASCII only: a Windows console shows a UTF-8 dash from `docker compose exec` as
    # mojibake.
    print("Shown once: only the hash is stored.")
    if bootstrap:
        # The whole point of the command: a token nobody knows where to put is the same
        # as no token. Name the exact prompt, because that is where a new user is stuck.
        print()
        print("Store it on the machine that will use it:")
        print("  synapse login --token   (its SYNAPSE_INGEST_TOKEN, in ~/.synapse/config.json)")
        print("No client there yet? First: curl -sSL <this server>/install | python3 -")
        print("  (Windows PowerShell: irm <this server>/install | python -)")
        print("Then start a new session. The board should stop coming back empty.")
    else:
        print(
            "On that machine, run `synapse login --token`; use the\n"
            "SYNAPSE_INGEST_TOKEN env var only where there is no config file (a service\n"
            "or container)."
        )


def _owner(args: argparse.Namespace) -> int:
    """``owner list | set | clear``: the exit code is :mod:`ingestion.kg_owner`'s."""
    with psycopg.connect(args.db_url, autocommit=True, row_factory=dict_row) as conn:
        if args.owner_cmd == "list":
            if not kg_owner.ready(conn, args.db_url):
                print(kg_owner.NOT_APPLIED, file=sys.stderr)
                return 2
            rows = kg_owner.flagged(conn)
            print("flagged (never a hop seed):" if rows else "no entity is flagged")
            for r in rows:
                print(f"  {r['uuid']}  edges={r['live_degree']}  {r['name']}")
            print("highest live degree (the owner's own node has the most edges):")
            for r in kg_owner.candidates(conn):
                flag = "  [flagged]" if r["is_self"] else ""
                print(f"  {r['uuid']}  edges={r['live_degree']}  {r['name']}{flag}")
            return 0
        act = kg_owner.set_owner if args.owner_cmd == "set" else kg_owner.clear_owner
        code, msg = act(conn, args.uuid, apply=args.apply, key=args.db_url)
        print(msg, file=sys.stderr if code else sys.stdout)
        return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="synapse-admin",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--db-url", default=os.environ.get("SYNAPSE_DB_URL", ""))
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list")

    ap_mint = sub.add_parser("mint")
    ap_mint.add_argument("label")
    ap_mint.add_argument("--full", action="store_true")
    ap_mint.add_argument(
        "--projects", default="", help="comma-separated project scope, or '*' for every project"
    )

    ap_labels = sub.add_parser("labels", help="audience label coverage, and the backfill")
    ap_labels.add_argument("--run", action="store_true", help="label the backlog first")
    ap_labels.add_argument("--workers", type=int, default=4, help="episode calls at a time")
    ap_labels.add_argument("--batch", type=int, default=None, help="lines per classifier call")
    ap_labels.add_argument("--rounds", type=int, default=None, help="stop after N rounds")

    ap_boot = sub.add_parser("bootstrap")
    ap_boot.add_argument("label")

    ap_rev = sub.add_parser("revoke")
    ap_rev.add_argument("surface_id")

    ap_owner = sub.add_parser("owner", help="flag the install owner's own KG entity (by uuid)")
    owner_sub = ap_owner.add_subparsers(dest="owner_cmd", required=True)
    owner_sub.add_parser("list")
    for name in ("set", "clear"):
        ap_act = owner_sub.add_parser(name)
        ap_act.add_argument("uuid")
        ap_act.add_argument("--apply", action="store_true", help="write it (default: dry run)")

    args = ap.parse_args(argv)
    if not args.db_url:
        print("no DSN — pass --db-url or set SYNAPSE_DB_URL", file=sys.stderr)
        return 2

    if args.cmd == "list":
        rows = list_surfaces(args.db_url)
        if not rows:
            print("no surfaces registered")
            return 0
        for r in rows:
            bits = [r["surface_id"], r["status"], r["trust"]]
            if r.get("label"):
                bits.append(f"label={r['label']}")
            if r["allowed_projects"]:
                bits.append("projects=" + ",".join(r["allowed_projects"]))
            if r.get("last_seen_at"):
                bits.append(f"seen={r['last_seen_at'][:19]}")
            print("  ".join(bits))
        return 0

    if args.cmd == "mint":
        trust, projects = _grant(args)
        _print_token(mint_surface(args.db_url, args.label, trust, projects))
        return 0

    if args.cmd == "bootstrap":
        # The deliberate exception to "default narrow": bootstrap exists to make a fresh
        # install usable (and to end a lockout), and a work-safe token cannot reach the
        # admin routes, so a work-safe bootstrap would leave you exactly as stuck.
        _print_token(mint_surface(args.db_url, args.label, "full", []), bootstrap=True)
        return 0

    if args.cmd == "owner":
        return _owner(args)

    if args.cmd == "labels":
        return _labels(args)

    if args.cmd == "revoke":
        n = revoke_surface(args.db_url, args.surface_id)
        print(f"revoked {args.surface_id} ({n} row(s))")
        return 0

    return 2  # pragma: no cover - argparse enforces the choices


if __name__ == "__main__":
    raise SystemExit(main())
