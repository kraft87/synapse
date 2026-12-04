#!/usr/bin/env python3
"""Assemble the installable Kimi Code plugin folder.

    python3 plugin-kimi/build.py --url http://synapse.example:8765 [--out DIR]

Kimi copies a plugin into its own managed directory and reads nothing outside the
plugin root, and its manifest takes the MCP server's URL as a literal. So the folder
Kimi installs is assembled: this directory's files, the client core
(``plugin/synapse_client``) copied beside them, the server URL written into the
manifest's MCP entry and into ``synapse.json`` (where the hooks read it). No token is
read or written: the manifest names an environment variable, ``SYNAPSE_KIMI_TOKEN``.

The default ``--out`` is ``plugin-kimi/dist/synapse`` (git-ignored). Install it in Kimi
with ``/plugins install <that folder>``, then ``/reload``. Run it again after any
change, and install again: Kimi runs its own copy.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "plugin" / "synapse_client"
#: What an installed plugin is made of, from this directory.
FILES = ("kimi.plugin.json", "SYSTEM.md", "README.md")
TREES = ("hooks",)
_SKIP = shutil.ignore_patterns("__pycache__", "*.pyc")

sys.path.insert(0, str(CORE.parent))
from synapse_client.settings import normalize_url  # noqa: E402


def build(url: str, out: Path) -> Path:
    """Write the plugin for the server at ``url`` into ``out`` (replaced when it
    exists) and return it. Raises ValueError for a URL that is not a plain http(s)
    base URL."""
    base = normalize_url(url)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(HERE / name, out / name)
    for name in TREES:
        shutil.copytree(HERE / name, out / name, ignore=_SKIP)
    shutil.copytree(CORE, out / "synapse_client", ignore=_SKIP)
    manifest = json.loads((out / "kimi.plugin.json").read_text(encoding="utf-8"))
    manifest["mcpServers"]["synapse"]["url"] = base + "/mcp"
    (out / "kimi.plugin.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "synapse.json").write_text(json.dumps({"url": base}) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assemble the Synapse plugin for Kimi Code.")
    parser.add_argument("--url", required=True, help="the Synapse server's base URL")
    parser.add_argument("--out", type=Path, default=HERE / "dist" / "synapse")
    args = parser.parse_args(argv)
    try:
        out = build(args.url, args.out)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 2
    print(f"built {out}")
    print(f"in Kimi: /plugins install {out}   then /reload")
    return 0


if __name__ == "__main__":
    sys.exit(main())
