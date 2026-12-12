"""Wire Synapse into Antigravity (`agy`): its global plugin folder and enable state.

``synapse install agy`` builds ``<agy config>/plugins/synapse/``:

    plugin.json       Antigravity plugin manifest (version = client core __version__)
    mcp_config.json   stdio MCP bridge backed by synapse_client (reads ~/.synapse/config.json)
    hooks.json        SessionStart, PreInvocation, PreToolUse, PostToolUse, Stop hooks
    assets/logo.svg   plugin icon
    rules/AGENTS.md   always-on Synapse usage guideline
    scripts/*.py      thin entrypoints invoking the bundled synapse_client
    synapse_client/   this client's core, with harnesses/agy/ and no other harness

The new folder is assembled beside the old one under a dot-name and swapped in atomically
with two renames, matching ``harnesses/hermes/install.py``. If ``agy`` is on PATH and
reports the plugin as disabled, ``agy plugin enable synapse`` is called via the official
CLI (never hand-editing ``~/.gemini/config/config.json``).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ... import __version__

PLUGIN = "synapse"
_TIMEOUT = 30

Runner = Callable[..., "subprocess.CompletedProcess[str]"]

_WRAPPER_TEMPLATE = """#!/usr/bin/env python3
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

{body}
"""

_SCRIPT_BODIES: tuple[tuple[str, str], ...] = (
    (
        "session_start.py",
        "from synapse_client.harnesses.agy.hooks import run_session_start\n"
        'raise SystemExit(run_session_start(Path(__file__).resolve().with_name("stop_hook.py")))\n',
    ),
    (
        "pre_invocation.py",
        "from synapse_client.harnesses.agy.hooks import run_pre_invocation\n"
        "raise SystemExit(run_pre_invocation())\n",
    ),
    (
        "pre_tool_use.py",
        "from synapse_client.harnesses.agy.hooks import run_pre_tool_use\n"
        "raise SystemExit(run_pre_tool_use())\n",
    ),
    (
        "post_tool_use.py",
        "from synapse_client.harnesses.agy.hooks import run_post_tool_use\n"
        "raise SystemExit(run_post_tool_use())\n",
    ),
    (
        "stop_hook.py",
        "from synapse_client.harnesses.agy.hooks import run_stop\n"
        "raise SystemExit(run_stop(Path(__file__).resolve()))\n",
    ),
    (
        "mcp_bridge.py",
        "from synapse_client.harnesses.agy.mcp_bridge import main\nraise SystemExit(main())\n",
    ),
)


def _here() -> Path:
    return Path(__file__).resolve().parent


def _core() -> Path:
    return _here().parents[1]


def default_config_dir(env: Mapping[str, str] | None = None) -> Path:
    """``$AGY_CONFIG_DIR`` (expanded), else ``~/.gemini/config``."""
    environ = os.environ if env is None else env
    value = (environ.get("AGY_CONFIG_DIR") or "").strip()
    if value:
        return Path(os.path.expanduser(os.path.expandvars(value)))
    return Path.home() / ".gemini" / "config"


def _hook_python() -> str:
    return "python" if os.name == "nt" else "python3"


def _mcp_python() -> str:
    return sys.executable or _hook_python()


def _ignore(directory: str, names: list[str]) -> set[str]:
    """Copy the client core minus bytecode and every harness except ``agy``."""
    skip = {name for name in names if name == "__pycache__" or name.endswith((".pyc", ".pyo"))}
    if Path(directory).resolve() == _core() / "harnesses":
        skip |= {name for name in names if name not in ("__init__.py", "agy")}
    return skip


def _manifest() -> dict[str, Any]:
    return {
        "name": PLUGIN,
        "displayName": "Synapse",
        "version": __version__,
        "description": (
            "Connects Antigravity to Synapse persistent memory: wires recall/remember MCP "
            "tools, injects board and preferences at session start, and ships session transcripts."
        ),
        "logo": "assets/logo.svg",
        "suggestedPrompts": [
            "Recall what we worked on recently in this project",
            "Search Synapse memory for past decisions about this codebase",
            "Remember this preference for future sessions",
        ],
        "author": {"name": "kraft87", "url": "https://github.com/kraft87"},
        "homepage": "https://github.com/kraft87/synapse",
        "repository": "https://github.com/kraft87/synapse",
    }


def _hooks_config(py: str) -> dict[str, Any]:
    return {
        PLUGIN: {
            "enabled": True,
            "SessionStart": [
                {"type": "command", "command": f"{py} ./scripts/session_start.py", "timeout": 20}
            ],
            "PreInvocation": [
                {"type": "command", "command": f"{py} ./scripts/pre_invocation.py", "timeout": 5}
            ],
            "PreToolUse": [
                {
                    "matcher": ".*synapse.*(recall|recall_full_turns|recall_feedback|fetch_session|remember)$",
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"{py} ./scripts/pre_tool_use.py",
                            "timeout": 5,
                        }
                    ],
                }
            ],
            "PostToolUse": [
                {
                    "matcher": ".*synapse.*(recall|recall_full_turns)$",
                    "hooks": [
                        {
                            "type": "command",
                            "command": f"{py} ./scripts/post_tool_use.py",
                            "timeout": 5,
                        }
                    ],
                }
            ],
            "Stop": [{"type": "command", "command": f"{py} ./scripts/stop_hook.py", "timeout": 15}],
        }
    }


def _mcp_config(final_plugin_dir: Path, py: str) -> dict[str, Any]:
    bridge = (final_plugin_dir / "scripts" / "mcp_bridge.py").as_posix()
    return {
        "mcpServers": {
            PLUGIN: {
                "command": py,
                "args": [bridge],
            }
        }
    }


def assemble(target: Path, *, final_dir: Path | None = None) -> None:
    """Build the self-contained Antigravity plugin folder at ``target`` (must not exist)."""
    install_dir = (final_dir or target).resolve()
    target.mkdir()
    (target / "assets").mkdir()
    (target / "rules").mkdir()
    (target / "scripts").mkdir()

    (target / "plugin.json").write_text(json.dumps(_manifest(), indent=2) + "\n", encoding="utf-8")
    (target / "hooks.json").write_text(
        json.dumps(_hooks_config(_hook_python()), indent=2) + "\n", encoding="utf-8"
    )
    (target / "mcp_config.json").write_text(
        json.dumps(_mcp_config(install_dir, _mcp_python()), indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(_here() / "logo.svg.tmpl", target / "assets" / "logo.svg")
    shutil.copy2(_here() / "AGENTS.md.tmpl", target / "rules" / "AGENTS.md")
    shutil.copytree(_core(), target / "synapse_client", ignore=_ignore)

    for filename, body in _SCRIPT_BODIES:
        script = target / "scripts" / filename
        script.write_text(_WRAPPER_TEMPLATE.format(body=body), encoding="utf-8")
        if os.name != "nt":
            script.chmod(0o755)


def swap_in(plugins_dir: Path) -> Path:
    """Assemble a fresh ``plugins/synapse`` and atomically swap it into place."""
    plugins_dir.mkdir(parents=True, exist_ok=True)
    final = plugins_dir / PLUGIN
    stage = Path(tempfile.mkdtemp(prefix=f".{PLUGIN}.new-", dir=plugins_dir))
    old: Path | None = None
    try:
        built = stage / PLUGIN
        assemble(built, final_dir=final)
        if final.exists():
            old = Path(tempfile.mkdtemp(prefix=f".{PLUGIN}.old-", dir=plugins_dir)) / PLUGIN
            final.rename(old)
        try:
            built.rename(final)
        except OSError:
            if old is not None:
                old.rename(final)
                old = None
            raise
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if old is not None:
            shutil.rmtree(old.parent, ignore_errors=True)
    return final


def installed_version(config_dir: Path) -> str:
    """The client version the installed plugin was built from; "" when unknown."""
    try:
        data = json.loads(
            (config_dir / "plugins" / PLUGIN / "plugin.json").read_text(encoding="utf-8")
        )
        return str(data.get("version") or "") if isinstance(data, dict) else ""
    except (OSError, ValueError):
        return ""


class AgyHarness:
    """The Antigravity (`agy`) harness. ``runner``, ``which`` and ``env`` are test seams."""

    name = "agy"
    label = "Antigravity"

    def __init__(
        self,
        *,
        runner: Runner | None = None,
        which: Callable[[str], str | None] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._runner: Runner = runner or subprocess.run
        self._which = which or shutil.which
        self._env = env

    def _config_dir(self, explicit: Any = None) -> Path:
        if explicit:
            return Path(os.path.expanduser(str(explicit)))
        return default_config_dir(self._env)

    def _program(self) -> str | None:
        try:
            return self._which("agy")
        except Exception:
            return None

    def _run(self, program: str, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return self._runner(
            [program, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_TIMEOUT,
            check=False,
        )

    def _is_enabled(self, config_dir: Path) -> bool | None:
        """True if enabled, False if disabled, None if unknown."""
        program = self._program()
        if program and config_dir == default_config_dir(self._env):
            try:
                done = self._run(program, ("plugin", "list", "--json"))
                if done.returncode == 0:
                    items = json.loads(done.stdout or "[]")
                    if isinstance(items, list):
                        for item in items:
                            if isinstance(item, dict) and item.get("name") == PLUGIN:
                                enabled = item.get("enabled")
                                if isinstance(enabled, bool):
                                    return enabled
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
        # Fallback: read config.json plugins.synapse.enabled (never mutates config.json).
        try:
            cfg = json.loads((config_dir / "config.json").read_text(encoding="utf-8"))
            plugins = cfg.get("plugins") if isinstance(cfg, dict) else None
            entry = plugins.get(PLUGIN) if isinstance(plugins, dict) else None
            if isinstance(entry, dict):
                enabled = entry.get("enabled")
                if isinstance(enabled, bool):
                    return enabled
        except (OSError, ValueError):
            pass
        return True  # discovered plugins with no config.json override are enabled by default

    def _enable_if_needed(self, config_dir: Path, *, dry_run: bool) -> str:
        enabled = self._is_enabled(config_dir)
        if enabled is not False:
            return "enabled"
        program = self._program()
        if not program or config_dir != default_config_dir(self._env):
            return "disabled; enable with `agy plugin enable synapse`"
        if dry_run:
            return "would enable via `agy plugin enable synapse`"
        try:
            done = self._run(program, ("plugin", "enable", PLUGIN))
            if done.returncode == 0:
                return "enabled"
        except (OSError, subprocess.SubprocessError):
            pass
        return "disabled; enable with `agy plugin enable synapse`"

    # -- Harness protocol -------------------------------------------------------------

    def detect(self) -> bool:
        """``agy`` on PATH, or an Antigravity config/brain directory on disk."""
        try:
            if self._program():
                return True
            if self._config_dir().is_dir():
                return True
            gemini = Path.home() / ".gemini"
            return any(
                (gemini / name).is_dir()
                for name in ("antigravity", "antigravity-cli", "antigravity-ide")
            )
        except Exception:
            return False

    def wired(self) -> bool:
        """The plugin folder is there and carries this client's Antigravity adapter."""
        try:
            folder = self._config_dir() / "plugins" / PLUGIN
            return (folder / "plugin.json").is_file() and (
                folder / "synapse_client" / "harnesses" / "agy" / "hooks.py"
            ).is_file()
        except Exception:
            return False

    def status(self) -> str:
        """What ``synapse status`` prints for Antigravity. Never raises."""
        try:
            if not self.wired():
                return "found, not wired" if self.detect() else "not found"
            if self._is_enabled(self._config_dir()) is False:
                return "installed, disabled; run `agy plugin enable synapse`"
            return "wired"
        except Exception:
            return "installed; enable state could not be read"

    def install(self, url: str, *, dry_run: bool = False, **options: Any) -> str:
        """Install (or refresh) the Antigravity plugin and enable it if needed."""
        explicit = options.get("agy_home")
        if not explicit and not self.detect():
            raise RuntimeError(
                "Antigravity was not found on this machine (no `agy` program and no "
                f"{self._config_dir()}); install it, or name its config dir with --agy-home"
            )
        config_dir = self._config_dir(explicit)
        target = config_dir / "plugins" / PLUGIN
        if dry_run:
            note = self._enable_if_needed(config_dir, dry_run=True)
            return f"Antigravity: would install plugin {__version__} in {target}; {note}"
        try:
            swap_in(config_dir / "plugins")
        except OSError as err:
            raise RuntimeError(f"could not write {target}: {err}") from err
        note = self._enable_if_needed(config_dir, dry_run=False)
        return f"Antigravity: plugin {__version__} installed in {target}; {note}"

    def update(self) -> str | None:
        """Rebuild the plugin folder when it was built by another client version."""
        if not self.wired():
            return None
        config_dir = self._config_dir()
        disabled = (
            "; disabled — run `agy plugin enable synapse`"
            if self._is_enabled(config_dir) is False
            else ""
        )
        if installed_version(config_dir) == __version__:
            return f"Antigravity: plugin already at {__version__}{disabled}"
        try:
            swap_in(config_dir / "plugins")
        except OSError as err:
            return f"Antigravity: not updated: {err}"
        return f"Antigravity: plugin updated to {__version__}{disabled}"
