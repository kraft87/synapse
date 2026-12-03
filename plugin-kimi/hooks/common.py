"""Settings, credential and state for the Kimi Code hooks: a thin layer over the client
core (synapse_client).

ONE CREDENTIAL. Everything Kimi is shown goes to the model provider's servers in the
prompt, so this client is served only what its own device credential allows, and the
hooks send only that credential: ``SYNAPSE_KIMI_TOKEN`` from the environment, else from
``$KIMI_CODE_HOME/synapse.env``. They never read ``~/.synapse/config.json``, the Claude
plugin's settings, ``SYNAPSE_INGEST_TOKEN`` or an enrollment record: on a machine that
also runs the Claude or Codex client those hold a full-trust token. So ``Settings`` is
built here field by field and ``Settings.load`` (the core's resolution over those
stores) is never called. No token, or no server URL, means no ``Settings``: every hook
then prints nothing and exits 0.

The server URL is fixed when the plugin is assembled (``build.py`` writes
``synapse.json`` beside the manifest, the same URL the manifest's MCP entry carries), so
the token goes to that server only, whatever ``SYNAPSE_URL`` says in the environment.

State (the first-prompt markers, the shipped ledger, the outbox, a log) lives under
``$KIMI_CODE_HOME/synapse/``, not under ``~/.synapse``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import types
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

ROOT = Path(os.environ.get("KIMI_PLUGIN_ROOT") or Path(__file__).resolve().parents[1])
# The core: beside the manifest in an assembled plugin (build.py copies it there), in
# the sibling plugin/ when the hooks run from a checkout.
_CORE = ROOT if (ROOT / "synapse_client").is_dir() else ROOT.parent / "plugin"
sys.path.insert(0, str(_CORE))
from synapse_client import __version__  # noqa: E402
from synapse_client.settings import Settings, base_url  # noqa: E402

if TYPE_CHECKING:
    from synapse_client.api import Client

TOKEN_ENV = "SYNAPSE_KIMI_TOKEN"
TOKEN_FILE = "synapse.env"
#: The ``client`` of an uploaded turn: the platform label the server stores.
CLIENT = "kimi_code"
USER_AGENT = f"synapse-client/{__version__} kimi"
#: The memory tools as Kimi's model sees them (``mcp__<server>__<tool>``).
RECALL_TOOL = "mcp__synapse__recall"


def kimi_home(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    return Path(env.get("KIMI_CODE_HOME") or os.path.expanduser("~/.kimi-code"))


def state_home(environ: Mapping[str, str] | None = None) -> Path:
    return kimi_home(environ) / "synapse"


def token(environ: Mapping[str, str] | None = None) -> str:
    """The Kimi device token: ``SYNAPSE_KIMI_TOKEN`` in the environment, else the same
    name in ``$KIMI_CODE_HOME/synapse.env`` (``NAME=value`` lines, optional ``export``
    and quotes). "" when neither holds one. No other source is read."""
    env = os.environ if environ is None else environ
    value = (env.get(TOKEN_ENV) or "").strip()
    if value:
        return value
    try:
        text = (kimi_home(env) / TOKEN_FILE).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, value = line.partition("=")
        if sep and name.strip() == TOKEN_ENV:
            return value.strip().strip("\"'")
    return ""


def server_url() -> str:
    """The server this plugin was assembled for (``synapse.json``); "" when it was not
    assembled (a checkout) or the file is unreadable."""
    try:
        data = json.loads((ROOT / "synapse.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    url = data.get("url") if isinstance(data, dict) else None
    return base_url(url) if isinstance(url, str) else ""


def _flags(environ: Mapping[str, str]) -> Mapping[str, str]:
    """The ``SYNAPSE_*`` switches of ``environ`` (``SYNAPSE_BOARD``, ...): nothing that
    names a token, a URL or a home, so no setting the core reads later can point it at
    another credential or server."""
    return types.MappingProxyType(
        {
            k: v
            for k, v in environ.items()
            if k.startswith("SYNAPSE_")
            and not any(word in k for word in ("TOKEN", "URL", "HOME", "ROLE"))
        }
    )


def settings(environ: Mapping[str, str] | None = None) -> Settings | None:
    """The ``Settings`` every hook uses, or None when there is no Kimi token or no
    server URL (the hook then does nothing).

    ``enrolled`` is True with no enrollment record: the token IS this client's device
    credential, minted for it, so the core's "run `synapse login`" explainers (for a
    machine with no credential of its own) do not apply and are never shown."""
    env = os.environ if environ is None else environ
    tok, url = token(env), server_url()
    if not tok or not url:
        return None
    home = state_home(env)
    return Settings(
        home=home,
        base_url=url,
        ingest_url=url + "/ingest",
        token=tok,
        token_note=types.MappingProxyType({}),
        device=types.MappingProxyType({}),
        enrolled=True,
        # Shared with `synapse private`: a session marked off the record there stays
        # off the record here.
        private_dir=Path(
            env.get("SYNAPSE_PRIVATE_DIR") or os.path.expanduser("~/.synapse/private")
        ),
        device_origins=frozenset(),
        environ=_flags(env),
        config=types.MappingProxyType({}),
        extras=(),
    )


def client(conf: Settings) -> Client:
    from synapse_client.api import Client

    return Client(conf, USER_AGENT)


def read_event() -> dict[str, Any]:
    """The hook's stdin JSON, ``{}`` when it is missing or malformed."""
    try:
        data = json.loads(sys.stdin.read() or "{}")
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def session_file(kind: str, session_id: str, environ: Mapping[str, str] | None = None) -> Path:
    """A per-session state file. The name is a hash: a session id is whatever the
    harness sends, and must not be able to name a path."""
    name = hashlib.sha256(session_id.encode("utf-8", "surrogatepass")).hexdigest()[:32]
    return state_home(environ) / kind / name


def log(line: str, environ: Mapping[str, str] | None = None) -> None:
    """One line in ``$KIMI_CODE_HOME/synapse/kimi.log``. Never raises."""
    try:
        folder = state_home(environ)
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "kimi.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {line}\n")
    except OSError:
        pass
