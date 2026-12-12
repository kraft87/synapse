"""Stdio-to-Streamable-HTTP MCP bridge for Antigravity.

Antigravity spawns this script as a local stdio MCP server from ``mcp_config.json``.
Every JSON-RPC request reads the current Synapse URL and device token from
``~/.synapse/config.json`` via ``synapse_client.settings.Settings.load()``, so:
  - No token is ever written into ``mcp_config.json``.
  - ``synapse login`` / ``synapse config url`` changes take effect without rewiring.
  - No UI variable prompts are needed, so the plugin is active immediately on install.

Requests are forwarded over stateless Streamable HTTP to ``<base_url>/mcp`` using
``synapse_client.http.Transport`` (handling both JSON and SSE replies). If the server
is briefly unreachable during ``initialize`` or ``tools/list``, local fallbacks keep
the MCP connection healthy so tool calls succeed once the server returns.
"""

from __future__ import annotations

import json
import sys
import urllib.error
from collections.abc import Callable, Iterable, Mapping
from typing import IO, Any

from ... import __version__, http, tools
from ...settings import Settings

USER_AGENT = f"synapse-client/{__version__} agy-mcp"
_DEFAULT_TIMEOUT = 60.0
_INIT_TIMEOUT = 8.0


def _fallback_initialize(protocol_version: str) -> dict[str, Any]:
    return {
        "protocolVersion": protocol_version,
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "synapse", "version": __version__},
    }


def _fallback_tools_list() -> dict[str, Any]:
    converted = [
        {
            "name": item["name"],
            "description": item["description"],
            "inputSchema": item["parameters"],
        }
        for item in tools.schemas()
    ]
    return {"tools": converted}


def _matching_reply(messages: Iterable[Any], request_id: Any) -> Mapping[str, Any] | None:
    for msg in messages:
        if (
            isinstance(msg, dict)
            and msg.get("id") == request_id
            and ("result" in msg or "error" in msg)
        ):
            return msg
    return None


def _forward_rpc(
    request: Mapping[str, Any],
    settings: Settings,
    *,
    protocol_version: str,
    timeout: float,
) -> dict[str, Any]:
    """Forward one JSON-RPC request to ``<base_url>/mcp`` and return the JSON-RPC reply."""
    transport = http.Transport(
        settings.base_url,
        settings.token,
        USER_AGENT,
        default_timeout=timeout,
    )
    req_id = request.get("id")
    body = json.dumps(request).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": http._MCP_ACCEPT,
        "MCP-Protocol-Version": protocol_version,
    }
    with transport.open("POST", "/mcp", body=body, headers=headers, timeout=timeout) as resp:
        kind = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if kind == "text/event-stream":
            for data in http.sse_events(resp):
                reply = _matching_reply(http._messages(json.loads(data)), req_id)
                if reply is not None:
                    return dict(reply)
            raise ValueError("SSE stream ended without a matching JSON-RPC reply")
        parsed = json.loads(resp.read() or b"{}")
        reply = _matching_reply(http._messages(parsed), req_id)
        if reply is None:
            raise ValueError("HTTP response held no matching JSON-RPC reply")
        return dict(reply)


def handle_message(
    message: Mapping[str, Any],
    *,
    load_settings: Callable[[], Settings] = Settings.load,
    protocol_version: str = http.PROTOCOL_VERSION,
) -> tuple[dict[str, Any] | None, str]:
    """Process one incoming JSON-RPC message; return ``(reply_or_none, protocol_version)``."""
    method = str(message.get("method") or "")
    has_id = "id" in message and message["id"] is not None
    req_id = message.get("id")

    if not has_id:
        # JSON-RPC notification (e.g. notifications/initialized, notifications/cancelled)
        return None, protocol_version

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}, protocol_version

    if method == "initialize":
        params = message.get("params")
        if isinstance(params, Mapping) and isinstance(params.get("protocolVersion"), str):
            protocol_version = params["protocolVersion"] or protocol_version
        settings = load_settings()
        if settings.base_url:
            try:
                reply = _forward_rpc(
                    message, settings, protocol_version=protocol_version, timeout=_INIT_TIMEOUT
                )
                return reply, protocol_version
            except Exception:
                pass
        return (
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": _fallback_initialize(protocol_version),
            },
            protocol_version,
        )

    settings = load_settings()

    if method == "tools/list":
        if settings.base_url:
            try:
                reply = _forward_rpc(
                    message, settings, protocol_version=protocol_version, timeout=_INIT_TIMEOUT
                )
                return reply, protocol_version
            except Exception:
                pass
        try:
            return (
                {"jsonrpc": "2.0", "id": req_id, "result": _fallback_tools_list()},
                protocol_version,
            )
        except Exception as err:
            return (
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32603, "message": f"Synapse unavailable: {err}"},
                },
                protocol_version,
            )

    if not settings.base_url:
        if method == "tools/call":
            return (
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": "Synapse is not configured yet. Run `synapse login` in a terminal.",
                            }
                        ],
                        "isError": True,
                    },
                },
                protocol_version,
            )
        return (
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32000,
                    "message": "Synapse is not configured (run `synapse login`)",
                },
            },
            protocol_version,
        )

    try:
        reply = _forward_rpc(
            message, settings, protocol_version=protocol_version, timeout=_DEFAULT_TIMEOUT
        )
        return reply, protocol_version
    except urllib.error.HTTPError as err:
        detail = f"Synapse HTTP {err.code}"
        if err.code == 401:
            detail += " (not enrolled or invalid token; run `synapse login`)"
        if method == "tools/call":
            return (
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": detail}], "isError": True},
                },
                protocol_version,
            )
        return (
            {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": detail}},
            protocol_version,
        )
    except Exception as err:
        detail = f"Synapse request failed: {type(err).__name__}"
        if method == "tools/call":
            return (
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": detail}], "isError": True},
                },
                protocol_version,
            )
        return (
            {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": detail}},
            protocol_version,
        )


def serve(stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> int:
    """Run the newline-delimited JSON-RPC stdio loop until EOF."""
    inp = sys.stdin if stdin is None else stdin
    out = sys.stdout if stdout is None else stdout
    protocol_version = http.PROTOCOL_VERSION

    for raw in inp:
        line = raw.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict):
            continue
        reply, protocol_version = handle_message(message, protocol_version=protocol_version)
        if reply is not None:
            out.write(json.dumps(reply, ensure_ascii=False) + "\n")
            out.flush()
    return 0


def main() -> int:
    return serve()
