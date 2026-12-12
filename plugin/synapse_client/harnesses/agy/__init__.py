"""Antigravity (`agy`) harness adapter for Synapse.

Bundles a self-contained Antigravity plugin into ``~/.gemini/config/plugins/synapse/``:
  - ``plugin.json`` + ``assets/logo.svg`` + ``rules/AGENTS.md``
  - ``mcp_config.json`` running a stdlib stdio MCP bridge backed by ``synapse_client``
    (reads URL and device token from ``~/.synapse/config.json`` at run time; no static
    token in config and no manual UI variable prompt)
  - ``hooks.json`` + ``scripts/*.py`` for SessionStart (board + preferences + catch-up),
    PreInvocation (per-prompt recall nudge + optional feedback nudge), PreToolUse
    (session id injection), PostToolUse (feedback arming), and Stop (detached turn
    upload via ``synapse_client.turn_upload.TurnUploader``)
"""
