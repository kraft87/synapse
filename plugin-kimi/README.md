# Synapse plugin for Kimi Code

Gives [Kimi Code](https://www.kimi.com/code) Synapse memory: the recall tools, a recall
reminder with the session board, and upload of finished turns.

Everything Kimi is shown is sent to the model provider in the prompt. So this client
uses **its own device credential**, and the server decides from that credential what it
is served. Mint a restricted one for it; never give it a machine's full-trust token.

## What it adds

| Part | What it does |
|---|---|
| MCP server `synapse` | `recall`, `fetch`, `recall_full_turns` over HTTP. Read-only: no `remember`, no `recall_feedback`. |
| `UserPromptSubmit` hook | Adds the recall reminder to each prompt. On a session's first prompt (and the first after a compaction) it also adds the board and the preferences block. Kimi's `SessionStart` hook cannot reach the model, which is why the board rides on the first prompt. |
| `Stop` hook | Uploads the session's finished turns from its `wire.jsonl`, once each, as client `kimi_code`. Thinking and harness-injected reminders are left out. |
| `SYSTEM.md` | Memory usage rules in the system prompt. |

## Install

1. Mint a device credential for Kimi on a full-trust machine. Restricted, with the
   projects it may read:

   ```
   /synapse-devices mint "kimi-code" --projects <project>
   ```

2. Store the token where Kimi and the hooks read it. Do not put it in a shell profile
   that other tools read.

   ```sh
   umask 077
   printf 'SYNAPSE_KIMI_TOKEN=%s\n' '<token>' > ~/.kimi-code/synapse.env
   ```

3. Assemble the plugin for your server. This copies the client core into the folder
   and writes the server URL into the manifest. It reads and writes no token.

   ```sh
   python3 plugin-kimi/build.py --url http://<your-synapse>:8765
   ```

4. Start Kimi with the token in its environment. The MCP connection reads it from the
   process environment (`bearerTokenEnvVar`); the hooks also read `synapse.env`.

   ```sh
   set -a; . ~/.kimi-code/synapse.env; set +a
   kimi rc        # or kimi, or kimi web
   ```

5. In Kimi: `/plugins install <repo>/plugin-kimi/dist/synapse`, then `/reload` (or
   `/new`). `/mcp` should list `synapse` as connected.

The CLI, the web UI and Remote Control run through one server process, so one install
covers all three.

## After a change

Kimi runs its own copy (`~/.kimi-code/plugins/managed/synapse/`), so an edit to this
folder does nothing until you rebuild and reinstall:

```sh
python3 plugin-kimi/build.py --url http://<your-synapse>:8765
```

Then in Kimi: `/plugins install <repo>/plugin-kimi/dist/synapse` and `/reload`.

## The token rule

The hooks send one credential only: `SYNAPSE_KIMI_TOKEN`, from the environment or from
`~/.kimi-code/synapse.env`. They never read `~/.synapse/config.json`, the Claude
plugin's settings or `SYNAPSE_INGEST_TOKEN`. With no Kimi token they print nothing and
send nothing. The token goes only to the server the plugin was built for.

To cut this client off, revoke its device: `/synapse-devices revoke <surface_id>`.

## Settings

Environment switches, each `0` to turn off:

| Variable | Turns off |
|---|---|
| `SYNAPSE_BOARD` | the board on the first prompt |
| `SYNAPSE_PREFS_BLOCK` | the preferences block on the first prompt |
| `SYNAPSE_RECALL_NUDGE` | the recall reminder |
| `SYNAPSE_PROMPT_TIMESTAMP` | the wall-clock line |
| `SYNAPSE_INGEST` | turn upload |

A session marked private with `synapse private` is not uploaded.

## State

`~/.kimi-code/synapse/`: first-prompt markers (`board/`), the record of shipped rows
(`shipped/`), uploads waiting for the server (`outbox/`), and `kimi.log`.
