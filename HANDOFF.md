# Handoff log

Newest first. One entry per change that alters how a machine is set up or operated. An
entry whose heading names `plugin <version>` is published as that client version's
release notes, so it is kept short: what changed in a few bullets (the pull request and
the docs carry the detail), what to do on each machine, what was proven in a line or
two, and everything that is still open.

Which number a client change takes: the patch for a fix, a docs change or an internal
change; the minor (`0.24.x` to `0.25.0`) when the client gains something a user can use or
has to do differently, such as a new command, harness, platform or setting, or a changed
default.

## 2026-12-23 — one-shot `claude -p` calls skip every SessionStart hook (plugin 0.27.1)

**What changed**

- **The guard now covers all six SessionStart hooks.** 0.27.0 stopped the board fetch and
  the upload of a one-shot `claude -p` call. The other five hooks still ran on every call:
  skills sync, config sync, the git feeder, the catch-up sweep and the remember spool. Each
  now returns at once under a one-shot call (`oneshot.skip_hook`, the same command-line
  test as the board). A session started later does the work, so nothing is lost, only
  delayed.
- **Measured on a real call** (Claude Code 2.1.357, Linux, a local stand-in server, skills
  sync, config sync and one timeline repo switched on): with the guard off
  (`SYNAPSE_ONESHOT=1`) one call made 11 requests at session start and started a sweep
  over 20 old transcripts; with the guard on it made 0 requests and started no sweep. Two
  runs each way, the same counts.
- **Still fail-open.** A command line that cannot be read is a session, and
  `SYNAPSE_ONESHOT=1` runs everything as before.

**Not covered**

- The per-prompt hooks (the recall reminder, the tool-call hooks) still run under a
  one-shot call. They make no request of their own.
- A machine that only ever runs one-shot calls never runs the catch-up sweep or flushes
  the remember spool. The Stop hook still uploads each real session's own turns.
- Not run on macOS or Windows.

## 2026-12-22 — board: the timeline digest and the preferences block are removed

**What changed**

- **The board has no "Last 7 days" section.** It holds the banner and the note hooks.
  The room the section used goes to notes.
- **`GET /context` serves no preferences block.** A client that asks for the part gets
  `"preferences": ""` and prints nothing. The key stays so that an older client does not
  read `/preferences/top` and render the block itself.
- **Why.** A replay test on real sessions (2026-11-28, N=36) removed each block in turn.
  The agent's first reply did not change (inside A/A noise). Only 7 of 100 timeline lines
  and 2 of 245 preference lines were relevant to their session.
- **Server only.** There is no plugin release. Old and new clients both keep working.
- **`SYNAPSE_PREFS_BLOCK` now does nothing.** Clients keep it for older servers.
- **The data stays.** Timeline events are still extracted and still fed by the git feeder,
  but no session-start block reads them now. Preferences are still stored, and
  `/preferences/top` still serves them.
- **`board_serves` keeps its event and preference columns.** They are empty in new rows.

**What to do**

Nothing. The server image deploys itself.

**Proven**

- Tests: a board built with recent timeline events in the database has the same text as
  one built without them. A request for the preferences part gets the same board and an
  empty block, and a request for that part alone records no serve.

## 2026-12-22 — one-shot `claude -p` calls get no board and are not uploaded (plugin 0.27.0)

**What changed**

- **A one-shot `claude -p` call is not a session.** A script that calls `claude -p` once
  per item ran every plugin hook on every call: each call fetched a board it never read
  and was uploaded as a one-turn episode. One batch job put about 2,700 episodes of
  scraped text into memory that way. Such a call is now served nothing and its
  transcript is not uploaded, whichever script starts it.
- **How a call is recognised** (`plugin/scripts/oneshot.py`). The environment cannot
  tell: `CLAUDE_CODE_ENTRYPOINT` is `sdk-cli` for Remote Control and the desktop bridge
  too. So there are two tests.
  - At session start no transcript exists, so `board_block.py` reads the command line of
    the Claude Code process (`CLAUDE_PID`, else the nearest Claude ancestor): print mode
    (`-p` / `--print`) without `--input-format stream-json` and without `--resume` /
    `--continue`.
  - The upload also runs from the catch-up sweep, in another process, so
    `ingest_hook.py` reads the transcript: every stamped `entrypoint` is `sdk-cli`, and
    the prompts are exactly one with `turnOrigin: sdk` and none of any other origin.
- **A skipped transcript is marked in the cursor file** (`oneshot: true`, the size it
  had). The sweep does not come back to it. If the file grows, it is read whole and
  judged again, and a call that became a conversation is uploaded from its first turn.
- **`SYNAPSE_ONESHOT=1`** switches the guard off, for a user who wants their `claude -p`
  calls in memory. This is a changed default: before, every such call was uploaded.
- Both tests fail open. A process that cannot be read (Windows has neither `/proc` nor
  `ps`), or a transcript from a Claude Code that does not stamp `turnOrigin`, is treated
  as a session, which is the behaviour from before.

**What to do**

1. Run `synapse update`. Nothing changes on the server.
2. A launcher that already passes `--settings '{"disableAllHooks":true}'` or
   `--restricted` needs no change; it never ran the hooks.

**Proven**

- Tests (`tests/test_oneshot_guard.py`): the command-line cases, the transcript cases
  (record shapes cut from real transcripts: a batch call, a batch call with a retry
  notice, Remote Control, the bridge, stream-json with two prompts), the upload skip on
  both paths with the cursor mark, the re-judge when the file grows, and the board hook.
- Live, Claude Code 2.1.355 on Linux: a real `claude -p` call with the two hooks of this
  branch made no `/context` request and logged `ONESHOT skip stop`; the same call with
  `SYNAPSE_ONESHOT=1` requested its board.

**Not covered**

- The other session-start hooks (skills sync, config sync, the git feeder, the remember
  spool, the catch-up sweep) and the per-prompt nudge still run on a one-shot call.
- Not run on macOS or Windows. The `ps` fallback for macOS is covered by unit tests only.
- Codex, Kimi, Hermes and Antigravity hooks are unchanged.

## 2026-12-22 — import: claude.ai and ChatGPT exports from the CLI (plugin 0.26.0)

**What changed**

- **`synapse import claude-ai PATH` and `synapse import chatgpt PATH`.** They import the
  conversations of a vendor's data export from any machine with the client. PATH is the
  zip as downloaded, the folder it was extracted to, or the conversations file. Before
  this, an export went in only through a backfill run on the server box.
- **Two `/ingest` formats, `claude_ai` and `chatgpt`.** Each record is one conversation
  as exported, whole. The server cuts it with the parser its backfill uses, so an import
  and a backfill of the same export store the same turns under the same span ids.
- **Same prompts as the other imports.** An optional date range by each conversation's
  last activity, a summary, a confirmation; `--dry-run` and `--yes`.
- Only the conversations are read. The projects, memories, users and attached files of
  an export are not imported, and a ChatGPT temporary chat is not sent.

**What to do**

1. Let the server image deploy first. A server from before this change answers the new
   formats with a 400; the command names that and imports nothing.
2. Run `synapse update` on a machine that will import an export.

**Proven**

- Tests: the command against the backfills' own parsers stores the same span ids as
  `ingestion.claude_ai_backfill` and `ingestion.openai_backfill`, and a re-run adds
  nothing. The route sends each format to its parser.

**Still open**

- Not run against a live server or a real export yet: the tests use made-up exports.
- A conversation is sent whole and is never cut. One very large conversation is one
  large request, and a proxy with a body limit in front of the server may refuse it.
- The server-side backfills have no date range (`--since-days`).
- The turn count in the summary is an estimate made on the client.

## 2026-12-14 — trust: the label rule is always on, `SYNAPSE_SERVE_LABELLED` is removed

**What changed**

- **No switch.** A work-safe credential is always served by the label rule: an item is
  served iff it is labelled `work-safe` AND its project is in the credential's scope
  (`allowed_projects`, or `*` for every project), own uploads excepted. The setting is
  no longer read; a leftover value does nothing.
- **A reply to a work-safe credential says `work-safe`.** A caller with no credential
  still gets `restricted`.
- **A note's project never decides its audience.** An unstated audience from a
  full-trust machine is stored `personal` and the note is served by the classifier's
  verdict on its text.
- **A mint or enroll without stated projects gets an empty scope.** Nothing is inherited
  from other work-safe devices.

**What to do**

1. Before the image deploys: `synapse-admin labels` must show nothing pending (schema
   072 to 074 applied, backfill done). An unlabelled item is not served.
2. Give every work-safe credential a scope. One with an empty `allowed_projects` reads
   only its own uploads. `*` is every project.
3. Remove `SYNAPSE_SERVE_LABELLED` from environment files. It is ignored.

**Proven**

- The full test suite passes against a scratch Postgres at schema 074. No setting brings
  the old serve back (test).

**Still open**

- The scope functions still hold the pre-072 branch for a plain list
  (`surfaces.episode_scope_sql`, `note_scope_sql`, `kg_pg.scope_predicate`, the
  preferences read). No serving path reaches it: `SurfaceTrust` always hands out the
  typed values. Removing it, and the two marker types with it, is a separate change.
- The client's device-admin help (`plugin/commands/synapse-devices.md`,
  `plugin/scripts/device_admin.py`, `plugin/scripts/config.py`) still says an unstated
  scope is inherited.

## 2026-12-11 — agy: Antigravity harness on the client core (plugin 0.25.0)

**What changed**

- **Antigravity (`agy`) harness adapter.** Added `plugin/synapse_client/harnesses/agy/` and registered it in the client harness registry (`synapse install agy`, `--agy-home`, `synapse status`, `synapse update`).
- **Stdio MCP bridge.** Reads the server URL and device token from `~/.synapse/config.json` at runtime, so no secret is written into `mcp_config.json`.
- **Hooks & turn upload.** Runs on `synapse_client` (`SessionStart` board/preferences/catch-up, `PreInvocation` recall nudge, `PreToolUse`/`PostToolUse`, and detached `Stop` turn upload as `client="antigravity"`).

**What to do on each machine**

- `synapse update` to pull client `0.25.0`.
- On any machine running Antigravity, run `synapse install agy` once to wire the plugin (`synapse update` refreshes already-wired harnesses after that).

**Proven**

- Verified locally with `synapse install agy`, `synapse status`, `agy plugin list`, `agy plugin validate --strict`, and unit tests in `tests/test_agy_harness.py`.

## 2026-12-10 — install: fixes from a clean-machine quickstart test (plugin 0.24.24)

**What changed**

- **Claude Code off `PATH`.** Claude Code's own installer puts `claude` in `~/.local/bin`
  and on Windows leaves that directory off `PATH`. `synapse login` then found no CLI and
  took the `settings.json` route, which needs two restarts. The client now also looks in
  `~/.local/bin`, so the plugin installs through the CLI.
- **First boot no longer crashes the pollers once.** The Postgres health check ran over
  the unix socket and passed against the temporary server the image runs while it applies
  the schema. The app services started, got "Connection refused" and restarted. The check
  now goes over TCP, which answers only once the real server is up.
- **The installer names the right next command.** It ended with "Now run: synapse login";
  a server set up with `bootstrap` needs `synapse login --token`. It now prints that, and
  plain `synapse login` for a server with sign-in.
- `synapse --version` works, the same as `synapse version`.
- `docs/install.md`: the verify step's wait is up to about 6 minutes, the Windows first
  build takes 7 to 20 minutes, the Claude Code `settings.json` route is described, and
  troubleshooting covers `docker compose up` over SSH on Windows.

**What to do on each machine**

- `synapse update`.
- On a server run from this repo's `compose.yml`: the next `docker compose up -d` recreates
  the Postgres container once, because its health check changed. The data volume is kept;
  expect a restart of a few seconds. A server with its own compose file is not affected
  until that file takes the same change.

**Proven**

- The quickstart ran as written on a fresh Ubuntu 24.04 VM and a reset Windows 11 VM, from
  an anonymous clone: install, verify step, and a new Claude Code session that recalled an
  earlier one. A first boot of the bundled Postgres with the new check turned healthy only
  after TCP answered.

**Open**

- The Claude Code fix and the health check were not re-run on Windows after the change.
  The health check waits up to about 4 minutes for a first boot (180 s grace, then 5
  tries); first-boot time on Windows was not measured.

## 2026-12-03 — trust: two levels, a label on every item, one serving rule behind a switch

**What changed**

- **Two trust levels, `full` and `work-safe`.** Schema 073 renames `restricted`. It is the
  same level; the server reads the old spelling for one release (stored rows, the `trust`
  field released clients send, OAuth claims), and replies still say `restricted` until
  the switch below is on. No client change.
- **Every episode, timeline event and preference gets an audience label** (schema 072),
  as notes, web research and KG facts already have. The poller labels every episode from
  its whole text, newest first; a timeline event takes its source episode's label; the
  rest and the preferences are labelled from their own text. Job search, interviews,
  recruiters, offers, salary and career moves are `personal`. A rewritten text loses its
  label and is judged again.
- **`SYNAPSE_SERVE_LABELLED`, off by default.** Off: a work-safe credential is served
  exactly as a restricted one was. On: one rule for every kind of item, served iff
  labelled `work-safe` AND its project is in the credential's scope, own uploads
  excepted, nothing unlabelled. Scope is `allowed_projects`, or `*` for every project.
- **`synapse-admin labels`** prints coverage per kind (work-safe, personal, pending);
  `--run --workers N` works through the backlog. Poller knobs:
  `SYNAPSE_EPISODE_AUDIENCE_BATCH` / `_CALLS` / `_WORKERS`.
- With the switch on, a note's label no longer follows credential scopes (rule 3 of the
  audience precedence is off), so widening one scope cannot relabel later notes.
- **Notes are labelled from their text** (schema 074). `notes.content_audience` holds the
  classifier's verdict on hook and body; `notes.audience_source` says whether the stored
  audience was passed to `remember` (`explicit`) or derived. With the switch on, a
  stated audience decides and otherwise the verdict does; no verdict is no serve.
  `notes.audience` is not rewritten, so with the switch off nothing changes. Rows older
  than 074 are treated as derived, because nothing recorded which ones were stated.
- With the switch on, a work-safe credential's `remember` is reconciled only against
  notes it could be served, and a mint or enroll without stated projects gets an empty
  scope (off: it inherits, as before).
- Only a full-trust caller can state that a note is `work-safe`. From a work-safe
  credential the value is not a statement, and the note waits for the classifier.
- **The labeller cannot be stalled by one text.** A turn, note, timeline event or
  preference that breaks every call
  gets a strike per cycle, is tried alone after three, and is written `personal` only
  when a probe call before and after it succeeds. An outage labels nothing.
- Every window of a turn starts with the request the turn answers. A label from an older
  prompt version is pending again (and stays served as it is until relabelled).
- Schema 072 no longer creates an index on the label column, runs each VALIDATE as its
  own statement, and sets a `lock_timeout` of 5 seconds. If it stops on the timeout, run
  it again.

**What to do**

1. Let the image deploy. Nothing is served differently: the switch is off.
2. Apply `schema/072_audience_labels.sql`, `schema/073_work_safe_trust.sql` and
   `schema/074_note_content_label.sql` (`scripts/apply_schema.sh`). Image first, then the
   files. All three are optional for boot.
3. Run `synapse-admin labels --run --workers 8` in the poller's container. The poller's
   own defaults would need more than a week for the existing store. Scaled from a
   measured sample of 201 real turns (Haiku 4.5, 10 windows per call): 470,000 windows,
   50,000 calls, about 200 million input tokens and 5 million output tokens, about 16
   seconds per call, so about 27 hours with 8 workers. The
   model is `SYNAPSE_EPISODE_AUDIENCE_MODEL`, else `SYNAPSE_LLM_MODEL`, else Haiku 4.5.
   The run can be stopped and started again.
4. Run `VACUUM (ANALYZE) episodes` when it is done. Each label write added one entry to
   every index of `episodes`.
5. If a note's audience was reviewed by hand and must not follow the classifier, state it
   again: `remember(..., audience=...)`.
6. When `synapse-admin labels` shows nothing pending, set `SYNAPSE_SERVE_LABELLED=1` on
   the MCP server and in the environment where `synapse-admin mint` runs.
7. Only then mint a work-safe credential for a harness that sends what it reads outside
   your control, with its projects stated (`synapse-admin mint <label> --projects <p>`).

**What was proven**

- With the switch off, every scope predicate is the pre-change SQL text, the filter values
  have their old types, and wiping or flipping every new label changes nothing a work-safe
  credential is served on any read path (tests).
- With the switch on, a credential scoped to one project is served no item that is
  labelled personal or not labelled, on recall, full turns, fetch, session fetch, board
  counts, timeline, preferences, notes and facts; `*` serves by label alone.
- With the switch on, a note is served by its stated audience or else by the verdict on
  its text, and a work-safe write is matched against no note outside that set. With the
  switch off the note statements name no 074 column.
- No recall or fetch path reads `chunks` or `session_summaries`; the two generic search
  legs are only called for `episodes` and now refuse any other table under the rule.
- Local scratch Postgres only. Nothing was applied to or read from production.

**Still open**

- With the switch on, a note is not served to any work-safe credential between a write
  (or an edit) and the poller's next labelling cycle, the writer included.
- The cost and duration of labelling the existing store are scaled from 201 turns of
  three projects; tokens are counted from characters (4 per token), because the CLI
  client reports none. Other projects can have longer or shorter turns.
- The classifier is not the same on every run. On the sample, 34 to 37 of 201 turns were
  `personal` in three runs at 40 windows per call. A known private clause deep in a
  technical turn was missed in 3 of 5 runs at 40 windows per call and in 0 of 8 at 10,
  so 10 is the default. Eight runs is not proof that it is never missed.
- One kind of miss stays on Haiku 4.5: a technical turn with one phrase that ties it to
  a job interview was `work-safe` in 2 of 4 runs when its windows shared a call with
  other turns, and `personal` in 3 of 3 runs on `claude-sonnet-5-5`
  (`SYNAPSE_EPISODE_AUDIENCE_MODEL`). The stronger model was tried on 24 turns only; its
  cost for the whole store is not measured.
- A label write is not a HOT update on a full table page, with or without an index on
  the label (measured on a scratch database). The cost is index growth during the
  backfill, which the VACUUM in step 4 makes reusable.
- The old serving path and the `restricted` spelling are removed in a later release.

## 2026-11-16 — hermes: a turn that grows is uploaded once (plugin 0.24.23)

**What changed**

- **The fault.** When Hermes added rows to a conversation after a turn was uploaded (a
  background task's report and the reply to it), the client took the longer turn for a new
  one and uploaded all of it again. The user's message was stored twice.
- **The provider keeps a record of the rows it has shipped,** one per server, under
  `~/.synapse/shipped/hermes/`. A turn that grew sends only its new rows. The reply to a
  report Hermes wrote is an episode of its own; the report's text is not sent.
- **Hermes's session store is consulted, never used as the text.** The text and its order
  still come from the list Hermes hands the provider, which Hermes has already scrubbed
  of secrets. `state.db` is read by row id for a label the list lost, for who started a
  gateway turn, and to check a row is stored. When the store cannot be read, the client
  does what it did before and says so once in the log.
- `synapse private off --forget` clears the session's record too, and a running Hermes
  notices: the turns the server dropped as private go up at the next upload, with no
  restart.
- `synapse import hermes` shares the record, so an import after live use, or live use
  after an import, adds nothing. It sends stored text as it is, as before; the server
  redacts credentials at ingest.

**What to do on each machine**

- `synapse update`, then `hermes gateway stop` so the next `hermes` loads the new
  provider. Nothing to do for Claude Code or Codex.

**What was proven**

- A real Hermes v0.23.1 run through the gateway with a capture of what the client sent: a
  background task stored once with its reply apart, a pasted key never on the wire, a
  model switch, a compaction, private mode with `--forget`, and an import that added
  nothing.
- Against a copy of the 0.24.22 cut and uploader on 2,000 random conversations and the 23
  sequences six independent reviews produced: the same or better on all but one shape.

**Still open**

- After a run fails and the user switches model, the next message typed is not stored, as
  before. Steered messages and the instruction inside a `/skill` run are not stored, as
  before. A rewind cannot withdraw rows already sent.
- One shape found only by random testing stores one message less than 0.24.22 did: a
  message folded into a marker row after a failed run, when a later list shows the rows
  apart. A test marked as an expected failure keeps it in view.
- Not yet run on Windows outside CI.

## 2026-11-14 — client: Hermes and Codex setup says what is true; presets lower the episode floor (plugin 0.24.22)

**What changed**

- `synapse status` says when Hermes has Synapse installed but runs another memory
  provider, and names the command that switches. It said "wired". `synapse update` says
  the same.
- The hint to switch providers keeps `--hermes-home` when a home was given.
- The Codex trust step is printed only when Codex would ask: a new, changed or never
  trusted Synapse hook. Otherwise login says Codex already trusts the hooks.
- `synapse login` on a machine set up with `--token` says the stored token is in use.
- In a Hermes session where Synapse is off (a chat platform, the API server), the model is
  no longer shown the memory tools. Calls were already refused.
- **Presets:** `voyage.env` and `openrouter.env` set `SYNAPSE_RECALL_FLOOR=0.40`, down from
  0.60. At 0.60 recall served no episodes for questions memory could answer.

**What to do on each machine**

- `synapse update`. With Hermes, then `hermes gateway stop`.
- A server set up from a preset with `SYNAPSE_RECALL_FLOOR=0.60` in its `.env`: change it
  to `0.40` and `docker compose up -d`. A server that sets its own value is not touched.

**What was proven**

- Each client fix on a real Hermes v0.23.1 and Codex setup, before and after. The tool
  change against Hermes's own memory manager on v0.23.1 and main.
- The floor on 150 answerable LongMemEval-S questions: 2 lose their episodes at 0.40, 22
  at 0.50, 60 at 0.60. Of 752 real recalls, 0.7% fall under 0.40 and 13.6% under 0.60.

**Still open**

- A Hermes background task's report still makes the client upload the turn that started
  it a second time. A first fix cut ordinary turns in two and was held back.

## 2026-11-14 — board: the server records what each session start was served (plugin 0.24.21)

**What changed**

- **New table `board_serves` (schema 071, optional).** One row per `GET /context` that
  built the board or the preferences block: the note (`n:`), event (`t:`) and preference
  ids in the order the reply shows them, a sha256, line count and token estimate of each
  block, the preferences text (at most 7 lines; preferences have no history table), and
  the session id, project, surface, trust and User-Agent. Stored episodes do not hold the
  injected text, so before this no board line could be measured.
- **The reply does not change.** The row is written after the reply is sent, as a
  background task, and any failure is dropped. A database without 071 records nothing.
- **The client names the session.** Claude Code and Codex send the hook payload's
  `session_id`, Hermes the id `initialize` gets, as `?session=`: the id its turns are
  uploaded under. A session whose private-mode marker is set or unreadable is not named,
  and the server records nothing for a session in `private_sessions`.
- Rows older than 180 days are deleted by the writer, at most once an hour.

**What to do on each machine**

- Server: `scripts/apply_schema.sh "$SYNAPSE_DB_URL"` (071 is not manual), then deploy.
  Before 071 the new image records nothing and runs as before.
- Clients: `synapse update`. A client before 0.24.21 is recorded without a session id.

**What was proven**

- On a scratch database with the full schema: the route's text is byte-identical to
  `build_board` and `top_block`; the recorded ids equal the `n:`/`t:` ids parsed from the
  served text, in order; a private session gets no row; a restricted device's row holds
  only what it was shown; a database without the table records nothing.

**Still open**

- The row records what the server sent, not what the model kept: Codex drops a reply
  that comes after its deadline, and a continuing Hermes session restores its stored
  prompt.
- Clients before 0.24.11 read `/preferences/top`, which is not recorded.
- The board hash changes whenever the banner's episode count does; per-line questions use
  the ids.
## 2026-11-14 — client: Claude Code hooks find Python on Windows (plugin 0.24.20)

**What changed**

- **The hooks no longer need `python3` on Windows.** A python.org install has no
  `python3`, and the Microsoft Store stand-in answers in its place, so every Claude Code
  hook failed with "Python was not found": no board, nothing uploaded. On Windows each
  hook now goes through `plugin/bin/synapse-python`, which uses the first of `python3`,
  `python` and `py -3` that is Python 3.11 or newer, and runs the hook once. With none, a
  session shows one line naming the fix. The MCP headers helper, the `bin/` shims and the
  slash commands use the same lookup.
- **Linux and macOS run the hooks as before:** `python3`, with one shell test in front.
- `synapse status` and `synapse login` say on Windows when the hooks will find no Python,
  or no Git for Windows (Claude Code runs plugin hooks with its Git Bash).
- **Hook logs on Windows** go to the temp folder. They went to a folder that does not
  exist there, so nothing was written.
- Installer: the note about a plugin that points at another server is kept, and an update
  on an enrolled machine no longer ends with "Now run: synapse login".
- `docs/install.md` has the Windows steps where a Windows user meets them, with PowerShell
  commands.

**What to do on each machine**

- `synapse update`, then restart Claude Code or run `/reload-plugins`. Nothing else: on
  Windows a machine that worked around this with a `python3` of its own keeps working.

**What was proven**

- On a Windows 11 machine with python.org Python and a dead `python3`: a session got the
  board, its turns were uploaded and recall worked, with no "Python was not found" line.
  With no Python at all: one line at session start. On Linux: a session with the new
  hooks got the board, the tools and uploaded its turn; hook start time is unchanged.

**Still open**

- Claude Code on Windows without Git for Windows runs hooks in PowerShell, where they do
  not work. `synapse status` says so.

## 2026-11-14 — hermes: `synapse import hermes` imports past Hermes sessions (plugin 0.24.19)

**What changed**

- **New command.** `synapse import hermes` reads `<hermes_home>/state.db` and uploads the
  turns of past Hermes sessions, with their original times. `--hermes-home PATH` names
  another home, `--dry-run` shows the summary and sends nothing, `--yes` skips the
  confirmation. Plain `synapse import` still imports Claude Code history.
- **The live provider's rule decides what is imported.** Only local sessions of this
  machine's owner. Chat platforms, the API server, cron, subagents, tool sessions, a
  session another person or agent wrote a turn in, a private session and a session that
  continues one are skipped, and the summary says how many and why.
- **No duplicates.** A turn the provider already uploaded gets the same id from the
  import, so importing after live use, or live use after an import, adds nothing. Copies a
  branch or a compressed continuation holds of its parent's turns are left out.
- The store is opened read-only and nothing under the Hermes home is written. A store
  schema this client does not know stops the import before anything is read.

**What to do on each machine**

- `synapse update`, then `synapse import hermes` where Hermes has history worth keeping.
  Each imported turn runs extraction on the server's LLM, so bound a first import by date.

**What was proven**

- On a real Hermes v0.23.1 store: sessions the provider had uploaded added nothing; a
  session deleted on the server came back with the same ids and times; a live turn after
  the import made no duplicate; private, API-server, subagent and tool sessions added
  nothing.

**Still open**

- The model recorded is the session's last one, for every turn of a session that switched.
- A store from before Hermes kept creation receipts has no record of who created a local
  chat, so those chats are skipped.

## 2026-11-14 — hermes: Synapse works in Hermes on Windows, and Windows client fixes (plugin 0.24.18)

**What changed**

- **Hermes on Windows.** Hermes names the machine's owner `sid:<sid>` there. The provider
  now reads the same SID, so a local Hermes session on Windows gets the board, the tools
  and its turns uploaded. Before, every session on Windows got nothing. When the SID cannot
  be read, no session matches and Synapse stays off.
- **Outbox on Windows.** Two processes draining the outbox at once could drop a payload as
  unreadable. It is now left to the other process; a payload can be sent twice, and the
  server keeps one copy.
- **Private mode on Windows.** With a file where the private folder goes, a session read
  as not private. It now reads as unknown and nothing is sent.
- **Installer on Windows.** Only the default Synapse home is added to the user `PATH`.
- CI has a `Windows client` job: the SID against the OS and against Hermes's own identity
  code, and the client's install, wiring, hook and Hermes tests.

**What to do on each machine**

- `synapse update`. On Windows with Hermes, then `hermes gateway stop` so the next
  `hermes` loads the new provider. Nothing changes on Linux or macOS.

**What was proven**

- On a Windows runner: the SID equals `whoami /user` and the subject Hermes v0.23.1 mints
  for a same-user client. On a Windows 11 machine: a Hermes chat stored the owner's `sid:`
  subject and its turns reached the server.

## 2026-11-14 — docs: a new user's install works as written for Claude Code, Codex and Hermes (plugin 0.24.17)

**What changed**

- Docs only, no client code. The install guide, README Quick start, `.env` presets and
  the client READMEs now match what a new user meets, found by a full rehearsal on a fresh
  server with all three harnesses.
- New in the guide: prerequisites, `SYNAPSE_OWNER_NAME` and `SYNAPSE_TIMEZONE` set before
  the first session, a second machine (`mint --full`), Codex's trust and per-tool approval
  prompts, the Codex history backfill, how Hermes picks up the provider and what
  `--replace` does, and Postgres on loopback for a laptop.

**What to do on each machine**

- Nothing. `synapse update` brings the new READMEs.

**Still open**

- A Hermes background `delegate_task` uploads its turn twice; `synapse status` says Hermes
  is wired while another provider is active; re-running login repeats the Codex trust nudge.

## 2026-11-14 — hermes: the client no longer guesses which sessions hold copied turns (plugin 0.24.16)

**What changed**

- **The guessing is gone.** Since 0.24.10 the Hermes provider counted turn starts to
  guess that a session "said to be new" held turns copied from a session nothing names.
  It was built for the fork of the ACP adapter's own session manager. `hermes acp` does
  not run that manager: it runs its sessions in the gateway, where a fork is a branch
  that names its original. And the guessing kept ordinary turns from being uploaded: a
  chat whose first message got no reply, and a first turn whose upload never ran.
- **Two rules stand in its place.**
  1. An ACP session with no gateway identity gets nothing from Synapse, as a
     chat-platform session does. That is the adapter's own session manager. Its forks
     name no session, so a private one could not be followed.
  2. The first upload an agent makes for a session looks back ten turns, whatever
     Hermes says of how new the session is.
- **A branch is still known by its row.** Private mode follows the parent the row
  names, the server is asked once, and `settled/` records it. None of that changed.
- **Old `copied/` records are read for one more release.** A session a 0.24.10 to
  0.24.15 client recorded there, and one that goes on from it, uploads only the turns
  that end in it from now on. No new record is written.
- In the core, `TurnUploader` lost `begin`, `begins=` and `copied=`. The provider's
  `on_turn_start` keeps the model name and the author check.

**What it costs**

- An agent whose first upload for a session shows more than ten finished turns sends
  the last ten. Before, a session Hermes called new sent them all. This needs a session
  none of whose uploads ran. The same limit holds after `synapse private off --forget`
  when the agent uploaded nothing for the session before it went private.
- `/private` typed in an ACP session outside the gateway is refused: that session
  uploads nothing.

**On each machine**

1. `synapse update` for plugin 0.24.16. Nothing to migrate, nothing on the server.
2. Restart Hermes where it is running (`hermes gateway stop`; the next `hermes chat`
   starts it again): a running process keeps the plugin code it loaded.

**Proven**

- Tests: `tests/test_hermes_copied_turns.py` (18) replays Hermes's recorded orders of
  hooks: both rules, the turns the guessing lost, and the old `copied/` records. Eleven
  mutations (each rule out, each read of an old record out, the last-turn exception
  widened) were each caught.
- Against the Hermes checkout at bca51750: `tests/test_hermes_integration.py` and
  `tests/test_hermes_checkout_names.py` (19, both plugin isolation modes). Two new
  tripwires: `hermes acp` builds its agent with no session manager, and a branch writes
  the row that names its parent before it copies a row. CI has no Hermes checkout, so
  these ran on cortex only.
- In a real gateway at bca51750 with the real plugin and a local fake server, through
  the gateway API and through `hermes acp`: a branch or fork of a session on the record
  stores its own turn only; one of a private session gets its row on the server and
  uploads nothing; one of a private session whose marker had lapsed asks the server
  first, and uploads nothing. `/private on` still works in an ACP session.
- An independent review of the commit found no order of Hermes's hooks that uploads a
  private session's turn under another id, and none that loses a turn beyond the cost
  above.

**Open**

- **Nothing shipped for Hermes has run on upstream Hermes head.** Every run used the
  checkout at bca51750. Head (d3d4ee4c, 2026-11-14) was read, not run. Read there: the
  store, branch and memory-provider files the client reads are byte-identical, and the
  source lines the tripwires check are the same. To run it, on a machine with a Hermes
  checkout at head and its `.venv`: `SYNAPSE_HERMES_CHECKOUT=<checkout> pytest
  tests/test_hermes_integration.py tests/test_hermes_checkout_names.py`.
- A session seeded with another session's messages (`session.create` with messages and
  no parent) names no session they came from. Its first upload sends up to ten of the
  copied turns, whatever the session they came from was. Unchanged.
- The `copied/` path, with `messages.joined` and the look-back of 0, can go in the
  release after this one. Nothing prunes `settled/`, `copied/` or `inert/`.
- **With `gateway.managed_workers: true`, Synapse is off in every session.** Found in
  this work, and not new in this version: Hermes runs each turn in a worker process and
  hands its agent no `chat_type`, so the session does not read as a local one. Run at
  bca51750 with the real plugin: three turns, no request at all. The setting is off by
  default, and Hermes allows it only for a CLI session on a custom provider. The
  README said until now that such turns were uploaded without context; that was read
  from the source, not run, and wrong. Not decided: whether to accept such a session.
- Not run: a real `hermes chat` or TUI client.

## 2026-11-14 — hermes: `/private` takes the session it is typed in off the record (plugin 0.24.15)

**What changed**

- **Hermes has a `/private` command.** Before, private mode in Hermes was only
  `synapse private on <session-id>` in a terminal, and you had to find the id. Hermes
  hands a plugin command the id of the session it was typed in, so the command needs
  none.
- **`/private on`** is the same toggle (`private_toggle.Toggle`): the marker on this
  machine and the row on the server. It answers ON only when the server has confirmed
  the row. What was uploaded before stays stored.
- **`/private`** alone and **`/private status`** say where the session stands.
- **There is no `/private off`.** Private mode covers whole sessions. `/private off`
  says so and changes nothing: to go back on the record, start a new session.
- **Only the owner's own local sessions.** Hermes runs a plugin command on every
  surface, and in a messaging chat anyone can type it. The command applies the rule the
  provider applies to a session, and refuses anywhere else before any request or file.

**On each machine**

1. `synapse update` for plugin 0.24.15. Nothing to migrate, nothing on the server.
2. Restart Hermes where it is running (`hermes gateway stop`; the next `hermes chat`
   starts it again): a running process keeps the plugin code it loaded.

**Proven**

- Tests: `tests/test_hermes_private_command.py` (88). Eleven rules of the command were
  taken out in turn; the tests failed each time.
- In real Hermes bca51750 with the real plugin and a local fake server, in both plugin
  isolation modes: `/private on` through `slash.exec` (what the CLI, the TUI and
  Desktop send), through `command.dispatch`, and typed in an ACP editor session. Each
  made one `PUT` and one `GET`, and the turns after it made no upload. A second session
  made private before its first turn uploaded nothing. The gateway's `commands.catalog`,
  which the CLI reads first, lists `private` after the first turn.
- With the server answering 500, the reply says FAILED and that the session is not off
  the record; with a server that takes 8 seconds for a request, the reply comes after 16.
- `tests/test_hermes_integration.py` runs the command through Hermes's own dispatch;
  CI has no Hermes checkout, so those cases ran on cortex only.

**Open**

- **`/private` is unknown in a gateway started just now, until the first message of
  the first session has been sent. That message is uploaded.** Hermes loads a memory
  provider with the first agent it builds, and its plugin discovery skips a memory
  provider. A gateway that `hermes chat` started exits after ten idle minutes, so this
  is the first session after a break. Hermes says the command is unknown; nothing says
  ON. A second, stand-alone plugin for the command alone would close this. It is not
  built: it adds a second plugin folder and an entry in Hermes's enabled-plugins list.
- Not run: a real `hermes chat` or TUI client (the runs sent their requests to a real
  gateway), `gateway.managed_workers`, and the classic CLI's own-process fallback off
  the gateway.
- The stand-alone TUI backend (`python -m tui_gateway.entry`) takes the gateway's lock,
  so the provider uploads nothing from it. At bca51750 no product code starts it: the
  TUI and Desktop attach to the gateway. The backend takes the same lock at upstream
  head d3d4ee4c (read, not run).

## 2026-11-14 — recall: callers are told the name to use in a query about the owner (no schema change)

**What changed**

- **The fault.** Facts are third-person sentences under the owner's name. Every
  recall query is written by a model, and a model asked "what do I like?" searches for
  "what do I like": a query with no name in it and no word a stored fact shares. Vague
  owner questions ("what do I own?", "what am I working on?") came back with whatever
  else used their other words and no notes; the same questions with the owner named
  returned the owner's facts and three notes each.
- **One sentence, in two places.** The server instructions (the only text every MCP
  client always loads) and the board (for a client that reads only the board) now say:
  `Memory is written in third person and calls the user "<name>": in a recall query about
  the user, write "<name>", not "I" or "my".` The name is `SYNAPSE_OWNER_NAME`.
- **Who is not told.** An install with no name set gets no sentence: its facts say "User",
  which a first-person query already finds. A restricted surface gets none on its board:
  it is not served the owner's facts and is not told the owner's name.
- **The query is not rewritten on the server.** The caller knows whether an "I" in its
  query is the owner or part of a quoted phrase; the server would be guessing.
- This had to wait for the facts. With half of them worded "User", naming the owner
  found the named half and lost the rest (entry below).

**What to do on each machine**

An install that set `SYNAPSE_OWNER_NAME` after it had stored facts runs
`scripts/rename_owner_in_facts.py` first (entry below): while old facts still say "User",
a query that names the owner loses them (rank 1.05 -> 5.85 on the 20 such questions).
Then take the new image. No client change: the board text is the server's.

**What was proven**

- `tests/test_tool_surface.py`: the instructions carry the sentence and still fit Claude
  Code's 2 KB cut (1,345 bytes with a four-letter name). `tests/test_board.py`: the board
  carries it, with the configured name, and not when no name is set or the surface is
  restricted.
- The stored facts were renamed on prod on 2026-11-14 (entry below). Two full
  classification runs proposed 4,320 and 4,326 facts. The plan that was applied kept only
  the words both runs named, 4,212 facts, after 97 facts the runs disagreed on and 14
  read as wrong by hand were left out ("User and Sam are neither lexically nor
  vector-similar": the word is talked about, not used). Backup in
  `kg_owner_rename_20261114`. Live facts with a capital "User": 3,180 -> 221. Facts on
  the owner's entity that say "user" and never the name: 1,304 -> 21.
- The 60 owner questions on prod, before and after the rename (a fact not served counts
  as rank 21). Asked with the owner named: 54/60 at rank 3.37 -> 60/60 at rank 1.15.
  Asked in the first person: 58/60 at rank 1.70 -> 59/60 and 58/60 at ranks 1.40 and
  1.73 over two runs, so the rename cost first-person questions nothing. The 20 questions
  whose fact said "User": named 16/20 at rank 5.85 -> 20/20 at rank 1.10.

**Open**

- The 140 golden-generator calls ingested on 2026-11-09 listed facts beside the owner's
  name, so a question that names the owner drew them: 91 of the 333 episodes served for
  the 60 named questions, against 6 of 319 in the first person. They were deleted from
  prod on 2026-11-14 (no chunk or fact cited them; backup in
  `episodes_harness_purge_20261114`). The contamination guard keeps new ones out.
- A first name also matches a namesake's older facts; the extraction rule that tells
  them apart covers new facts only.
- The same sentence is not in the clients' own prompt nudges.

## 2026-11-14 — hermes: a turn's upload runs after `sync_turn` has returned (plugin 0.24.14)

**What changed**

- **`sync_turn` made its requests inside the call.** Hermes's guide says the hook must
  not block. Hermes runs it on one worker for each agent. That worker also runs the
  agent's prefetches and the two hooks of `/new`, and Hermes takes a call past 30
  seconds for a stuck one. One call asked the server about each session the turn's
  session continues, sent a batch for each few turns and drained the outbox the home
  shares. With six batches in the outbox and a server that took 6 seconds for a request,
  one call ran 42 seconds.
- **Now the hook hands the upload over and returns.** The provider has a thread of its
  own (`background.py`, started through Hermes's `spawn_context_thread`). It runs one
  upload at a time, in the order the turns ended, with the same upload code and the same
  private-mode checks as before. It ends when no upload is left.
- **The session a turn is for is settled in the hook.** Hermes can move the agent to
  another session (`/new`) before a waiting upload is sent. The upload still goes under
  the session its turn ended in, and private mode is checked for that session when the
  upload runs.
- **`shutdown` waits at most 5 seconds for the uploads handed over.** Hermes calls it as
  it closes a session, after `on_session_end`.
- **At most 16 uploads wait.** With a server that answers nothing, each upload takes its
  whole timeout (20 seconds). One more turn is not queued: it goes up with the next
  upload that runs.

**On each machine**

1. `synapse update` for plugin 0.24.14. Nothing to migrate, nothing on the server.
2. Restart Hermes where it is running (the gateway daemon, an open TUI or Desktop): a
   running process keeps the plugin code it loaded.

**Proven**

- Tests: `tests/test_hermes_background_sync.py`. The hook is back before its request is
  answered. Uploads keep the order of their turns. A backlog in the outbox does not keep
  the hook. A turn handed over with no session id is not sent under the session the
  agent went to since, with the old session on the record or private. Three of the new
  rules were taken out in turn; the tests failed each time. Every other Hermes test
  runs its uploads on the new thread too.
- In real Hermes bca51750 (`tests/test_hermes_integration.py`, both plugin isolation
  modes): with a server that takes 1.5 seconds to answer, Hermes's worker has run the
  hook in under 1 second, and Hermes's own shutdown waits for the upload in flight.
  Without the wait in `shutdown` that test fails in both modes.
- In a real Hermes gateway and through real `hermes acp`, against a fake server: a
  branch or fork of an open, a private and a lapsed-private session gives the same
  uploads as 0.24.13 (the child of a private session uploads nothing). With six batches
  queued and a server that takes 6 seconds a request, the next turn ran while the
  backlog went up; all eight turns arrived and the outbox ended empty.

**Still open**

- An upload that waits in memory when the process is killed is not in the outbox. The
  session's next agent sends its turns: a resumed session looks back ten turns.
- An upload still running after the 5 seconds at close has its batch in the outbox. A
  later drain sends it, not sooner than 60 seconds after its request began.
- A turn not queued at the limit leaves the uploader's count of turn starts one too
  high, as a sync that Hermes's gate skipped always did. That count is used only for a
  session that holds copied turns.
- Hermes's gate no longer sees a slow Synapse server, since the hook returns at once.
  The limit of 16 waiting uploads is what bounds the work now.
- The 0.24.10 notes say Hermes records no origin for an ACP fork. Run at Hermes bca51750
  on 2026-11-14, a `hermes acp` fork is a recorded branch: its row names its parent.
  The rules 0.24.10 added for forks with no recorded origin are still in the code.
  Whether to remove them is not decided.

## 2026-11-13 — codex: a turn is uploaded with its model and cwd (plugin 0.24.13)

**What changed**

- **Codex turns after a session's first were stored with no model and no cwd.** Codex
  writes a turn's `turn_context` record, which carries both, just before the turn's user
  message. The Stop hook cut each tail forward to that user message, so the record was
  never sent. In prod, 200 of the 1,142 Codex episodes of the last 60 days have neither.
  The project label was not affected: the hook sends it apart from the records.
- **Now a tail is sent as read.** What Codex writes between two turns goes along
  (lifecycle events, injected instructions, the next turn's `turn_context`). The server
  reads the `turn_context` and skips the rest.
- **A tail that starts inside a turn sends the whole rollout again.** That is a tail with
  an assistant message, a tool call or a tool's output before its first user message: a
  sweep shipped the turn half written, or its last records landed after the hook had
  read. The turn's start is before the cursor, and the server drops the turns it already
  holds. Before, when the same tail also held a later user message, the rest of the turn
  was cut away with the tail's start and never sent.
- **A tail of lifecycle events alone is sent as it is.** It used to send the whole
  rollout again.

**On each machine**

1. `synapse update` for plugin 0.24.13. Nothing to migrate, nothing on the server.

**Proven**

- Tests: `tests/test_codex_ingest_retry.py` (a later turn is posted with its
  `turn_context`, and the server's parser gives its episode the model and cwd) and
  `tests/test_client_server_rule_parity.py` (the hook and the server's parser agree on
  what belongs to a turn). Each of the hook's new rules was taken out in turn (7
  changes); the tests failed every time.

**Still open**

- Episodes already stored keep their empty model and cwd. This change repairs none.
- A turn shipped half written and then whole is stored twice, once as the half: the two
  end on different items, so the server takes them for two turns. That was already so
  for a tail with no user message in it.
- Sending the rollout whole is one large request for a long session. It happens only for
  a tail that starts inside a turn.
- A user message whose text Codex carries as `output_text` is a turn for the server and
  not for the hook (a known difference, marked in the parity test).
- Not run in a real Codex session: Codex on cortex cannot run either configured model.
  The shapes come from the 30 rollouts on cortex: in each of their 79 later turns the
  `turn_context` sits between the turn before and the user message.

## 2026-11-13 — hooks: the shipper reads from its cursor, and the waiting hooks import less (plugin 0.24.12)

**What changed** (the detail and the measurements are in the pull request)

- **Claude Code's shipper reads from its cursor.** After every turn the detached
  worker parsed the whole transcript to find the few records past its cursor. It now
  looks at the size first (an unchanged file is not opened) and reads from the cursor
  on. On a 32.6 MB transcript: about 0.4 s and 95 MB before, 10 to 20 ms and 20 MB
  after.
- **The private check is as strict as before.** A transcript is held back while any
  session id its records carry is in private mode. The cursor entry now keeps those
  ids (`sids`, in `ingest_cursors.json`), so the ones before the cursor still count.
  An entry with no ids (from an older plugin, or after a failed first upload), a file
  with more than 64 ids and a truncated file are read whole.
- **The hooks a user waits for import less.** The six hooks that run at each prompt,
  after each recall and after each turn loaded the request stack and `dataclasses`
  without using them. They take about half the time now (each prompt: 130 ms before,
  69 ms after, on cortex).
- **For code that uses the core:** `Settings` is an immutable class written out by
  hand. A changed copy is `settings.replace(...)`; `dataclasses.replace(settings, ...)`
  no longer works. `config.SURFACE` is worked out at its first read, and Codex's
  `common.SURFACE`, which had no reader, is gone.

**On each machine**

1. `synapse update` for plugin 0.24.12. No setting to change and nothing to migrate: the
   cursor file is read as it is, and each entry gains its ids at its next upload.
2. Nothing on the server.

**Proven**

- Tests: `tests/test_ingest_hook_cursor.py` (the cursor read and the private check),
  `tests/test_hook_imports.py` (runs the six hooks and fails when one loads the request
  stack again), `tests/test_client_core_settings.py`. 42 single changes to the new
  rules were tried, and the tests failed on each.
- Measured on cortex on a real 32.6 MB transcript, and over 40 runs of each hook, old
  and new taken in turn.

**Still open**

- **The flag hooks still load the settings.** What is left is `json`, `pathlib`, `typing`
  and `hashlib` (the device token's fingerprint). A module that only reads flags would
  bring the four hooks closer to a bare interpreter. Not done: it is about 20 ms a
  prompt, for a parity test on every flag.
- **A file rewritten in place without shrinking below its cursor.** The records before
  the cursor are not read again, so a session id that only the new content holds there
  is not seen. No record of a private session is sent either way: each batch is checked
  where it leaves (`_post_records`). What is lost in that case is holding back the rest
  of the file.
- The two shippers are still two files; merging them comes later.
- Not run on Windows or in a real Codex session.

## 2026-11-13 — session start: the board and the preferences are one request (plugin 0.24.11)

**What changed** (the detail is in the pull request and `docs/client-harnesses.md`)

- **A session start is one request.** `GET /context?parts=board,preferences` returns
  the board and the preferences block together, and the server renders the block.
  Before, every client also read `/preferences/top` and rendered the block itself; in
  Claude Code that was a second hook and a second Python process.
- **Only the parts asked for are built.** A request with no `parts` gets the board
  alone, which is what every client released so far sends: their replies are unchanged.
- **Who is served what is unchanged.** The block comes from the query behind
  `/preferences/top`, with the trust the caller's token resolves to.
- **Claude Code's `preferences_block.py` hook and script are gone**: `board_block.py`
  prints both. `SYNAPSE_PREFS_BLOCK=0` and `SYNAPSE_BOARD=0` each leave their piece out
  of the request; with both off there is no request.
- **An older server still works.** Its reply has no `preferences`, and the client then
  reads `/preferences/top` itself. That fallback is kept for one release.

**On each machine**

1. Nothing has to happen in order: the server deploys by itself, and each side works
   with the other's older version.
2. `synapse update` for plugin 0.24.11. No setting to change.

**Proven**

- Tests: the route in `tests/test_context_parts.py` and, against a real database, in
  `tests/test_board.py` and `tests/test_preferences_routes.py`; the clients in
  `tests/test_client_core_context.py`, `test_claude_on_core.py`, `test_codex_on_core.py`
  and `test_hermes_provider.py`. 25 single changes to the new rules were tried, and the
  tests failed on each.

**Still open**

- The saving was not measured. It is one HTTP request and, in Claude Code, one Python
  process fewer per session start.
- Not run on Windows, in a real Codex session, or in a real Hermes session (the Hermes
  tests drive the provider through a Hermes checkout's own loader).
- The fallback for an older server (`context.preferences_block`, `Client.preferences`)
  is to be removed in a later release, once no server from before this one is in use.

## 2026-11-13 — client: one private-mode toggle, and a Hermes conversation stays private under a new session id (plugin 0.24.10)

**What changed** (the detail is in PR #270, `docs/client-harnesses.md` and
`plugin/README.md`)

- **One toggle, in the core.** `synapse private` and the `private_mode.py` of the
  Claude Code and Codex plugins now run the same code
  (`synapse_client/private_toggle.py`). Same commands, one wording for both.
- **A server URL that cannot be read fails the request, not the program.** With such a
  URL, `private on` wrote no marker and the `SessionEnd` hook left one in place.
- **Private mode covers whole sessions.** A session is private or it is not: by its
  marker on this machine, and by the server's row, which drops everything ingested
  under that session id. Nothing keeps a list of the turns spoken while it was
  private. `synapse private off <id>` removes the marker and leaves the row, so the
  session's turns go on being dropped: to go back on the record, start a new session.
  `off --forget <id>` deletes the row too and puts that session back whole.
- **Hermes: a private conversation stays private under a new session id.** Hermes
  gives a conversation a new id when it branches it and when a compression starts a
  new session. The turns spoken off the record used to go up under the new id, up to
  ten of them. Now the new id gets the marker and the server row. With no marker to go
  by (it lasts twelve hours, and `off` removes it) the server is asked before the new
  session's first upload; until it answers nothing is uploaded, and the turns that
  finish are kept in memory. A session is asked about once: an empty file under
  `$HERMES_HOME/synapse/settled/` says so. `/new` and `/resume` open another
  conversation, and nothing is carried to it.
- **Hermes: an ACP fork no longer uploads the turns copied into it.** Hermes copies a
  session's turns into a fork and records no origin, so the fork's first turn uploaded
  them all, those of a private session too. Now only the turns begun in the fork go
  up. An empty file under `$HERMES_HOME/synapse/copied/` says a session holds copies,
  for the agents Hermes builds for it later and for the sessions that go on from it.
- **Hermes: a flush that names no session** (`on_session_end`, `on_pre_compress`) goes
  under the id Hermes named last only when the provider can tell whose turns it holds.
  Otherwise nothing is sent.
- **Hermes has no command of its own for private mode.** It is `synapse private
  on|off|status <session-id>` in a terminal (`hermes sessions list` shows the id).

**On each machine**

1. `synapse update` for plugin 0.24.10. Nothing to migrate, no setting to change, no
   server change. A Hermes session that continues another is asked about once, at its
   next upload: one `GET /private-sessions/<id>` for each session up its chain, as far
   as the first one with a recorded answer.

**Proven**

- Tests: the core in `tests/test_client_core_upload.py`,
  `test_client_core_turn_upload.py`, `test_client_core_private_toggle.py` and
  `test_private_mode.py`; Hermes's own orders of hooks in
  `test_hermes_private_lineage.py`, `test_hermes_private_moves.py` and
  `test_hermes_turn_starts.py`; a real Hermes checkout (bca51750) in
  `test_hermes_integration.py` and `test_hermes_checkout_names.py`. Each rule was taken
  out of the code in turn (288 changes, one at a time); the tests failed every time.
- Reviewed ten times by a separate agent that tried to make private turns leave. Nine
  were under an earlier rule (keep the turns of a private stretch out after
  `off --forget`, turn by turn), which was cut: Hermes passes nothing that says which
  turns those are. The tenth, on this version, found no order that puts a private
  turn on the record. The five smaller things it found are fixed, and a last look at
  those fixes found them sound.

**Still open**

- `off --forget <id>` on a session that was private because of the one it came from
  puts back the turns it took over from that session too. They go up under its id
  (the last ten, for an agent that was moved to it or resumed it), while the session
  they were spoken in stays private. That is what "whole" means here, and the README
  says so: to go on without them, start a new session.
- "Whole" has two gaps, both to the private side. A turn that ended after a plain
  `off`, or after the marker ran out, was sent and dropped by the server's row: the
  agent that sent it counts it as sent and does not send it again after `--forget`
  (an agent built later looks back ten turns and does). And an ACP fork marked private
  and put back uploads from its next turn on: the turns that ended in it while it was
  private are not told from the copies it began with (tested).
- Turns kept for a session the server has not answered about are in memory only. They
  are not queued: another process's drain would send them without knowing the question
  is open. They are lost if Hermes exits before the server answers, past 200 the oldest
  are given up with a WARNING, and at a switch to a new id they stay with the id left:
  they are not uploaded under the new one, which looks back ten turns of its own.
- While the server is down, each upload for a session it has not answered about, or
  has not been told about, waits up to 5 seconds per request. For the upload that ends
  a turn that is on Hermes's background worker, and so is the flush at `/new`. At a
  compression the flush and the switch to the new id wait on the turn's own thread,
  and at exit the flush waits on the thread that closes the agent. A session the
  server has not been told about writes a WARNING line each turn.
- A session from before this version is asked about once too, up its whole chain (one
  request per session in it). A branch made before a session above it went private then
  turns private, as does one bound but not yet answered about when its parent goes
  private. `synapse private off --forget <id>` puts it back, and that holds.
- The record is a file in the Hermes home, written once the session's question is
  closed. Where it is missing (it could not be written, the session's marker could not
  be written, so that no record is kept, the session store was copied to another home
  without it, or the server was down for as long as the agent that carried the session
  lived), the session is asked about again: it turns private again while the session
  it came from is. In the last case the session is private by its own marker only,
  which runs out after twelve hours: from then on it is private for as long as the
  session it came from is (read off the code, not tested). A session whose marker
  could not be written has the server's row and nothing on this machine once its
  agent is gone: if the session it came from was put back with `off --forget` by
  then, the next agent sends its turns and the row drops them, as after a plain `off`.
- An agent built for a session with a record under `copied/` looks back at nothing,
  and so does the agent of every session that goes on from it. A turn whose
  `sync_turn` had not run when the agent before was replaced is not picked up, the
  first turn such an agent uploads goes without context, and that turn is not uploaded
  when it holds more than one exchange (below). That is every session Hermes said was
  new, with no message of it in the store as the agent was built, that was then found
  to hold turns: an ACP fork, of a session on the record too; a branch whose row the
  desktop app could write only at its first prompt; a session a gateway with managed
  workers served (below), from its second turn. Where that record could not be
  written, an agent built later looks back ten turns, the copies among them.
- An ACP fork has no such record before it is found to hold copies: at its first turn
  start, or at its first upload when that start names no message before. An agent
  Hermes builds for the fork before then did not see the copies arrive. The user picks
  another model before the fork's first prompt, and the ACP adapter builds a new agent
  for the same session, with no restart (`acp_adapter/server.py`); or the adapter is
  restarted. That agent is told it resumes a session, and looks back ten turns: the
  copies go up. When the copy is one message that got no reply, it is told the session
  is new and holds a message: it keeps the copy out, in memory, and records nothing
  (a record is written only when Hermes's store held no message of the session as the
  agent was built), and the agent built after it looks back and uploads the message;
  so does one built for an id a compression moved the fork to since. Both are tested
  as they stand. The same is read off the code, not tested, for an agent built for a
  session that goes on from the fork (a compression's new id) before the fork's first
  turn start. For the model switch this can be closed in the provider: a note, for as
  long as the process lives, of a session that was empty when its first agent was
  built and in which no turn has begun. That is left for a change of its own. Across a
  restart nothing Hermes records tells such a fork from a chat opened again.
- A seeded session (`session.create` with messages and no parent,
  `tui_gateway/methods_session.py`; who calls it that way was not established) is a
  copy that names no origin, and Hermes writes its row before it builds the agent: the
  agent is told it resumes a session, and looks back ten turns. Copied from a private
  session, up to ten of its turns are uploaded. Nothing here tells such a session from
  a resumed one: Hermes would have to record where the copy came from. One seeded with
  no reply among its messages is said to be new: the agent built then keeps the copies
  out as a fork's does, in memory, and with messages in the store no record is kept,
  so an agent built later looks back at them (tested as it stands, with one message).
- An ACP fork is known by its first turn start saying a message came before, or by its
  first upload holding more turns than were begun. Both miss a fork whose turn start
  names no message before and whose copied history counts as one turn: a flush inside
  its first turn, or a first message with no text, then uploads that turn. Hermes
  passes the text of the newest earlier user message, and there is none when that was
  a picture alone, when it held only a memory-context block, or when every earlier
  user row is one Hermes wrote or hid.
- The first turn a session that holds copies sees begin (a fork's first turn, or the
  first one of an agent built for it later) is not uploaded when it holds more than
  one exchange by the time its upload runs: Hermes wrote a row in the user's place
  while it ran (a nudge to go on, a task-list snapshot at a compression), a reply
  Hermes began landed on it, its message had no text, or Hermes folded the message
  into an earlier one that got no reply (the row stays out whole, the new message with
  it). Hermes leaves the same key on a row a compression or a micro-compaction merged,
  which is then read the same way (from Hermes's source, not tested). Nor is it
  uploaded when Hermes never runs its `sync_turn` (the turn was stopped): a flush
  leaves the turn for that upload, and a later turn's upload counts it as a copy.
- A user message Hermes folded a compaction summary into is not uploaded, in any
  session: the row's text is the summary's too, and the two are not told apart here.
  Its reply lands on the turn before. That was so before this version.
- A turn start with no upload to end it stays counted, for as long as the agent
  lives. The turn was stopped, or ended with no reply text: Hermes makes no upload for
  either, and nothing tells the provider. Or Hermes held the upload back because it
  counted the provider as stalled, or the upload was skipped because Hermes's session
  store could not be read then. The count is read only at the first upload of a
  session that holds copies, where one start too many lets through a last turn that
  ended with no turn start seen. No order of Hermes's hooks was found that gets
  there. The count also rests on two things nothing here checks: the uploads that end
  turns come in the order the turns began (Hermes's one worker takes them first in,
  first out), and each shows the turn it ends as the last in its messages.
- Copies are not context: the first turn uploaded after them goes alone, also the
  first one under a new id after a later compression.
- A branch Hermes says is new (its agent is told the session is not resumed) uploads
  every turn it holds at its first turn, the parent's among them, under its own id.
  That was so before this version; a branch of a private session is private.
- A flush names no session. It goes under the id Hermes named last only when that is
  the bound id or goes on from it, so a session resumed in place sends nothing at a
  flush: a finished turn whose `sync_turn` has not run when Hermes exits is not
  uploaded. After a move Hermes did not announce, a flush that runs before any hook
  names the new id goes under the id from before, past a private mode set by hand on
  the new one. `on_turn_start` comes before `prefetch`, and Hermes runs no `prefetch`
  for a trivial prompt, a bare skill invocation, an owner scope that refuses it, a
  fork with its hooks off, or while its gate holds a stuck call: the turn's
  `sync_turn` is then the first to name the id. A return to an id the agent was moved
  away from is seen only when `prefetch` or a switch names it.
- `synapse private on` marks one session id, and a conversation can have left the id
  a user has at hand. A marker on an id the conversation left covers the id it went on
  to only while that id has not been settled: before its first upload. After a turn
  that compressed the session and then failed, the TUI shows the id left until the
  next turn ends, and that window is covered (tested). `hermes sessions list` shows
  the current id.
- A session Hermes says is new sends nothing at a flush before its first turn start.
  A turn that ends in it with no start seen is not uploaded, and the session then
  counts as one that holds copies. An ACP fork of a session on the record no longer
  uploads the copied turns under the fork's id.
- A session Hermes says is new though it holds its own turns is taken for a fork. A
  gateway with `gateway.managed_workers` on builds an agent for every turn and tells
  each the session is new (`resumed=False`, no message count). Each turn then goes up
  without the turn before as context, a turn with a `/steer` row in it is not
  uploaded, a turn whose `sync_turn` was dropped is not picked up by the next
  agent, and a turn whose message Hermes folded into an earlier one that got no reply
  is not uploaded: both messages and the reply are lost. All four went up before this
  version. The last holds for the first turn of an ACP fork as well, of a session on
  the record too. Nothing Hermes passes tells such a worker from a fork.
- So is a chat whose first message got no reply, opened again: Hermes says it is new
  though the store holds its messages (`resumed=False`, a message count above 0), and
  its first turn start names a message before. The agent built then does not upload
  the first exchange (Hermes folds the new message into the one that got no reply),
  and the next turn goes up without context. No record is kept of it, so an agent
  Hermes builds for the chat later looks back ten turns and uploads that exchange. If
  none is built, it is not uploaded.
- After a compaction in the middle of a turn, Hermes restates the request still in
  progress in a row led by a header of its own (`[STILL IN PROGRESS ...`). The adapter
  does not know that header: the row opens the turn, and the request is uploaded with
  the header in front. That was so before this version.
- The core's rule for copies needs a harness that says when turns start
  (`TurnUploader.begin`). One that does not, with a look-back of 0, uploads none of
  the turns a session holds at its first upload. Rows with no `id` are told apart by
  what they hold: two turns opened by rows that read the same are one turn to it.
- `off --forget` in the moment between a branch's marker and the server getting its row
  is undone when the row is written. That moment is the session start (5 seconds at
  most) and, while the server cannot be told, every turn until it is; the WARNING lines
  say so. Run it again after they stop.
- An upload for an id the agent was not moved to goes by that id's row in Hermes's
  store. With no store to read (`hermes_home` not passed) or no row, nothing says what
  it continues, and it is uploaded.
- Errs private: any switch reason but `resume` carries; a reset child from a Hermes that
  did not yet write `_reset_from` reads as a continuation; so does a child with a parent
  whose `source` is `tool`.
- Not seen in a live Hermes session: the switch was driven through Hermes's own
  manager in tests, not by a real compression or a TUI branch with a real model. Not run
  on Windows.
- A Hermes slash command or tool for private mode. The toggle is typed in a terminal.
- From 0.24.8, unchanged: turns of a Hermes session whose marker cannot be read are not
  uploaded and are lost at exit.

## 2026-11-13 — extraction: the owner is written by name; a script renames the stored "User" facts (no schema change)

**What changed**

- **The fault.** Recall searches fact text. The extractor wrote "User ..." when a
  conversation never said the owner's name and the name when it did, so one memory held
  two wordings for one person. The alias map (`SYNAPSE_OWNER_NAME`,
  `SYNAPSE_OWNER_ALIASES`) merged the entities; nothing made the text agree. Measured on
  prod with 60 questions about the owner, each asked in the first person and again with
  the owner named: facts worded with the name went from rank 1.70 to 1.00 when the
  question named the owner, and facts worded "User" went from rank 1.05 to 5.85, with 4
  of 20 no longer served. Neither way of asking finds every fact.
- **The prompt names the owner.** With `SYNAPSE_OWNER_NAME` set, the extraction prompt
  says that name in every example where it said "User", and one added rule
  (`_OWNER_NAME_RULE`, `ingestion/extraction_llm.py`) says: the name is the user's
  whether or not the text says it; someone else with the same first name is written with
  a surname or a role, never the bare first name; the assistant's own work is stated
  without a doer, not credited to the owner. Without the setting the prompt is
  byte-for-byte what it was.
- **`scripts/rename_owner_in_facts.py`** rewrites the facts stored before the rule. It
  numbers each "user" word of a fact ("User", "the user", "user's"; never part of a
  longer word such as "users", "user_id", "end-user"; never "a user" or "user input",
  where a name cannot stand), a classifier names the numbers that mean the owner, and
  the script swaps exactly those for the name. No other character can change. Each fact
  is classified twice, among different neighbours, and a word is renamed only when both
  passes name it. Retired facts, web facts, entity names and summaries, edges, dates and
  labels are not touched.
- **The ingest guard drops two more of Synapse's own prompts.** `is_harness_call`
  (`ingestion/contamination.py`) now refuses a single-turn session that opens "A personal
  AI memory stores ...": the rename classifier's prompt and the golden-question
  generators'. 140 generator calls were ingested on 2026-11-09. They hold stored facts
  beside the owner's name, so they answered a question that names the owner before real
  history did.

**What to do on each machine**

1. Take the new image. Server only: no client change, no schema change. An install
   without `SYNAPSE_OWNER_NAME` is done here.
2. With `SYNAPSE_OWNER_NAME` set, rename the stored facts (the plan file holds private
   fact text: keep it outside the repository; DSN from `--db-url` or `$SYNAPSE_DB_URL`):
   - `scripts/rename_owner_in_facts.py --propose --out <outside>/plan.jsonl`, where the
     pipeline's LLM settings are (`SYNAPSE_OWNER_RENAME_MODEL` beats `SYNAPSE_LLM_MODEL`).
     It reads only. It prints how many facts it would rename, leave, could not classify,
     and how many the two passes read differently.
   - Read a sample of the plan (`old` / `new` per line) and delete any line you disagree
     with.
   - `--apply <plan> --dry-run`, then `--apply <plan>`, where the embedder's settings
     are. Each row is first copied to `kg_owner_rename_<YYYYMMDD>`, then written with a
     new embedding, only where the stored text still equals the plan's `old`. A run that
     stops can be run again.
   - A second `--propose` later picks up facts written between the first one and the new
     image.

**Rollback**

The previous image writes "User" again. `scripts/rename_owner_in_facts.py --restore
<YYYYMMDD>` puts back the text and embedding of every backed-up row that still holds the
text the script wrote.

**What was proven**

- `tests/test_extractor.py`: the default prompt has no naming rule and still writes
  "User"; a configured name replaces every owner "User" in the prompt and adds the rule.
  `tests/test_rename_owner_in_facts.py` (27) and `tests/test_rename_owner_in_facts_db.py`
  (4, scratch database): which words are numbered, only a picked word changes, a reply
  that cannot be lined up renames nothing, one pass alone renames nothing; dry run writes
  nothing, apply backs up then writes text and embedding, a row changed since the plan is
  skipped, a second apply is a no-op, restore does not overwrite a later edit.
- Extraction A/B, write-free, the prod model on 38 prod chunks (the owner unnamed in the
  text, a namesake manager, "users" as a generic noun, the owner named): facts with a
  capital "User" 58 -> 4 and 2 over two runs of the final rule (what is left is
  "User-Agent" and "User interface"); facts that say the name 76 -> 199 and 178; total
  facts 680 -> 717 and 720; edges on the owner's entity 38 -> 44 and 48, the added ones
  standing facts about the owner that the old prompt left off the entity. The namesake
  was written with his surname in every arm, and a generic "user" stayed "user".
- The same A/B is why the rule has its last sentence. Without it the named owner was
  credited with the assistant's work ("Sam built the package" for a package the
  assistant built): 4 or more such facts in a run, against none before. A shorter
  sentence gave 2, 5 and 12 over three runs; the final wording gave 2 and 2.
- Classifier trial on the first 240 candidate facts, read against each line: one pass
  renamed 196 with 5 wrong ("User Message", "user input": the word names a kind of
  thing); a second single pass got those right and 2 others wrong; two passes in
  different orders renamed 186, none of the 7 among them, and left 5 facts that do mean
  the owner.
- Two passes over all 5,551 candidate facts on prod, read-only: 4,320 to rename, 1,231
  left, 280 the passes read differently, none unclassified. Of 170 renames drawn at
  random, all were the owner. A search of the plan for the word before a system noun or
  after "a" / "one" found about ten that were not ("a user's config", "user turns"):
  those two shapes are now never numbered.

**Open**

- A recall query about the owner should name them, since facts are third person. That is
  the caller's job; the hint to callers ships once the stored facts are renamed and the
  owner questions are measured again.
- About 2 facts in 700 still credit the owner with something the assistant did.
- Not renamed: entity names and summaries that say "User" ("User's mother"), the text of
  stored preferences, retired facts, and the owner words the two passes disagree on.
- A rename reads "per Sam preference" where the fact said "per user preference": the
  meaning holds, the grammar does not.
- Entity rows already split for one person (a namesake stored twice, the owner's login
  names) are not merged by this change.
- The guard stops new generator calls at ingest; the 140 episodes already stored are
  still there.

## 2026-11-13 — notes: a related note is kept beside the old one, and replaced text is kept (schema 070, optional)

**What changed**

- **The fault.** `remember()` compares a new note's hook with the stored notes. A close
  match of the same type went to a confirm call that could answer only "same" (replace
  the stored text) or "contradicts" (retire the stored note). A new benchmark result on
  the topic of an older one fitted neither, was called "same", and replaced the older
  note's text. Nothing in the notes table kept what was replaced.
- **A third answer, "related".** Same topic, but each note records its own thing (another
  measurement, a later event, a different result): the new note is stored beside the old
  one and the old one is not touched. The prompt says to prefer it when unsure.
- **A confirm call that fails keeps both notes.** It used to answer "same". A wrong
  "same" loses text; a wrong "related" leaves a duplicate that the nightly notes lane
  merges. A new note identical to its match (same hook and body) is "same" without a
  call, so a replayed write still lands on the stored note. `SYNAPSE_NOTES_CONFIRM=0` is
  unchanged: every match is "same".
- **Schema 070, `notes_history`.** Two triggers on `notes` copy the row as it was before
  any change of hook, body, type, project, tier or `superseded_by`, and before a delete.
  Every writer is covered, the nightly lane and hand-run SQL included. Read a note's
  earlier versions with
  `SELECT * FROM notes_history WHERE note_id = N ORDER BY recorded_at`.

**What to do on each machine**

1. Take the new image. It runs the same with or without 070 (the file is optional).
2. `scripts/apply_schema.sh "$SYNAPSE_DB_URL"` from a checkout of this version. It
   applies 070 and moves the stamp. Nothing needs stopping.

**Rollback**

The previous image runs on a database with 070. To remove the table:
`DROP TRIGGER notes_history_update_trg ON notes; DROP TRIGGER notes_history_delete_trg ON notes; DROP FUNCTION notes_history_record(); DROP TABLE notes_history;`

**What was proven**

- `tests/test_notes_store.py`, `tests/test_remember_notes.py`: "related" and a failed
  confirm call each insert and leave the stored row as it was; identical text updates
  with no call; an update, a retirement, a retype and a delete each leave the earlier row
  in `notes_history`; a write that changes no content leaves none.

## 2026-11-13 — skills: accepting a retune runs its routing check, which had never run

**What changed**

- **The routing check on a retune accept had never run.** `/skills/proposals/act` hands
  the check a connection whose rows are dicts. The check read its first row by position,
  its own `except` swallowed the error, and every retune accept came back with the note
  `routing-eval skipped: 0`.
- **Now it runs.** Once a retune proposal is applied, the skills model
  (`SYNAPSE_SKILLS_MODEL`, default Opus) is asked once: for up to eight of the phrasings
  the skill missed, which active skill does each one route to, with the registry as the
  accept left it. The accept result carries the answer
  (`routing-eval: 2/3 missed phrasings map to '<skill>' after the retune`) and the review
  CLI prints it.
- **It is advisory and bounded.** The accept is applied before the check is asked,
  whatever it then says. The check gets 20 seconds, because the review client waits 30
  for the accept. After that the result comes back with
  `routing-eval skipped: no answer within 20s`. A failure is logged as a warning on the
  server and reported as `routing-eval skipped: <error type>: <message>`. An answer that
  does not name one skill per phrasing is not counted.
- **The catalog the model sees is the active skills.** It was every registry row, retired
  ones included.
- **No transaction is open while the model answers.**
- The dashboard's approve still makes no model call.

**On each machine**

1. Nothing to do: no migration, no setting, no client update.
2. Expect `accept` on a retune proposal to take 6 to 12 seconds longer (19 was measured
   once), and to make one model call from the MCP server container, on the login the
   pollers use. An accept that is refused makes no call.

**Proven**

- `tests/test_skill_accept_applies.py` runs the real check through the real accept, with
  only the model replaced: the count, the catalog (active skills, each with its own
  description), no call when there are no missed phrasings, an answer that does not fit, a
  model that fails, a model that does not answer in time, and no open transaction while
  the model is asked. All seven failed before the fix with `routing-eval skipped: 0`.
- Three deliberate breaks (the read left open, the model waited for, retired skills in the
  catalog) each fail one of those tests.
- One real accept on a scratch database with 28 skills and the real model: applied in
  8.8 seconds, `2/3 missed phrasings already map`.

**Done since** (the same day): the check was first asked before the accept was applied,
so it judged the description the retune was about to replace. It is now asked after the
apply, and reads the registry the accept wrote. Four things follow.

- The catalog carries the retuned description, including one the reviewer supplied with
  `--body-file`.
- A refused accept makes no model call. Before, a stale draft or a rename waited for the
  model and was then refused.
- The skill asked about is the one the retune was written to, not the candidate's name.
- The prompt no longer tells the model which skill is hoped for.

Proven by four more tests in `tests/test_skill_accept_applies.py`, each failing on the
earlier code, and by a real accept on a scratch database with 27 skills and the real
model. Asked directly before the accept, with a description that did not cover the three
missed phrasings, the check answered 0/3. The accept's own answer, after the retune was
written, was 3/3, and the accept took 6.6 seconds.

The comment at the top of `plugin/scripts/skill_review.py` said the check "runs first"; it
was corrected with the next client version (plugin 0.24.10).

## 2026-11-13 — schema: `apply_schema.sh` keeps a ledger, so an upgrade is one command

**What changed**

- **Before, the script was for an empty database.** It ran every schema file each time,
  and a second run stopped at 001. An upgrade meant reading the stamp and piping the files
  above it to `psql` by hand, one at a time.
- **Now the script records what it applies.** A table, `schema_migrations`, holds one row
  per schema file the database has had (`version` is the file's number, plus `filename`
  and `applied_at`). A run applies the files that have no row, in order, and records each.
  A second run does nothing. An upgrade is `scripts/apply_schema.sh "$SYNAPSE_DB_URL"`
  from a checkout of the new version.
- **The script creates the table itself.** It is not a numbered schema file, so this
  release has no new schema number, the stamp does not move, and no service waits on it.
- **A database from before the ledger starts from its stamp.** The first run records
  every file up to `synapse_meta.schema_version` without running it (`applied_at` is NULL
  on those rows) and applies the rest. It refuses a database that has a schema and no
  stamp, a stamp that is not a file's number, and a stamp above the newest file in the
  checkout: in each case it cannot tell which files the database has had.
- **A file can be marked manual**, with the header line `-- schema-apply: manual`. On a
  database that holds episodes an upgrade does not run such a file: it leaves an optional
  one alone and names it, and it stops before a required one with exit status 2.
  `--only NNN` runs it. 067 (the pollers are stopped first) and 069 (no undo) carry the
  marker. A database with no episodes runs them in turn, as first boot and CI do.
- **Two new modes.** `--status` prints the stamp, what is applied and what is pending, and
  changes nothing. `--only NNN` applies one file, and refuses to step over an earlier file
  that an upgrade would apply.
- **A file, its row and the stamp go through one `psql` session, in that order.** A file
  that fails leaves no row, so the next run starts at it. The stamp is the highest number
  in the ledger and never moves down.
- **The boot check is unchanged: it reads the stamp, not the ledger.** A file piped to
  `psql` by hand has no row, and a check that read the ledger would keep the services
  down on a database that has the file.
- **The script passes `-X`**, so a `~/.psqlrc` (`\set AUTOCOMMIT off`, for one) cannot
  change how the files run.
- **The file list is checked before anything runs**: three-digit numbers, one file per
  number, in rising order. A number the ledger holds under another filename stops the run
  (two branches used the same number).

**On each machine**

1. The release itself needs nothing: no migration, no setting, no client update. No
   service reads the ledger.
2. To start the ledger on an existing database, once, whenever you want:
   `scripts/apply_schema.sh --status "$SYNAPSE_DB_URL"` shows what a run would do, then
   `scripts/apply_schema.sh "$SYNAPSE_DB_URL"`. On a database stamped 069 it records 001
   to 069 and applies nothing. If an optional file below the stamp was never applied
   there, delete its row afterwards and run the script again.
3. From then on an upgrade is: pull, run the script, restart. A file applied some other
   way needs its row inserted by hand (`docs/install.md` > Upgrading).

**Rolling back**

- Revert as usual. The table stays and nothing reads it; the older script ignores it.
- `DROP TABLE schema_migrations` removes the ledger. The next run of the new script starts
  it again from the stamp, which forgets any file below the stamp that was left alone.

**Proven**

- `tests/test_apply_schema_runner_db.py` runs the real script, its file list swapped for
  eight stand-ins, on a scratch database: an empty database gets every file once, in
  order, with a row for each; a second run applies nothing; a file with no row is the only
  one applied; a file that fails leaves no row and the next run resumes at it; a
  `~/.psqlrc` with `AUTOCOMMIT off` changes nothing; a database from before the ledger is
  recorded from its stamp and gets only the files above it; `--status` creates nothing;
  each refusal above changes nothing; an optional manual file is left alone and a required
  one stops the run, on a database that holds episodes only; `--only` runs a manual file
  and steps over nothing an upgrade would apply; the stamp never moves down.
- Each of seven deliberate breaks of the script (no `-X`, the manual marker ignored, the
  marker applied to a database with no episodes, no row written, the stamp moved down,
  `--only` stepping over an optional file, a stamp above the newest file trusted) fails
  that module.
- `tests/test_schema.py`: the database CI provisions with the script has a row for every
  schema file.
- The real 68 files on PostgreSQL 17, through the first-boot hook of a new container: all
  68 applied (68 rows, stamp 069), and a second run applied none. Then, with one episode
  in it and the rows for 061, 067, 068 and 069 deleted: a run applied 061 and stopped
  before 067 (exit 2); `--only 068` was refused; `--only 067` ran it; the next run applied
  068 and left 069 alone; `--only 069` ran it.
- On a database built by the previous script, where that script's second run fails at
  001, `--status` changed nothing and the first run recorded 68 files and applied none.

**Done since**: the production database was moved onto the ledger on 2026-11-13. The first
run recorded 68 files and applied none; the stamp stayed at 069.

**Still open**: a fresh install still replays all 68 files. Folding them into one baseline
file was considered and dropped.

## 2026-11-13 — ingest: a webhook URL is a credential; the stored-row repair leaves no rule out

**What changed**

- **Incoming-webhook URLs are redacted.** A Discord or Slack webhook URL is the whole
  credential: whoever holds it can post to the channel. `redact_secrets` matched
  neither, so one pasted into a session was stored and served back by recall. Now
  `discord.com/api/webhooks/<hook id>/<token>` (also `discordapp.com`, `ptb.`,
  `canary.` and `/api/v<n>/`) keeps the host and the hook id and loses the token, and
  `hooks.slack.com/{services,workflows,triggers}/<workspace>/...` keeps the workspace
  id and loses the rest of the path. The marker is `[REDACTED:webhook]`. The scheme is
  not needed. A placeholder (`<id>/<token>`, `$TOKEN`, Slack's all-`X` example) and a
  URL with no token stay as they are.
- **The webhook rule runs before the provider-token rules.** A webhook token can
  contain what reads as a provider key. A provider rule that ran first would mark that
  part and leave the characters before it.
- **`scripts/redact_stored_secrets.py` had no prefilter entry for seven rule shapes.**
  The script fetches only the rows its server-side prefilter matches. The six formats
  added after the script was written (Logfire, Matrix, Voyage, Firecrawl, ElevenLabs,
  Telegram) and `private_key=` assignments had no entry. A stored row holding only
  such a value was never fetched, and the report counted its table as clean. Long rows
  were mostly fetched anyway, because `token`, `basic` or `://` appears somewhere in
  them; a short one (a fact, a note hook) was not. The prefilter now has an entry for
  every rule, and for a webhook URL written without a scheme.
- **A test keeps the rules and the prefilter in step.**
  `tests/test_redact_stored_secrets_db.py` holds one sample per rule, checks in Postgres
  that the prefilter matches each, and fails when a rule has no sample. It also runs
  the script against a scratch table: a dry run writes nothing, `--apply` rewrites the
  row a rule changes and no other, and the report prints no value. The script had no
  test before.

**On each machine**

- **Server:** nothing to do. New ingests are redacted once the image is deployed.
- **Rows already stored:** run the script once per database, dry run first
  (`python scripts/redact_stored_secrets.py <DSN>`, then the same with `--apply`). It
  is idempotent. As before, embeddings and earlier backups keep what they had.
- **A webhook that was ever stored:** regenerate it. That makes every old copy
  harmless, including the ones in backups.
- **Clients:** nothing. No client file changed.

**Proven**

- The tests fail when the rule is broken: with the webhook rule removed (11 fail);
  with it moved after the provider rules (the token-taken-whole test); with `/` taken
  out of the Slack value (the three Slack shapes); with the placeholder check removed
  (the two placeholder URLs).
- A second pass over redacted text changes nothing, for every shape. An earlier draft
  that kept Slack's later ids and marked only the last segment failed this: the second
  pass took a long id for a token.
- The prefilter on main misses 16 of the 52 samples: the six formats, the three
  `private_key` spellings, and the seven webhook shapes without a scheme. The new one
  misses none, and each of its 32 entries carries at least one sample: removing any
  one entry makes the test fail.
- The full suite (unit, db, db pooled), ruff and mypy pass on PostgreSQL 17. CI runs
  PostgreSQL 18.

**Still open**

- Other URLs that are credentials have no rule: Teams and Office connectors, IFTTT
  maker keys, Zapier catch hooks, Home Assistant webhook ids.
- The placeholder check reads three `x` in a row as a placeholder, so about one real
  Discord token in 500 would be left. The same check already guards
  `scheme://user:pass@host`.

## 2026-11-12 — cli: `synapse update` lets the client it installed update the harnesses (plugin 0.24.9)

**What changed**

- **Before, one process ran two client versions.** `synapse update` ran the installer,
  then went on in the same process: the old CLI dropped the old `synapse_client` from the
  interpreter (`_forget_other_core`), imported the new client's, and drove its harness
  list. Old CLI code called new core code, and anything that had already imported the old
  package kept it.
- **Now the update is two processes.** The first fetches `<server>/install` and runs it,
  as before. It then starts the CLI of the client that is now current, through the
  launcher (`~/.synapse/bin/synapse_run.py plugin/scripts/synapse_cli.py update
  --rewire`), and exits with its exit code. That second process updates the Claude Code
  plugin, re-writes Codex's wiring when it is wired, and rebuilds the Hermes provider
  folder, all with the new client's own code. `--rewire` is internal and not in `--help`.
- **A server that serves an older client** (0.24.8 or earlier, which has no `--rewire`):
  that client is asked for a whole `synapse update`. It installs itself once more, which
  changes nothing, and updates the harnesses with its own code. Every managed client has
  `update`: it arrived with the launcher in 0.20.0. This is the usual case for a CLI
  newer than its server, such as the Claude plugin's `synapse` against a server that is
  behind.
- **The two are told apart by what the installed CLI can do, not by its version.** The
  first process reads the installed `synapse_cli.py` for the flag. A version number
  compared part by part puts a pre-release label such as `0.24.9rc1` before 0.24.9, and
  a constant naming "the first version with the step" goes stale when a PR is re-bumped.
- **An update cannot become a chain of processes.** The process a hand-over starts is
  marked (`SYNAPSE_UPDATE_HANDED_OVER=1` in its environment) and never hands over
  again: if it was wrongly asked for a whole update, it installs once more and updates
  the harnesses itself.
- **A hand-over that fails says so.** The first process prints that the client was
  installed, that the harness refresh did not finish (with the exit code or signal), and
  to run `synapse update` again. A child ended by a signal is exit 1.
- **No managed client to hand over to** (no launcher, or a current version whose CLI is
  missing or cannot be read): the harnesses are updated from the running process, as
  before.
- **The harness list always comes from the core beside the running CLI.** It used to
  prefer the managed client's core. So `synapse install hermes` typed inside a Claude Code
  session (the plugin's own `synapse`) builds the Hermes folder from the plugin's core;
  the next `synapse update` rebuilds it if the managed client is another version.
- **One URL rule.** `harness.py` had its own copy of `normalize_url`, kept equal to the
  core's by a test, because importing the core there would have pinned the old package
  during an update. It now uses the core's.

**On each machine**

1. `synapse update` for plugin 0.24.9. This run is still done the old way (the client
   being replaced is the one running it); updates after it use the hand-over. Nothing to
   migrate, no setting to change, no server change.

**Proven**

- `tests/test_update_handover.py` runs the update as real processes for a scratch user
  against a local server: this checkout's CLI installs a client calling itself 9.9.9,
  and the Hermes folder is rebuilt as 9.9.9 from that client's core, after the installer
  made it current, with one installer run. The same holds for a client calling itself
  `0.24.9rc1` or `dev`. With an installed client from before the step, that client's
  `update` runs, its exit code comes back with the failure line, and the caller builds
  nothing. A client that has the hand-over but is taken for an older one ends after two
  installer runs with the Hermes folder rebuilt. The test server serves the installer at
  most three times, so a hand-over that went round fails in about a second.
- `tests/test_synapse_cli.py`: the installer runs first and the hand-over second with
  `SYNAPSE_HOME` set and the mark in its environment; the caller touches no harness;
  `update --rewire` fetches nothing and runs no installer; a marked process does not
  hand over; no managed client, or one whose CLI is missing or unreadable, falls back to
  the running process; the flag is not in the help.
- `tests/test_claude_on_core.py`: a managed client of another version on the machine
  (launcher and Codex installer in place, as the installer leaves them) does not put a
  second `synapse_client` into the process.
- An independent review ran real updates between this client and exported 0.24.8, 0.24.4
  and 0.20.0 clients in both directions, with homes that have spaces or are symlinked:
  all ended with exit 0 and no call back. Its findings (no loop guard, the hand-kept
  version constant, a test fixture that proved nothing, the silent failure) are the four
  points above.

**Still open**

- Not run on Windows. The hand-over is a child process, not an `exec`, so it does not
  depend on one.
- Two things every later client must keep: `update --rewire` (an older CLI on some
  machine asks for it) and plain `update` (a newer CLI asks an older client for it). A
  test pins that the flag exists; nothing stops a later change from removing it.
- Against a server that serves an older client, the installer's text prints twice (it
  runs twice).

## 2026-11-12 — client: the private-mode check sits where a turn leaves the machine (plugin 0.24.8)

**What changed**

- **Before, every uploader had to remember the check.** A session in private mode is kept
  off the server by a check each uploader made before it called the sender. The senders
  themselves sent whatever they were handed. `synapse-import` made no check at all: it
  relied on the server's `private_sessions` row alone, so a session whose row had not
  landed (the toggle then exits nonzero and leaves the marker in place) was imported.
- **Now the sender refuses.** `private.check_payload` reads the sessions a body names
  (its own `session_id`, and each record's `sessionId`) and raises `PrivateSession`
  before any request when one is in private mode, or has a marker that cannot be read.
  It runs in:
  - `Client.ingest`, the only place the client core posts to the ingest route;
  - `_post_records` in the Claude Code Stop hook, which the catch-up sweep and
    `synapse-import` share;
  - `_post` in the Codex Stop hook.
  The uploaders keep their own earlier check (it saves reading the transcript). A session
  marked between that check and the request is skipped, and is not counted as a failed
  upload: no cursor moves, nothing is marked pending, no warning streak starts.
- **`synapse-import` skips private sessions**, by the transcript's file name and by its
  records, prints `skipped (private session)` for each, and no longer exits nonzero when
  the only files it did not import were private ones. It reads the whole file before the
  first batch goes, so a file is imported whole or not at all. A file skipped because a
  marker could not be read is counted apart (`not imported: a private marker could not be
  read`), and an import that sent nothing for that reason exits 1.
- **One uploader in the core** (`plugin/synapse_client/upload.py`). `Uploader.send` queues
  a body ahead of its request, sends it, and removes it or keeps it as waiting; it answers
  sent, queued, lost or private. `TurnUploader` uploads a conversation's finished turns
  once each in the `messages` format. Both were inside the Hermes provider; the turn
  rules moved with them (`plugin/synapse_client/messages.py`), and the Hermes adapter
  keeps only the conversion from Hermes's message dicts. A fourth harness hands its
  records to `TurnUploader` and gets the check, the queue and the retry with them.
- **A drain no longer sends what went private while it waited.** A queued upload whose
  session was taken off the record afterwards is dropped by the next drain (the server
  would refuse it anyway). One whose marker cannot be read stays queued, unsent, with a
  log line, and does not count toward the 20 uploads a drain handles. The drain goes on
  to the rest in both cases.
- **Hermes: an upload that is lost is a warning again.** A batch that failed and could
  not be queued either is the one thing nothing sends again; its line is logged at
  WARNING (`could not queue a failed upload (...); it is lost`).
- **Hermes: a session is no longer skipped because another one started at the same
  moment.** The marks lookup (`harnesses/hermes/marks.py`) asked "is anything there?"
  and then "is it a broken link?" as two steps. When another session of the same home
  created `<hermes_home>/synapse/` between them, the lookup took the new folder for a
  broken link, and that call was skipped with `the session store or its marks could not
  be read`. It now looks once more. This was the cause of a test that failed about one
  run in twelve.

**On each machine**

1. `synapse update` for plugin 0.24.8. Nothing to migrate, no setting to change, no
   server change.

**Proven**

- `tests/test_client_core_upload.py` (24 tests): `Client.ingest` sends nothing for a
  private session however the body names it; an unreadable marker refuses without
  claiming the session is private; a body is on disk before its request and gone after;
  a failed send waits with its reason; a private session is neither sent nor queued,
  including one marked between the uploader's check and the request; a drain drops what
  went private, keeps what it cannot tell about, and sends the rest; turns go once each,
  with the lookback and the retry the Hermes provider had.
- Claude Code hook, Codex hook and import: each sender refuses a private batch with no
  request made; a session marked after the first check is skipped with nothing recorded
  as failed; the import skips by file name, by record and for an unreadable marker, and
  still imports the rest.
- The Hermes provider's own tests pass unchanged apart from where the moved functions are
  imported from, the in-flight and failed-turn suites included.
- The marks race: a test that creates the folder between the two looks fails on the old
  code and passes on the new. The concurrency test that failed 1 run in 12 on main passed
  40 of 40 with the fix.
- An independent review of the change found no path by which a private session's turns
  leave. Its follow-ups are in: the whole-file check in the import, the import's exit
  code, the drain's count, and tests that fail when each of these is taken out (a
  transcript marked between two of its requests keeps its cursor and resumes; a turn
  refused at the request is sent once the session is back on the record; the Hermes
  provider's drain goes through the check).

**Still open**

- Claude Code's and Codex's Stop hooks still have their own shippers (cursor files, the
  catch-up sweep). They run the shared check; they do not use `Uploader` yet.
- The private-mode toggle is still one script per harness, and Hermes has none.
- Hermes: a conversation that goes on under a new session id (a compression, `/branch`)
  is not private because the id it left was. No Hermes session can be private without a
  hand-made marker today; this has to be closed before Hermes gets a toggle.
- Hermes: while a session's marker cannot be read, its turns are neither sent nor
  queued, and are lost if the process exits first. One log line per attempt says so.

## 2026-11-12 — hermes: the provider works on `hermes chat`, for the owner only; failed turns and exits no longer corrupt or lose uploads (plugin 0.24.7)

**What changed**

- **Before this change the provider did nothing on `hermes chat`.** `hermes chat` and
  the TUI run their turns in Hermes's gateway daemon, which passes a chat identity even
  for the owner's own terminal. The provider read any chat identity as a messaging
  gateway and went inert: no board, no nudge, no upload, and every tool call an error.
  Only the in-process surfaces (stdio TUI backend, Desktop, ACP, the classic CLI) worked.
- **A daemon session is active only when it is provably the owner's local session**
  (`harnesses/hermes/sessions.py`):
  - the local shape: `chat_id` `local-<hex>`, `chat_type` "dm", the
    `agent:<profile>:local:dm:` route and `user_id` `uid:<this OS user>`;
  - its row in `<hermes_home>/state.db`, opened read-only;
  - and a creation receipt there that names the owner as creator, an owner's chat as
    the source (not `--source tool`), no Bot Chat title, and no `follow_profile_config`
    in the request (the Desktop's mark for its Bot Chat and Group Chat members).
  - No row of the same chat may be titled "Bot Chat" or "Group: ...": a `/new` or an
    auto-reset in the Bot Chat publishes an untitled child that peers still reach.
  - Everything else stays inert: messaging platforms, the API server, hosted rooms,
    peer agents, the Bot Chat, Desktop Group Chat members, subagents, sessions someone
    else created, and any shape not listed. The reason is logged once.
  - The session's rows, and those of the chat its route answers on, are read again
    before the system prompt block and each nudge, upload and tool call. A session that
    stops passing, or a gateway session whose row is gone, turns the instance inert for
    good.
  - The project comes from the `cwd` the client sent, never from the daemon's.
- **In-process sessions** (no chat identity) are active unless the process is the
  gateway daemon (its `gateway.lock` or `gateway.pid` record holds this pid: a
  `/background` or `/btw` side agent), it was started with a `--source` that is not an
  owner's chat (`HERMES_SESSION_SOURCE` "tool", "kanban", ...), or its row is titled
  "Bot Chat" / "Group: ..." or carries `follow_profile_config` / `room_plumbing` in
  `model_config`.
- **Cron jobs are inert, the tools included.** They used to get the tools: whoever can
  have the bot schedule a job chooses its prompt and where its output is delivered.
  `CRON` stays importable; no session gets it.
- **A turn another agent or person wrote turns the session inert for good**, logged once,
  and is not uploaded. Hermes names a turn's author on `on_turn_start` (before the
  nudge) and in `sync_turn`'s `turn_author`. The daemon names one on every turn, the
  owner's own as the session's `user_id` and not a bot (`gateway/run_turn_runner.py`);
  in-process, a human turn has none. A bot (the flag alone, with or without an id),
  another id, or any author in-process is someone else. The owner's id as author means
  only that nobody stamped the turn: an unstamped delivery into a Bot Chat is stopped
  by the chat's own marks, not by this rule.
- **A chat others wrote into stays off after its title is gone, its agent is rebuilt or
  it is branched.**
  - The first time a session is judged a Bot Chat, a Group Chat member or a chat that
    follows its profile, or is handed a turn someone else wrote, it is marked, together
    with the chat that said so and the parent sessions down to it: one owner-only file
    each under
    `<hermes_home>/synapse/inert/`, named by the SHA-256 of the id and holding the id
    and the reason (`harnesses/hermes/marks.py`).
  - A mark makes that session and every session of that chat inert. Before, "for good"
    lasted only as long as the provider instance: a rebuilt agent started active again
    and, resumed, uploaded up to ten earlier turns as the owner's, the foreign ones
    among them. A Bot Chat archived or renamed read as an owner's chat.
  - A session is held to the sessions it descends from (`harnesses/hermes/lineage.py`):
    a parent row, any row of a parent's chat, a parent chat's receipt that says Bot
    Chat, Group Chat member or `follow_profile_config`, or a parent's mark. A branch of
    a Bot Chat under a title of its own used to pass.
  - A parent's mark is copied down to the session that inherits it, its chat and the
    parents between, the first time that session is judged. Hermes clears a child's
    `parent_session_id` when the parent is
    deleted or pruned, so the copy is what keeps a branch off after that. A branch not
    judged before then is still found by the `_branched_from` (or `_reset_from`,
    `_compressed_from`) its `model_config` keeps, when the session it names was marked.
  - Marks are only added, and a mark on a branch never marks its parent. A session
    comes back on only when every file that names it, its chat and the sessions it
    descends from is deleted (each file holds the id it is for), and the rows no longer
    say what was marked.
  - Marks that cannot be read make the session inert at `initialize` and skip the call
    afterwards: a folder that cannot be searched, a file in its place, or a link that
    leads nowhere (an unmounted volume). Only "nothing there" reads as not marked. A
    mark that cannot be written is logged; the session is still off for that agent.
- **A process whose environment carries `HERMES_TURN_AUTHOR` is inert from
  `initialize`.** A backstop only: no Hermes path builds an agent in such a process
  today (see Open).
- **A tool call before `initialize` is refused.** It used to reach the server. Hermes
  refuses such a call itself (`agent/memory_manager.py`, `caller_scope`), so nothing
  that worked stops working. With cron gone, a tool call works only in an active
  session.
- **A failed turn is never uploaded.** Hermes's notice for a failed turn (an assistant
  row typed `display_kind: failed_turn`, or the bare notice) was uploaded as the
  assistant's reply. The failed turn is now dropped, its user message included. An
  assistant row of any other `display_kind` keeps only its tool calls.
- **An upload in flight when the process exits waits in the outbox.**
  - Each batch is written to the outbox before its request, unsynced, as
    `<name>.json.<deadline>.sending`. It is removed once delivered; a failed send renames
    it to waiting.
  - No drain takes it until three times the request timeout has passed (60 s for a turn
    upload). After that a drain sends it, at most once more than needed, which the
    server's span-id dedup absorbs.
  - This holds for every session and process sharing a home's outbox. It adds about
    0.2 ms per batch on Hermes's background worker.
  - The session-start upload warning does not count a batch still within its send.
- **The outbox's directories are owner-only**, every parent it creates included (POSIX).
- **`synapse install hermes`** reads `memory.provider` with `hermes config get --json`.
  - A provider named "null" now counts as another external provider, not as Hermes's
    built-in memory.
  - A config.yaml that already selects synapse is reported "already selected": without
    the program, or when the program cannot answer. It no longer prints a command to
    run.

**On each machine**

1. `synapse update` once the server serves 0.24.7 (or `synapse install hermes`).
2. `hermes gateway stop`, so that the daemon loads the new provider; the next
   `hermes chat` starts it again. Until then a running daemon keeps the old provider,
   which stays inert on `hermes chat`.
3. Nothing on the server.

**Proven**

- New tests in seven new files: `test_hermes_gateway_sessions.py` (the rule, over a
  `state.db` built like Hermes's), `test_hermes_privacy_audiences.py` (73: each
  audience above, its shape built from what Hermes writes and cited),
  `test_hermes_failed_turns.py`, `test_hermes_inflight_upload.py` (a child process
  killed mid-request, sessions sharing an outbox), `test_client_core_outbox_writeahead.py`,
  `test_client_core_outbox_private_dirs.py`, `test_hermes_install_selection.py`.
  - Non-db suite: 4463 passed, 38 skipped, 2 xfailed.
  - With `SYNAPSE_HERMES_CHECKOUT`, the integration test and
    `test_hermes_checkout_names.py` pass against Hermes `bca51750`, the columns the
    rule reads from its store and the `model_config` keys that name a copy's origin
    among the names checked. Ruff is clean.
  - The rule as merged, run over a copy of the `state.db` those real runs left (30
    sessions): the 25 owner sessions active, the three `--source tool` ones inert, the
    Bot Chat and the `follow_profile_config` session inert and marked. That store has
    no branch, so the parent check ran on built stores only.
- Real `hermes chat` (Hermes `bca51750`, a scripted stub model, the production server):
  ten messages, nine complete turns and one failed; seven turns uploaded.
  - The board and preferences reached the system prompt and the nudge reached each
    user message. A `recall` call round-tripped to the model.
  - Each complete turn became one row, platform `hermes`, project `hermes-scratch`
    (from the client's cwd). A resumed session's second turn added exactly one row.
  - A turn whose model call failed was not uploaded. Neither its notice nor its user
    message is in the next turn's upload.
  - A turn whose upload hung (a black-hole proxy) was still in the outbox after
    `hermes gateway stop`. The next session, past the deadline, sent it once (one POST
    in the server log) and left the outbox empty.
  - Two concurrent `hermes chat` sessions in one daemon got one row each, each holding
    only its own turn.
  - Sessions started with `--source tool` stayed inert: no board, no nudge, no upload,
    the reason logged. The model's `recall` there got the local-only JSON error and
    nothing reached the server.
- After the privacy fixes, three more turns (tests 11 to 13):
  - An ordinary `hermes chat` stays active: board and preferences in the system prompt,
    the nudge on the message, `recall` returned real results, one row uploaded (245709).
    (Test 11, before the turn-author fix, showed the daemon names the owner as author on
    every turn: the session went off and uploaded nothing.)
  - A session created over the control channel with `follow_profile_config` (Hermes's
    own client, no title, the owner's receipt) stayed inert: no board, no nudge,
    `recall` got the local-only error, nothing uploaded, reason "a chat that follows
    its profile".

**Open**

- Messaging-gateway and API-server sessions still get nothing: they need a way to say
  whose chat it is.
- Not driven live in this change: `hermes --tui` over the daemon (it reaches the
  provider as `hermes chat` does), Desktop, the Webapp and ACP. Whether a Desktop or
  Webapp submit stamps a turn author was not determined; if one does, those chats turn
  inert at their first turn.
- The marks, the parent check, a deleted parent and a rebuilt agent are covered by unit
  tests only.
- Hermes keeps the nudge in its stored transcript (`api_content`). The upload strips
  it; the transcript is Hermes's.
- An automation turn in an owner's chat (a cron delivery or notice, a `display_kind`
  row) is skipped as synthetic, so the assistant's reply to it is filed with the
  previous real turn.
- The welcome-trial mark `follow_adopted` is not read: Hermes sets it on an ordinary
  chat created on the trial model (`gateway/session_local.py`) as well as on Bot Chats.
- The board already in a stored system prompt stays: Hermes restores it verbatim for a
  continuing session (renamed, branched, handed off). Only later rebuilds go without.
  Two moves then take it, with the whole transcript, to a messaging chat: the owner's
  own `/handoff`, and on Matrix `/resume <id or title> --cross-room` from anyone allowed
  to message the bot (other platforms need a configured admin for it). Read in Hermes's
  source, not run; not reported upstream yet. The provider cannot stop either.
- The first turn's prompt is built before `on_turn_start` names an author. A bot-to-bot
  delivery run as a one-shot through the daemon would get the board on that one turn
  before the session turns off. Nothing in Hermes `bca51750` starts such a run:
  `hermes chat` and both one-shot paths run in the daemon, whose environment has
  `HERMES_TURN_AUTHOR` stripped, so the environment check never fires there.
- Whoever can sign in to the Hermes dashboard or Webapp is the owner here: Hermes maps
  every login to the owner's `uid:` subject. That covers a remote Desktop, a phone and
  a standalone dashboard.
- A side agent built in the stdio TUI or Desktop backend's own process has no parent
  and no row, so it is active even when its parent is a Bot Chat.
- A chat that stopped looking like a Bot Chat before this provider first judged it has
  no mark. An older Bot Chat (no `follow_profile_config`, a random request id) that was
  archived or renamed before this version ran reads as an owner's chat, and resuming it
  uploads up to ten earlier turns.
- A copy that names no origin reads as the owner's chat. Two in-process paths copy a
  session's turns into a new row with no `parent_session_id` and no `_branched_from`:
  ACP `fork_session` (`acp_adapter/session.py`) and a seeded `session.create` without a
  parent (`tui_gateway/methods_session.py` `_seed_row`). Only the owner's own client can
  make one. A copy of a Bot Chat made that way uploads up to ten copied turns when
  resumed.
- A branch never judged before its parent was deleted is found only when the session it
  was branched from carries a mark itself: it was judged, or it lies between a judged
  session and what marked it. One cut from a segment of a marked chat that no judged
  session descends from reads as the owner's chat. So does the child of an in-process
  compression whose parent row alone is deleted: it names its parent by the link only
  (`agent/conversation_compression.py`).
- In the stdio TUI or Desktop backend a model switch on a draft builds the prompt
  before the session has a row, so a draft that becomes a Bot Chat or Group Chat member
  can keep the board in its first prompt.
- Automation turns in an owner's chat (wake, goals, notifications) run with the nudge
  and the tools: Hermes gives them the owner as author.
- Wrongly inert, known:
  - a session from before Hermes's creation receipts, resumed through the daemon (its
    chat id is the old row id, not `local-<hex>`);
  - the owner's own `/background` and `/btw` in the daemon;
  - every daemon session on Windows (the owner subject there is a SID);
  - an agent built while `state.db` could not be read, until Hermes rebuilds it;
  - a chat the owner titled exactly "Bot Chat", "Bot Chat #N", "Bot Chat (...)" or
    "Group: ...", even briefly: once judged under that title it is marked for good, and
    so is each branch of it judged from then on;
  - every later segment (`/new`) of a chat branched from a marked one: the branch's
    chat is marked with it;
  - a branch cut from a session before that session was handed a turn someone else
    wrote: it holds none of it, and is marked with its chat once judged;
  - every session of a home whose marks folder cannot be read.

## 2026-11-12 — one memory, the cleanup: the group column and the merge ledger go (schema 069, optional)

**What changed**

- **Schema 069, optional.** Since 067 no service reads or writes `group_id`, and every row
  says `technical`. 069 drops the column from `kg_entities`, `kg_relationships`, `notes` and
  `preferences`, the nine indexes that lead with it, and the seven `kg_pile_merge_067_*`
  tables (the merge's undo ledger). `kg_entities_one_self`, `notes_live_idx` and
  `preferences_live_idx` are built again on `owner_id` alone before the column goes.
  `recall_metrics.group_id` stays: it is telemetry history.
- **No service needs it.** The boot guard still asks for 068, and the same image runs with
  or without 069. A fresh install gets it at first boot.
- **It refuses rather than guesses.** A preflight changes nothing and names what to look at
  when the stamp is below 068, a row's `group_id` is not `technical`, an owner-only index
  from 067 is missing, or anything else depends on the column (a view, a trigger, a
  generated column, a constraint, an index 069 does not know). Every later step refuses
  unless that preflight passed in the same session, takes its table lock first, and waits
  at most 5 s for it. The stamp moves to 069 only once the file has checked the end state.
- **Reads of one entity's facts name its owner.** After 069 every index on the fact table
  leads with `owner_id`; `kg_rel_src`, which 069 drops, was the last narrow one a read by
  source alone could walk. The dashboard's entity page and graph, and `synapse-admin owner`,
  now read an entity's facts under that entity's own owner (a fact is filed under its
  endpoints' owner, so nothing is hidden) and range over an index with or without 069.
- **The merge's undo is over.** `scripts/pile_merge.py` is deleted, with its preview, health
  check and exclude list (its undo already refused on a database stamped above 067), and
  069 drops the before-images it read. 067 is its file alone, and stamps only once no
  personal row is left.
- **Older schema files leave the column alone once it is gone.** 017, 035, 041, 066 and 067
  run their `group_id` statements only while the column exists, so applying one again
  after 069 brings back no column, index, trigger or function.
- **`repair_numbered_entity_magnets.py --restore` refuses a backup taken before 069** on a
  merged database (stamp 067 or later): such a backup may predate the merge, and restoring
  it could bring back entities the merge folded away. New backups name their columns.
- **The upgrade instructions are right now.** The boot hint and `docs/install.md` no longer
  send an existing database to `scripts/apply_schema.sh`, which is for an empty one and
  stops at the first file that cannot be applied twice. They say: read the stamp, apply the
  files above it one at a time, in order.

**On each machine**

1. The release itself needs nothing: no migration, no setting, no client update.
2. The cleanup, whenever you want it, on a database at 068 or later, with nothing stopped:
   `psql -X "$SYNAPSE_DB_URL" -v ON_ERROR_STOP=1 -f schema/069_one_memory_cleanup.sql`.
   Never `-1`. Take a dump first: after 069 a dump is the only way back. If a step gives up
   on its lock (a long reader was in the way), nothing is half done: run the whole file
   again, with no older schema file applied in between.

**Rolling back**

- The release: revert as usual. Any build from the one-memory release on runs with or
  without the column.
- 069: there is no undo. A build older than the one-memory release cannot write these
  tables afterwards (its statements name `group_id`); going back that far means restoring
  a dump.

**Proven**

- `tests/test_one_memory_cleanup_069_db.py`: on a database at 068 the file drops what it
  says and keeps every row; each preflight refusal changes nothing, also when the client
  does not stop on the error; a second run changes nothing and waits for no lock; a run that
  stopped after its first step completes when run again; a reader that then writes is never
  a deadlock victim; a column dropped by hand, or a one-self index of another shape, is not
  stamped; every schema file applied again after 069 brings nothing back.
- `tests/test_no_group_sql.py`: no statement in `mcp_server/`, `ingestion/` or `dream/`
  names `group_id`, and none reads the four tables with `*` (a prepared `SELECT *` fails
  when a column is dropped under it).

- **Rehearsed on a copy of a live database** (53k entities, 105k facts, PostgreSQL 17)
  brought to 068 the way that database got there. The file applied in 0.35 s while pooled
  connections of the services' own code held prepared statements on the four tables: no
  read or write path failed after the drop, and the longest read waited 9 ms. Every row of
  the four tables was identical before and after, all 21 remaining indexes valid. A reader
  holding a transaction open made step 1 give up after 5 s with nothing changed; a row not
  `technical` was refused by the preflight; a second run under an open reader took 0.3 s
  and no lock; 066, 067 and 068 applied again brought nothing back; the boot check passed
  on this build and on the one before it.
- The recall bench on that copy found every gold answer before and after (five gathers).
  481 of 490 contexts were identical across the cleanup, against 487 of 490 between two
  gathers before it; about half of the differences are the same ids in another order. The
  rehearsal wrote and removed its own marker rows between those gathers, and the file
  touches neither search index, but one changed context was not traced to a cause.
- The reads that now name the owner, on that copy at 069, without and with the owner: an
  entity page's facts 27 to 1.5 ms (the owner's own node 29 to 13.5), its counts 30 to 0.3
  ms, a graph level 23 to 4.9 ms, the graph's edges 24 to 0.8 ms, the owner node's degree
  46 to 5 ms.
- The rehearsal found that the preflight accepted a database at 067 and would have stamped
  069 over a 068 that never ran; the floor is 068 now. The file rehearsed differs from the
  one shipped in that floor and in comments.
- CI applies every schema file on PostgreSQL 18, the gate on 17.

**Still open**: `recall_metrics.group_id` (history) and the `group_id` argument that
`recall` still accepts and ignores. 067 applied again after 069 still runs its two
`ANALYZE`s (about 2.6 s on that database).


## 2026-11-12 — install: `synapse` is linked into `~/.local/bin` when that is on PATH

**What changed**

- **The command works without a profile edit where the usual user bin directory exists.**
  The installer keeps the client in `~/.synapse` and its shim in `~/.synapse/bin`, as
  before. On Linux and macOS, when `~/.synapse/bin` is not on `PATH` but `~/.local/bin` is
  an existing directory on `PATH`, it now also creates `~/.local/bin/synapse` as a
  symlink to the shim, and says so. Before, it only printed the line to add to a shell
  profile, so on a machine where nobody added it the command was not found outside a
  Claude Code session.
- **It takes the name only when the name is free.** A file, or a link to anything else,
  named `synapse` in `~/.local/bin` is left as it is; the installer says so and prints the
  profile line as before. It never creates `~/.local/bin` and never edits a profile.
- **Only the default home is linked.** An install under a `SYNAPSE_HOME` other than
  `~/.synapse` is a side install and gets the printed line, never the link.
- **Windows is unchanged** (the installer already adds `~/.synapse/bin` to the user
  `PATH` there).

**On each machine**

1. Nothing until the server runs this image. Then `synapse update` (or
   `~/.synapse/bin/synapse update` where the command is not found yet): the update runs the
   installer again, which creates the link. No plugin version change; the installer is
   served by the server.
2. A line that adds `~/.synapse/bin` to `PATH` in a shell profile can stay or go; with it
   the installer finds the directory on `PATH` and creates no link.
3. To remove the client by hand, remove `~/.local/bin/synapse` along with `~/.synapse`.

**Proven**

- `tests/test_install_route.py` runs the rendered installer in a subprocess with a scratch
  `HOME`: the default home with `~/.local/bin` on `PATH` gets the link, `synapse` resolves
  through it and runs the installed client, no profile line is printed, and a second run
  finds the link and says nothing; with `~/.local/bin` missing or off `PATH` there is no
  link, the directory is not created and the line is printed; a regular file, a link
  elsewhere and a dangling link of that name are each left untouched; a `SYNAPSE_HOME`
  elsewhere is never linked.
- Each rule was broken once (side home linked, off-`PATH` directory linked, foreign file
  replaced, own link not recognized, link never made) and a test failed each time.

**Still open**

- No uninstall command exists; removal is by hand (step 3).

## 2026-11-12 — recall: after a compaction, a session can find its own earlier turns again (plugin 0.24.6)

**What changed**

- **Self-exclusion stops at the last compaction.** `recall` and `recall_full_turns` leave
  out the calling session's own turns because the model still holds them. That stops being
  true when the harness compacts the conversation: the turns before that point are gone
  from the context and were still hidden, so a long session could not look up its own
  earlier work. Both tools now take `self_since`, the time of the session's last
  compaction. With it the server hides only the session's turns from that time on, and a
  fact counts as the session's own only when every source is one of those turns. Without
  it nothing changes.
- **Earlier own turns are added, never swapped in.** With the cut, the other sessions'
  turns served are exactly those served without it. At most two of the session's earlier
  turns are then added (`SYNAPSE_RECALL_SELF_PRIOR_LIMIT`, `0` = none), each only when it
  scores at least as well as the weakest other turn served, so a list can be two longer.
- **The client reads the compaction time from the transcript.** The Claude Code and Codex
  PreToolUse hooks add `self_since` next to `self_session`
  (`plugin/synapse_client/compaction.py`: the last `compact_boundary` line of a Claude Code
  transcript, at the first message the harness kept verbatim when the line names one; the
  last `compacted` line of a Codex rollout). The Hermes provider takes the time when Hermes
  commits an in-place compression. A transcript that cannot be read, or one with no
  compaction, sends nothing, and the whole session stays hidden as before.
- **Telemetry.** A call that carried a cut records `self_since` and `n_self_served` (how
  many of the served episodes are the caller's own) in `recall_metrics.served_ids`.

**On each machine**

1. Nothing to migrate and no setting to change. The server part takes effect with the image.
2. `synapse update` for plugin 0.24.6; until then a client sends no `self_since` and
   behaves as before. A server older than this release rejects the argument, so the client
   must not get ahead of its server; `synapse update` cannot, because the installer serves
   the client that matches the server it runs on.

**Proven**

- With no cut the SQL and its parameters are what they were. On the standard recall bench
  (491 questions, no cut sent) the result is identical to main's in 475, where main run
  twice twenty minutes apart agrees with itself in 465, and every gold answer one finds
  the other finds.
- Replayed on 48 real recalls made after a compaction: the old path served none of the
  session's own turns; with the cut, 20 calls served one or two, and 21 gained facts from
  earlier in the session. A pairwise judge preferred the new results in 20 of the 30 calls
  whose results changed and the old in 3, with 7 ties. (Before the earlier turns had a lane
  of their own, when they competed for the same places, it was 17 and 12.)
- In 45 of those 48 calls the other sessions' turns were identical with and without the
  cut. The 3 that differed are the reranker's own variation, which repeats of the old path
  alone show too: a score moves by about 0.001 between two identical calls, and two
  passages with the same text come back in either order.
- With the cut, both tools serve the same other-session turns, in the same order and with
  the same scores, as without it: with the reranker on, degraded, and on the score-cutoff
  path, including a pool where more own turns than the passage window holds rank first.
- Each rule has a test that fails when the rule is broken: the comparison at the cut; an
  own turn with no usable time stays hidden; the session-scoped drill-down ignores the cut;
  the hooks add it only to the two tools, only for their own session, and never overwrite
  one; a marker that appears inside tool output is skipped.

**Still open**

- Hermes keeps a verbatim tail across an in-place compression. Those few turns are stamped
  before the cut, so they can be served while still in the context.
- Subagent calls are unchanged: they carry the parent's session id, and now its cut.
- Not run on Windows: the scan maps the transcript read-only while the harness appends to it.

## 2026-11-12 — plugin: the Claude Code hooks run on the client core (plugin 0.24.5)

**What changed**

- **`plugin/scripts/config.py` resolves and sends through the core.**
  - URL, ingest URL, MCP URL, flags and token come from `Settings.load`, fed the plugin's
    own sources in the old order: the `CLAUDE_PLUGIN_OPTION_*` environment, the
    `settings.json` plugin options, and the pre-0.20 `credentials.json` and `device.json`.
    Every name another script, test or doc uses is kept.
  - `get_json`, `post_json` and `request_json` send through `Transport`. The bearer goes
    only to the origins of the server, ingest and MCP URLs; before, the helpers sent it to
    any absolute URL they were given. No shipped script asks for one.
  - Requests carry `User-Agent: synapse-client/<version> claude-code` (was
    `synapse-plugin/0.9`).
- **Session start prints the core's blocks.** `board_block.py` prints the token notice and
  `context.board_part`, with Claude Code's enrollment explainers passed in;
  `preferences_block.py` prints `context.preferences_part`. Still two hooks with their
  own kill switches (`SYNAPSE_BOARD`, `SYNAPSE_PREFS_BLOCK`).
- **The prompt hook prints `context.prompt_nudge`**, naming `synapse:recall` and
  `synapse:remember`.
- **The Stop hook uploads through `Transport`** to the ingest URL exactly as configured
  (trailing slash and query kept), and asks `private.is_private` about private mode. The
  marker TTL is still read from the environment only. The shipper is unchanged: byte
  cursor, chunking, the detached `--ship`, retry bookkeeping, `--catchup`.
- **`enroll.py`'s explainers are the core's**, with Claude Code's sign-in hints. The core
  gains `restricted_block(paste_aside=)` for the "/plugin" aside.
- Core additions, each tested: `Settings.with_sources`, the `notice_part` and
  `override_notice` source wording, `board_part(not_enrolled=, restricted=)`,
  `restricted_block(paste_aside=)` and `Transport.open`.

**On each machine**

1. `synapse update` once the server serves 0.24.5. `hooks.json` is byte for byte the
   same (pinned), so no hook changes.
2. What a Claude Code user sees: no change in any hook's output for any reply the server
   sends. The server's logs show the new User-Agent.
3. Changes only a broken setup or a malformed reply can reach:
   - `SYNAPSE_URL` of only slashes, an ingest URL from another source, and an enrolled
     machine: the device-token decision now looks at the ingest URL alone, since the
     empty base URL is never requested. The notice and token differ in 3 of 4200
     generated homes.
   - A board reply whose `text` is not a string now prints, with the notice; before, the
     hook printed nothing at all. A preferences reply with a non-dict item prints the
     valid ones; before, nothing.
   - A clock the platform cannot format: the prompt hook prints nothing and exits 0;
     before, a traceback and exit 1.

**Proven**

- Full non-db suite: 3866 passed, 34 skipped, 2 xfailed (3781 before). Ruff check and
  format are clean.
- New `tests/test_claude_on_core.py` (73 tests), against local fake servers:
  - the resolution ranking and the token rules, notices byte for byte;
  - the bearer kept off another origin, for `config.py` and for the Stop hook's upload,
    redirects included;
  - each session-start hook's bytes for a normal reply, a 401 enrolled or not, a
    restricted caller with and without a device token, a 500, the server down and its
    kill switch;
  - the prompt hook for each kill switch and source;
  - the Stop hook's POST (URL, User-Agent, bearer, body), its 401 and 500 log lines and
    recorded reasons, and the private skip, stale marker and path-like record id;
  - `hooks.json` unchanged.
- Old vs new, one fresh process per case, temp homes, made-up tokens:
  - `config.py` and `mcp_headers.py`, 4200 generated homes: before vs before 0; before
    vs after 3, the slashes-only URL case above. `mcp_headers.py` identical in all.
  - The hooks against a fake server, 1112 cases (normal, 401, restricted, 500, hung,
    not ok, kill switches, malformed replies): only the User-Agent and the two
    malformed-reply cases above.
  - `ingest_hook.py --ship`, 318 cases (URL forms, token sources, replies, private
    markers, TTL values): identical apart from the User-Agent.
- `recall_nudge.py` takes 26 ms more (median of 30). All of it is `config.py` now
  importing the core (`typing`, and `dataclasses` pulling in `inspect`), which
  `recall_feedback_nudge.py` already paid.
- Read-only smoke on this machine, against the real server: `board_block.py`,
  `preferences_block.py`, `recall_nudge.py` (timestamp masked) and `mcp_headers.py`
  print the same bytes from the installed 0.24.1, from 0.24.4 and from this change
  (compared by length and hash).

**Open**

- Not run on Windows. The hook paths use no POSIX-only calls, and `~` expands as before.
- The two harnesses' wiring moving into `harnesses/` beside Hermes's.

## 2026-11-12 — ingest: the transcript line rules live in one module

**What changed**

- **New `ingestion/render.py`.** It holds what every transcript parser rendered by hand:
  - the line shapes `[context]`, `[user]`, `[assistant]`, `[tool:name]`, `[result]` and
    `[title]`, with their caps (300, 3000, 3000, 300, 500, 200);
  - a `[result]` line only for text longer than 20 characters;
  - the NUL strip and the blank-line join;
  - the loop that opens a new group at each user turn;
  - the check that emits a repeated span id once.
- **The six parsers use it** (`jsonl`, `codex`, `messages`, `openai`, `cursor_sqlite`,
  `claude_ai`). Their private `_strip_nulls` copies and grouping loops are gone. Each
  parser still decides which records become which line, in what order, and when a group
  is too empty to keep.
- `claude_ai_client.py` keeps its own `[user]` and `[assistant]` lines: it caps them at
  5000, not 3000.
- **New `tests/test_ingest_render.py`:**
  - unit tests for each rule at its boundary (a 20-character result gets no line, 21
    does);
  - a golden render for each of jsonl, codex and messages, pinning the full content
    string, so their differences stay visible: jsonl puts a record's tool lines before
    its `[assistant]` line and messages after; all three join a message's text parts
    with a newline; jsonl drops `Stop hook feedback:` text; messages hashes
    a turn's own lines before `[context]` is added;
  - a source guard that fails when an `ingestion/*_client.py` file spells a line prefix
    in a string or f-string, or defines `_strip_nulls`. claude.ai's two lines are its
    one named exception.

**On each machine**

1. Nothing. Server-only refactor; no schema, plugin or config change. Stored span ids
   and content do not move.

**Proven**

- Output is byte-identical. A throwaway differential script ran the parsers from
  origin/main and from this branch over the same inputs and compared every Episode
  field: 17,507 local Claude Code transcripts (plus 3,502 each re-parsed whole and as a
  tail through the `/ingest` seam), 28 Codex rollouts (whole, pushed, tail), synthetic
  messages, ChatGPT, claude.ai and Cursor inputs built from 599 real turns, and the 174
  parser calls the old and new tests make. 25,543 cases, 33,663 episodes, 0 differences.
  The same run with origin/main on both sides also found 0, and a deliberately changed
  rule was caught.
- Full non-db suite: 3782 passed, 34 skipped, 2 xfailed. Ruff check and format are
  clean; mypy reports nothing in `ingestion/`; bandit finds no issues.

**Open**

- Three defects this change left alone were fixed the same day, in the parsers:
  - jsonl kept only the last text block of a record. It now joins every text block in
    order, and in a user record leaves out a block of Claude Code machinery;
  - a null tool name rendered as `[tool:None]` in jsonl and codex. It now falls back to
    `tool` (codex: `function` for a function call), as messages does;
  - jsonl rendered a whitespace-only tool detail. It now gets no line.
  - None of the three changes what any transcript on cortex renders to: Claude Code
    writes one block to a record.
- Left as it is: Cursor renders tool results as `[tool:name]` lines, never `[result]`.
- codex's "a group with only `[context]` is kept" cannot happen: every group after the
  first opens with a user message, which always renders a `[user]` line.

## 2026-11-12 — plugin-codex: the Codex hooks run on the client core (plugin 0.24.4)

**What changed**

- **`plugin-codex/scripts/common.py` is a thin layer over the core.**
  - It resolves with `Settings.load`, adding what only Codex has: the Claude plugin's
    saved options (ranked below `config.json`, as before), its pre-0.20 `device.json`,
    and the `http://localhost:8765` default.
  - `get_json`, `post_json` and `request_json` send through `Transport`, and so does the
    Stop hook's upload. The bearer goes only to the configured server's origin and the
    ingest URL's; before, the helpers sent it to any absolute URL.
  - Requests carry `User-Agent: synapse-client/<version> codex` (was
    `synapse-codex-plugin/0.1`, and `synapse-codex-hook/0.1` for uploads).
- **Session start prints the core's block**: token notice, upload warning, board,
  preferences, in that order (Codex printed preferences before the board).
  - A machine that is not enrolled and gets a 401 sees the core's "not enrolled"
    explainer; one served as restricted without a device token sees the restricted one.
  - The board and preferences are fetched side by side, each request at most 10 s, while
    the skills sync runs (at most `SYNAPSE_CODEX_SKILLS_SYNC_TIMEOUT`, default 12 s).
    15 s after the hook starts, it prints whatever has arrived. Codex kills it at 20 s.
- **The prompt hook prints the core's nudge**, and gains the timestamp line Claude Code
  already had (`SYNAPSE_PROMPT_TIMESTAMP=0` turns it off).
- **One recall-feedback nudge text, in the core** (`context.recall_feedback_nudge`).
  - Both hooks print it. It is a developer setting, off unless
    `SYNAPSE_RECALL_FEEDBACK_NUDGE=1`; Codex's hook used to be on unless `0`.
  - The Claude hook's output is unchanged, byte for byte (pinned). Codex keeps its own
    check on the tool name.
- **The Stop hook asks the core whether a session is private** (`private.is_private`).
  - A marker older than `SYNAPSE_PRIVATE_TTL_HOURS` (default 12) is removed and the hook
    uploads again; the server still drops sessions its private-mode row names.
  - A marker that cannot be read counts as private.
- `http.Transport` opens through the module's `urlopen`, so a test that fakes the network
  patches one name for the core and the hooks.

**On each machine**

1. `synapse update` once the server serves 0.24.4. No hook needs re-trusting in Codex:
   every hook path and command text is unchanged, and `install.py` writes the same blocks
   byte for byte.
2. What a Codex user sees change:
   - session-start context in the order above, with the enrollment explainers when they
     apply;
   - a timestamp line with each prompt;
   - session start never waits past 15 s;
   - a private marker older than 12 hours no longer holds uploads back on the machine;
   - one more notice case: a token in `~/.synapse/config.json` that the device token
     overrides;
   - the new User-Agent, in the server's logs.
3. The recall-feedback nudge is now off in Codex. To keep it, put
   `SYNAPSE_RECALL_FEEDBACK_NUDGE=1` in Codex's environment.

**Proven**

- Full non-db suite: 3781 passed, 34 skipped, 2 xfailed (3728 before, plus the 53 new
  tests). Ruff check and format are clean.
- New `tests/test_codex_on_core.py` (53 tests), against local fake servers:
  - common.py keeps no HTTP or token logic of its own;
  - the localhost default, and a device token kept from that default;
  - the bearer kept off another origin;
  - session start's order, explainers, kill switches, partial output on a 500, the 15 s
    deadline, and a hook against a hung server exiting on time;
  - the prompt nudge with and without the timestamp;
  - the feedback nudge's rule and bytes in both hooks;
  - the Stop hook's private check: fresh, stale, unreadable and non-plain ids.
- `install.py` writes byte-identical hook and MCP blocks for the checkout and the managed
  client (pinned).
- The old and new common.py were run over 630 combinations of environment, `config.json`,
  Claude settings and `device.json`. The URL, ingest URL, token, private dir and the two
  settings sampled (`SYNAPSE_SKILLS_SYNC`, `SYNAPSE_BOARD`) agree in all of them. The
  notice differs in 26, each by the core's added `config.json` line.

**Open**

- Not tried under a real Codex: hook trust after the update, how Codex shows the
  `systemMessage` warning, the 20 s kill, the skills sync's time on a large folder, and
  payloads Codex might send that the tests do not.
- Claude Code's hooks are next onto the core.


## 2026-11-12 — client: dead code out, and the hooks' copies of server rules pinned (plugin 0.24.3)

**What changed**

- **`scripts/synapse_ingest_hook.py` is gone.** It was the stale Stop hook outside the
  plugin, still carrying the defects listed in the 0.24.2 entry below. Nothing shipped
  or ran it: no Dockerfile, compose file, Makefile, CI job or `/install` bundle names
  it. ARCHITECTURE.md now describes the live hook, `plugin/scripts/ingest_hook.py`, in
  the overview, the ingest diagram, §4.2 and the repo tree, and names the Codex `Stop`
  hook where the same holds for it.
- **Code that only tests called is removed:**
  - `ingest_hook._select_tail`. The Stop path seeds its cursor inline in `_ship`.
  - `config.RECALL_URL` (and its `SYNAPSE_RECALL_URL` docstring line),
    `config.PROPOSALS_DIR` and `config.ensure_dirs`. A pasted `/recall` suffix is still
    stripped from the base URL.
- **`enroll.py` takes `BOOTSTRAP_CMD` and `PASTE_CMD` from the core**
  (`synapse_client.context`), reaching it the way `synapse_project.py` does. The two
  notices that use them are unchanged byte for byte.
- **New `tests/test_client_server_rule_parity.py`.** It pins the hooks' copies of server
  rules:
  - the machinery prefixes, for Claude Code and for Codex;
  - whether a record starts a turn, on a table of records for each;
  - the Hermes `<memory-context>` pattern.

**On each machine**

1. Nothing beyond the usual update: `synapse update` once the server serves 0.24.3. No
   behaviour changes on the client. On the server, a Claude Code transcript record with
   `"message": null` no longer fails its whole `/ingest` batch (below).

**Proven**

- Full non-db suite: 3728 passed, 34 skipped, 2 xfailed. Ruff check and format are clean.
- The new byte-for-byte tests of `bootstrap_hint()` and `restricted_block()` passed on
  the old definitions in `enroll.py`, and still pass after the switch.
- `harness.normalize_url` and the core's `settings.normalize_url` agree on every case in
  the parity table, and their patterns and flags are equal.
- With `--runxfail`, each of the two known differences fails at the hook's answer, not
  in the test's setup.
- The parity table found one server defect, fixed here: `JSONLParser` read a record's
  message with `record.get("message", {})`, which is `None` for an explicit null, and
  raised AttributeError. That returned 500 for the whole batch, and the hook never
  advances its cursor past a failed POST. It now reads a null message as an empty one,
  as the hook always did; the case is an ordinary test in the parity table.

**Open**

- The hooks and the server differ on two records. Each is an xfail in the parity
  tests; no code changed for them:
  - A sidechain user record with real text: `ingest_hook._is_turn_start` treats it as a
    turn start, but the server drops sidechain records before grouping.
  - A Codex user message whose only part is `output_text`: the server counts it as a
    turn, but the hook's `_is_user_boundary` reads only `input_text` and `text`.
- `harness.normalize_url` keeps its own copy of the core's rule. `synapse update` calls
  it before the installer runs. Importing the core at that point would leave the old
  client's `synapse_client` in `sys.modules`, and the update would build its harness
  registry from that one. Instead, a test pins the two copies equal.
- No test covers `_ship`'s stop-mode fallback: when the tail window holds no turn
  boundary, it seeds the cursor at offset 0.

## 2026-11-12 — client: six defect fixes from the client parity review (plugin 0.24.2)

**What changed**

- **The bearer stays on its own origin.** Every hook that sends a credential now opens
  through the core's `synapse_client.http.urlopen`: Claude Code's config helpers, the
  ingest hook, the login's machine-token call, and Codex's helpers and Stop hook. A
  redirect to another scheme, host or port drops the Authorization header; a redirect
  within the server keeps it. Before, urllib copied the header wherever the server
  pointed.
- **A session id must be a plain file name before a hook puts it in a path.** An id
  holding `/`, `\` or NUL, or one that is `.` or `..`, is not a plain file name. The
  ingest hook and Codex's Stop hook build no private-marker path from such an id (it
  reads as not private). Both private-mode toggles refuse it, and quote the id in the
  URL they send to the server. `config_review accept` refuses a file key that resolves
  outside the config directory, and writes and applies nothing.
- **A mistyped number in the environment no longer stops a hook.** The ingest hook,
  Codex's Stop hook, the remember spool and git_feeder fall back to their defaults.
  Before, `SYNAPSE_INGEST_TIMEOUT=thirty` killed the hook at import.
- **The remember spool keeps an intent refused with 401, 403, 408 or 429** and retries it
  at the next flush. Any other 4xx still drops it.
- **The core outbox (Hermes) drops a payload only on 400, 413 or 422.** Every other
  status, 404 included, keeps it.
  - The cap rose from 500 to 2000.
  - Payloads dropped for the cap or as refused are counted in `.dropped` beside the
    queue, and the session-start warning names the count.
  - A drain that leaves the queue empty clears the count, along with the recorded
    reason.
- **The `/install` bundle leaves out symlinks**, and anything under `__pycache__`,
  `.mypy_cache`, `.ruff_cache`, `.pytest_cache`, `.venv`, `venv`, `node_modules` or
  `.git`. This is the one server change. Other dot-directories, such as
  `.claude-plugin`, stay in.

**On each machine**

1. Nothing beyond the usual update: `synapse update` once the server serves 0.24.2
   (merge, then the image).

**Proven**

- Full non-db suite: 3640 passed, 34 skipped. Ruff check and format are clean.
- With each fix's source reverted at the final commit, its own tests fail:
  - redirect: 27 (`test_client_redirect_bearer.py`, `test_client_core_http.py`);
  - session id: 32 (`test_session_id_paths.py`);
  - env numbers: 55 (`test_hook_env_numbers.py`);
  - spool: 3 (`test_remember_spool.py`; 401 was already kept);
  - outbox: 18 (`test_client_core_outbox.py`);
  - bundle: 8 (`test_install_route.py`).
- The redirect tests drive all eight credential senders at two real stdlib servers on
  127.0.0.1, one redirecting to the other's port.

**Open**

- `scripts/synapse_ingest_hook.py`, the stale copy outside the plugin, still has the
  redirect, session-id and env-number defects. Deleting it is a separate change.
- Codex's Stop hook, with no `transcript_path` in the payload, still puts the session id
  into an `rglob` pattern (`_find_rollout`). It reads only what the payload could already
  name through `transcript_path`.
- On Windows, the plain-name rule (in the core and in the hook copies) allows a
  drive-relative `C:x`.
- The spool and the outbox keep different 4xx rules:
  - the spool drops every 4xx except 401, 403, 408 and 429;
  - the outbox drops only 400, 413 and 422.

## 2026-11-12 — span ids start with the platform; `/ingest` takes a neutral `messages` format (schema 068)

**What changed**

- **One name per client.** A turn's span id now starts with the platform that produced it.
  Three parsers used the transcript format instead, so one row said `claude_code` in
  `platform` and `jsonl:` in `span_id`. Renamed: `jsonl:` → `claude_code:`, `openai:` →
  `chatgpt:`, `cursor-sqlite:` → `cursor:`. `codex:` and `claude_ai:` already matched.
  `source` still names the transcript format.
- **Schema 068** renames the stored span ids and leaves a trigger
  (`episodes_canonical_span_id`) that rewrites the three old spellings on every write.
- **`/ingest` format `messages`**: a client that holds its conversation as chat messages
  posts them with its own `client` name (ARCHITECTURE §4.1). Nothing uses it yet; the
  Hermes provider will. A client may not take a name another parser stamps.

**Order of rollout: the database first, then the image**

1. Merge order: after schema 067. 068 stamps the database past 067, and the boot guard
   only compares the highest number, so 067 must already be applied.
2. Apply `schema/068_span_id_prefix_is_platform.sql` while the previous image is still
   serving. That image keeps writing `jsonl:<uuid>`; the trigger stores `claude_code:<uuid>`,
   and a turn that is already stored hits `episodes_span_id_idx`, which the route counts as
   a span collision and skips. The boot guard lets a build start on a database ahead of it.
3. Then merge, so watchtower ships the image. Not the other way round: the new image on a
   database without 068 would miss every stored `jsonl:` span and store re-sent turns a
   second time. 068 is therefore not marked optional, and the new image refuses to start
   without it.
4. `VACUUM (ANALYZE) episodes` afterwards. The UPDATE rewrites every renamed row (32k of
   54k on prod: 27,554 `jsonl:`, 3,944 `cursor-sqlite:`, 490 `openai:`), and each new row
   version is entered into the BM25 and HNSW indexes too.

If 068 stops with "stored under both the old and the new span id", a newer build already
ran against the database. Nothing was changed; delete the newer copy of each pair and run
the file again.

**What was proven**

- On a scratch ParadeDB built to 066 and seeded with every spelling a parser has written:
  068 renamed exactly the three old prefixes, left `codex:`, `claude_ai:`, the older
  `cursor:<hash>:<n>` rows, bare Logfire ids and NULLs alone, and a second run changed
  nothing.
- `tests/test_span_prefix_migration_db.py`: the trigger on insert and update; the
  both-spellings refusal; and the route end to end with the previous build's parser
  re-sending a stored turn (`ingested: 1, span_collisions: 1`, no second row).
- Prod, read-only: no `cursor-sqlite:` span collides with an existing `cursor:` one, and
  `episodes` and `episodes_quarantine` are the only tables with a span-id column.

**Still open**

- Not rehearsed on a copy of prod, so the UPDATE's run time there is an estimate.
- `ingestion/backfill.py` from a checkout older than this change raises on a turn that is
  already stored (it has no span-collision handler). It is a manual tool; run it from a
  current checkout.

## 2026-11-12 — guards: only a full-trust device takes a session back on the record; appends to one session take turns (plugin 0.24.1)

**What changed**

- **`DELETE /private-sessions/{session_id}` needs a full-trust device.** It removes the row
  that keeps an off-the-record session from being ingested, and it sat behind the ordinary
  client gate, so a restricted device or the root token could put back on the record a
  session another device had taken off it. It now sits behind the admin gate: a caller that
  clears the client gate only gets a 403 with a plain reason. `PUT` and `GET` are unchanged.
- **`private_mode.py off --forget` says what happened** (the Claude plugin and its Codex
  copy). A 403 says the delete must be done from a full-trust device. Any other failed
  delete reads the flag back first: still there after an HTTP error means the session stays
  off the record; still there after a transport error means the delete may still be
  applying, check `status`; gone means the forget worked; unreadable means unknown. Every
  failure also says the local marker was removed, which leaves the session where a plain
  `off` leaves it.
- **Appends to one session take turns.** `remember`, `/ingest` and the backfills each read
  the session's highest sequence number and then upserted at the next one, so two writers
  could pick the same number and the second replaced the first one's row.
  `EpisodeStore.append_episode` takes a per-session advisory lock and takes the number
  inside the `INSERT`; a row is never rewritten by another writer's append.
  `upsert_episode` stays for a deliberate rewrite of a known row.
- **A remembered item reads session context only from turns of its own project.** The
  names handed to the extraction model came from every turn of the session, so a name from
  another project could end up in a fact that cites only this one's episode.

**On each machine**

1. Nothing to migrate and no setting to change.
2. `synapse update` for the 0.24.1 `private_mode.py` wording (older clients keep working;
   they print the old lines). The server change takes effect with the image.
3. To take a session back on the record, run `private_mode.py off --forget` on a full-trust
   device.

**Proven**

- A restricted device's `DELETE` through the routes the server itself registers gets a 403
  and its `PUT` lands; a full-trust device's `DELETE` removes the row.
- A writer that loses its number appends after the winner, and many appends at once get
  distinct numbers and keep their own rows; the tests fail
  if the session lock is released before the `INSERT` runs or a writer goes back to
  upserting.

## 2026-11-12 — client: Hermes gets Synapse as its memory provider; the CLI walks one harness list (plugin 0.24.0)

**What changed**

- **A Hermes adapter on the client core** (`plugin/synapse_client/harnesses/hermes/`): a
  `MemoryProvider` with the board and preferences in the system prompt, the recall nudge
  each turn, the six memory tools proxied to MCP `tools/call`, and every finished turn
  uploaded to `/ingest` in the `messages` format (client `hermes`, source `hermes-sync`).
  Failed uploads wait in `$HERMES_HOME/synapse/outbox/`. No server change: the `messages`
  format landed in #251.
- **Local sessions only.** The provider is active for a primary session on the Hermes
  CLI, TUI, Desktop or ACP with no chat identity. Cron jobs get the tools only; gateway
  (chat-platform) sessions, the API server and subagents get nothing, and a tool call
  there returns an error. The rule and the Hermes source lines it rests on:
  `docs/client-harnesses.md`.
- **`synapse install hermes [--hermes-home PATH] [--replace]`** builds
  `$HERMES_HOME/plugins/synapse/` (a copy of the core plus `harnesses/hermes/`, swapped in
  whole) and selects `memory.provider: synapse`. Another external provider already selected
  is left alone unless `--replace`. The `hermes` program is only run on a home that already
  has a `config.yaml`; a home without one gets a new two-line file.
- **The CLI walks one list** (`harness.harnesses()`): Claude Code and Codex wrapped over
  their old functions, then the core's registry. `synapse login` and `synapse install`
  wire Hermes when they find it, `synapse update` rebuilds the Hermes folder when it is
  wired, and the new `synapse status` prints a line per harness. Claude Code and Codex
  behave and print exactly as before.

**On each machine**

1. `synapse update` (the server must serve 0.24.0 first: merge, then the image).
2. On a machine with Hermes: `synapse login` (re-wires, no new sign-in) or
   `synapse install hermes`; for a Hermes profile, add `--hermes-home <profile home>`.
   Restart Hermes. `synapse status` should print `Hermes: wired`.
3. If the report says another provider was left selected, decide: `--replace`, or keep it
   (Hermes runs one external provider at a time).

**Proven**

- Full non-db suite: 3457 passed, 32 skipped.
- `tests/test_hermes_integration.py` against a real Hermes checkout
  (`SYNAPSE_HERMES_CHECKOUT=~/workspace/hermes-agent`): Hermes's own loader and
  `MemoryManager` through initialize, system prompt, prefetch, a tool call, two synced
  turns, pre-compress, session end and shutdown, with plugins in-process and with
  `plugins.isolation: host`. The fake server's bodies, parsed by the route's own
  `MessagesParser`, are four turns each stored once; no connection left the loopback
  address; the temp Hermes home stayed at about 145 KB.

**Open**

- Not ported to Hermes: the remember spool, the recall-feedback nudge, a private-mode
  command, skills and config sync, a `state.db` history importer, and any gateway session.
- Claude Code's hooks and Codex's still carry their own config and HTTP code; moving them
  onto the core is next, Codex first.

## 2026-11-11 — one memory per owner: the personal/technical split is gone (schema 067)

**What changed**

- **One knowledge graph per owner.** Extraction no longer sorts entities and facts into a
  `personal` and a `technical` group, so a fact between an entity of each kind is written
  instead of dropped, and matching and contradiction search see the whole graph. What a
  restricted device may be served is decided by each fact's audience label (schema 066) and
  the provenance of its source episodes, never by a group. `domain` survives only as a tag on
  timeline events.
- **`recall` takes no `group_id`.** A client that still sends one is accepted and the
  argument is ignored (the server writes one log line per call that carries it); `tools/list`
  no longer shows it. `POST /recall` ignores the body field too, without a log line.
- **`SYNAPSE_PERSONAL_SCOPE` and `SYNAPSE_PERSONAL_PROJECTS` are gone.** Remove them from your
  `.env`; nothing reads them. `SYNAPSE_OWNER_NAME` and `SYNAPSE_OWNER_ALIASES` stay.
- **A restricted read needs the label.** Without schema 066 a restricted device is served no
  facts; the provenance-only fallback is gone. The boot guard keeps a service from starting
  on a database without 066 unless it is switched off (`SYNAPSE_SCHEMA_CHECK=0`) or could not
  reach the database at that moment (it logs a warning and does not look again). A new fact
  is written unlabelled, so a restricted device is not served it until the labeller has
  marked it `work-safe`.
- **Schema 067** is required: it merges the existing `personal` rows into `technical`, folds a
  personal entity into its same-name technical twin, builds three owner-only indexes, gives
  `group_id` a `'technical'` default on the four tables that carry it, drops the 066 insert
  trigger and stamps 067. `scripts/pile_merge.py` previews, health-checks and undoes it.

**Order of rollout**

1. Stop the pollers (`docker compose stop poller poller-drain`).
2. `python scripts/pile_merge.py --preview` (read-only; counts and uuids, no text). Read the
   numbers.
3. Apply 067 by itself, before the release: `psql "$SYNAPSE_DB_URL" -v ON_ERROR_STOP=1 <
   schema/067_kg_one_memory.sql`. It runs two transactions of its own, so never inside
   `BEGIN` and never with `-1`. A re-run is safe and does nothing when nothing is left.
4. `python scripts/pile_merge.py --health --just-merged` must exit 0 (pollers still stopped,
   no dashboard deletes since step 3). The flag makes two more checks fail the run: no
   survivor has left `technical`, and the fact count equals the one before the merge. Without
   the flag (later, once the graph has moved on) those two sit in the `reported_not_checked`
   block, for reading; they never fail the run.
5. Deploy the release, then start the pollers. If a poller ran the old image after step 3,
   it may have written a personal row, or a folded uuid again: apply 067 once more, check
   with `--health`, and restart the pollers (a poller keeps a deleted uuid in its name index
   for up to 15 minutes).

**Rolling back**

- Code only (behaviour, latency, a crash): revert the release. The data stays merged and the
  older code runs on it (a database ahead of a build only logs a warning), but that code
  writes the personal group again, and without the insert trigger those facts arrive
  unlabelled, so a restricted device is not served them. Re-deploying the new release and
  re-running 067 folds them back.
- Data (a bad fold): revert the code first, stop the pollers, then `python
  scripts/pile_merge.py --undo` (a dry run) and `--undo --apply`. It re-creates the folded
  entities from their before-images, restores the groups and the 066 trigger, and stamps 066
  once every run is undone; a row changed since the merge is reported as drift and left alone.
- Restores that write `group_id`, `src_uuid` or `tgt_uuid` from an older backup must not run
  after the merge unless it is undone first: `repair_numbered_entity_magnets.py --restore`
  of a run made before it, and a restore from the tz-fix backup table.

**Still open**: a later migration drops the `group_id` columns and the `kg_pile_merge_067_*`
ledger, once nobody needs the undo.

## 2026-11-07 — dream→config lane: identity by meaning, a coverage gate, a queue that tends itself (plugin 0.23.1, schema 065)

**What changed**

- **The lane never produced a proposal** because two corrections were "the same rule" only
  at 0.5 token overlap, and the best cross-session pair scored 0.294: 208 rows, all
  `observe`, none with two sessions, and a long session re-scanned whole each night added
  near-duplicates. Identity is now the cosine of the rules' embeddings against the row's
  founding embedding (0.82 across sessions, 0.75 for a session the row already counts;
  `CONFIG_IDENTITY_COSINE`, `CONFIG_IDENTITY_COSINE_SAME_SESSION`).
- **Coverage gate**: before a row is proposed, one judge call asks whether the user's own
  global rule files (`config_registry`, scope `global`) already cover it. Covered rows go to
  `rejected` / `auto:covered`. Proposed rows are re-checked when the files change.
- **A queue that tends itself** (the skills lane's treatment): a stored `recommendation`
  per proposal (it rejects a rule whose quotes ask for opposite things, which embeddings
  cannot see), a 21-day expiry (`rejected` / `expired`, reopened by a new session's
  sighting), and a plain-text report stored in
  `skills_lane.skill_scan_cursor.config.config_last_report` (`{at, text}`) next to the
  skills lane's own `last_report`, also posted to `SKILLS_DISCORD_WEBHOOK` when set.
  Proposals stay ask-only: nothing is applied without `/synapse:config-review accept`.
- A rule rejected in the last 30 days, or accepted or applied, absorbs re-sightings instead
  of opening a new proposal (closes the config-lane cooldown gap in
  `docs/dashboard-contract.md`).
- `/config/proposals` and `config_review.py list|show` carry the recommendation and the
  days pending (plugin 0.23.1).

**Order of rollout**

1. Merge → the dream image. Until 065 is applied the lane probes, logs one line
   (`schema 065 not applied; the lane idles`) and does nothing; its scan watermark does not
   move, so the first run after 065 starts where the lane stopped. That run still scans at
   most `CONFIG_LANE_LIMIT` x 4 sessions (120) before it moves the watermark, as the lane
   always has, so apply 065 soon after the image to keep the backlog under that.
2. Apply `schema/065_config_lane_identity.sql` (marked optional; four nullable columns,
   guarded, one UPDATE that stamps `proposed_at` for rows already proposed). Apply 063 and
   064 first if they have merged, so the version stamp stays in order.
3. Re-cluster the existing rows (needs no schema change, so it can run before or after 2):
   `scripts/recluster_config_proposals.py` is a read-only dry run;
   `--apply` folds the clusters, runs the gate and copies every touched row to
   `config_lane.config_proposals_bak_<YYYYMMDD>` first. `--restore YYYYMMDD --apply` undoes
   it. Credentials via the environment (`SYNAPSE_DB_URL`, `VOYAGE_API_KEY`); the judge is the
   local `claude` CLI, called stripped.
4. Morning briefing: a separate patch to the operator's briefing script adds a "Config
   proposals" block (it reads `config_proposals` directly, with a pre-065 fallback); it is
   not part of this change.
5. `synapse update` on each machine for the 0.23.1 review CLI (older clients keep working;
   they just don't print the recommendation).

**Note for restricted devices**: merged evidence spans sessions, so a restricted caller
(`_OWN_PROPOSAL` needs every evidence session to be its own) sees fewer proposals; a full-trust
caller is unaffected.

## 2026-11-06 — dream→skills autopilot: the lane decides the routine proposals itself (plugin 0.23.0, schema 064)

**What changed**

- **Applied without a person** when a reviewer (the `claude` CLI, Opus) accepts and an
  independent verifier (a non-Claude model, evidence in both orders) passes it: a new skill
  that met the recurrence gate, or a description-only change to an unpinned skill. At most 3
  a night, 1 new skill a night, 3 a week. **Auto-rejected** (30-day cooldown, no grounded -3)
  when the reviewer rejects and the verifier agrees. Body edits, merges, pinned skills and
  any disagreement stay proposed, with the reviewer's recommendation.
- One write path: `skill_sync_routes.apply_candidate(actor)` serves a person's accept and the
  autopilot; `skill_history` keeps the replaced body, two-way sync delivers the change. The
  constraint is now "a grounded weight, or `applied_by='auto'` with a recorded review"; the
  auto path never writes a grounded entry. Every decision is a row in
  `skills_lane.skill_auto_reviews` (audit trail and judge-once memo).
- **Undo**: `skill_review.py revert N` (retires an auto-created skill; puts a description back
  and keeps later hand edits). Automatic for 14 days: a dismissed or deviating fire after the
  change, the owner editing the description away or retiring the new skill. A local edit a sync
  pulled over the change is kept: the description is merged onto it, or the local body is
  restored and the row returns to the queue. Two rollbacks in 14 days pause the autopilot
  (`skill_review.py autopilot status|resume`).
- **Report**: auto-applied lines first, each ending `undo: revert N`; every built report is
  also stored in `skill_scan_cursor.config.last_report` (`{at, text}`) for whoever delivers it
  (`skill_review.py report`).
- **The reviewer call is stripped** (`dream/skills/claude_cli.py`): no tools, settings, MCP,
  hooks, memory files or side calls, so a call carries the prompt plus about 1.6k tokens of
  preamble instead of 16k to 76k. The calibration script makes the same call, and so does
  every judge and drafting call of the lane (`claude_cli.call`, behind `skill_measure.run_judge`
  and `skill_derive._draft_call`).

**Order of rollout**

1. Merge → image. Until 064 is applied the stage logs one line and skips; a person's accept
   works as before.
2. Apply `schema/064_skills_autopilot.sql` (marked optional; `scripts/apply_schema.sh`).
3. The reviewer needs a logged-in `claude` CLI. If the dream container has none, run
   `scripts/skills_autopilot.py` on a host that does, after the nightly dream (drafting
   happens there), through `scripts/skills_autopilot_cron.sh`, which reads the database URL
   and the verifier's key from env files so no password sits in the crontab:
   `<min> <hour> * * * <checkout>/scripts/skills_autopilot_cron.sh <file with SYNAPSE_DB_URL>
   <file with OPENROUTER_API_KEY> [--notify-cmd '<command that posts its last argument>']
   >> <log> 2>&1`. The nightly lane then reconciles and reports only. Set
   `SKILLS_AUTOREVIEW_REVIEW=1` instead when the container has a login.
4. `SKILLS_AUTOREVIEW` defaults to `live`; `shadow` records what it would do, `off` skips.
5. `synapse update` on each machine for the 0.23.0 review CLI (`revert`, `report`, `autopilot`).

**Still open**: see the PR's Not done list.

## 2026-11-06 — repair numbered-entity magnets (script only, no schema or serving change)

**What changed**

- **`scripts/repair_numbered_entity_magnets.py`** repairs graphs written before the
  numbered-name guard (#230). For every edge, live or retired, with an endpoint whose whole
  name is an identifier (`PR #N`, `draft PR #N`, `pull request #N`, `issue #N`, `task #N`,
  a ticket key `ABC-123`), it reads the fact for identifiers of the same kind. A fact that
  names exactly one, other than the endpoint's own number, moves that endpoint to the
  entity named for it for the same owner (an existing one spelled `PR #N`, `PR N` or
  `pull request N` is reused; created if missing, embedded as an entity, type and project
  copied). Facts naming their own number, none, several or a range stay; so
  does a move that would join an edge to itself. Entities that lose an edge get an empty
  summary, refilled by the next mention. Fact text, embeddings, `episodes` and
  `source_projects` are never touched.
- **Wrong supersessions are listed, not auto-fixed.** A retired edge whose successor shares
  an identifier entity with it but names a disjoint set of identifiers is a candidate. Many
  candidates are real corrections whose identifier is the changed value, so only uuids an
  operator reviewed and listed in `--unretire-allow FILE` are un-retired.

**How to run** (DSN from `--db-url` or `$SYNAPSE_DB_URL`; the plan, the allow file and the
samples hold private text: keep them outside the repository)

1. Dry run (read-only connection): `scripts/repair_numbered_entity_magnets.py --samples 20
   --plan-out <outside>/plan.json`. It prints counts per family, the health numbers now and
   as they will be after the plan, and sample moves.
2. Review `unretire_candidates` in the plan; write the uuids to un-retire, one per line, to
   an allow file. Leave out a candidate whose old edge does not move (it would come back
   live on an entity named for another number).
3. Benchmark before, then `--apply --unretire-allow <file> --date <YYYYMMDD>`. The plan is
   recomputed at apply time and every write is conditional on the row still holding the
   planned value. Every touched row (each moved or un-retired edge, each entity that loses
   an edge) is first copied to `kg_magnet_repair_<YYYYMMDD>_{relationships,entities,created}`.
4. `--metrics` prints the audit's two numbers to verify.
5. Undo: `--restore <YYYYMMDD>` (dry run) then `--restore <YYYYMMDD> --apply`. It reverts
   what the run changed and keeps what was written since: an entity drained of every edge
   and then deleted by the daily orphan sweep is re-created from its backup, endpoints go
   back, an un-retired edge is retired again unless something retired it since, a cleared
   summary comes back unless a mention rewrote it, and created entities that new facts
   have attached to are kept and counted.

No restart is needed: the extractor's dedup index re-reads entities within its TTL
(`SYNAPSE_DEDUP_CACHE_TTL_SECONDS`, 900 s), and its exact-name lookup falls through to
the database.

**Proven**

- Rules: 46 unit tests; 11 database tests on a scratch database (dry run and metrics read
  through a read-only connection and write nothing, apply moves/creates/clears/backs up,
  provenance unchanged, a second apply is a no-op, a row changed after the read is
  skipped, restore returns every row, keeps a retirement or summary written after the run,
  re-creates a magnet the orphan sweep deleted, metrics before/after).
- Read-only dry run on prod, 2026-11-06: 2,961 identifier endpoints examined; 1,175
  endpoint moves (966 live, 209 retired) out of 83 entities, 10 of which lose every edge;
  62 existing targets reused, 213 created; 10 supersession candidates, 1 un-retired after
  review (the other 9 are real updates, stale on their own, or stay on the magnet). The
  audit's numbers as planned: live edges on `PR #N` entities lacking their own number
  72.4% -> 13.8% (whole name) and 75.5% -> 26.4% (name contains `PR #N`); disjoint-ID
  supersessions 29 -> 28.
- Independent review read 51 sampled moves (all families, live and retired) and 33 sampled
  stays against their fact text: no wrong move, no wrong stay.

**Open**

- The prod `--apply` and the after-benchmark: run by an operator (this session's
  permission policy refused the production write).
- Left alone by design: facts naming no or several identifiers (the residual 13.8%),
  entities whose name decorates the identifier ("widget refactor (PR #12)": 56 edges there
  would match the rule), bare `#N` entities, and the same number in two repositories (one
  target, as the guard itself cannot tell them apart: of 20 targets fed by facts carrying
  a repository URL, 1 is fed by two repositories).
- A plan's "PR 1" / "PR 3" (a step in a planned series, not a pull request number) moves
  onto the real early `PR #1` / `PR #3` entities: 2 edges on prod, no rule can tell them
  apart.
- Between the plan and the write, live extraction can create the same target the run
  creates (seconds wide): the result is a duplicate entity, not a wrong edge.
- For up to the dedup TTL after the apply, a mention of a magnet can write its old summary
  back from the extractor's in-memory index (`NodeDeduper.summary_of`, longer wins).
  Recall no longer serves entity summaries, so this is cosmetic.

## 2026-11-06 — dream→skills lane: live detectors, a real recurrence gate, a queue that tends itself (plugin 0.22.1, schema 062)

**What changed**

- **post_fire and dismissals see the user again.** A Skill fire is stored as the call
  (seq N) and the loader's "Base directory for this skill: .../<skill>" banner + body
  (seq N+1). Both detectors read N+1 as the next fire / the user's reply, so since 07-18
  every post-fire window was empty and nothing was ever marked dismissed.
  `skill_db_source.is_loader_episode` skips it; post_fire counts `empty_window` on its own.
- **Derive proposes on real recurrence**: 2 distinct sessions started on 2 distinct days
  (salience and score paths unchanged). Scan nights no longer count, and a judge signal
  votes once per session. Session days come from episodes (min created_at) when an entry
  has none, and a nightly re-gate applies this to open rows.
- **Derive identity** also matches rejected rows (cooldown and -3 kept; while a person's
  reject stands, only the score path can re-propose one) and rows retired in the last 60
  days (they reopen instead of starting over).
- **Under-trigger judges each session against the skills it was served** (global +
  `project:<label>` by `_evidence_scope`; a multi-project session is global).
- **The review queue looks after itself** (`dream/skills/review_queue.py`, after drafting):
  undeliverable retunes are auto-rejected as `auto:<code>` (no_target, retired, renamed,
  scope_mismatch, no_change, covered) with the 30-day cooldown and **no** -3; proposals
  unanswered for 21 days retire as `expired`; each draft gets one stored recommendation
  (accept/reject + a sentence) from the lane's judge. Nothing is auto-applied.
- **Report** (replaces the new-ids-only digest): plain text, verdict first, under 1500
  chars, sent when tonight added a proposal, auto-rejected or expired one, else once a week.
  Still stdout when `SKILLS_DISCORD_WEBHOOK` is unset.
- **dream_runs**: the lane's counts land in `counts` as `skills_*`; `proposals_raised`
  counts `proposed_at` (a row that went proposed after sitting in observe now counts).
- **Review CLI** (plugin 0.22.1): `skill_review.py list` shows the recommendation and days
  pending; `skill_review.py revive <id>` puts a rejected/expired/retired proposal back.

**Order of rollout**

1. Merge → image (watchtower). The lane runs without 062: expiry, recommendations and
   proposed_at stamping skip with one log line, proposals_raised keeps counting new rows.
2. Apply `schema/062_skill_review_queue.sql` (marked optional; `scripts/apply_schema.sh`).
   Its backfill sets proposed_at = updated_at on rows already proposed, capped at 7 days
   ago, so **#142** (bug-hunt extend, proposed 10-11) gets a recommendation and two weeks
   in the queue instead of expiring on the first night.
3. Optional: set `SKILLS_DISCORD_WEBHOOK` in the docker VM's synapse `.env` so the report
   reaches Discord instead of the container log.
4. Optional: apply `/home/neuron/workspace/synapse-salvage/morning-briefing-skills.patch`
   to `~/scripts/morning-briefing.py` (verdict + days pending per item; falls back before 062).
5. `synapse update` on each machine for the 0.22.1 review CLI (older clients keep working;
   they just don't show the new fields or have `revive`).

**Proven** (read-only replays of prod, 2026-11-06)

- post_fire over the 61 registered-skill fires of the last 60 days: 61/61 empty windows
  before; after, 54 windows, 5 session-tail fires, 2 genuinely empty (the loader itself
  chains into another skill). Dismissal over all 102 fires: the check read the loader
  banner 94 times and a skill body 8 times; after, 67 short real turns, 13 long ones, 9
  next-skill banners (0 dismissals in the window: no reply was a short negation).
- The gate over the 84 gap_scan derive rows: 9 all-time, 2 opening in the last 60 days
  (#153 job-application-tailoring 10-23 + 10-28, #157 android-tv-adb-debug 10-29 + 11-02),
  matching the audit verifier; none of the six single-session re-scans passes.
- First night on a scratch copy of prod's open rows: re-gate raises #153 and #157; #76
  (docx widen) auto-rejects as scope_mismatch, keeping its 2 transcribe_ai sessions; #142
  would have expired under an uncapped backfill (the shipped backfill gives it two weeks).

**Open**

- Embedding identity for derive (the audit's 0.78 cosine leg) is not in this change; the
  signature check still misses the cited repeat pairs (sigJ 0.07-0.35).
- Whether the lane should keep excluding transcribe_ai (it does not by default today) is
  Kyle's call.
- Auto-apply of any skill change is a separate policy decision; the 023 CHECK is unchanged.

## 2026-10-12 — skills scoped by trust and project (plugin 0.22.0, no schema change)

**What changed**

- **Who is served which skills** (`mcp_server/skill_sync_routes.py::SkillAccess`, the board's
  trust rule applied to skills): full trust reads and writes every scope; a restricted
  device is served only `project:<p>` skills whose project is in its allowlist (any case)
  and may publish only there; a caller with no device credential (the root token included)
  is served nothing. This covers `/skills/list`, `/skills/fetch`, `/skills/publish`,
  `/skills/overwrite` and the `skill://` MCP resources (`PgSkillsProvider`). Retire,
  rescope and the review lane are full-trust only (403). Before this, every approved device
  was served every global skill (and could fetch any skill by name, list any project's
  skills, and publish global skills that fanned out to full-trust machines).
- **One scope per skill, moved explicitly**: a publish from another scope's folder is refused
  (`scoped`) instead of moving the skill, so an old copy can no longer undo a move.
  `synapse skill scope <name> global|project:<label>` (`POST /skills/rescope`, full trust)
  moves it, logged in `skill_history` as `rescoped`.
- **Withdrawn skills leave like retired ones, through one path**: the client sends the names
  it holds (`held`); the listing answers `withdrawn` for those still active but no longer
  served there (moved, or not this device's to read). The client's `_settle_unserved` (the
  retire path from #222/#223, generalised) deletes a copy that is exactly a version Synapse
  delivered (current or recent past bodies, `content_hashes`, or a version a pull wrote into
  that folder: the new `pulled-<folder>.json` record), never pushes it back, and never
  deletes a folder git tracks or one linked in. `publish: false` keeps a restricted
  device's own global-folder skills local instead of being refused every session.
- **Codex project skills**: the Codex session hook passes `--cwd`; `project:<label>` syncs
  into `<project root>/.agents/skills` (Codex reads it from any subfolder).
- **`.git/info/exclude`**: every project skill folder a sync pulls into a git repository is
  listed in that repository's `info/exclude` (a worktree's go to the main repo's), never
  `.gitignore`. A project skill folder the repository tracks is never pulled over. Empty
  skill folders are no longer created.
- **A pull cut short is safe**: SKILL.md is written last (whole, already carrying the
  server's time), so a sync killed mid-pull (Codex's session-start budget) pulls again
  next time instead of pushing the half-pulled copy over the server's.

**Order of rollout (matters)**

1. Merge → image (server first; old clients keep working: they ignore `publish`/`withdrawn`,
   their refused pushes write nothing).
2. From a full-trust machine, move the work skills the work laptop needs into its project
   (Kyle to confirm which project each belongs to), e.g.
   `synapse skill scope <skill> project:<label>`. A skill whose SKILL.md hard-codes
   its global install path needs that path made project-relative first.
3. Update the work laptop's client (`synapse update`). At its next session start its
   exact delivered copies of global skills are removed, and the moved skills arrive in
   the project folder (and are excluded from that repository).

**Proven**

- Reproduced first on `main` with the real routes, real device credentials and the real
  sync engine (local ParadeDB): a restricted device was served all global skills, could
  fetch any skill and list every `skill://` resource, published its own skills as global,
  and a re-scope was undone at the next sync of a full-trust machine holding the old copy.
  After: none of that.
- On a local replica of prod's registry (names/scopes/status, read-only) with the work
  laptop's real 13-entry allowlist: `main` serves it 30 global skills, a `transcribe_ai`
  project skill, 37 `skill://` resources and any skill by name; this branch serves exactly
  the 6 skills of its allowlisted project (in either casing) and returns its 30 held global
  skills as `withdrawn`.

**Open**

- Kyle: confirm the project for each of the three work skills the work laptop needs, then
  run the three `synapse skill scope` commands (not run here).
- Copies of global skills an older client delivered whose bundled files changed on the
  server since are not recognised (no file history); delete those by hand if any remain.
- The same before/after against prod itself needs a read-only run Kyle approves.

## 2026-10-12 — one project label everywhere (plugin 0.21.0, no schema change)

**What changed**

- **One resolver** (`plugin/scripts/synapse_project.py`, loaded by the Codex plugin too):
  a `.synapse-project` marker file (first non-comment line; searched from the working
  directory up to the git toplevel, and in a linked worktree also at the main checkout's
  root; UTF-8 with or without BOM, or UTF-16 from PowerShell 5.1), else the git toplevel's
  name (a linked worktree, Claude Code's `.claude/worktrees/<id>` included, is its main
  checkout; a bare repo's worktree is the repo's name), else the folder's name. Both
  separators, case kept. A folder that is gone (a removed worktree swept by catch-up) takes
  the label of the repository its nearest surviving parent is in. No subprocess.
- **Every client uses it**: the Claude ingest hook (Stop, catch-up, `synapse-import`) and
  the Codex Stop hook now send `"project"` with every `/ingest` body; the board hook and
  Codex session start ask `/context` for it; skills sync, skill review, config sync and the
  git feeder label with it. Claude project skills now sync into `.claude/skills` at the
  project ROOT (Claude Code reads it from any subfolder), not into each subfolder.
- **Server**: `ingestion/project_label.py` is the parsers' fallback for bodies without a
  label (both parsers used to split on "/" only, so a Windows cwd became the whole path);
  `/ingest` cuts a client-sent label to a bare name (a non-string `project` used to 500).
  A restricted allowlist matches case-insensitively (`resolve_caller` widens it to every
  stored casing via a skip scan on the `project` index, cached 60 s); skill scopes match
  case-insensitively. `ingestion/project_id.py` (dead) and `MEMORY_PROJECT` are gone.
- **`scripts/relabel_projects.py`**: maps stored labels to canonical names and rewrites
  `episodes.project` (the 056 trigger keeps KG `source_projects` in step), every other
  `project` column, `surfaces.allowed_projects`, and `project:` scopes in the skill
  registry and config lane. `--dry-run` (or `--inventory-sql` + `--dry-run --inventory`,
  which needs no DSN) writes nothing; `--plan-out` saves its plan and `--apply --plan`
  executes exactly that plan, never a fresh one. An allowlist entry whose new name would
  reach another folder's sessions is kept and flagged. Keep the alias file and the plan
  outside the repo.

**On each machine**: `synapse update` (or the plugin update) to 0.21.0. Optional: put a
`.synapse-project` file in a repository whose folder name differs between machines.

**Server**: before deploying, read the dry run's "case-insensitive matching" section: the
server matches a restricted allowlist case-insensitively from its deploy on, and an old
subfolder entry (`dev`, `src`) can match another project's `Dev`. If it lists one, run the
relabel first or drop that entry. Then merge → image, and only after Kyle approves the
dry-run table: `scripts/relabel_projects.py --apply --plan <the dry run's plan file>`.
Until the relabel runs, old labels stay as they are (new sessions arrive under canonical
names; a replay of an old session is still recognised by its folder).

**Proven**

- Real failures reproduced first, then fixed: the server parsers labelled
  a work project's `C:\Users\…\<repo>` (and a lowercase-drive variant) with the whole path, from
  both harnesses; main's real hooks, run as subprocesses against a local server in a real
  repo, labelled a session in `MyRepo/tickets/lab` as `lab`, a worktree as `agent-x`, sent no
  `project` from either ingest hook, and synced `project:lab`. After: all five hooks send
  `MyRepo`.
- Prod (read-only, 2026-10-12): 189 label/source rows; 1,858 episodes under Windows paths;
  the work laptop's allowlist has 13 entries for its few projects. The mapping table names
  private projects and paths, so it goes to Kyle directly and is not committed.
- Tests: resolver on real git layouts (worktrees, bare, submodule, markers), hook wiring with
  real subprocesses, case-insensitive allowlists end to end on ParadeDB, relabel planner +
  apply/idempotency on ParadeDB.

**Open**

- Kyle approves the relabel mapping; then `--apply` on prod.
- Windows not run on a real host (paths exercised as strings; the resolver's filesystem
  walk is OS-neutral).

## 2026-10-12 — `synapse login` is the single setup step (#222, plugin 0.20.0, schema 060)

**What changed**

- **Harness-independent config: `~/.synapse/config.json`** (`plugin/scripts/synapse_home.py`):
  server URL, token, machine role, `skills_sync`, `config_sync`, `config_paths`, and the
  enrollment record (formerly `~/.local/share/synapse-skills/device.json`). Written 0600,
  atomically. Both `plugin/scripts/config.py` and `plugin-codex/scripts/common.py` resolve
  env → `config.json` → the Claude plugin's legacy options (`CLAUDE_PLUGIN_OPTION_*`, then
  `settings.json`) → default; the Codex Stop hook's private copy of that resolution is gone.
  `SYNAPSE_HOME` overrides `~/.synapse`.
- **Claude plugin MCP auth via a headers helper**: `plugin.json` gains
  `"headersHelper": "python3 scripts/mcp_headers.py || python … || py -3 …"` (Windows
  often has no real `python3`); Codex uses the same script
  (`plugin/scripts/mcp_headers.py`; `plugin-codex/scripts/mcp_headers.py` is now a shim
  for old `config.toml` lines). The static `Bearer ${user_config.SYNAPSE_INGEST_TOKEN}`
  header stays as the fallback. `userConfig` now asks only for `SYNAPSE_URL` and the
  optional token. Correction to the issue's premise, verified on Claude Code 2.1.296: a
  *plugin's* helper runs with no trust prompt (also in `claude -p`); only project/local
  `.mcp.json` helpers are trust-gated. So the helper is the primary path everywhere and the
  static header covers helper failure.
- **`synapse` CLI** (`plugin/scripts/synapse_cli.py`, `harness.py`): `login` (sign in /
  enroll, ask role + "Sync skills to this machine?" once, save to `config.json`, wire every
  harness found), `config`, `install claude|codex`, `update`, `skill retire`, plus
  `devices`/`private`/`import` passthroughs. `synapse-login` is now an alias of
  `synapse login`. Claude Code is wired through `claude plugin marketplace add` +
  `claude plugin install synapse@synapse --config SYNAPSE_URL=<url>` (settings-key
  bootstrap when there is no `claude` CLI); Codex through `plugin-codex/install.py`.
  First `synapse login` on an old install copies the old install-prompt answers (and a
  token Claude kept in `.credentials.json`) into `config.json`, updates a cached older
  plugin, and drops the four options the plugin no longer declares once 0.20 is
  installed. Moving to another server needs `--reenroll` (or a yes), also on a machine
  set up with a pasted token; the old server's token is never sent to the new one, and the
  new URL is saved only after it enrolls. `synapse config url`, `install` and `update`
  refuse another origin while the machine holds a credential, including one Claude Code
  keeps for the plugin (`.credentials.json`, the macOS keychain); `--same-server` is for
  a server's new address. The hooks and the headers helper send a device token only to
  the server that minted it (the record's `server`) and to wherever a plugin config that
  holds that token points (its MCP header sends it there anyway), even when `config.json`
  is edited by hand; when they withhold it, session start says so in one line. A pre-0.20
  plaintext token copy in the plugin's options follows a new token only while the plugin
  points at that token's server (a move re-points the plugin first; with `--no-install`
  the copy is removed).
- **`GET /install`** (`mcp_server/install_routes.py`, `install_script.py`): an
  unauthenticated stdlib installer with this server's own client inside. It unpacks into
  `~/.synapse/lib/<version>/`, points `lib/CURRENT` at it, writes `~/.synapse/bin/synapse`
  (+ `.cmd`) and the fixed launcher `~/.synapse/bin/synapse_run.py`, records the server URL,
  and adds `~/.synapse/bin` to the user PATH on Windows (prints the line on POSIX;
  the login-bash startup file on macOS). `synapse.cmd` is ASCII only (cmd reads batch
  files in the console code page): the runner is `%~dp0synapse_run.py`, a profile- or
  Program Files-relative interpreter is written as `%LOCALAPPDATA%\…`/`%ProgramW6432%\…`,
  and a missing one falls back to the `python` on PATH with the current directory
  excluded. The call jumps to the exit on its own line, so `synapse update` rewriting the
  running shim is harmless. All `.cmd` shims now return Python's exit code. The
  Dockerfile now copies `plugin/` and `plugin-codex/` into the image.
- **Codex installer is Windows-safe** (`plugin-codex/install.py`): every command is a bare
  interpreter token plus double-quoted forward-slash paths (no `shlex.join`, no raw
  backslashes in TOML); the whole file is validated with `tomllib` before one write; old
  broken Windows lines are repaired; Synapse hooks that point elsewhere are re-pointed in
  place. Under the managed client, commands call `~/.synapse/bin/synapse_run.py <relative
  script>`, never `lib/<version>/`, because Codex trusts a hook by a hash of its command:
  updates no longer switch the hooks off.
- **Skill retire**: schema 060 (`skill_registry.retired_at`, optional), `POST
  /skills/retire`, `/skills/list` returns retired entries under a separate `retired` key
  (old clients ignore it), and `/skills/publish` refuses to reactivate a retired skill
  unless the pushed edit is newer than the retirement (old clients can no longer resurrect
  it), nor with the retired content itself under a newer timestamp (a clone or a copy
  renews an mtime). `/skills/list` lists every retirement whatever the scope asked for. The
  client sync removes a local copy that is exactly a version Synapse delivered (ledger
  under `~/.synapse/skills/`, kept after the removal so a restored copy goes again)
  whatever its timestamp, pushes an unrecognised one edited after the retirement, and
  leaves everything else alone (symlinks and junctions included). In another scope's
  folder only the exact retired content counts: a different skill of the same name there
  is never touched.
  Accepting a retune of a retired skill now needs `--force`.

**On each machine**

1. Existing installs keep working with no action (legacy `settings.json` and `device.json`
   are still read).
2. To move over: `curl -sSL https://<server>/install | python3 -` (PowerShell:
   `irm https://<server>/install | python -`), then `synapse login`. On an enrolled machine
   it signs in again only with `--reenroll`.
3. Codex machines: after that first `synapse login`, trust the re-pointed hooks once in
   `/hooks`. The work laptop's hand-patched helper line is rewritten by it too.
4. A token pasted into Claude Code's install dialog lives in Claude's secure storage, which
   nothing else can read; `synapse login` says so and `--reenroll` fixes it.

**Server**: merge → image → apply `schema/060_skill_retired_at.sql`
(`scripts/apply_schema.sh`). Until 060 is applied the server boots and behaves as before;
only `synapse skill retire` is refused.

**Proven** (scratch homes against a local server on this branch)

- Codex-only machine (no `~/.claude`): `curl …/install | python3 -`, `synapse login
  --token …`, then a real `codex exec` (Codex 0.162.1): SessionStart/UserPromptSubmit/Stop
  hooks ran, the board text reached the model, the `mcp__synapse` tools were listed through
  the headers helper, and the turn was ingested.
- Claude Code 2.1.296: after `synapse login`, `claude mcp list` connects through the helper
  with no token in Claude's config; with the helper refusing it fails (401) — and connects
  again from the static fallback token alone.
- Retire across a Claude-side and a Codex-side machine: delivered copies removed on both;
  a copy edited after the retirement pushed back and active again.
- A legacy install (token in `settings.json`, `device.json`, no `config.json`) works
  untouched; `! synapse-login` then migrates it.

**Open**

- Windows was not run on a real host: command strings are proven by `tomllib` and by
  executing them through `sh`/`bash`, and by the documented cmd/PowerShell quoting rules;
  the `.cmd` shims (goto-based exit codes, `NoDefaultCurrentDirectoryInExePath`) by their
  text only.
- Pre-existing, not changed here: the Claude hooks' `commandWindows` in
  `plugin/hooks/hooks.json` still run `python3`, which a python.org-only Windows machine
  lacks (the MCP helper now falls back to `python`/`py -3`).
- `docs/media/setup-demo.gif` still shows the old `/plugin install` flow.
- Out of scope (separate issues): Go port of the client, SEP-2640 serving, gateway-pilot
  teardown, board cap-loop/connection-pool perf.
