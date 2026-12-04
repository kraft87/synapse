# Auth and device trust

Who can talk to your Synapse, and what each machine is served once it can. The install steps
themselves are in [docs/install.md](install.md); the design reasoning is
[ARCHITECTURE.md §7.4](../ARCHITECTURE.md#74-auth) and
[§7.5](../ARCHITECTURE.md#75-audience-scoping--credential-bound-surface-trust-schema-053--054).

## Two kinds of bearer token

- **Machine token** (`SYNAPSE_MACHINE_TOKEN`): one shared root bearer per deployment. It is
  the services' credential for `/ingest` and the internal write lanes, and it is verified by
  constant-time compare with no database read, so a Postgres blip never becomes an auth
  outage on the lane that repairs things. It identifies a *deployment*, not a machine, so it
  resolves to no surface and is served restricted. It also cannot enroll a device, mint one,
  list surfaces, or reach the dashboard API.
- **Device token**: one per machine, stored as a `sha256` hash in the `surfaces` table with
  a trust level and a project allowlist. This is what decides what a session is served.
  Revoking one clears its hash, so it matches no row at all and the row survives as the
  audit record.

The client keeps whichever token you give it in one slot, `token` in
`~/.synapse/config.json` (env name `SYNAPSE_INGEST_TOKEN`), and one token covers ingest,
recall, skill sync, and MCP. In practice that value should be a device token.

That slot is the config file, not an environment variable. The MCP connection reads it
through a headers helper (`plugin/scripts/mcp_headers.py`) that Claude Code and Codex both
run with credential-named variables stripped from its environment, so a
`SYNAPSE_INGEST_TOKEN` exported from a shell profile, or from the `env` block of
`settings.json`, reaches only the hooks, which would then upload as one credential while
recall is served as another. To prevent that, an enrolled machine's hooks resolve to its
device token whatever the environment says. The enrollment record (`device` in
`config.json`; `device.json` in the Claude plugin's data dir before 0.20) keeps the token's
sha256 and the server that minted it, never the token. Session start prints one line when
an env value was overridden, naming where to remove it. Two limits:

- The device token only goes to the server that minted it (the record's `server`), and to
  wherever a Claude plugin config that holds that very token points, since that config's
  own MCP header sends it there anyway (a pre-0.20 plugin URL changed to the same server's
  new address keeps working). A record too old to name its server, with no such plugin
  config, goes by `config.json`'s URL. If the URL points anywhere else
  (`SYNAPSE_URL`/`SYNAPSE_INGEST_URL` in the environment, or a hand-edited `config.json`),
  an env token is used for that server, as before; with nothing else to send, no token is
  sent and session start says so in one line, as does the headers helper's log.
- Nothing in the CLI points a harness at another origin while the machine holds a
  credential (an enrollment, a pasted token, or a token Claude Code keeps for the plugin,
  including one in the macOS keychain): `synapse config url`, `synapse install` and
  `synapse update` refuse, naming the two ways out. `--same-server` says the new address
  is the same server (the enrollment record, even one too old to have named its server,
  moves with it); `synapse login --url <url> --reenroll` moves the machine, and saves the
  new URL only once that server has enrolled it.
- A token copy left in the Claude plugin's `settings.json` options by a pre-0.20 install
  feeds the plugin's static header, which goes to the plugin's URL. It is kept in step
  with a new token only while that URL is the new token's server: a move takes it out
  until `synapse login` has re-pointed the plugin, and a move made with `--no-install`
  leaves it out.
- A machine enrolled before the record carried a hash has none. Its plugin-config token is
  taken as the device token, because enrollment wrote it there and only a hand edit
  replaces it. `synapse login --reenroll` records the hash.

Installs from before 0.20 kept the token in the Claude plugin's config (`/plugin` > synapse >
Synapse token). That still works as a fallback, and the first `synapse login` copies it into
`config.json`: from `settings.json`, or from `~/.claude/.credentials.json` where Claude Code
kept a token typed into its install dialog. On macOS Claude Code keeps such a token in the
keychain, which nothing else can read; `synapse login` then says so, and
`synapse login --token` (or `--reenroll`) gives `config.json` its own copy.

## Getting a device token

**Self-enrollment (needs an IdP configured).** On the new machine, after installing the
client (`curl -sSL https://<your-synapse>/install | python3 -`):

```
synapse login          # or `! synapse-login` in the Claude prompt
```

It runs one device flow (RFC 8628): it prints a short code, you approve at
`github.com/login/device` (or your OIDC provider) from any device, and it polls until done. No
same-host browser, so it works on servers and headless boxes. That one approval both signs
you in and **enrolls** this machine: the server polls the IdP, reads the identity, checks the
same allowlist every other login clears, and mints a token belonging to this machine,
written into `~/.synapse/config.json`. The shared root token is never fetched.

`--browser` keeps the legacy loopback flow. Its OAuth token cannot enroll a machine, so it
is followed by the device-flow enrollment: two approvals. Prefer the default.

**Bootstrap (no IdP, or nothing trusted left).** On the server host:

```bash
docker compose exec mcp-server synapse-admin bootstrap "<label>"
```

Prints a full-trust device token once, because only its hash is stored. This is the local
quickstart's normal path, since a purely local stack usually has no IdP at all. Store it on
the machine with `synapse login --token`.

**Mint from an already-trusted machine.** For a box that will never run a browser flow (a
service, a container):

```
/synapse-devices mint "<label>" [--full] [--projects a,b]
```

Defaults to work-safe, inheriting the project scope other work-safe devices already have
(`--projects '*'` is every project; see [Two trust levels](#two-trust-levels)).
The token prints once. On the target machine, run `synapse login --token`. Use a
`SYNAPSE_INGEST_TOKEN` environment variable only where there is no config file to hold it,
such as a service or container.

The `label` is display only and is deliberately never matched against an existing row:
keying an enrollment on a self-reported name would reintroduce hostname spoofing through the
back door.

## Personal or work

`synapse login` asks for this machine's role (`role` in `~/.synapse/config.json`,
`SYNAPSE_MACHINE_ROLE`; before 0.20 the plugin's install prompt asked), and the answer
becomes the enrolled device's trust level. It is authoritative because the person who
answered it is the person who just authenticated.

- **personal** (default): full trust. The single-user common case is a machine that should
  see everything, and a default that makes the normal path silently useless gets worked
  around rather than understood.
- **work**: work-safe (released clients send its old name, `restricted`). Work-safe notes
  plus an allowlist of projects, so personal memory is
  never served on employer-owned hardware.

The narrow default lives one layer down: the *server* treats an unstated role as work-safe.
Human says nothing means personal; software says nothing means work-safe.

## Two trust levels

A credential has one of two trust levels (schema 073). The level names the audience the
credential may read.

| Trust | Reads |
| --- | --- |
| `full` | Everything. |
| `work-safe` | With `SYNAPSE_SERVE_LABELLED` off (the default): what the tables in the next section say, the serve this level has always had. With it on: only items labelled `work-safe`, inside the credential's project scope, plus its own uploads. |

`work-safe` was called `restricted` before schema 073. It is the same level: 073 renames
the stored rows, and for one release the server reads the old spelling wherever it comes
in (a row the migration has not reached, the `trust` field released clients send to
enroll or mint, an OAuth claim). Replies keep saying `restricted` while the switch is off,
and always for a caller with no credential, because released clients key their
not-enrolled notice on that word. The rest of this document says "restricted" where it
describes the serve with the switch off.

A credential is minted per harness install: one coding agent on one machine. A machine can
hold a `full` credential for one harness and a `work-safe` one for another.

**Project scope** is `allowed_projects`: a list of projects, or the single entry `*` for
every project (`synapse-admin mint <label> --projects '*'`). An empty list is no project.
`*` counts only with the switch on; with it off it is an ordinary entry that matches no
project. With the switch off, a credential minted or enrolled without a stated scope
inherits the union of the other work-safe credentials' lists (never `*`); released
clients rely on that for a second work machine. With the switch on nothing is inherited:
an unstated scope is empty, and the credential reads only its own uploads until a scope
is stated. The switch is read in the process that mints (`synapse-admin mint` reads its
own environment).

### The label rule (`SYNAPSE_SERVE_LABELLED=1`)

One rule for every kind of item: **it is served iff it is labelled `work-safe` AND its
project is in the credential's scope.** An unlabelled item is never served.

| Item | Label | Project test with a list | With `*` |
| --- | --- | --- | --- |
| Episodes (recall, `recall_full_turns`, `fetch`, `fetch_session`, the board's counts) | `episodes.audience` (schema 072) | `project` in the list | none; an episode with no project is in scope |
| Timeline events (board, `/timeline/recent`) | `timeline_events.audience` (072) | `project` in the list | none |
| Preferences (`/preferences/top`, the board's block) | `preferences.audience` (072) | `project` in the list | none |
| Notes (board, recall, `fetch`) | `notes.audience` (053) when it was stated on `remember` (`audience_source = 'explicit'`), otherwise `notes.content_audience` (074), the verdict on the note's text | `project` in the list, so a note with no project is out | none |
| KG facts | `kg_relationships.audience` (066), with no fall-through for facts from before 066 | every source project in the list (056) | none; the label alone decides |
| Web research | `web_artifacts.audience` (063) | none: web research has no project | none |

The credential's own uploads stay readable whatever their label (schema 057), as before.
Full trust is not affected by the switch.

**Where the labels come from.** The poller labels every episode, newest first, from its
whole text (the user's words, the reply, and every tool result quoted in the turn), in
overlapping windows; one private window makes the turn `personal`. A timeline event takes
the label of the episode it was written from; an event with no such episode, and every
preference, is labelled from its own text. The rules are the KG fact labeller's: health,
private relationships, **career moves (job search, applications, recruiters, interviews,
offers, salary, opinions about the employer)**, personal life and money, secrets, and
general knowledge on a private subject are `personal`. Rewriting an item's text clears its
label, so it is judged again before it is served. Every window of a turn starts with
the request the turn answers, so a window from the middle of a tool result is not judged
out of context.

**Notes (schema 074).** `notes.audience` was filled three ways: stated on `remember`,
derived from the writing device, derived from the note's project. Only the first is a
decision about the text. So a note also gets a verdict on its text (hook and body, same
classifier), in `notes.content_audience`, and `notes.audience_source` records whether the
stored audience was stated (`explicit`) or derived. Under the label rule:

- A stated audience decides, in both directions. `remember(audience="work-safe")` is
  served whatever the classifier would say, and `audience="personal"` is never served.
  A later restatement without `audience` keeps both the audience and the fact that it
  was stated.
- Only a full-trust caller can state `work-safe`. From a work-safe credential (or a
  caller with no credential) `audience="work-safe"` is not a statement: the note waits
  for the classifier like any other. The same holds when such a caller rewrites a note
  whose audience was stated earlier. `audience="personal"` counts from any caller.
- Otherwise the verdict decides. No verdict yet is no serve, so a note is invisible to a
  work-safe credential from the moment it is written or edited until the poller has
  classified it (the next maintenance cycle). That includes a note the credential wrote
  itself.
- A note from a full-trust machine is served to work-safe credentials once its text is
  classified `work-safe` and its project is in their scope.
- Rows written before 074 have no record of how their audience came about (nothing
  stored it, and `notes_history` shows that an audience changed, not who decided). They
  are treated as derived. To keep a hand-reviewed audience, state it again with
  `remember(..., audience=...)`.

With the switch off none of this is read: `notes.audience` decides, and it is not
rewritten.

**`remember` from a work-safe credential.** With the switch on, the write is reconciled
only against notes the credential could be served (label and scope). It cannot update or
retire a note outside its scope, and the outcome tells it nothing about one.

**When the classifier fails.** A reply that does not line up is split and retried. A
backend that fails call after call ends the cycle and labels nothing. A text that breaks
every call it is in gets a strike per cycle; after three it is tried alone, between two
probe calls, and is written `personal` (`label_model` `error:<model>`) only when both
probes succeed. A new prompt version makes older labels pending again; until an item is
relabelled it is served under its old label.

**Coverage.** `synapse-admin labels` prints, per kind, how many items are `work-safe`,
`personal` and still pending (a note counts under the label it would be served by).
`synapse-admin labels --run [--workers N]` (in the poller's container, which has the LLM
settings) works through the backlog; it can be stopped and started again. In the poller,
`SYNAPSE_EPISODE_AUDIENCE_BATCH`, `_CALLS` and `_WORKERS` set how much one maintenance
cycle labels.

**Labelling an existing store.** The poller's defaults (one worker, twelve calls per
cycle) keep up with new turns; they would need more than a week for a store of tens of
thousands of turns. Use `synapse-admin labels --run --workers 8`. The model is the
episode stage's (`SYNAPSE_EPISODE_AUDIENCE_MODEL`, else `SYNAPSE_LLM_MODEL`, else
`claude-haiku-4-5` on the `claude-code` provider or `anthropic/claude-haiku-4.5` on the
`openai` provider). Scaled to about 63,000 turns from a measured sample of 201 real
turns (Haiku 4.5, 10 windows per call): 470,000 windows, 50,000 calls, about 200 million
input tokens and 5 million output tokens; about 27 hours with 8 workers at the measured
16 seconds per call. Keep the calls short: at 40 windows per call the run costs a
quarter of the calls, but a short private clause in a long technical turn was missed in
3 of 5 runs. On the `claude-code` provider the
calls count against the subscription's usage limit, and a usage-limit stop ends the run
(start it again later).

**Database cost of the backfill.** Each label is one UPDATE of the row. No index holds a
label column, but on a table whose pages are full the update is still not a HOT update
(measured on a scratch database: 3 of 60,000), so each labelled episode gets one new
entry in every index of `episodes`, the same as one `retrieval_count` bump. Measured with
embeddings and both search indexes present: about 4 ms per episode, and the indexes grew
by about 40 percent until the space is reused. Run `VACUUM (ANALYZE) episodes` after the
backfill; `REINDEX INDEX CONCURRENTLY` on the vector and BM25 indexes is optional.

**Rollout.** Leave the switch off until `synapse-admin labels` shows nothing pending,
then set `SYNAPSE_SERVE_LABELLED=1` on the MCP server (and in the environment
`synapse-admin mint` runs in). With the switch off, a work-safe
credential is served by project and not by label, so **do not mint a work-safe credential
for a harness that sends what it reads to a party outside your control until the switch
is on.** The server cannot enforce this for you: with the switch off it has no rule that
tells such a credential from a work laptop's.

## What a restricted machine is served

This is the serve of a work-safe credential with `SYNAPSE_SERVE_LABELLED` off, the default.

| Path | Notes | Episodes / timeline | KG facts |
| --- | --- | --- | --- |
| `GET /context` (board) | `audience='work-safe'` only | filtered to the project allowlist plus the machine's own uploads, NULL project excluded | n/a |
| `recall` / `POST /recall` | `audience='work-safe'` only | both legs filtered to the allowlist plus own uploads | only facts whose source episodes all sit in allowlisted projects (schema 056) and that are labelled `work-safe` (schema 066; a fact from before 066 that was never labelled follows the allowlist alone). No facts at all while the label is absent |
| `recall_full_turns` | n/a | same as recall | n/a |
| `fetch(ids)` | `audience='work-safe'` only | same as recall | n/a |
| `fetch_session` | n/a | same as recall, on the probe and both row reads | n/a |
| `POST /timeline/recent` | n/a | same as the board, except that the board also leaves out the projects in `SYNAPSE_BOARD_HIDE_PROJECTS` / `SYNAPSE_BOARD_HIDE_PROJECTS_ALWAYS` and this route does not | n/a |
| `GET /preferences/top`, and the preferences block of `GET /context` | n/a | preferences from allowlisted projects only | n/a |
| `/config/*` | n/a | its own mirrored config only; proposals mined only from its own sessions | n/a |
| `/skills/*`, `skill://` resources | n/a | only `project:<p>` skills for allowlisted projects (any case); no global skill; publish only there; no retire, scope change or review | n/a |

The knowledge graph is one memory per owner, so what a restricted machine may be served is
decided fact by fact, by the audience label and the sessions a fact came from, and never by
which graph holds it. A fact written after schema 066 is served to a restricted machine
only once the labeller has marked it `work-safe`; until then it is held back, however its
sessions sit against the allowlist. Without the label (schema 066 not applied) a restricted
machine is served no facts at all, never the allowlist rule alone. The boot guard prevents
that state unless it is switched off (`SYNAPSE_SCHEMA_CHECK=0`) or could not reach the
database when the service started, in which case it logs a warning and does not look again.

`fetch` and `fetch_session` are filtered because ids are sequential integers: an unfiltered
drill-down would let a restricted caller enumerate exactly what the board withholds. A session
outside the allowlist reports the same "not indexed" answer an unknown id does, deliberately
indistinguishable.

An enrolled restricted machine always reads back the conversations it ingested itself,
even with an empty project allowlist: each ingested turn is stamped with the surface of the
device token that uploaded it (schema 057). Turns uploaded under the root token, and every
turn ingested before 057, carry no stamp and stay reachable only through the allowlist. A
turn rewritten by a different credential loses its stamp. Until 057 is applied the server
behaves exactly as before it: nothing is stamped, and the allowlist alone applies.

The session-start routes (`/timeline/recent`, `/preferences/top`) and the config lane
(`/config/*`) resolve the machine from its token as well, never from a `surface` field in
the request. The root token is not a machine: it gets nothing from them, and a 403 on
config writes.

Resolution never fails open. No credential, no row, a non-approved row, a missing table, an
unreachable database, a malformed row: all resolve to restricted with an empty allowlist. An
unknown caller serves nothing rather than everything.

Serving nothing is not silent. When an authenticated caller (root token, device token, or
OAuth sign-in) resolves to unknown, or to a restricted surface with no projects, the server
says so: a `WARNING:` line right under the board header, and the same text first in the
`warnings` list of `recall`, `recall_full_turns`, `fetch`, `fetch_session` and
`POST /recall`. The text names the cause and the fix (enroll with `synapse-login`; mint a
device a new credential with projects; grant an `oauth:<login>` identity with `PUT`), and
no ids. Full trust and restricted-with-projects get no notice, and neither does an open
server, where no credential would change the answer. Once schema 057 is applied, neither
does a restricted device with no projects: it reads back its own uploads, which is the
intended work-laptop setup, and minting it a new credential would leave those uploads
behind under the old one. Old clients show the notice too, since it is part of the
server's response rather than the plugin.

Note-writing follows the same line: a write from a live, approved restricted surface defaults
to `work-safe`, symmetric with what it may read, so notes written at work do not vanish from
the work board next session.

## Managing devices

```
/synapse-devices                       # list: id, trust, label, project scope, last seen
/synapse-devices mint "<label>"        # for a machine that cannot run a browser flow
/synapse-devices revoke <surface_id>   # effective on that device's very next request
```

These routes require a full-trust **device** token. The shared machine token is refused by
design, so if the CLI reports 401 that is the reason.

**Break-glass is not a token.** `synapse-admin` (`list` / `mint` / `revoke` / `bootstrap`)
talks to Postgres over a direct DSN, so recovery needs shell access on the host, a strictly
higher bar than holding a bearer. It is a console script inside the image;
`scripts/surface_admin.py` remains as a host-side shim for a database you reach without the
container. It covers the three cases where nothing else
works: no IdP configured at all, the IdP down or the account locked, and no full-trust device
left.

```bash
docker compose exec mcp-server synapse-admin list
docker compose exec mcp-server synapse-admin mint "<label>" [--full] [--projects a,b]
docker compose exec mcp-server synapse-admin revoke <surface_id>
docker compose exec mcp-server synapse-admin bootstrap "<label>"
```

## GitHub OAuth and the claude.ai connector

The MCP server supports two auth modes at once, so machines and the claude.ai web connector
can share one server:

- **Machine bearer** — the static tokens above, sent by the plugin's hooks to `/ingest`,
  `/recall`, and `/mcp`. Headless boxes set it directly.
- **GitHub OAuth** — for the claude.ai web connector and the plugin's `synapse-login`. Login
  defaults to the device flow (RFC 8628): approve a short code at
  `github.com/login/device` from any device — no same-host browser — and the token is stored
  for you (`--browser` keeps the legacy loopback flow). Access is gated to an allowlist of
  GitHub users (`ALLOWED_GITHUB_USERS`); the GitHub OAuth App needs "Enable Device Flow" on.

Set `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET`, `ALLOWED_GITHUB_USERS`, and
`SYNAPSE_PUBLIC_URL` (the public base URL advertised in OAuth discovery metadata).
`SYNAPSE_OAUTH_SIGNING_KEY` keeps issued tokens valid across server restarts.

A central instance can be exposed to claude.ai over a Cloudflare tunnel; the MCP server
handles auth itself, so no separate proxy is needed.

## OIDC instead of GitHub

Instead of GitHub, any OIDC-compliant IdP (Authelia, Keycloak, Pocket ID, ...) can back the
same three interactive flows — set `OIDC_CONFIG_URL` (the provider's
`/.well-known/openid-configuration`), `OIDC_CLIENT_ID`, `OIDC_CLIENT_SECRET`, and
`ALLOWED_OIDC_USERS` (matched against `preferred_username`, then `email`). MCP discovery can
only advertise one authorization server, so this replaces GitHub for that deployment; leave
the OIDC vars unset to keep the GitHub default. Register both `{base_url}/auth/callback` and
`{base_url}/auth/callback/dash` as redirect URIs on the OIDC client, grant
`openid profile email offline_access`, and (for the MCP leg's allowlist) configure the IdP to
put `preferred_username`/`email` in the id_token — e.g. an Authelia claims policy. The device
flow needs the IdP to support the device authorization grant. Two knobs adapt to IdP
differences: `OIDC_SCOPES` (default `openid profile email offline_access`; trim
`offline_access` for IdPs that reject the scope, like Google, at the cost of short-lived
connector sessions) and `OIDC_USER_CLAIMS` (default `preferred_username,email`; the ordered
claims read for the user's identity).

## Private mode

Auth decides what a machine is *served*. Private mode decides what gets *captured*: it takes
one session off the record, so nothing from it ever becomes memory. It is a plugin-side
command, documented in
[plugin/README.md](../plugin/README.md#private-mode).

## Memory-write spool

A `remember()` that cannot reach the server is queued locally and replayed when the server is
back, so a memory write is never silently lost. Details:
[plugin/README.md](../plugin/README.md#memory-write-spool).
