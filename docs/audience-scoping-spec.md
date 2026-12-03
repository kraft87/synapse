# Audience scoping — keep personal memory off untrusted hosts

Status: v1 SHIPPED 2026-08-31 (schema 053, PRs #172/#174). Revised 2026-09-01 for
**credential-bound trust** (schema 054), which replaces the hostname anchor.
Written 2026-08-13.

## Problem

Private mode (schema 050, shipped 2026-08-12) controls what gets **captured**. Nothing
controls what gets **served**. The board (`GET /context`) injects the full User/feedback
note set plus the last-7-days timeline digest into *every* session on *every* machine
that has the plugin installed, and `recall()` searches the whole corpus regardless of
where the query comes from.

Concrete failure: a work laptop ingests into the same Synapse (it already does — work
project episodes exist in the corpus). Opening any session on that laptop injects
personal notes — family, health, job search — into a transcript sitting on
employer-owned, employer-monitorable hardware. The board's recency weighting makes it
worse: whatever is most personally urgent is exactly what floats to the top.

Serving is the leak, so serving is where the filter goes. (Same rationale as private
mode's drop-at-ingest decision inverted: one enforcement chokepoint, not N consumers
remembering to filter.)

## Shape

Server-side only; the plugin stays a thin client and never sees what it isn't served.

### 1. Audience tier on notes

`notes.audience TEXT NOT NULL DEFAULT 'personal' CHECK (audience IN ('personal','work-safe'))`.
Two tiers, not N: every extra tier is a classification decision the user has to make per
note, and the failure mode of a rich taxonomy is nobody maintains it. Default `personal`
— **fail-closed**: an unclassified note never leaves trusted hosts.

Write-time tagging at the single chokepoint, `ingestion/notes.py:reconcile_note` →
`db.insert_note`. Rules, in precedence order:

1. Explicit `audience` param on `remember()` wins.
2. A `remember()` from a **registered, approved** restricted surface defaults
   `work-safe` — symmetric with what that surface is allowed to read (else notes written
   at work vanish from the work board next session).
3. Otherwise: `work-safe` iff the note's `project` is in the union of **approved**
   restricted surfaces' `allowed_projects`, else `personal`. This keeps the work board
   from decaying to empty without inventing new classification machinery.

Reconciling a write against the live notes works one tier at a time. A write never edits
a live note of another tier, and a restricted caller never sees, edits or retires a
personal note:

- Only a registered caller's write can match, edit or retire an existing note. A caller
  whose credential is not a registered device or identity (the shared root token, an
  unregistered OAuth identity, no token) is restricted for reads, so its write looks at no
  note: no tier is searched, no judge is called, and the note is stored at its derived
  tier. The answer is "created" whether or not a similar note exists, so it cannot be used
  to find out that one does. The nightly lane merges same-tier duplicates later.
- A restricted caller is matched against `work-safe` notes only, in SQL, whatever
  `audience` it passed. The personal tier is never queried for it.
- A full-trust caller is matched in the tier its write will be stored under, then in the
  other tier. In the other tier, a contradiction retires the note and the new note takes
  its own tier; a restatement leaves the note alone and creates the new note in its own
  tier (so the same wording can have a twin in each tier); only an explicit `audience`
  updates the note in place and moves it. An LLM outage or `SYNAPSE_NOTES_CONFIRM=0`
  counts as a restatement.
- A restatement within a tier keeps the stored `audience`.
- The edit or retirement that follows the confirm call applies only if the note is still
  live and still in the tier it was read in. If another write moved or retired it in the
  meantime, the note is left as it is and the new note is created instead.
- The nightly notes lane follows the same rule. A DUPLICATE verdict on two notes of
  different tiers is not applied (neither is retired, the pair is memoised, and the
  curation row says `kept: other tier`), so it cannot undo the twin a restatement made. A
  CORRECTION is applied whatever the tiers, as a contradiction is at write time.

The dream notes judge (retype / re-project / supersede) never changes `audience`. A
retype moves a note's type and project only, so the project a model picks cannot change
who can read the note. A tier moves only by an explicit write (an `audience` argument or
the backfill script).

### 2. Timeline

Until schema 072 `timeline_events` had no `audience` column: it already has `domain
IN ('personal','technical')` (038), which fails open (NULL), and a second overlapping
label was judged to invite drift. The board's last-7-days digest for a restricted surface
filters events by the surface's project allowlist, excluding NULL project (fail-closed).
Schema 072 adds the column after all, for the label rule (section 2c): a project
allowlist cannot keep a personal event of an allowlisted project off the board, and
`domain` is a topic tag written by the timeline gate, never a serving rule. `domain` is only a tag on the event: no
serving rule reads it (the dashboard's Timeline page filters on it, as an operator view).

### 2b. Knowledge-graph facts: one memory, a label on each fact

The knowledge graph is one memory per owner. No graph partition is a trust boundary, and no
`group_id` column is left to read (schema 067 merged the former personal and technical
groups, and 069 dropped the column). What a restricted surface may be served is decided per fact by two
things: the fact's provenance (below) and its audience label, `kg_relationships.audience`
(schema 066), which uses the same two tiers as notes: `personal` or `work-safe`, NULL until
labelled. A `personal` fact is never served on a restricted surface. A fact written after
066 is born unlabelled (extraction writes no label) and is served only once the labeller has
marked it `work-safe`; a fact from before 066 that was never labelled follows its provenance
alone. A restricted read serves no facts unless the label exists, so a database without 066
never falls back to provenance alone.

### 2c. Two trust levels and the label rule (schema 072, 073)

Sections 1 to 2b grew one filter per kind of item: a tier on notes, a project allowlist on
episodes, timeline events and preferences, provenance plus a label on facts, a label on
web research. That serves a work laptop well and nothing else: a turn in an allowlisted
project is served whole, whatever it quotes (a memory search made in a work project puts
its results into that project's turn), and timeline events and preferences have no
sensitivity test at all. A credential for a harness that must never see personal material
needs every kind of item to pass the same test.

**Trust.** Two levels: `full` and `work-safe` (073 renames `restricted`). Trust names the
audience a credential may read. The level and the audience label share a spelling and are
different columns; the code keeps a constant for each (`WORK_SAFE_TRUST`,
`RESTRICTED_AUDIENCE`) and never compares one with the other.

**The rule.** For a work-safe credential, an item is served iff it is labelled `work-safe`
AND its project is in the credential's scope. Unlabelled is never served. The credential's
own uploads stay readable. Scope is `allowed_projects`: a list, or `*` for every project
(then an item with no project is in scope too, and a fact needs only its label). An empty
list is nothing. Web research has no project: label only.

**Labels on everything (072).** `episodes`, `timeline_events` and `preferences` get
`audience`, `label_version` and `label_model`, NULL until labelled, cleared by a trigger
whenever the text is rewritten.

- *Episodes* are labelled from their whole text in overlapping windows
  (`ingestion/episode_audience.py`); one private window makes the turn `personal`. Every
  episode is labelled, newest first, whatever its project, because a scope can be widened
  later. A turn too long to read is `personal`.
- *Timeline events* take their source episode's label when `source_ref` is `ep:<id>` and
  that episode has a classifier verdict; otherwise they are labelled from their own text.
- *Preferences* are labelled from their own text: a merge rewrites it with no record of
  which turn each part came from.
- The rules are the fact labeller's prompt (P1 to P6): job search, interviews,
  recruiters, offers, salary and career moves are `personal` (P3).

**Rollout switch.** `SYNAPSE_SERVE_LABELLED`, off by default. Off, a work-safe credential
is served exactly as a restricted surface was before 072: no read path looks at the new
labels, and the SQL is the old SQL (tests pin the text). On, the rule above replaces the
per-kind filters for every work-safe credential, the work laptop included. A later
release removes the old path and the switch. Until the switch is on, do not mint a
work-safe credential for a harness that passes what it reads to a party outside the
owner's control; no cheap server-side guard exists for this, because with the switch off
nothing distinguishes that credential from a work laptop's.

**Note labels no longer follow scopes.** Precedence rule 3 (a project some restricted
surface reads makes a note `work-safe`) ties a note's label to the scopes that exist when
it is written. Under the label rule, adding a project to one credential's scope would
then relabel every later note of that project for all credentials. With the switch on,
rule 3 is off: a note is `work-safe` only when `remember` is told so (rule 1) or a
work-safe credential wrote it (rule 2). With the switch off, rule 3 works as before.

**Notes under the label rule (schema 074).** `notes.audience` is not a statement about
the text unless the user made it: rule 2 (the writing device) and rule 3 and the 053
backfill (the project) filled it without reading the note. So the rule does not test it
directly.

- `notes.content_audience` / `label_version` / `label_model`: the verdict of the episode
  classifier on hook and body (`ingestion/note_audience.py`, the episode labeller on
  another table). A trigger clears it when hook or body is rewritten.
- `notes.audience_source`: `explicit` when `audience` was passed to `remember()`,
  `derived` otherwise. NULL on rows older than 074, read as derived: no stored evidence
  says which rows were stated (the audience backfill script applied reviewed proposals
  without marking them, `notes_history` records that an audience changed and not who
  decided, and the remember metrics record the audience and not whether it was passed).
- The served label is `CASE WHEN audience_source = 'explicit' THEN audience ELSE
  content_audience END` (`surfaces.NOTE_LABEL_SQL`). A stated audience wins over the
  classifier in both directions; anything else follows the text; no verdict is no serve.
- `notes.audience` itself is never rewritten by the labeller, so with the switch off
  every caller is served what it was served before, and the switch can be turned off
  again.
- A restatement that passes `audience` makes the note's audience stated. One that does
  not keeps the stored audience and its source (the existing rule: rephrasing never
  reclassifies).
- `notes_history` gains `audience_source`, so an old version shows whether its audience
  was stated. The verdict is not kept there (it is a function of the text the row
  holds), and writing a verdict adds no history row.

**The write side under the label rule.** A work-safe credential's `remember` is matched
with its notes filter (`SurfaceTrust.audience_filter`, a `ScopedAudience`), so only
notes it could be served are candidates for the confirm call, an update or a
retirement. With the switch off the match is the `work-safe` tier, as before.

**Mint under the label rule.** A mint or enroll without stated projects gets an empty
scope. Inheriting the other credentials' union stays the behaviour with the switch off.

**Open points.**

- *A note is not served between a write and its classification.* That holds for the
  credential that wrote it too. The poller's next maintenance cycle closes the gap.
- *An explicit audience from a work-safe credential is trusted.* Such a credential can
  pass `audience="work-safe"` on its own note and other work-safe credentials with the
  project in scope are served it unclassified. It could already write work-safe notes
  (rule 2); the text is its own.
- *Timeline events and preferences that break every call* still end their stage's cycle
  each time (they are one line each, so one bad row is isolated by the split in the same
  cycle; the stall needs a run of bad rows). Only episodes and notes have strikes.
- *Skills.* `/skills/*` matches project names literally, so the `*` scope is served no
  project skill.

### 3. Trust — a surface is a CREDENTIAL, not a hostname (schema 054)

**What v1 got wrong.** Schema 053 keyed trust on the plugin's self-reported
`SYNAPSE_SURFACE`/hostname constant, accepted under the one shared machine token. Its
own threat model said so out loud: "an employer READING a transcript, not attacking the
API." But the untrusted machine has to hold the machine token in order to ingest at all,
so anything on that machine could send `surface=<trusted-host>` and be served the whole
corpus. The trust boundary was a string chosen by the side being bounded. That is not a
threat model, it is a hope.

**The fix.** One token per device. The credential IS the surface identity, so there is
nothing left to claim.

- `surfaces` extends with `token_hash` (sha256 hex, unique where non-null), `status IN
  ('approved','revoked')`, a display-only `label`, and `last_seen_at`. `trust` and
  `allowed_projects` keep their meaning and their fail-closed defaults. `status`
  defaults to `revoked` — it reads odd and is deliberate: every real creation path sets
  it explicitly, so the default only ever catches a hand-written row, and "nobody
  granted this" should behave exactly like "this grant was pulled".
- **Only `status='approved'` serves anything.** Revoking also clears the hash, so a
  revoked credential matches no row at all, and the row survives as the audit record.
- Two caller kinds resolve through `ingestion/surfaces.resolve_caller`:
  1. **device token** — sha256 lookup; the row's trust applies and any `surface` param
     is ignored;
  2. **`oauth:<login>`** — the claude.ai connector lane, unchanged from PR #174: an
     identity the server verified, resolved by id. The id lane matches credential-less
     rows only, so a device row (including a full-trust `dash:<login>` row) is
     reachable by its token and never by its id.

  Every other caller resolves to unknown: restricted, empty allowlist. That includes
  the ROOT token, which for one release after 054 could still name a legacy hostname
  row through a `surface` param. **That lane is closed.** It let anyone holding the
  shared root token (every machine that ever ran the plugin) borrow any row's trust,
  `full` included. A `surface` param, query arg or body field is now ignored on every
  path, read and write: `GET /context?surface=`, `POST /recall` and
  `POST /remember/spool` bodies, and the `surface` argument of every MCP tool.
  (`mcp_server/caller_trust.py` takes no `surface` argument at all; the server logs once
  per call site when a client still sends one.) There is no switch to re-open it.

### Enrollment is anchored to the owner's identity

A new machine gets its device token by completing the IdP's device flow (RFC 8628 — the
same lane `synapse login` already uses: a short code approved in a browser on any
device, phone included) and passing the resulting `device_code` to
`POST /surfaces/enroll {device_code, label, trust, allowed_projects}`. The server polls
the IdP, reads the identity, enforces the same allowlist every other login clears, and
only then mints. The row lands `approved` immediately.

**TOFU was considered and rejected.** The first cut of this design used a pair code: a
new machine enrolled `pending`, printed a 6-character code, and a second already-trusted
machine approved it. That ceremony exists to compensate for an ANONYMOUS enrollment
credential — if all a new machine can prove is "I hold the shared token", something else
has to vouch for it. An OAuth-verified owner standing at the new machine has already
answered the only question the ceremony was asking, so it bought a second round trip, a
pending state in which a laptop silently has no memory, and a code to copy between
screens, in exchange for nothing. **Accepted in the threat model:** theft of the owner's
IdP credential, mitigated by the IdP's own 2FA (Authelia here) and in any case already
sufficient to reach the dashboard and read everything directly.

`trust` is the answer to the plugin's install-time "personal or work?" prompt
(`SYNAPSE_MACHINE_ROLE`), and it is authoritative because the person who answered it is
the person who just authenticated. The prompt defaults to `personal`, because the
single-user common case is a machine that should see everything and a default that makes
the normal path silently useless gets worked around rather than understood. The narrow
default lives one layer down: the SERVER treats an *unstated* role as `restricted`, so a
client that never asked the question cannot resolve it to full access. Human says
nothing ⇒ personal; software says nothing ⇒ restricted. A restricted enrollment that
names no projects inherits the union of what approved restricted surfaces already read
(a second work machine should see the same work projects as the first); an explicit `[]`
still means empty.

**`POST /surfaces/mint`** is the same operation for a machine that will never run a
browser flow — a headless box, a service, a container. It is `admin`-gated, so it needs
a machine that is already trusted, and the token is carried over by hand.

**The root machine token cannot enroll or mint.** It is the services' credential for
`/ingest` and the internal write paths, and every machine that ever ran the plugin has
held it. A credential that widespread must not be able to create a new credential.

**Two gates, and their asymmetry is the design.**

| Gate | Admits | Guards |
| --- | --- | --- |
| client (`_machine_authorized`) | root token, or any APPROVED device token | `/ingest`, `/recall`, `/context`, skills, config, timeline, preferences, private mode (`PUT`/`GET`), remember-spool |
| admin (`_admin_authorized`) | APPROVED **full-trust device** token only — **never root** | `/surfaces/{mint,list,PUT,DELETE}`, `DELETE /private-sessions/{id}`, all of `/dash/api/*` |

The dashboard had to move for the same reason: `/dash/api` serves the whole corpus
unfiltered, so leaving it on the root token would be a bypass around the entire filter.
The dashboard login now mints a full-trust device token for the OAuth-allowlisted
identity (`dash:<login>`, one row per identity, rotated per login) instead of handing
the browser the root token. `issue_machine_token` refuses device tokens: leaves do not
get to fetch the root.

**Break-glass** is deliberately not a token: `scripts/surface_admin.py` (list / mint /
revoke / bootstrap) talks to Postgres directly, which requires shell access on the DB
host — a strictly higher bar than holding a bearer. It is the answer for the three cases
where nothing else works: no IdP configured at all, the IdP down or the account locked,
or no full-trust device left.

**Root token verification never touches the database.** The services on the Docker host
authenticate with it to reach `/ingest` and the internal write paths; a verifier that had
to read PG to admit root would turn every PG blip into a total auth outage on the one
lane that repairs things.

`resolve_caller` is the single resolution point and **never fails open**: no credential,
no row, a revoked row, missing table, unreachable database, malformed row — all return
restricted with an empty allowlist. `project = ANY('{}')` is false for every row, NULL
project included, so an unknown caller serves *nothing* rather than everything.

**Enforcement on a restricted surface** (v1, plus KG provenance from schema 056):

- **Board**: notes filtered to `audience='work-safe'`; timeline digest and episodes
  banner filtered by project allowlist, plus (schema 057) the caller's own uploads.
- **recall / recall_full_turns**: notes by `audience`; episodes (BM25 + vector legs) by
  `project = ANY(allowed_projects)`, widened by schema 057 to `OR surface_id = <caller>`
  for a credential-bound caller, so a restricted device reads its own uploads. **KG facts
  by provenance** (schema 056): a fact is served only when
  `kg_relationships.source_projects` (the distinct projects of its source episodes,
  trigger-maintained) is known, non-empty, and a subset of `allowed_projects`. Unknown (a
  missing or project-less source episode, or no episode provenance) and mixed provenance
  are never served, and the fact must also pass the audience label rule (see 2b). Before
  056 is applied, no facts.
- **fetch(ids) / fetch_session**: same predicates — ids are guessable, drill-down must
  not bypass the overview filter.
- **Plain-HTTP `POST /recall`**: same enforcement, resolved from the bearer.
- **`/timeline/recent`**: the board digest's predicate. **`/preferences/top`**, and the
  preferences block `/context` returns with the board (the same query): project
  allowlist only. A preference has no tier and its merged text has no per-turn provenance,
  so a new preference is matched only against live preferences with the same readers: for
  every approved restricted device, both projects on its allowlist or both off it
  (case-insensitive, a missing project on no list; if the lists cannot be read, the same
  project only). A row with other readers is never re-asserted, merged into or retired by
  the write, and the judge never sees its text; the new item is stored as its own row. The
  check is made at write time: adding a project to a device's allowlist shows that device
  the project's preferences as they stand, including wording merged in earlier from other
  projects that had the same readers at the time. **`/config/*`**:
  a restricted device reads and writes only its own mirror, and sees only proposals whose
  every evidence session consists solely of its own turns. All resolved from the bearer;
  the root token and unknown callers get nothing.
- **Facts from a remembered item**: the extraction behind a `remember()` item reads session
  context only from turns of the item's own project (case-insensitive; no project matches
  only no project). The facts it writes cite only the item's own episode, so a name taken
  from a turn in another project would sit in a fact whose provenance does not show it.
- **Taking a session back on the record**: `DELETE /private-sessions/{session_id}` removes
  the row that keeps an off-the-record session from ever being ingested, so it needs the
  admin gate: a full-trust device only. A restricted device, or a caller holding just the
  root token, gets a 403 and the row stays. `PUT` and `GET` keep the client gate, so any
  approved device can still take a session off the record and read the flag back.

## Rollout order (schema 054)

The order matters: 054 tightens `/dash/api` and moves every client onto a new credential,
so an operator who runs it out of order locks themselves out of their own dashboard.

1. **Apply `schema/054_credential_bound_trust.sql` on prod.** Existing rows are stamped
   `approved` (they were owner-registered), so nothing that works today stops working.
2. **Deploy the server.** The dashboard's *existing* fragment token (the root token)
   now 401s on `/dash/api` — that is expected, see step 4. Root-token clients are
   served nothing (see step 6).
3. **Update the plugin to 0.17.0 or later and run `synapse-login` on each machine.** It
   signs in, then enrolls: a second device-flow approval that mints that machine's own
   token, scoped by its install-time personal/work answer, stored in the same
   `SYNAPSE_INGEST_TOKEN` slot. Until a machine enrolls it is served nothing (it can
   still ingest), and its SessionStart block says it is not enrolled.
4. **Log into the dashboard again.** The login flow mints its own full-trust device
   token; the old fragment token is dead.
5. **For a machine that cannot run a browser flow anywhere** (headless, a service):
   `/synapse-devices mint "<label>" --projects work-thing` from an already-trusted
   machine, or `scripts/surface_admin.py mint` on the DB host, and carry the token over.
6. **Done:** the legacy `surface` param and the root token's serving lane are gone. A
   root-token caller resolves to unknown whatever it sends, so an un-enrolled machine
   (a pre-0.17 plugin, or one that never ran `synapse-login`) is served an empty
   board and empty recall until it enrolls. Legacy hostname rows are now unreachable:
   a `full` one is inert, and a `restricted` one only keeps widening audience
   derivation's project rule. Revoke the ones you no longer want with
   `synapse-admin revoke <id>`; `/surfaces` shows `has_token` per row.

## What this does NOT do

- No per-note ACLs, no multi-user sharing model. One owner, two audiences, per-device
  trust. Anything richer waits for a real second user.
- No retroactive classification of 40k+ episodes. Project allowlist is the episode
  boundary; accept the coarseness.
- No client-side filtering. The plugin never sees what it isn't served.
- No KG fact whose provenance is unknown or mixed, or whose label is not `work-safe`, on
  restricted surfaces (see above), and no entity summaries there at all.
- No device-token expiry or rotation schedule. Revocation is manual and immediate; a
  TTL would add a renewal path (and a renewal credential) for no threat this model has.
- No enrollment without an identity provider. A bearer-only deployment has no identity
  to anchor an enrollment to, so `POST /surfaces/enroll` reports 503 and points at the
  break-glass CLI. Adding a weaker fallback would recreate exactly the hole 054 closes.

## Decisions

1. Scope: full filtered access on a restricted surface — work-safe notes and feedback
   rules serve there, not just work-project episodes. Project-scope-only would gut the
   board's value on a machine that gets daily use. (2026-08-31)
2. Backfill: heuristic + manual review via `scripts/audience_backfill.py`, to a local
   file outside the repo — the repo is public and the review file lists every note hook.
   (2026-08-31)
3. `remember()` from a restricted surface defaults `work-safe`. (2026-08-31)
4. ~~Surface spoofing: hostname self-reported under the shared machine token is accepted
   for the current threat model.~~ **Superseded 2026-09-01**: the machine token has to
   live on the untrusted machine for ingest to work, so a self-reported hostname was
   never a boundary. Per-device tokens (schema 054).
5. Enrollment is OAuth-anchored, not trust-on-first-use. Rejected alternative: pending
   rows + a pair code approved from a second trusted machine. That ceremony compensates
   for an anonymous enrollment credential; with an allowlisted identity at the new
   machine there is nothing left for it to establish, and it costs a state in which a
   laptop silently has no memory. IdP-credential theft is accepted as out of scope
   (Authelia 2FA, and such an attacker could read the dashboard directly). (2026-09-01)
6. The install prompt defaults to `personal` while the server defaults an *unstated*
   role to `restricted`. A narrow prompt default would make the common single-user case
   silently useless and get worked around; a wide server default would let a client that
   never asked the question resolve it to full access. (2026-09-01)
