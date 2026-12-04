# Synapse memory

Synapse is the user's persistent cross-session memory: past conversation turns,
knowledge-graph facts extracted from them, a dated event timeline, and curated notes.
You reach it through three read-only tools on the `synapse` MCP server. This client is
served a filtered part of that memory, decided by the server from this device's
credential.

## When to search

- BEFORE answering anything that references past work (a prior decision, a device, a
  tool, a project, a person, a preference), call `recall(query)` first. Assume memory
  has context; the failure is not checking.
- Call it again when the topic shifts to something plausibly discussed before.
- Do not call it for facts already visible in this conversation, or for general
  knowledge with no user-history angle.

## How to search

- Query in plain language with the message's distinctive nouns. Leave `project` unset
  unless results come back noisy from another domain.
- Memory is written in third person and calls the user "Kyle": in a query about the
  user, write "Kyle", not "I" or "my".
- `fetch(ids)` expands ids you already hold: episode ids (`e:N`) from recall results
  and note ids (`n:N`) from the board. It does not search.
- `recall_full_turns(query)` searches complete raw turns. Use it when a recall passage
  is truncated or the overview comes back thin.

## How to read results

- Absence from results means unknown, not false. This client is also served less than
  the whole memory, so an empty result never proves that something did not happen.
- A served fact supports exactly what it states. One mention of an activity is not
  evidence of frequency, currency, or identity, and a fact about a document describes
  the document.
- For "current state of X", weight newer user-stated content over older assistant
  text, which may be a plan that never happened.
- A `warnings` list in a result means a search leg degraded or this connection is
  served almost nothing: a configuration problem, not empty memory. Tell the user.

## The board

On the first prompt of a session a `[Synapse board]` block may arrive with the prompt.
It lists note hooks with their ids. Absence from the board means search, not
"does not exist". Expand a note body with `fetch(["n:N"])` when its hook matters.

## What this client cannot do

This client cannot write memory. There is no `remember` tool and no feedback tool
here. When the user states a durable fact or a correction, do not say it was saved or
"noted" in memory. Finished turns of this session are uploaded automatically after
each turn; nothing else is stored.

Anything written in the user's voice uses only what they said. A gap is a question,
never an invented detail.
