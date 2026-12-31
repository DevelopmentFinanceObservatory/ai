# Studio wire contract v1

> Frontend developers: read [`frontend-interface.md`](frontend-interface.md)
> first. It is the self-contained integration guide. This document records
> the contract's design decisions.

The interface between the DFO harness (this repo) and the website's Studio
experience (chat + canvas). This document and the pydantic models in
`services/harness/src/harness/wire/` are the contract's source of truth:
the models are what the server actually validates and emits, this document
explains the protocol around them, and `services/harness/tests/wire/test_wire.py`
pins the two together against the fixtures in
`services/harness/tests/wire_fixtures/studio/`.

Members marked optional may be absent from a body or frame, and a client
ignores a member it does not know. An added shape leaves every existing one
as it was, so `schema_version` stays 1. A harness refuses a request member it
does not name with 422, so a request member deploys on the harness before it
deploys on a page that sends it.

The contract is frozen at `schema_version: 1`. Agent internals (planning,
tool selection, models) will keep moving underneath it; a
breaking structural change bumps the version and ships a migration note.

## Endpoints

| Method | Route                     | Returns                                                     |
| ------ | ------------------------- | ----------------------------------------------------------- |
| POST   | `/api/studio/turn`        | SSE stream of frames                                        |
| POST   | `/api/studio/interrupt`   | a NEW SSE stream resuming the paused turn                   |
| POST   | `/api/studio/resume`      | a NEW SSE stream carrying on a running turn its client left |
| POST   | `/api/studio/cancel`      | 204, or 200 for a Stop naming another turn                  |
| POST   | `/api/studio/composition` | the new composition manifest, as a JSON body                |
| GET    | `/api/studio/state`       | the conversation as stored, as a JSON body; takes no lease  |
| GET    | `/api/studio/places`      | the places a card's role can change to, as a JSON body      |
| POST   | `/api/studio/erase`       | what was erased, as a JSON body; for the website's server   |

The Studio's other routes (`/api/sources`, `/api/datasets/{spec_id}`,
gallery, published views) are website/platform reads served outside the
harness.

## Auth and conversation identity

Every studio request carries:

- `Authorization: Bearer <token>`: required; a request without it is 401.
  In v1 the harness treats the token as opaque: a presence check, plus a
  shared-secret comparison when the `STUDIO_API_TOKEN` setting is present.
  **This is placeholder access control.** A server with the setting absent
  accepts any non-empty token and logs a warning at startup. The
  verification check is one function in `harness/studio/auth.py`, where full JWT
  validation plugs in later without touching routes.
- `conversation_id` in the body: client-minted, stable for one
  conversation. `session_id`, its earlier name, is an unknown member and
  is refused.

Server-side conversation state is keyed on (principal derived from the
token, `conversation_id`), so conversations are isolated per principal.
Each conversation also gets its own presentation-platform session (the
platform leases canvas components to the `x-dfo-session` that created
them, verified live): the harness holds one platform-facing client per
conversation, so a conversation's components group under one platform
session. The header value is a per-conversation transport id that the
server maps to the `conversation_id`.

That keyed state (the turn index, pending interrupts, plan version
lineage, the composition manifest, turn records, and plan approvals)
persists in the harness's own Postgres tables, one conversation row and its
per-item rows. Any harness instance can load it and continue: a plan
approval, an elicitation answer, and a follow-up turn all land correctly
whichever instance receives them. A conversation streams at most one
segment at a time, on any instance: a durable segment lease on the
conversation's row is claimed by `/turn` and by `/interrupt`'s
resume, expires 45 s after it is last renewed, and is renewed by its
owner every 5 s; a second stream on a live segment gets the 409
`TRANSIENT_UNAVAILABLE` below with `retry_after_seconds` set to the
lease's remaining time. The owning instance saves the full conversation
state into its row, and clears the lease, in one write before any frame
that says "paused" (`plan.proposed`, `elicitation.request`) or "done"
leaves the wire. A write that fails ends the stream with a stream-fatal
`transient_unavailable` error in that frame's place, so any success
frame the client sees already matches the stored conversation. Every
stream ends on exactly one ending frame, which is its last. The
database is a deployment setting (`DATABASE_URL` or the `SESSION_STORE_*`
family, see `services/harness/README.md`). The harness refuses to start
without it. A stalled owner that lost its segment cannot write the
conversation or its turn, whose writes are fenced on the lease, but a
presentation-platform write already in flight can land as an orphaned
component. One piece of state stays bound to the instance that produced
it regardless of the database: editing a component requires the
instance that created it, because the presentation platform leases a
component to the MCP session that created it (above), and that session,
and the frame lineage behind it, exist only in that instance's process.

A `composition.mutate` body also carries `conversation_id` (the
`request-05` fixture carries it).

## Requests: five kinds, discriminated on `kind`

Models: `TurnRequest`, `InterruptResponse`, `CompositionMutation`,
`CancelRequest`, `ResumeRequest` (`STUDIO_REQUEST_ADAPTER` parses the
union). `GET /api/studio/state` takes query parameters and no body.

- **`turn.request`** starts or continues a turn. `message` is the user's
  prose. `surface` ∈ `studio | download | embed` and is **optional with
  default `"studio"`**: the parse is lenient, and the fixtures omit it. It sets what a turn may
  do: on `download` the agent fetches one dataset and plans nothing.
  `component_ref` scopes the turn to one card ("Ask follow
  up" / agent-driven "Edit Card"). `authored` is what the user typed when
  `message` opens with a recap (see "The session's title"). `seed_spec` is the Search handoff
  (see "Seeds from Search" below). `auto_add`
  (optional, default `true`): when `false`, components the turn
  creates still stream as `component.created` but are NOT appended to the
  composition; the client adds them later with an `add` op (the Auto-add
  toggle and the "✓ Added" chip). `after_turn` (optional) names
  the turn the request follows.
- **`interrupt.response`** resumes a paused turn: `interrupt_id` echoed
  verbatim from the pausing frame, `decision` ∈
  `approve | amend | reject | answer | skip | switch`. `switch`, on a plan card only, moves
  one choice to another of its options ("Count chips and count rows on the plan card", "A unit row
  on the plan card"). `payload` carries the
  amendment text of `amend`. An elicitation's `answer` carries `answers`,
  one per question id of the frame. `skip` applies
  to an elicitation whose frame sets `skippable`: it dismisses the whole
  pause and answers no question. When the orchestrator asked, the turn
  closes. When the planner asked, the skip counts as the user declining to
  choose, and the planner plans on without a pick of theirs.
- **`turn.cancel`** → `POST /api/studio/cancel` aborts the conversation's in-flight segment (the Stop button), whichever instance owns it: the request records a durable Stop request on the conversation's row, and the owning instance's own heartbeat observes it and ends the stream within one heartbeat interval (5 s). Idempotent; returns 204, or 200 for a Stop naming another turn than the latest. The aborted stream, if still open, ends with a stream-fatal `error` frame whose code is `cancelled` (a studio-side addition to the error grammar); no `done` follows. A Stop that lands after the turn's pause was stored but before the stream ended ends the stream on `cancelled` alone, with no `plan.proposed` or `elicitation.request` before it. A Stop also ends a calculation the turn is running, so no later turn carries it on. Client disconnect (closing the SSE response) stops the running segment when the server observes it (the response's ASGI call ends and the stream's owner cancels the work) but leaves the turn and its calculations unfinished: the next `turn.request` carries an unfinished calculation on and lists its results, a retried `interrupt.response` with the same answer carries the turn on where it stopped, and `turn.resume` carries the turn on with no answer. To end the work, send `cancel`. A `cancel` may name the turn it stops in `turn_index`.
- **`turn.resume`** → `POST /api/studio/resume` carries on the
  conversation's open turn `turn_index`, see "Resuming a turn and reading
  the conversation" below.
- **`composition.mutate`** applies canvas operations
  (`add | reorder | remove | pin | unpin | set_layout_hints | set_card_meta`) and returns the new manifest. `composition_id` is optional: omitted, it targets the conversation's
  current composition, and an all-`add` mutate on an empty canvas bootstraps one. `add` appends a
  block for a component this conversation already streamed (the server
  rebuilds revision/type/title from what it sent). `set_card_meta`
  writes presentation-only card fields the platform intent
  cannot hold (`meta: {subtitle, description, x_label, y_label, style}`),
  owned by the harness manifest and never sent to the platform, rendered by the client (the Edit Card
  panel's manual fields). `expected_revision` is optimistic concurrency: a stale value is
  refused with an `edit_conflict` tool error and **nothing applies**;
  re-render from the current manifest and retry. Removing a block does not
  delete the component; it stays addressable.

`/turn` reads at most 6,356,992 bytes of body (six seeds of a version 1 spec block at 1,048,576 bytes each, and 65,536 bytes for the rest of the request), `/composition` 1,048,576 bytes, and `/cancel` and `/resume` 4,096 bytes each. A longer body is refused with 413 `resource_exhausted` before it is parsed. A `remove` or `pin` operation takes about 60 bytes, so a `/composition` body holds about 17,000 of them.

## The SSE stream

Frames are SSE `data:` lines, one JSON object per frame, discriminated on
`event` (`STUDIO_FRAME_ADAPTER`). Fourteen frame types; at least one fixture
each in `wire_fixtures/studio/` (elicitation has three: the plain
question, the skippable free-text question, and two questions in one
pause; `plan.proposed` has a second showing a failed switch).

| `event`               | What it is                                                                                                                                                                                                                           |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `message.delta`       | append to the streaming assistant message; text is GitHub-flavored Markdown; render it                                                                                                                                               |
| `message.complete`    | final text for the turn's message. A turn its cards answer sends the text streamed beside its calls, the notes and the basis line, and none when it has none of these.                                                               |
| `plan.proposed`       | the plan awaiting approval; **pauses and ends the stream**                                                                                                                                                                           |
| `plan.versioned`      | a new plan replaces the one `supersedes` names; a fresh `plan.proposed` follows. `version` can be lower than the superseded one (see below)                                                                                          |
| `plan.approved`       | the plan the user approved; sent by the segment whose `approve` node takes the approval, and again as the first frame of an answer retry or `turn.resume` that carries on a turn which already took it; a page keys it by `revision` |
| `activity.step`       | one execution step, the only progress channel; `step_id` is the call's position within the stream (see `docs/frontend-interface.md`)                                                                                                 |
| `component.created`   | a new card: opaque `payload` + `fact_summary` + inline `provenance`                                                                                                                                                                  |
| `component.revised`   | new revision under the same `component_id`                                                                                                                                                                                           |
| `composition.updated` | the authoritative canvas manifest                                                                                                                                                                                                    |
| `elicitation.request` | one to three clarifying questions; **pauses and ends the stream**                                                                                                                                                                    |
| `suggestions`         | follow-up chips (may be empty)                                                                                                                                                                                                       |
| `session.title`       | a new title for the session, at most once in a turn, at any time before the stream ends (see "The session's title")                                                                                                                  |
| `error`               | stream-fatal tool error                                                                                                                                                                                                              |
| `done`                | turn complete: `trace_id` + final composition or null, and `new_question`                                                                                                                                                            |

`component.created.payload` / `component.revised.payload` are the platform's resolved revision, passed through verbatim as the envelope `{schema_version, catalog_version, component_id, revision, provenance, component}` that dfo-spec-kit's `envelope.schema.json` defines. `payload.component` is the resolved component for its type, points included, and `payload.provenance` is the platform's provenance for that revision, authoritative for the card's back. The member is opaque to this contract, which does not restate its shape.

`fact_summary.unit` is the Presentation contract's unit slot, and this contract does not restate its shape either: a unit name string of 1 to 200 characters, or the platform's unit object forwarded with every member it states (an empty object included). The key is absent, or null, when the platform states no unit; the harness reads a null as absent. The harness refuses an empty or longer string and any other JSON type, and does not read the object's members, so a member the platform adds reaches the website unchanged.

`component.created.description` / `component.revised.description` are the platform's account of the card, the `Description` of dfo-apis' `/v2` contract, passed through verbatim. The member is opaque to this contract and absent, never null, when the platform gives none. On `component.revised` it is the new revision's, and its absence means that revision has none, so the page drops the one it holds. No stored card and no model view holds it.

`fact_summary.period_mode`, `fact_summary.period_start`, `fact_summary.period_end`, `fact_summary.latest_periods` and `fact_summary.period_grain` ride the `component.created` and `component.revised` frames alone, as the Presentation write reply states them. `period_mode` is `fixed` when the card's span of periods stays as published and `rolling` when it moves with newer data. `period_start` and `period_end` are the first and last period of the window the card draws, period labels in the frame's grain, on every card that draws a period: a chart's axis window, a table's first and last row period, an entity bar chart's one period, a stat card's period or its change's two periods. `period_grain` is that grain: `year`, `month` or `day`. `latest_periods` is N, a positive integer, for a card whose window is the latest N periods; a `rolling` card without such a window (no window, a one-sided window, data that stops before a stated end) carries none. Each key is absent when the reply states none or a value the harness does not know. presentation-mcp carries them to the harness in the `write_component` result's `_meta` (`PERIOD_META_KEY`), outside the text and `structuredContent` a model reads; `describe_component` passes the platform's read body to the model whole. A state read's stored cards carry none of the five; the component read (`GET /api/presentation/components/{id}`) states them for a card read back.

### Interrupt resume protocol

`plan.proposed` and `elicitation.request` are **terminal for their HTTP
response**: the run is genuinely paused (nothing is computed; the plan's data may already be loading),
the frame is the last one on that stream, and the stream closes. To resume,
POST `interrupt.response` to `/api/studio/interrupt`; the response is a
**new SSE stream** continuing the same turn. A new stream per resume is
deliberate: human approval can take minutes, and idle SSE connections
through the website proxy and Cloud Run are fragile.

Amendment flow: `decision: "amend"` yields `plan.versioned` followed by a
fresh `plan.proposed` (a new pause, new `interrupt_id`) on the new stream.
The new `version` is higher than the one it supersedes. An `amend` whose
text asks a different question ends the turn instead ("A new question on the plan card", below).

A plan the harness cannot read when the client approves or amends it is
planned again from the question. The new stream sends a `message.delta`
and `message.complete` saying so, then `plan.versioned` with
`version: 1`, a new `plan_version_id` and `supersedes` naming the card
it replaces, then a fresh `plan.proposed`. That `version` can be lower
than the one it supersedes, so a client replaces its card from the
`plan.proposed` that follows. When no plan can be drafted, the turn
closes with `message.complete` and `done`.

An `/interrupt` answer stays retryable after a crash: the answer is
recorded durably before the resumed stream starts, so a client that gets
no response (the instance resuming it died before finishing) can retry
the identical `interrupt.response` body. Retrying while that resumed
segment is still live answers 409 `transient_unavailable` with
`retry_after_seconds` set to the lease's remaining time; retrying after
that segment's lease has expired resumes the turn again, on a fresh
stream whose `seq` starts in a block of numbers past every one the dead
stream could have sent, so it never repeats a `seq` the dead stream sent.
When the turn had already paused again on a later question before the
resumed stream was lost, the retry's stream sends that question
(`plan.proposed` or `elicitation.request`, with the later pause's own
`interrupt_id`) and runs nothing again, and the client answers it as it
answers any pause.
Retrying with a DIFFERENT decision, payload or answers than the one that actually resumed answers 409
`edit_conflict`. Once the turn has paused again on a later question, a
different answer finds no pending interrupt and answers 404 `not_found`. The approval record for a plan interrupt is appended
once per `interrupt_id`, on its first answer, however many times the
resume itself retries.

### `seq`

`seq` increases **per turn**, across resumed segments. Each segment of a
turn reserves a block of 1,048,576 numbers (2^20) when it is claimed (a
new turn numbers from 0), and a resumed segment, whether it follows a
pause or a dead stream, starts in the block after every one reserved
before. The first frame after a resume therefore carries a number past
the paused segment's last, with a gap between them. Gaps are legal, and
`seq` always orders frames. Use it for ordering only.

### Heartbeats

During long tool calls (data mints run up to ~125 s) the stream carries SSE
comment lines (`: ka`) roughly every 5 seconds. Standard SSE clients
ignore comments; proxies see traffic. Heartbeats carry no `seq`.

### Error fatality

Two failure channels, by scope:

- A **step-scoped** failure arrives as `activity.step` with
  `status: "failed"`, and its `detail` is one sentence for the user, chosen by the failure's code (the tool error stays in the trace). The run
  continues where the plan allows, and `done` still arrives. A failed step
  can be followed by a `complete` frame on the same `step_id` when a later
  try succeeds.
- A **top-level `error` frame is stream-fatal**: `done` does not follow it.
  Branch on `error.retry`: `correct_and_retry` means a fixed call can work
  and `fix` says how; `refresh_then_retry` means your state is stale;
  `retry_after_delay` says when; `do_not_retry` means don't offer one.

The error grammar (`ToolError` × four retry modes) is a closed WIRE
vocabulary: the platform refusal codes the studio can surface, plus the
studio-side `cancelled` and `capability_unavailable`. The platform's own
grammar is a superset that keeps growing; codes the wire enum does not
know are surfaced as `transient_unavailable` with the real reason in
`detail`, and a step-scoped refusal shows as a failed `activity.step`.

`/interrupt` and `/composition` on a `conversation_id` the store does not
hold answer 404 `not_found`, `do_not_retry`, `pointer: "/conversation_id"`.
So does `/turn` when its body carries `component_ref` (there is no card to
edit or follow up on), save that with `authored` beside it, which opens a
session with a recap, the `pointer` is `"/component_ref/component_id"`: the
same message without the card is answered. A plain `/turn` on an unknown `conversation_id`
carries no such signal on the wire, and the server starts a new
conversation. `/cancel` on an unknown or idle conversation is a no-op
204, and a second `/turn` while one is already claimed on that
conversation answers 409 `transient_unavailable` with
`retry_after_seconds` set to the live segment's remaining lease.

### `interrupt_id` is opaque

Wire interrupt ids are opaque per-interrupt strings. Echo them verbatim.
The fixtures' literal `"approve"` is a sample value; the server mints a
fresh id per pause.

## Card edits, follow-ups, and canvas questions

Three turn shapes beyond the plain data question:

- **Edit a card**: `turn.request` with `component_ref: {component_id, revision, intent: "edit"}`. No search, no plan. The stream is:
  `activity.step` (read the card) → `activity.step` (apply/rebuild) → then
  EITHER `component.revised` (title/selection edits: same component_id,
  revision bumps, `changed` lists the patched fields) OR `component.created`
  (type/window edits: the platform cannot revise those, so a NEW component
  takes the replaced block's slot; the replaced component stays readable at
  its prior revisions) → `composition.updated` (only if the card was on the
  canvas) → `message.complete` → `suggestions` → `done`. A `component.created`
  that took a block's slot names the card it replaced in `replaces`; it is
  sent only after the canvas write that swaps it in commits. An impossible
  edit (e.g. selecting data the card's frame doesn't hold) closes with an
  honest `message.complete` and no component frame.
- **Card follow-up**: `component_ref.intent: "follow_up"` scopes the turn:
  the referenced card's digest slice travels with the question.
- **Canvas questions**: "what's on my canvas?" is answered from the
  conversation's canvas digest without any data search (message frames,
  `suggestions`, `done`). An empty canvas answers "nothing yet".

Cross-turn context: every model call of the turn's agent opens with
two digests, the canvas digest (block titles, types, fact
summaries, never rows; bounded to the newest 16 blocks), which is what
lets "now do the same for Uganda" resolve, and the conversation digest
(the newest 10 turn records: user message, assistant close, resulting
cards; byte-capped), which is what lets "the country I mentioned" resolve
when the earlier turn made no card. Context past either bound is served
on demand by the agent's `recall` tool (three calls per turn, a
mechanical store lookup: turn records, readings and fact summaries, never
rows).
Both digests and `recall` leave out the answers and cards that rest on a
dataset version withdrawn since (`ConversationState.withdrawn`).
Nothing about this appears on the wire: no new frames, no new request
fields.

## Composition state

The harness owns a minimal composition manifest in conversation state:
blocks (component_id, revision, type, title, pinned, optional `meta`),
server-computed `counts`, `revision`, and `layout_hints`. The front end holds no layout
state of its own; re-render from every `composition.updated` frame and
from `/api/studio/composition` responses. `expected_revision` mismatches
refuse with `edit_conflict`. `/composition` can land while a turn streams
on the same conversation, on the same or another instance: each change
(an edit from `/composition`, a card the turn adds, swaps, revises or
removes) applies under the conversation's row lock to the canvas as
stored, so both writers' edits survive.
The harness tells the model which cards are on the canvas and which are
pinned, and no card's place on it: the blocks keep the order cards joined
the canvas and any `reorder` ops, which is not the order Studio's board
shows.

## Plan detail

Among its optional fields, `plan.proposed` carries the three below, and `PlanStep` the fourth.
`steps` and `version` keep their original shape, so a client that reads
only them works unchanged.

- `PlanStep.args`: the tool arguments backing the step, for a client that
  wants to show more than the label.
- `PlanProposed.revision`: a string identifying the plan's approval key,
  distinct from the integer `version`.
- `PlanProposed.requirements`: the evidence requirements behind the plan,
  each `{id, kind, sentence, decision_ids}`.
- `PlanProposed.operations`: the plan's computed steps, each `{id, kind, sentence, requirement_id?}`. An operation that carries out no single
  requirement omits `requirement_id`.

`sentence` on both `PlanRequirement` and `PlanOperation` is composed
server-side (`harness/cards/plan_card/display.py`), never assembled by the client, so
the plan card and the model's own narration describe the same plan in the
same words.

## Seeds from Search

`TurnRequest.seed_spec` is a list of 1 to `MAX_SEEDS` (6) seeds, or `null`.
The reserved single `{spec_id, content_version}` reference shape still
parses and seeds nothing: the turn runs from the question, and the `seed`
node reports the reference in a failed step, `seed_reference_unused`.

A seed takes one of two forms. A `Seed` is a definite `/v2` Search part's
own members, copied verbatim: `{dataset, steps}`.

- `dataset` is the part's `dataset` member, `{id, href}`, its `href` at most 2,048 characters and its `id` `spec_`
  and 32 lowercase hex digits.
- `steps` are the part's steps Studio reads (`SeedStep`): `{verb, phrase,
  over, period}`, with no other member, at most `MAX_SEED_OPERATIONS` (8) of
  them, each phrase at most 200 characters. `period` is the year a forecast
  projects to, 1000 to 2200, set on a `forecast` alone. The steps are the
  one thing the harness reads of a seed that the Search API cannot give
  from the id.

A `VersionOneSeed` is the form an older Search page writes: `{spec,
operations}`, the part's version 1 spec block and its operations
(`SeedOperation`, `{verb, phrase, over, target_year}`, bounded as steps
are). The harness reads the block's `spec_id` and the version 1 identity
its `definition.identity` states, and asks the Search API's route 5 for the
`/v2` dataset that identity imports to, as a stored conversation's
conversion does, so the seed keeps the series the user saw. An import route
5 refuses for good drops the seed (`seed_dropped`); one that fails for now
fails its step `service_unavailable`. The block is at most 1,048,576 bytes of compact JSON and its identity at most 65,536; a seed past either fails its own step `seed_invalid`.

A seed carries no other member: one with any other is refused. Every label,
sentence, coverage count and definition a seeded turn uses comes from the
Search API's own description of the dataset.

The wire holds the items unparsed, and the route refuses a body past
`MAX_TURN_REQUEST_BYTES` before parsing it. A seeded request cannot
carry an `edit` `component_ref`. The workflow's `seed` node, the first of
every turn, reads each item once as a `Seed` (`harness.graph.seeds.take_seeds`),
so one the harness cannot use fails its own `seed-<n>` step
(`seed_invalid`, or `seed_duplicate` for a dataset id an earlier usable
seed names, or that an imported version 1 seed reads) and the others go on.

The node then describes every usable seed's dataset, all at once: one
`resolve_definition` call per seed to data-mcp, in process, which posts
the id alone to the Search API's route 4 (`{"base": id}`), and a read of
the definition route 6 stores for it. The turn waits for the slowest
answer. A seed data-mcp or Search could not be reached for fails its step
(`service_unavailable`); when that leaves no seed, the `seeds` step fails
too. A seed whose id Search refuses, no longer describes as a definite
part, or describes as another dataset, or whose answer the harness cannot
read, is dropped: its step fails as `seed_dropped`, with the reason and a
request to search for it again. The `seeds` step is recorded on every turn
that posts a list of seeds, counting the seeds kept, none included.

The seeds kept become definite parts of one search, read from Search's
answer, so the turn's agent holds them as it holds any search result,
and the planner reads them as search readings in this turn and later ones.
The agent's first message of
the turn lists them with the operations the user asked of each, and
names each dropped seed as `dataset <n> from Search` with Search's
reason, for the agent to tell the user. The agent fetches or plans with a
kept seed's `spec_id` with no `search` call. With no seed kept, the turn
goes on from the question alone. The node retrieves nothing.

Fixtures: `request-11-turn-seeded.json`, `request-24-turn-seeded-forecast.json`
(a forecast part's `dataset` and `steps`, its year in `period`) and
`request-25-turn-seeded-version-1.json` (an older page's spec block).

## A question that names no place

A dataset that names no place covers every place with data, at every
level: the world, regions, World Bank groups, countries and their
subdivisions. apis falls back to the countries when the full list is
over 5,000 places or unavailable, and says so in a `coverage_below_scope`
warning. A plan that ranks, totals, averages or shares such a dataset
keeps one level first, so "top 10 by GDP" never ranks World beside the
United States, and a total never sums a country with its own provinces.

The card shows the level as a step of its own, with no new wire shape:

- The retrieval's `PlanStep.label` and requirement `sentence` read "every
  place with data". Its `args` carry `place_types: true` when a level
  filter reads it.
- The filter step's label reads "Keep countries" (or "Keep continents",
  "Keep first-level subdivisions", and so on), and its sentence "Keeps
  rows where the place is a country". Its `args` carry one
  `place_level` predicate on `observationAbout_type`.
- A rank over it names the level: "Rank the top 10 countries by GDP".
- The decision that chose the level is a row of `decisions` like any
  other, resolved by the planner when the question names no level and
  reads as a comparison of countries, and by the user when the planner
  asks.

A place sits at each level its Data Commons types name, except that a
place carrying a Eurostat NUTS type is not a country: NUTS divides an EU
or EFTA state, so the place's figures sit inside that state's. Åland
(`nuts/FI2`), which Data Commons types both `Country` and
`EurostatNUTS1`, is kept by "Keep first-level subdivisions" and left out
of "Keep countries". A territory typed `Country` and
`AdministrativeArea1` with no NUTS type, such as Hong Kong, Guam or
Greenland, is a country, since its sovereign state's figures leave it
out.

A dataset holds every place exactly when its source leaves the place
axis, `observationAbout`, open and not known to hold a single place: a
counted axis with more than one member, or an axis the source did not
count. The compiler
refuses a requirement over such a source unless the requirement states
the place party in `across`, so the card's "every place with data", the
level step and the `place_types` argument all follow from `across`.

A question that names its places ("the states of India", "the world")
retrieves those places and shows no level step.

## Requested outputs on the plan card

`plan.proposed` carries an optional `asks`: each output the user asked for,
in the order the agent listed them when it called the
planner, as `{ask, answered_by, declined?, not_computed?}`. `answered_by`
holds the `PlanStep` ids whose results answer the ask; `declined` says in
words why the plan does not compute it. A declined ask has an empty
`answered_by`, unless the plan answers it in part: such an ask carries
both, and `not_computed` names the part the plan does not compute, in the
user's words. `not_computed` is optional and appears only on an ask
answered in part. An ask the user removed by amending the plan is
declined with the reason "you removed it from the plan", on every later
version of the plan until the user's own amendment asks for it again.
Every ask is answered, declined, or answered in part exactly once. A
plan given no asks omits the field.

## Several questions in one pause

`elicitation.request` carries `questions`, one to three, in place of the
top-level `question`, `input`, `options`, `allow_free_text` and
`rationale`. Each question is `{id, question, input, options?, allow_free_text, skippable, rationale?}`. Question ids (`q1`, `q2`, …)
are minted by the harness; option ids are scoped to their question, so
two questions may both offer `o1`. The frame keeps a top-level
`skippable`: the whole pause may be dismissed with `decision: "skip"`.

| Ask                                | Frame `skippable` | Question `skippable` | Question `allow_free_text`  |
| ---------------------------------- | ----------------- | -------------------- | --------------------------- |
| The agent's ask, one question      | `true`            | `false`              | `true`                      |
| The agent's ask, several questions | `false`           | `true`               | `true`                      |
| The planner's ask (always one)     | `true`            | `false`              | `true` unless fixed choices |

The planner's recommended option keeps `recommended: true`, and its
`rationale` sits on the question.

The reply is one `interrupt.response` with `decision: "answer"` and
`answers`, keyed by question id, naming every question of the frame
exactly once:

```json
{
  "q1": { "kind": "option", "option_id": "spec_4d5e6f7a33333333" },
  "q2": { "kind": "skipped" }
}
```

An answer is `{"kind": "option", "option_id"}`, one of that question's
offered ids; `{"kind": "text", "text"}`, non-empty, which a question with `allow_free_text` accepts and which reaches the agent or the planner in the user's words; or
`{"kind": "skipped"}`, only on a question marked `skippable`, which
leaves that choice to the agent and still resumes the turn. The route
answers 422 `binding_invalid` for a missing or extra question id, an
option id the question did not offer, a `skipped` answer on a question
that is not skippable, `payload` on an elicitation answer, `answers` on
a plan interrupt, an `answer` with neither `answers` nor `payload`
("decision 'answer' requires answers, one per question id"), a `skip`
that carries `payload` or `answers`, and `skip` on a frame that is not
skippable.

An elicitation opened in the single-question form, with a top-level `question` and no `questions`, and still paused takes its one
answer as `payload` (an offered option id, or free text). Any other
elicitation refuses `payload`.

`/interrupt` reads at most 641,536 bytes of body and refuses more with 413 `resource_exhausted` before parsing. `payload` and a `text` answer take at most 16,000 characters each. A longer one gets a 422 `string_too_long` on the field. `/resume` carries a stored answer whole, whatever its length.

## Plan summary, answer step, failed switch and approval

Every member below is optional, so a client that does not know one
ignores it and a harness that predates it omits it.

- `PlanStep.gives_answer`: true on the one step whose result answers the
  user's question; at most one step of a plan carries it. `label` stays
  the short step label and `description` the detail shown when the step is
  opened.
- `PlanProposed.summary`: one plain sentence saying what is counted, for
  whom, when and from which source.
- `PlanProposed.switch_failed`: `{choice_id, option_id, code, reason}`,
  set on the plan re-offered after a switch that did not apply.
  `choice_id` and `option_id` name the option the user picked, `code` is
  the refusal's code, and `reason` says in a reader's words why it failed.
- `plan.approved`: `{plan_version_id, version, revision?, title, summary?, steps[], choices[], caveats}`. Each step is `{id?, label, gives_answer?}`;
  each choice is `{question, chosen, changed_from?, choice_id, step_ids?, kind?}`, where `question` is
  the choice's short name (for example "Basis"), `chosen` the option label
  and `changed_from` the label it held before the user switched it. The
  harness sends it on the `approve` answer to
  `/api/studio/interrupt`, before the first frame of the resumed run, and an answer
  retry or `turn.resume` sends it again (see the frame table). The
  client attaches it to the message that stream produces and keeps it in
  the chat snapshot.

## Stable choice ids, a stopped switch and caveats

- `PlanDecision.choice_id` is `"<requirement id>:<axis>"`: the first
  requirement pinning a source the row stands for, and the axis the
  choice settles. A switch re-pins requirements and keeps their ids, so a
  row keeps its `choice_id` on every plan of the conversation, and a switch
  naming it resolves on any of them. `moved[].choice_id` and
  `switch_failed.choice_id` use the same ids. A row whose sources no
  requirement pins keeps Search's own id.
- `PlanSwitchFailed.retryable`: whether the same switch can succeed if
  asked again. The harness sets it from the failure: false when it will
  repeat, such as an option Search cannot serve; true when Search or the
  calculation service could not answer in time, and for a stopped switch.
- A `/cancel` while a switch runs stops the switch. The
  stream ends on `plan.proposed` re-offering the unchanged plan under a
  fresh `interrupt_id`, with `switch_failed.code` `switch_cancelled`,
  `retryable` true and the `reason` "You stopped this change, so the plan
  is as it was.", and the turn stays paused on it. The user asked for
  this outcome, so the client shows that reason as a quiet note on the
  row, with no failure lead and no error styling. A second `/cancel`
  before then, or 10 seconds with no re-offer, ends the stream with the
  `cancelled` error frame. A switch
  that fails before it can re-offer the plan ends the turn as any failed
  stream does.
- `plan.proposed.caveats` and `plan.approved.caveats`: the parts of the
  question the plan leaves out, with why, then the plan's decisions that
  qualify the answer, such as a share whose two sides count
  different providers or a total derived from its part's dataset, each one
  reader sentence; empty when there are none. The card carries them, so
  the user reads them before Approve, and `plan.approved` repeats the
  approved card's sentences.
- `plan.approved.choices[].changed_from` is the label the choice held on
  the card the turn's first switch of it was made from, set when the
  choice holds another label, whether the user switched it or a
  switch moved it, across several switches.

## Approved choices carry their id

- `plan.approved.choices[].choice_id` is the id the plan card's
  `PlanDecision.choice_id` carries for the same row:
  `"<requirement id>:<axis>"` for a scope choice and `"decision/<slot>"`
  for a planner decision. A client tells the two apart by the
  `decision/` prefix. A `plan.approved`
  a client stored earlier, such as one in a chat snapshot, has no
  `choice_id` on its choices, and the client reads it without one.

## A new plan in the same turn

- `plan.proposed.new_plan` is `true` on a plan card that starts a new plan
  after an earlier plan in the same turn, and absent otherwise. A first draft made after an
  earlier plan card in the turn starts a new plan: its card has a `plan_version_id` of its own,
  no `plan.versioned` precedes it, and its `version` counts from 1. A client treats it as a new
  plan and drops the choice labels it kept from the earlier plan. A client
  that ignores the member reads the card without it. The member is optional
  and absent from a `plan.proposed` stored earlier.
- A plan drafted over a plan the harness could not read restarts too: its
  `version` counts from 1 and its `plan_version_id` is new. Its first card
  carries no `new_plan`, because it stands for the same question. The card it
  replaces is superseded, as for any revision, and a client keeps the choice
  labels it holds.

## Resuming a turn and reading the conversation

A turn makes progress only while a client holds its stream. When the client leaves, the server stops the running segment and clears the lease, and the turn stays open at the node it was running. A page that comes back reads the conversation's state and carries the turn on.

### The turn index on every stream

Every stream, from `/turn`, `/interrupt` and `/resume`, names the index of the turn it carries in the `x-dfo-turn-index` response header, a decimal integer from 1. It is the `turn.index` a state read gives that turn and the `turn_index` of its entry in `closed_since`, so a page keys each prompt and reply on the server's index and counts nothing itself. A refused request carries no header. The header leaves every frame as it was, so a client that ignores it reads the stream as before.

### `GET /api/studio/state`

`GET /api/studio/state?conversation_id=<id>&since=<n>` answers `ConversationRead` as a JSON body. It takes no lock and no lease, so it answers while a turn streams on any instance, and it changes nothing but the one conversion of a conversation stored before `/v2` datasets (see [A conversation stored before `/v2` datasets](#a-conversation-stored-before-v2-datasets)). An unknown `conversation_id` answers 404 `not_found`. Members with no value are left out, as frames leave them out.

| Member         | What it holds                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `turn`         | the latest turn: `index`, `status` (`running`, `paused`, `done`, `failed`, `cancelled`, `abandoned`), `trace_id`, `user_message` (as `closed_since` words it, so a page can show the prompt of a turn it never held), `approved`, the `plan.approved` frame of each plan the open turn approved, one per `revision`, absent when it approved none, `card_change` on a turn that asks a change of a card in place, `lease_live`, and `retry_after_seconds`, the lease's remaining time, while `lease_live` is true; absent before the first turn                                                                                                                                                                                                                                                                                                                    |
| `closed_since` | the closed turns after `since`, oldest first, at most 3: `turn_index`, `user_message`, `reply` (as `message.complete` sent it, empty when the turn closed with none), `component_ids`, `cards` (each id's stored card: `component_id`, `type`, `title`, `revision`, `fact_summary`, `unit_change` and `replaces` as `component.created` gives them, `plan_version_id` and `plan_step_id` as its `created_from` gives them, and `card_changes` as `component.created` gives it; no `payload` or `provenance`, which the component id reads from the presentation platform), `approved`, the `plan.approved` frame of each plan the turn approved, one per `revision`, `error`, the code a turn that did not end cleanly closed on, `new_question` on a turn ended by one, and `card_change` on a turn that asked a change of a card in place; empty without `since` |
| `closed_total` | how many closed turns the conversation holds, which is the index of the last one                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `pause`        | when `turn.status` is `paused`: the `interrupt_id` to answer, its `kind` (`plan` or `elicitation`), and `frames`, the frames the pause was sent as, its `plan.proposed` or `elicitation.request` last, each with the `seq` it went out with                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `manifest`     | the composition manifest; absent when the conversation has no canvas                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `title`        | the session's title as the last stream to close stored it; absent until one did, and for a client that did not declare `session_title` (see "The session's title")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |

`user_message` is the turn's record. It holds the message, with a `(then: ...)` line for each amendment, answer or switch on the turn's cards.

Each read returns at most 3 closed turns, since each carries its cards. A page that lacks turns reads again with `since` set to the last `turn_index` it got, until it holds `closed_total` turns.

A closed turn's `cards` are the cards at their current revision. A card a later turn revised shows that revision's `type`, `title`, `revision` and `fact_summary`. The canvas shows current cards, so a page drawing a closed turn's cards draws what the canvas holds.

### Where a turn stands

The server derives one standing for the latest turn from its stored record, its stored cursor, the lease, and the pause's stored entry. The read reports the standing as `turn.status`, and `/resume` acts on the same standing, so every status the read gives has one page action and one `/resume` answer.

| Standing                                                                               | `turn.status`       | `lease_live` | `pause` | Page action                                                                                                                               | `/resume` answers                                      |
| -------------------------------------------------------------------------------------- | ------------------- | ------------ | ------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| a stream holds the turn, on any instance                                               | `running`           | `true`       | absent  | read again after `retry_after_seconds`, until the turn pauses, closes or its lease clears                                                 | 409 `transient_unavailable` with `retry_after_seconds` |
| running, and no stream holds it                                                        | `running`           | `false`      | absent  | send `turn.resume`                                                                                                                        | 200, a new stream running the turn on                  |
| paused on an answer `/interrupt` recorded and the turn has not yet taken               | `running`           | `false`      | absent  | send `turn.resume`                                                                                                                        | 200, a new stream carrying that answer on              |
| paused on a question whose entry the server never stored, or stored without its frames | `running`           | `false`      | absent  | send `turn.resume`                                                                                                                        | 200, a new stream sending the pause again              |
| paused on a question that awaits its answer                                            | `paused`            | `false`      | present | show `pause` and answer it with `interrupt.response`                                                                                      | 409 `edit_conflict`                                    |
| closed                                                                                 | the record's status | `false`      | absent  | append the turns in `closed_since` the page lacks; send a closed turn's `new_question` as the next turn when the page holds none after it | 409 `edit_conflict`                                    |

A live lease holds the turn whatever its record and cursor say, so a turn whose segment is still writing its pause or its close reads `running` until the write lands. A closed turn's status is the one its record states, since the record is what the stream told the client: `done` with no `error`, `cancelled` or `abandoned` for those codes, and `failed` for any other `error`, `state_not_saved` included. A closed status always comes with the turn's record, which a read with a lower `since` returns in `closed_since`.

The server writes a turn's record and closes its cursor in one transaction. The closing write that commits a record closes the cursor with the status the record states. A turn recorded with its cursor open reads closed by the record, and the next request that loads the conversation closes the cursor.

One failure stays ambiguous. A turn whose work failed ends its stream on the work's `error` frame. When the closing write that stores its record fails too, the store holds the turn running with no lease, which is what an instance that died mid-turn leaves. The read then reports `running` with `lease_live: false`, and `turn.resume` runs the turn on, although the page already showed its error. The store cannot tell the two apart, so the page follows the read. It resumes the turn and shows the stream the resume opens.

### `POST /api/studio/resume`

`POST /api/studio/resume` takes `{kind: "turn.resume", schema_version: 1, conversation_id, turn_index}` and answers a NEW SSE stream continuing the turn. The segment runs the node the turn stopped in again from its start, so the stream carries no `activity.step` lines for nodes before it. A `plan.approved` the turn has not yet sent goes out once, as on an `interrupt.response` retry. The stream opens with the `plan.approved` of each plan the turn already approved, under fresh `seq`s, since the client that left may have read none of them. A page keys them by `revision` and ignores one it holds. Frame numbers continue past every one the turn's earlier segments reserved. The stream ends as any segment does: `done`, a pause, or an `error` frame.

The route reads the standing before it claims the conversation and again after, since a segment whose lease lapsed can move the turn until the claim commits. Besides the answers in the table above:

| Case                                               | Answer                                                                  |
| -------------------------------------------------- | ----------------------------------------------------------------------- |
| `turn_index` is not the conversation's latest turn | 409 `edit_conflict`, `refresh_then_retry`, `pointer: "/turn_index"`     |
| a Stop is live for the turn                        | the turn closes `cancelled`, and the resume answers 409 `edit_conflict` |
| unknown `conversation_id`                          | 404 `not_found`                                                         |

Every 409 `edit_conflict` from `/resume` carries `refresh_then_retry` and `pointer: "/turn_index"`. Read the state again and follow what it shows. A resume whose client also leaves leaves the turn open in the same way, for the next resume.

## A new question on the plan card

Users type new questions into the plan card's revise box. The client sends them as `amend`, and the planner decides whether the text changes the plan or asks something else (a `plan` call with `new_question` hands the text back). For a new question, the turn ends with its plan set aside unapproved. The new stream sends a `message.complete` saying the plan was set aside for a new question, which a client that does not read `new_question` still shows, then `done` with `new_question` and no `plan.versioned` or new card. `new_question` is the user's latest words as sent. That is the `amend` text or, when the planner asked a question about the amendment and the answer was the new question, the answer's text. The turn closes `done`, its pending interrupt is cleared, so a later answer to it gets 404, and the conversation's next turn sees that the plan was set aside for a new question.

When the user's words ask for a new question without stating it, as "I want to ask something else" does, `new_question` carries those words like any other.

The client closes the card ("Taken as a new question") and sends `new_question` as the next `turn.request`, which is metered, opens its own trace, and plans or answers the question like any other. A state read's closed turn carries the same `new_question`, for a page that lost the stream before `done`. A client that ignores the field shows the message and loses the question. `done.new_question` is optional, and the turn adds no frame, request kind or turn status.

## A turn that names the turn it follows

A page that sends a closed turn's `new_question` as the next turn sends it automatically, and two pages open on one conversation can both send it. `turn.request` carries an optional `after_turn`, the index of the turn the request follows, as a state read's `turn.index` or the stream's `x-dfo-turn-index` header gives it (0 before the first turn). The server compares it with the conversation's latest turn index under the row lock every turn's claim takes, in the claim's transaction, so of two requests naming the same turn at most one begins a turn. The other is answered 409:

```json
{
  "error": "edit_conflict",
  "retry": "refresh_then_retry",
  "constraint_id": "turn_moved",
  "pointer": "/after_turn",
  "detail": "the request follows turn 3, and the conversation's latest turn is 4",
  "fix": "read the conversation's state and show the turns it holds"
}
```

`constraint_id: "turn_moved"` tells this refusal apart from a busy conversation, which answers 409 `transient_unavailable` with `retry_after_seconds`. A busy refusal comes first while another request's stream holds the conversation; once that stream ends, the retry answers `turn_moved`. On `turn_moved` the page reads the state, shows the turns it lacks, and does not send the question again. The check begins no turn, meters nothing and writes nothing. A request without `after_turn` is admitted as before.

## Count chips and count rows on the plan card

- `suggestions` offers count chips: `apply_choice` chips with `choice_id`
  `"<spec_id>:count"` and `option_id` the spec_id of another way of counting
  the part's flow that Search offered, such as net disbursements beside gross.
  They take the shape and request of a scope chip and run first
  (`docs/frontend-interface.md` 4.1.2).
- The row stating how a pinned source's flow is counted ("How the flow is
  counted.", with options such as "gross disbursements" and "net
  disbursements") carries `choice_id` `"<requirement id>:count"`,
  `active_option_id` and `options`, as any switchable row does. Sources
  counted the same way, such as a share's numerator and denominator, share
  one row, which offers only the counts every one of them offers. The
  requirement is the first pinning a source of the row, so the id survives
  every switch of the count. Each option's `option_id` is derived from its
  label, as a planner decision's is (`"option_"` and the first 12 hex
  digits of the label's SHA-256), and its `status` is `available`, since
  Search offered each count beside every source of the row.
- A client switches it as it switches a scope row: `interrupt.response`
  with `decision: "switch"` and `{choice_id, option_id}`. The harness
  re-pins every requirement on every source of the row to that source's
  other count, a dataset Search already named, in one revision, and offers
  the revised plan with no `moved` entries; the row then holds the chosen
  count as the user's choice. A
  switch to the count the row already holds is refused as any such switch
  is, and the plan is re-offered with `switch_failed`.
- `plan.approved.choices[]` carries the row under the same `choice_id`.
  A client tells it from a scope row by the `:count` ending, where it
  wants to word it apart.

## A unit question, a card's unit change and several answers

A unit is a currency, a price basis, and for constant prices a base year. Three shapes carry it.

```
UnitCurrency  {code, name, prices[], base_years?: [{from, to}]}
UnitChoice    {currency, prices, base_year?}
UnitOffer     {currencies[], presets[], start}
UnitChange    {spec_id, offer}
ApplyUnit     {component_id, spec_id, turn, unit}
```

- `prices` is `"current"` or `"constant"`. `UnitCurrency.prices` lists the bases the currency serves (at least one); `name` is the noun to show ("US dollars"). `base_years` is set when `constant` is among `prices`, and only then: at least one span `{from, to}` of base years, both years included, earliest first, with no overlap. A year between two spans has no exchange rate or deflator, and an answer or a change that names it is refused with the nearest years that work.
- `UnitChoice.base_year` is set when `prices` is `"constant"` and absent otherwise.
- `UnitOffer.currencies` holds every offered currency (at least one). `presets` lists the codes shown before "Change to any currency". `start` is the unit the chips open on.

### The unit question

`elicitation.request.questions[].input` may be `"unit"`. Such a question carries `unit`, a `UnitOffer`, and no `options`; `allow_free_text` is `false`. `unit` is absent on every other input. It may be `skippable`.

```json
{
  "id": "q1",
  "question": "Which unit should Kenya's debt service be shown in?",
  "input": "unit",
  "skippable": true,
  "unit": {
    "currencies": [
      {
        "code": "USD",
        "name": "US dollars",
        "prices": ["current", "constant"],
        "base_years": [{"from": 1970, "to": 2024}]
      },
      { "code": "KES", "name": "Kenyan shillings", "prices": ["current"] }
    ],
    "presets": ["USD", "KES"],
    "start": { "currency": "USD", "prices": "constant", "base_year": 2023 }
  }
}
```

The answer is `{"kind": "unit", "currency", "prices", "base_year?"}`, with the same base-year rule as `UnitChoice`, or `{"kind": "skipped"}`. A unit outside the offer is refused when the answer is read, not by the wire models. A skip, of the question or of a lone unit question's whole pause, goes on with the unit the offer starts on (`offer.start`), as the agent reads it: the reading is fetched in that unit.

### Several answers to one question

A `multi_select` question has `options` set and `allow_free_text` is `true`. Its answer is `{"kind": "options", "option_ids": [...]}` with at least one id and no repeats; `{"kind": "text"}` and `{"kind": "skipped"}` stay valid. A single `option` answer to a `multi_select` question, and an `options` answer to any other, is refused with 422. Each id must be one the question offered. The agent asks one when several answers can hold together, and offers labels only, so the answer elects no reading. It reads "The user chose: Health; Water", and the turn's record keeps the same labels.

### Question forms a client declares

`turn.request` and `interrupt.response` carry `client_features`, an optional list of at most 16 strings: `"unit_question"` when the client renders a question whose `input` is `unit`, `"multi_select"` when it renders one whose `input` is `multi_select`, and `"session_title"` when it shows the session's title (see "The session's title"). The harness ignores a value it does not know, and refuses a longer list with 422. The conversation stores the list the latest request carrying the field declared (`ConversationState.client_features`); a request without it leaves the list as it was, empty on a new conversation, and every question the turn asks, before and after a resume and on any instance, takes the forms it names (`harness.studio.translate.questions.asked_question`).

Without `"unit_question"`, a unit question is sent as `input: "single_select"` with no `unit` and `allow_free_text: false`. Its options are both price bases of the offer's start currency, or, when that currency serves one basis, of the first offered currency that serves both, the start's basis first, each id naming its unit (`harness.cards.units.offer.whole_units`). A constant unit takes the start's base year when the currency's range holds it, else the currency's latest.

```json
{
  "id": "q1",
  "question": "Which unit should Kenya's debt service be shown in?",
  "input": "single_select",
  "options": [
    { "id": "USD-constant-2023", "label": "Constant 2023 US dollars" },
    { "id": "USD-current", "label": "Current US dollars" }
  ],
  "skippable": true
}
```

An `option` answer to it resumes as the unit its option names, as a `unit` answer does, and a `text` answer is refused with 422. Without `"multi_select"`, a multi-select question is sent as `input: "single_select"` with the same options and free text, and an `option` answer resumes as a one-item `options` answer. A question keeps the form it was sent in (`PendingQuestion.input`, with its own form as `native_input`), so its answer is checked against that form whatever the answering request declares.

The harness deploys before the website: a harness without the field refuses it with 422, and a page opened before the website deployed sends none and gets the `single_select` forms on a conversation no newer page declared features for. The website sends both features on every turn and interrupt request.

### A card's unit change

`component.created` carries an optional `unit_change`, a `UnitChange`: the `spec_id` of the one reading the card draws from, which is the card's `provenance.inputs[0].spec_id`, and the offer its unit can move within. `offer.start` is the card's current unit. It is set when the card draws the frame of one `get_data` retrieval, with no `scope`, of a spec Search converts; a card on a derived frame, or on a retrieval whose rendering the harness cannot map back to `get_data`'s arguments, carries none. `component.revised` does not carry it, since a revise keeps the spec, the sum and the Search block the offer reads.

A client moves the card with `turn.request` carrying `apply_unit`, an `ApplyUnit`: the `component_id`, the `spec_id` from `unit_change`, the `turn` that drew the card (from 1), and the new `unit`. Like `apply_choice`, it comes alone: a request with `apply_unit` and `message`, `seed_spec`, `component_ref` or `apply_choice` fails validation. A request carries `message`, `apply_choice` or `apply_unit`.

The route answers 422 `constraint_violation` before any stream starts when the change cannot apply. `constraint_id` is `scope_choice_stale` (pointer `/apply_unit`) when the card is no longer on the canvas or its `provenance.inputs[0].spec_id` is not `spec_id`, and `unit_not_offered` (pointer `/apply_unit/unit`) for a card on the canvas that offers no unit change, a unit outside the card's offer or the unit it already shows. `detail` is copy for the user. `turn` is not checked beyond its range, so a card from any earlier turn, a pinned one included, can change unit, also on a reopened conversation.

Otherwise the change runs in code, with no model call, as the Edit Card route does (`harness.studio.edit.change.change_events`). Search reads the card's spec in the new unit, `get_data` fetches the new spec with the arguments that shaped the card's frame, and the card is written again from its stored intent on the new frame. Its title names the new unit where it named the old, and a title the client overrides moves with the card. The stream sends `activity.step` frames, a `component.created` for the new card with a fresh `unit_change` whose `offer.start` is the new unit, a `composition.updated` whose manifest holds the new card in the old card's slot, `suggestions` and `done`. `component.created` names the old card in `replaces` and is sent only after the canvas write that swaps the new card in commits. The new block keeps the old block's `pinned` flag and `meta`, the words of `meta`'s `subtitle`, `description`, `x_label` and `y_label` that named the old unit naming the new one (`harness.cards.units.moves.retitled`). A `row` entry of `layout_hints` that named the old card names the new one; a `comparison` entry, which aligns its members' units, drops it, and goes when fewer than two members remain. A card that leaves the canvas while its new unit is read ends the stream on a failed `activity.step` and a `message.complete` saying "This card is no longer on the canvas, so nothing changed.", with no `component.created`. The stream sends no `message.complete` when the change lands: the redrawn card is the answer. The turn's record keeps the sentence "The card now shows constant 2023 US dollars." for the next turn's model, and a state read gives the turn's `reply` as empty, as the stream sent it. A step that fails ends the stream on its failed step and a `message.complete` that begins "The card is unchanged.". The change counts as a turn. Its record reads "Changed Aid to Kenya to constant 2023 US dollars (spec\_…).", and the new reading joins the turn's readings, so the next turn's model reads the card in the new unit under its new spec_id. A state read gives the turn's `user_message` as "Change Aid to Kenya to constant 2023 US dollars.", with no spec_id.

## A unit row on the plan card

After the user answers a unit question, the plan card states the unit in one row for the parts the question covered that are served in the unit chosen. That row can be switched to another unit. A part Search could not read in that unit has a row of its own stating the unit it is served in, with no `choice_id`, and a switch of the unit row leaves it as it is.

- `PlanDecision` carries an optional `unit`, a `UnitOffer`, set only on a row that also carries `choice_id`, `active_option_id` and `options`. The row's `choice_id` is `"decision/user_unit_<lead part>"`, the lead part being the first spec_id the question covered. `unit.currencies` lists every unit all the series the plan reads for those parts convert into, a count or scope switch of the card included, and `unit.start` is the unit the plan states for them now.
- The row's `options` are whole units, so a client that renders no unit picker switches between them: both price bases of the start's currency, the start first and active; or, when that currency serves one basis, the start and then both bases of the first offered currency that serves both. Each `option_id` names its unit as a unit question's whole units do (`USD-current`, `USD-constant-2023`), and each `status` is `available`.
- `interrupt.response` carries an optional `unit`, a `UnitChoice`, allowed only with `decision: "switch"`. `choice_id`, `option_id` and `plan_revision` stay required; `option_id` names the unit `unit` carries in the same form. The harness reads `unit` when present, else the unit `option_id` names among the row's options, and refuses a unit outside the row's offer. A switch re-reads in that unit every series the plan reads for the parts the row covers and offers the revised plan; one series Search cannot re-read leaves every part as it was, and the plan comes back with `switch_failed`.
- A row stating a unit without `choice_id` cannot be switched.

```json
{
  "kind": "interrupt.response",
  "decision": "switch",
  "choice_id": "decision/user_unit_spec_5c1e…",
  "option_id": "USD-constant-2015",
  "plan_revision": "rev_01j9ze2k7d",
  "unit": { "currency": "USD", "prices": "constant", "base_year": 2015 }
}
```

## Erasing conversations

`POST /api/studio/erase` erases every copy the harness stores of the conversations it names, for good. The website's server sends it for a conversation whose account or whose saved copy was deleted. The website's proxy forwards no browser call to it, since the bearer token is shared by every user.

```json
{
  "kind": "conversations.erase",
  "schema_version": 1,
  "conversation_ids": ["conv_01J9ZC3AB4YT9Q6WGX0S6H2K9E"],
  "dry_run": true
}
```

A request names 1 to 100 conversations. The answer is `{"dry_run", "erased", "absent", "busy"}`, each conversation in one of the three lists: `erased`, `absent` when nothing is stored under the id, or `busy` when a turn is running, which leaves the conversation whole for a later request. With `dry_run` true nothing is erased, and `erased` lists what a request would erase. Repeating a request is safe. A server with no `STUDIO_API_TOKEN` refuses with 403.

The conversation's cards stay in dfo-apis, where a share or a page can still show them, and so do its traces in Langfuse.

## A Stop that names its turn, and a stored card's unit and slot

### A Stop that names its turn

`turn.cancel` carries an optional `turn_index`, the turn the Stop is for. It is the index the stream's `x-dfo-turn-index` header named, from 1 to 2147483647. A page leaves it out until a stream's header names its turn, and drops the index it held when it sends a `/turn`, which starts a new turn. A Stop sent before the new header arrives then reaches the new turn once that turn's claim has landed. One that lands earlier, on another server instance, can answer 204 without reaching the new turn, so a page that sent a Stop in that window sends it again with the new `turn_index` once the header arrives.

- When the conversation's latest turn is `turn_index`, the route acts on the Stop and answers 204. On a live lease, the Stop is recorded at once naming that turn, so a turn begun after it under the same lease runs on. When that lease was claimed by a `/turn` for the next turn, the save that begins the next turn closes the named turn `cancelled` when it has a cursor, and the next turn runs. An Edit Card or unit-change turn left open has no cursor and closes `abandoned`. A lease on that turn that goes live while the Stop is recorded, from an `/interrupt` or `/resume` of another tab, takes the Stop.
- When the latest turn is another, the route answers 200 with a `CancelSkipped` JSON body, `{"code": "turn_moved", "turn_index": <the latest turn>}`, `turn_index` being 0 before the first turn, and the conversation stays as it was. The turn the page stopped has already ended, and a later turn, begun from another tab say, runs on. A `turn_index` above the latest turn gets the same answer. A page sends only an index a header named. `/turn` answers a stale `after_turn` in another shape, a 409 `edit_conflict` whose `constraint_id` is `turn_moved`.
- Without `turn_index`, the Stop is for whatever turn the conversation runs.

A harness that does not know `turn_index` refuses it with a 422. A page that gets a 422 for a Stop carrying `turn_index` sends the Stop again without it.

```json
{
  "kind": "turn.cancel",
  "schema_version": 1,
  "conversation_id": "conv_01J9ZC3AB4YT9Q6WGX0S6H2K9E",
  "turn_index": 2
}
```

### A stored card's unit and slot

A state read's stored card (`closed_since[].cards[]`, `StoredCard`) carries `unit_change` and `replaces`, with the names and shapes `component.created` gives them, so a page applies one rule to a card from a stream and one from a state read.

- `unit_change`, a `UnitChange`, is the card's offer now, as `apply_unit` reads it from what the conversation keeps with the card. It is set while the card is on the canvas, and its `offer.start` is the unit the card shows. It can differ from the offer the card's `component.created` sent when a later turn kept a newer Search block for the same spec.
- `replaces` names the card whose canvas slot this card took, as for a unit change or an Edit Card rebuild. It comes on the closed turn that swapped the card in, recorded when the swap committed. A later turn that revised the card lists it with no `replaces`, and a card an earlier release stored has none.

Each is left out when it has no value.

## Where a typed question came from

`turn.request` carries an optional `prompt_source`, set when the page filled in the question for the user: `"example"` for a Studio landing example, `"availability"` for the button asking what data is available, and `"search_example"` for a Search example handed over to the Studio. A question the user typed carries none. The harness drops any other value, as it does an absent one, and runs the turn. The turn's `studio.turn` log line names it as `prompt_source`, and its Langfuse trace holds it under the metadata key `prompt_source`; a resume or an answer to the turn's pause keeps it.

A harness that does not know `prompt_source` refuses it with a 422, so the harness deploys before a page that sends it.

```json
{
  "kind": "turn.request",
  "schema_version": 1,
  "conversation_id": "conv_01J9ZC3AB4YT9Q6WGX0S6H2K9E",
  "message": "How much aid did Kenya receive in 2023?",
  "prompt_source": "example"
}
```

## Plan steps on cards, activity lines and choices

Each frame that concerns a plan step names it by the step's own id, `PlanStep.id`, so a page lists a plan's cards under it and joins its steps, Activity lines and choices without matching labels.

- `component.created.created_from` carries `plan_version_id` and `plan_step_id` on a card drawn from a plan step's result: the plan's `plan_version_id`, as `plan.proposed` and `plan.approved` carry it, and the step's `id`. A frame's registration records the plan step that returned it and the revision of the plan that step ran in, and a card the agent draws on that frame as the plan handed it back names that plan, as the turn's `approved` plans carry it. A card on a frame a replan carried forward names the earlier approved plan, the one its step ran in. A card drawn on any other frame names neither, and so does a card on a plan's frame that the agent fetched again itself, or one two final steps of the plan both returned, since the card draws the result of both. A card that takes another card's slot (`replaces`: a unit change, an Edit Card rebuild) names the plan of the card it replaced. A card drawn on the frame of a run an earlier turn left unfinished, which a later turn carries on, names no plan. `step_id` is the `activity.step` line that wrote the card.
- `activity.step` carries `plan_version_id` and `plan_step_id` on a line that runs a plan step: the `plan_version_id` of the card whose plan runs, and the `id` of the card step the line runs for, both or neither. A step the card shows no row for, such as a copy of a dataset read from its first year, runs for the row of the step it copies, so `plan_step_id` always names a step in the card's `steps`. A line of the agent's own work, such as a status line or a chart it draws, has neither.
- A state read's stored card (`closed_since[].cards[]`, `StoredCard`) carries `plan_version_id` and `plan_step_id`, as the card's `created_from` named them, so a page that missed the stream links the card to the turn's `approved` plan.
- `plan.approved.steps[]` carries `id`, the step's `PlanStep.id` on the approved card, so an approved step and its Activity lines share one id.
- `plan.proposed.decisions[]` and `plan.approved.choices[]` carry `step_ids`, the ids of the plan steps the decision applies to: the steps carrying out a requirement that cites it and every step reading their results. A decision no requirement cites applies to the whole plan and names every step.

A replan or a second plan in the turn can reuse step ids, so a page keys a plan step by the plan's `plan_version_id` and the step id together. A `plan.approved` a client stored earlier, such as one in a chat snapshot, has no `id` on its steps and no `step_ids` on its choices, and the client reads it without them. Each member is left out when it has no value.

## A card's years and places, and what a plan decision settles

A card drawn from one retrieval can change its years and its places with no model call, through the flow a unit change runs, and the changes compose: each change starts from the card's arguments, years and places as the last change left them.

- `component.created` and a state read's stored card carry `card_changes`, `{spec_id, window?, places?}`, set while the card is on the canvas and offers at least one change. A card revised in place through Edit Card offers what its revision draws. `component.revised` carries an optional `card_changes` in this shape, set on every revise in place through Edit Card: the years and places the revision offers, or `null` when it offers neither, as when the revised card cannot be read as one that offers changes. Other revises leave it out. A state read gives the offers the frame carries. Its `unit_change`, which the frame does not carry, stays as the card was created with it, except on a revised card that cannot be read, which offers no unit change either. The website ignores members of `component.revised` it does not know, so the harness and the website can deploy in either order. `spec_id` is the spec a change names. `window` is `{start_year, end_year, first_year, last_year, missing_years?, single?}`: the years the card draws, and the first and last years the spec holds over the places the card shows, with the years inside them that hold no figures (Search's `years_with_data`, else the window its answer serves, with none missing). The spec's Search block states the years of its own places. A card whose places a change moved off them offers the years one Search read states for the new places (a `resolve_definition` of the block's identity with those places, the facets and the `include` the card's fetch binds, made once per change that needs it), and no `window` when that read states none or fails; a card the model drew over other places than its block's offers no `window` until a change of places reads them. `start_year` equals `end_year` on a card that shows one year, including one asked for its latest year. `single: true` marks a card that shows one value per series, a key number or a bar chart of one year: `start_year` and `end_year` both name the one year it draws, read from its drawn payload (a key number's `period`, a bar chart's `category_axis.period`), so the picker starts on that year. Its years change one at a time, and a change names one year as both `start_year` and `end_year`. A change of its places fetches the new places at the year it shows, so the redrawn value is that year's, and a new place with no figures for it ends as a retrieval with no figures. Such a card whose drawn year cannot be read offers no `window`. Other cards leave it out. It is set when the spec holds more than one year. `places` lists one entry per role whose places the card binds, `{role, multiple, chosen[]}`, each place `{id, label}`: the places the card draws, the ones its chart's `select` names for the role where it names any of the frame's, else every place the frame holds, and whether the role takes more than one. Each place carries a name, and a role showing a place with no name (one the card's retrieval resolved without naming) is left out. `multiple` is fixed by the card's encoding, whatever number of places it shows: a role takes several where each place draws its own series, on a table, on a line chart whose `select` lists no other dimension, and on a bar chart whose listed dimension is the role's (one bar per place). It takes one on a key number, on a line or bar chart listing another dimension, on a line or bar chart where another place role already draws several series, and on a bar chart of one series over time, which a second place would turn into one bar per place at one period. A `select` entry holding a list of one value lists its dimension beside a role the `select` names. Beside a role it leaves unbound, only a list of two or more values lists one. An entry carries `max` and `label`, each left out when it has no value. `max` is the most places the card can draw for the role, read from the chart's own limit (`harness.cards.charts.binding.chart_draws`) as the admitted release states it: `MAX_LINE_CHART_SERIES` on a line chart, `MAX_SERIES_PER_COMPONENT` on a bar chart, and on a table no more than fit `MAX_TABLE_ROWS` rows over the periods it draws, years, months or days, as its fact summary's window states them, and none on a table whose periods the server cannot count, such as quarters; 1 where `multiple` is false; and absent on a card stored before it was kept. A role that draws more places than its `max` has no entry. `label` is what the card's served data calls the role's places, `{singular?, plural?}`, from the `noun` of the retrieval manifest's `coverage.dimensions` entry whose `axis` or `label` is the role: both forms where the entry states both, else the one it states, and never neither. It is absent where the data names none, as for `observationAbout`, and the page keeps its own word. It is set only where the deployment reads Search's places door, that is, where apis serves the `options` door. When the door answers 404 or outside its contract and Search's capabilities document lists no live `options` door, cards offer no places for 60 s, and `/places` answers `capability_unavailable` during that time; a card drawn then offers its places once the 60 s end. A role `observationAbout` is offered only where the places the card reads for it share one type, `Country` or `Continent`, as its Search block states their types, since Search lists the peers of no other; a place whose type the block does not state counts as either. A card cut to its largest members at one period ("10 largest of 70 in 2023"), as `make_charts` recorded it, has no `window` and no `places`, since another year or other places have other largest members. A card drawn on a derived frame has `card_changes` only when the frame is one sum by year of the card's one retrieval: the recipe dfo-apis' analysis runner stored with the frame is one `aggregate` call with `aggregation` `sum` over that retrieval's frame, with the period among its `group_by` columns, no rolling anchor, no parameter `aggregate` does not take, and any unit it pins named by ref (`harness.cards.units.card.summed_frame`, read once as the card is drawn). Such a card has no `unit_change`. A change of its years or places fetches the retrieval over the new scope, facets bound, calls `aggregate` again with the recorded parameters on the new frame, and redraws the card on that sum. The facets it binds on the fetch are the ones the card drew, the unit the sum pins, and the one value each facet axis of the retrieval's own frame holds, read from that frame's view, since the sum's series may name none. A frame view that cannot be read ends the change with "The card is unchanged. The total for that choice could not be worked out.", and one that names another value than the card drew, or another unit than the sum pins, with "The card is unchanged. The data for that choice is counted another way.". Before the sum, the new retrieval's frame view is read. A facet axis (`unit`, `provenance`, `measurementMethod`) holding two values ends the change with "The card is unchanged. The data for that choice is counted more than one way, so it cannot be totalled.", and one value other than the card's, or than the unit the sum pins, with "The card is unchanged. The data for that choice is counted another way.". A sum that analysis-mcp refuses, cannot work out, or finds no rows for ends on the frames a retrieval with no figures ends on, the card unchanged: "The card is unchanged." and the sentence for the refusal's code, "The total for that choice could not be worked out.", or "The data holds no figures for that choice.". The redrawn sum's title follows a plain card's rules, except that a title holding a number before its period other than a year the card's `window` spans ("from 32 donors", "8 largest of 36") is built from the block, and an axis label naming a number outside the unit's words is dropped, since the new sum can count other members. A role whose frame column the sum keeps (`group_by`) is offered as on any card. A role whose column the sum adds up is offered only while the card shows one place for it, with `multiple` false and `max` 1, so the sum still runs over one place; with several places shown it is left out, since other places would give another sum under the same title. The places a sum adds up draw no series of their own, so they leave the other roles' `multiple` as it would be without them. Any other derived frame, such as a share or a ranking, has no `card_changes`.
- `GET /api/studio/places?conversation_id=…&component_id=…&role=…` answers the places the role can change to, read from Search when asked for the identity the card reads now (its block's, with the places and window its scope names, so the other roles' places and the card's years filter the list, as they do for the check of a change of places), `{component_id, role, options[], truncated}`: at most 300 places `{id, label}` in label order (case and accents ignored, ties by `id`), `truncated` when Search listed more. The list holds the places with data in the card's years. Search lists every place with data at any date, so where the identity's `requested_window` is a range the server asks for each place's coverage over it and leaves out a place with none; a place Search lists with no coverage, as it does when its coverage read fails, is kept. Under `all` or `latest` every listed place holds data, so the server asks for no coverage. A card showing one value per series whose scope names no window is read over the one year it shows, `{kind: "range", start_year, end_year}` both that year, the year a change of its places fetches. On a local Search over the dev catalogue a first read of an identity took 0.25 to 1.3 s with coverage and up to 1.1 s without, and a repeat, answered from Search's cache, about 10 ms. It is read with no lease, as `/state` is. It refuses an unknown conversation 404 `not_found`, a card off the canvas or offering no change 422 `scope_choice_stale` (pointer `/component_id`), a role the card does not offer, or one whose places Search refuses to list (a 400 or 422, such as places of a type it lists no peers for), 422 `change_not_offered` (pointer `/role`), Search's door failing, taking more than 2 s or answering outside its contract 503 `transient_unavailable` with `constraint_id` `place_options_unavailable` and `retry_after_seconds`, and a deployment with the door off 503 `capability_unavailable`. A role's places are kept for 60 s, so a change applied from an open picker reads none again, and reads of one role made while its lookup runs share that lookup; a lookup that fails is kept for none and fails each read waiting on it.
- `turn.request` carries `apply_change: {component_id, spec_id, change}`, which comes alone, as `apply_unit` does. `change` is `{kind: "window", start_year, end_year}`, with `end_year` equal to or after `start_year` (one year when equal), or `{kind: "places", role, entities[]}`, the place ids for that role, 1 to 50. A places change replaces that role's places and keeps the others.
- The server refuses a change it cannot apply before the stream starts, `pointer` `/apply_change`: 422 `constraint_violation` with `scope_choice_stale` when the card has left the canvas or no longer reads `spec_id`, `change_not_offered` for a card on the canvas that offers no change (one cut to its largest members, say), years outside `first_year` to `last_year`, the years the card already draws, a range on a card whose `window` is `single`, a role it does not offer, two places for a role whose `multiple` is false, more places than the role's `max` (refused before Search is read), the places the card already shows (in any order), a place Search does not list for the role, or a role whose places Search refuses to list (a 400 or 422), and `change_no_data` for years that all fall in `missing_years`; and 503 `transient_unavailable`, `place_options_unavailable`, when Search's list for a places change cannot be read, which the server checks every place against, or 503 `capability_unavailable` when apis serves no places door, as `/places` answers, including for the 60 s the offers stay stopped after the server learnt it.
- The stream is a unit change's: `activity.step` frames, a `component.created` for the redrawn card, with `replaces`, the old card's plan, a fresh `unit_change` and `card_changes`, then `composition.updated`, `suggestions` and `done`. A retrieval that holds no figures for the new years or places ends on a failed `activity.step` and a `message.complete`, and the card keeps its slot and its offers; neither frame carries a code for it. A card-change turn that ends with reply text was refused or failed, and the text is the reason shown to the reader. After a change of years the title keeps the subject it named before its period and ends on the new period ("2010 to 2024", or one year for a one-year period). After a change of places the title names the new places where it named the old ones: the old places' words as a list ("Kenya and Uganda") replaced whole, else, for a change swapping places one for one, each place left that the title names once replaced by the one that took its place ("Health aid to Kenya, 2015 to 2020" becomes "Health aid to Uganda, 2015 to 2020"). Where neither holds, where the title already names a place the change brings, or where a place left is still named after it, the title is built from the block: the text of the first part of its Search answer's `sentence_plan` whose `axis` is `what` ("Gross ODA disbursements"), else its concept, else its measure, then the card's places, then the period the title named. A built title can leave out a qualifier the old title named, such as a sector. A built title is at most 120 characters, its period always whole and last. Its places give way before its subject: they are listed as far as they fit, closing on "and N others", then counted ("2 places"), then left out. A title never names a place by its ref; a place with no name leaves the places out. A year inside the served unit's words ("constant 2023 US dollars") is no period, and stays. A change of places rewrites only the changed role's `select` entry, the one keyed by the frame column the role is served in (`financingRecipient` for `destination`, `financingProvider` for `origin`, else the role's own name), so another role naming the same place keeps it. The places a card draws for a role are read from that entry too. Every change of years or places fetches with the facets the card was drawn with bound (`scope.facets`: `provenance`, `measurementMethod` and `unit`, the ones every drawn series' coordinates share, and each the spec's identity binds by ref), so the data API elects none again. A card whose fact summary lists only some of its series (`series_truncated`) binds none, since a series left out may name another facet, and a card on its retrieval's own frame then offers no change of years or places. A spec whose identity binds a facet by request, as constant prices do, binds none on the fetch. A retrieval whose series the data API continued with its source's estimates (its manifest's `trace.continuations`) binds no `measurementMethod`, since a bound method stops the continuation, and the redraw is held to the method the card drew all the same. A unit change binds the source and method on the identity it asks Search for. A redraw whose series name another facet on a bound axis is refused, the card unchanged, with "The card is unchanged. The data for that choice is counted another way.", and a bound facet with no data in the new scope ends as a retrieval with no figures. The model's `subtitle` and `description` are dropped, and an axis label is kept only when it names no four-digit year outside the unit's words and no place the card showed, so the chart's own labels show there. A unit change names the new unit in the title and `meta` where they named the old, in the unit offer's own words. The turn's record names the `get_data` arguments, scope included, that draw the new card, and its canvas entry keeps them, so the next turn's model fetches what the card shows. The entry of a card on a sum also names the `aggregate` step and its arguments (`summed_with`). A `comparison` layout hint keeps the card. A state read gives the turn's `user_message` as "Change Aid to Kenya to 2010 to 2024.".
- A state read's `closed_since[]` turns and its open `turn` carry `card_change`, `{component_id, kind, role?}`, on a turn that asked a change of a card in place, whether or not the change landed: the card the `apply_unit` or `apply_change` request named (the one the change replaced), `kind` `unit`, `window` or `places`, and `role` for a change of places. A page rebuilding its transcript shows such a turn as a change on that card; the turn's `reply` or `error` says how it ended. Other turns have none.
- `plan.proposed.decisions[]` and `plan.approved.choices[]` carry `kind`, what the decision settles, by the first rule that holds: `unit` for a unit question's row, `count` for the row of how pinned sources' flows are counted, the scope choice's axis (`sector`, `region`, `measure_basis`, `provider`), `unit` for a decision fixing the unit or its prices, `window` for one fixing the period or its first or last year, `places` for one fixing the places. It is left out where none holds.

Each member is left out when it has no value.

```json
{
  "kind": "turn.request",
  "schema_version": 1,
  "conversation_id": "sess_01j9zc0000",
  "apply_change": {
    "component_id": "cmp_01j9zc3aqw",
    "spec_id": "spec_8f3a1c5e9d2b4a7c6e0f1a2b3c4d5e6f",
    "change": { "kind": "window", "start_year": 2010, "end_year": 2024 }
  }
}
```

## Cards a drawing step announces, and a removal held until then

A page can hold a place for each card a turn is about to draw, so the canvas shows where the cards will land and never goes blank between a removal and the cards that replace it.

- The `running` `activity.step` of a `make_charts` call carries `coming`, `[{placeholder_id, type, title}]`, one entry per chart the call asks for, in its order, up to the 8 one call draws (`MAX_CHARTS_PER_CALL`). `placeholder_id` is `"<step_id>.<entry index>"`, the index of the chart in the call's `charts`. An entry whose type or title does not read is left out, and its index is skipped. `coming` comes on the running frame only.
- `component.created.created_from` carries `placeholder_id`, the entry the card fills. The harness takes it from the chart `make_charts` was drawing when it wrote the card (`harness.tools.charts.current_chart_entry`, the call's id and the entry's index), so two entries with the same title and type each get their own card.
- A placeholder ends when a card names it, when its step's line closes (`complete` or `failed`), or when the stream ends (`done`, a pause, `error`) or drops. No frame withdraws one. A refused chart's placeholder is named by no card and ends with its line. A redraw is a new `make_charts` call: a new line with new ids. Nothing is stored: `/resume` reruns the node and sends a new line, and a state read reports cards only.
- A page may rely on three things. The announced `type` is the type that lands. The card's title can differ from the announced one, since `make_charts` adds the period the card shows. A call draws at most the cards it lists, and may draw fewer.
- `turn.request`, `interrupt.response` and `turn.resume` carry `hold_removals`, an optional boolean, last in each body. Absent or `false` is the default. Any other value is refused with 422, as is the member on a harness that does not know it. It applies to the one stream its request opens, so each request of a turn chooses again.
- Without `hold_removals`, a `remove_cards` call's `composition.updated` goes out as the harness translates the call's answer, ahead of the call's closing `activity.step` line and of the frames of any card in the same records. Nothing is held. A turn that removes cards and then draws sends the removal's `running` line, the update, the removal's `complete` line, then the `make_charts` `running` line.
- With `hold_removals: true`, the update is held and goes out at the first of three points in the segment: right after the next `make_charts` running line whose `coming` announces at least one card, in the same frame batch; ahead of the frames of the next card that lands, whichever step drew it, a plan step's card or a card of a `make_charts` call whose line went out before the removal ran included; or as the segment ends. The same turn sends the removal's `running` and `complete` lines, the `make_charts` `running` line, then the update. A `make_charts` line that announces no card, as for `charts: []`, releases nothing, and neither does a response that draws nothing, whether it calls other tools or only writes text, so the update waits through a turn's search and fetch responses. A turn that never draws sends it after its reply's text, just before the frame that ends the stream. Several removals before one release point go out as one update, which carries all of them. The held update carries the canvas as stored when it goes out, so a `/composition` edit committed while it was held is on it.
- With `hold_removals: true`, a segment that ends with a removal no frame reported sends the update before the frame that ends the stream, whatever ends it: `done`, a pause, a recorded failure, a Stop, an `error` frame the server raised, or the transient error of a turn another instance abandoned or took over. That covers a removal the translator holds and one whose answer the drive never reached (`ConversationState.take_unreported_removal`). The stream's owner asks the work for what it owes as every segment ends (`harness.studio.stream.stream.Work.owed`). The instance that took a lease over cannot send it, since the unreported removal is this instance's process state. The manifest is one this instance committed, which a page ignores when it already rendered a newer revision.
- Without `hold_removals`, a segment owes nothing as it ends. A removal whose answer the drive never reached stays marked on the conversation. When the turn has a next stream on this instance, a `/interrupt` or `/resume`, that stream reports it at its first drain. When it has none, the next `/turn` starts a new turn (`ConversationState.begin_turn`), which clears the mark, and no frame reports the removal. The page learns the canvas from the next `done.composition` or from `GET /api/studio/state`.
- A removal is reported at most once, whichever mode each request of a turn asks for, and exactly once except in the case above. A removal reported by a segment, at its drain or as it ends, is not sent again by a later `/interrupt` or `/resume` in either mode. A removal an earlier segment left marked goes out from the later stream at its first drain, ahead of that drain's frames, without `hold_removals`, and held to that stream's next drawing line or its end with it.

Each member is left out when it has no value. `event-24-activity-step-coming-cards.json` shows a running line with `coming`, and `event-06-component-created.json` a card naming its placeholder.

## A conversation stored before `/v2` datasets

A conversation stored before Studio read `/v2` datasets holds version 1 dataset ids. The first request on it, `GET /api/studio/state` and `GET /api/studio/places` included, converts its records once: each version 1 dataset becomes the `/v2` dataset dfo-apis imports it to, and every read and stream after that names the `/v2` id. A turn left open on a version 1 dataset closes `abandoned`, so a plan it awaited approval for is set aside and the user asks again.

| Case                                                                                                  | Answer                                                                                                                 |
| ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| the conversion cannot finish yet, such as when dfo-apis does not answer                               | 503 `transient_unavailable`, `retry_after_delay`, `constraint_id: "conversation_converting"`, `retry_after_seconds: 2` |
| the conversion can never finish                                                                       | 503 `capability_unavailable`, `do_not_retry`, `constraint_id: "conversation_unconvertible"`                            |
| `apply_choice`, `apply_unit` or `apply_change` names a dataset the conversation holds as history only | 422 `constraint_violation`, `do_not_retry`, `constraint_id: "dataset_history_only"`, `pointer` the member              |

On `conversation_converting`, send the same request again after `retry_after_seconds`; nothing of the conversation was served or changed. On `conversation_unconvertible`, start a new conversation.

A dataset dfo-apis refuses to import stays in the conversation as history only: its turns keep their replies, and no chip, unit change or card change can name it. On `dataset_history_only`, search again for the data. A request naming a version 1 id the conversation converted reads the `/v2` dataset it became.

## The cards a turn is likely to draw

A turn shows nothing new on the canvas until it announces its first card. The harness guesses its cards as the turn starts, so a page can hold places for them sooner.

- The turn's first status line, the `activity.step` "Reading your question" or the line for what the turn opens with, such as datasets from Search, may carry `expected_cards`, `[{type}]`, one to three entries in the order the cards are likely to land. `type` is `"line_chart"`, `"bar_chart"`, `"stat_card"` or `"table"`. The harness sends one or two, both of one type, and `"table"` only when the user asks for a table by name. It comes on a second `running` frame of that line, with the line's `step_id` and `label`, ahead of the model's first output, at most once for each run of the node. A `/resume` that reruns the node may send it again.
- Any `/turn` with a message the user wrote may carry it, whatever the canvas holds. A chip (`apply_choice`) does not, since the harness writes its message. A stream that carries on after a question or a plan card does not, since it brings no new question. The harness asks a small model, Jev, about the user's message and what they wrote in their last three turns, leaving out chips and card changes, beside the agent's first call (`harness.graph.nodes.expected_card`), and does not wait for it. The member is absent when Jev is unset, slow or failing, or when it expects the turn to draw nothing.
- It is a guess and names no title or id. The turn may draw other types, more cards, fewer, or none, and no card's `created_from` names an entry. Ignore an entry of any other `type`.
- It outlives its line, which closes on the agent's first call. It ends with the turn's first `coming`, its first `component.created`, an opening that gets no data (next bullet), or the stream's end (`done`, a pause, `error`) or drop. No frame withdraws it, and nothing is stored.
- A turn's opening is every `running` `activity.step` with a `tool` that comes before the first of those lines is sent again as `complete` or `failed`, matched by `step_id`. The harness sends the `running` lines of all the calls of one model response before any of them closes. When the `tool` of any line in the opening is exactly `search` or `fetch`, the agent is getting data, and a page may then move its view to the places it holds. When one of the lines closes and none was `search` or `fetch`, a page may drop the places for the rest of the turn. After a conversation's first turn a page may instead hold no place until the turn's first `search` or `fetch`, whatever ran before it, since a follow-up that runs neither mostly talks about or edits the cards on show. A line without `tool`, or one sent only as `complete` or `failed`, such as the receipt of datasets from Search, is no part of the opening and does not end it.
- A turn's cards land in a new last row, so places held there move nothing. On a turn with `auto_add: false` the cards do not join the canvas, so a page holds none. The cards of a question asked about one card land after that card's row. When rows stand below it, a page holds none, since they would push them down.

`event-25-activity-step-expected-cards.json` shows the frame.

## The session's title

The harness names a session from the user's own questions, so a page can show a short title in place of the first question.

- `session.title` carries `title`, one line of 1 to 80 characters. A turn sends it at most once, at any time before the frame that ends the stream, often between two unrelated frames. It comes on the turn's `/turn` stream, or on the `/interrupt` or `/resume` stream that carries on a turn whose title had not come. It belongs to no step and no message.
- Only a client that lists `"session_title"` in `client_features` is sent the frame and the state read's `title`. For any other the harness writes no title.
- The first turn with a message the user wrote gets a title about a second after it starts. A later turn gets a new one only when the user has moved to a topic the title does not cover, or when the title names no measure, such as "Data on Kenya". A question that insults or demeans people, small talk or an order to the assistant names no session, and neither does a question whose title fails its check or whose request Gemini blocks. A conversation's first turn then sends `New session`, and a later turn sends nothing. A session with no title, or with that one, is named by the next question that can name it. A chip (`apply_choice`), a card change and a card edit send none, and an answer to a question or a plan card is not read for one.
- The title is written from the turn's opening message and the newest ten opening messages before it that passed the check (`ConversationState.title_questions`).
- `authored` on a `turn.request` says what the user typed when `message` opens with a recap of an earlier conversation, as on the first turn of a fork. It is `{message, earlier}`, this turn's question and the questions typed in that conversation, oldest first. The title is written from `authored`, the newest ten of `earlier` included, and the rest of the turn reads `message`. A first turn that carries it sends no `New session`. It cannot come with `apply_choice`, `apply_unit` or `apply_change`, and an Edit Card turn ignores it.
- Nothing in the turn waits for the title (`harness.studio.session_title`). A stream that ends before the title is ready carries none, and neither does one whose checks or model call fail. The session then keeps the title it has, and the turn's next stream, or else the next turn, tries again.
- The write that closes the stream stores the title, whether the turn is done, paused, failed, stopped or left by its client. A closing write that fails, or a segment that lost its lease, stores none, though the frame went out, and a turn carried on after that can send another.
- `GET /api/studio/state` answers the stored title as `title`. While a turn runs that is the title from before the stream opened, or none on a first turn, so a page keeps the one the frame gave it until the stream ends.
- The harness knows only the titles it wrote. A page that lets the user name the session ignores the frame and the state read's `title` once they have.

`request-24-turn-authored.json` shows `authored`. `event-26-session-title.json` shows the frame.

## Sample fixture values

Fixture values that are samples:

- The fixtures' `interrupt_id: "approve"` literal is a sample value (see "`interrupt_id` is opaque").
- Forward-dated catalogue versions in fixtures (e.g. `2026.10.0`) are
  sample values.
- Fixture tool names (e.g. `datasets.get`) are samples. `search` and
  `fetch` are the values of `tool` in `activity.step` a page may match on
  (see "The cards a turn is likely to draw"). Any other is
  a display string.
- The `component.created` fixture's `fact_summary.series[].change`
  arithmetic is a sample value.
- The `component.created` fixture's `payload` holds only `schema_version` and the component's `type` and `title`. A served `payload` is the full resolved revision.

## Known gaps (upstream, named)

- **Some searches refuse** with `capability_unavailable` ("identity does
  not reproduce spec_id"), an upstream/spec-kit identity gap on specific
  spec ids (not arity-dependent), reported to ONE. The search step fails
  with the refusal's own detail and the agent answers without that data.

## Reference implementation and fixtures

- Models (enforced): `services/harness/src/harness/wire/` (`frames.py` for frames, `requests.py` for requests, `seed.py`, `units.py` and `cards.py` for their shapes, `base.py` for the error grammar)
- Server: `services/harness/src/harness/studio/`, behind `POST /api/studio/*` on the harness app:
  `routes/` (one module per route), `runner.py` (the turn runner), `stream/` (the SSE stream),
  `translate/` (frames from the turn's events) and `edit/` (card changes); the stored
  conversation is `services/harness/src/harness/turn/conversation/store/`
- Static fixtures (one per frame/request):
  `services/harness/tests/wire_fixtures/studio/`
- To run a conversation yourself:
  `just studio-live` (it runs the harness on the local Postgres `just pg-up`
  starts, unless `.env` sets `DATABASE_URL`) and any SSE client that follows the resume protocol
  above; `just ask "<question>"` drives one turn from the shell
