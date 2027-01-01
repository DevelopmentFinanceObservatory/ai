# Studio wire contract v1

The interface between the DFO harness in this repository and the website's Studio, a chat with a canvas of cards. The models in `services/harness/src/harness/wire/` state the shape of every request, frame and answer, and the server validates against them. This page states the rules a client follows that the shapes do not show. `services/harness/tests/wire_fixtures/studio/` has an example of each request and frame.

A **conversation** is one chat with its one canvas. A **turn** is one user message, or one change the user makes to a card, and the response to it. A **segment** is the part of a turn that one stream sends. A **frame** is one JSON object on a stream. The **composition** is the list of cards on the canvas, and its **manifest** is the composition as the server states it.

## Decisions

- **A pause ends the stream.** A person can take minutes to approve a plan, and an idle stream through the website's proxy and Cloud Run is fragile. So the answer to a pause opens a new stream.
- **The server owns the canvas.** The page draws each manifest it receives, so a tab, a turn and a canvas edit cannot disagree about which cards are there.
- **The server writes the words.** Plan sentences, refusal reasons and step labels are composed in the harness, so the plan card and the assistant's message say the same thing.
- **A turn runs only while a client reads its stream.** When the client leaves, the turn stops where it is and stays open for a page to carry on.

## Versions and unknown members

The contract is frozen at `schema_version` 1, which every request body states. A change that breaks an existing shape raises the version and comes with a migration note. An added member leaves the version as it is.

- **The client ignores what it does not know**: a member of a frame or an answer, and an entry of a list whose `type` it does not recognise. It draws a card of an unknown `type` as an unsupported block. `ComponentType` is closed in version 1, so a new card type comes with a new version.
- **The server refuses what it does not know.** A request with a member the models do not name gets a 422. The exceptions are values: an unknown `client_features` entry and an unknown `prompt_source` are ignored.
- **So the harness deploys first.** A page sends a new request member only once every harness it can reach accepts it.
- **A member with no value is left out.** Two members of `component.revised` give absence and emptiness different meanings (see [A card's offers, warnings and description](#a-cards-offers-warnings-and-description)).
- A snapshot the page stored earlier can lack members added since, such as `choice_id`, `step_ids` and the step `id` of a `plan.approved`. Read it without them.

## Authentication between the services

The browser calls the website's proxy, and the proxy calls the harness. Every `/api/studio/*` request needs `Authorization: Bearer <token>`, and one without it gets a 401. The proxy adds the token, which must never reach the browser.

- The token is one secret that every user of the website shares. It admits the website, which decides who may open a conversation. When `STUDIO_API_TOKEN` is set on the harness, the token must equal it. When it is unset, any token that is not empty is accepted, so set it on every deployment.
- The harness cannot tell one user from another. The website decides who may reach a conversation, and checks it before it forwards a call.
- The harness keys each conversation on a hash of the token together with `conversation_id`. A changed token therefore finds none of the conversations stored under the old one.
- The client makes a new `conversation_id` for each conversation and sends it with every request, in the body or, on a GET, in the query.
- The harness sends no CORS headers in production. For local work, `STUDIO_CORS_ORIGINS` lists the browser origins it answers, separated by commas.

The proxy can also name who asks, in `x-dfo-account`, `x-dfo-caller`, `x-dfo-visitor-token` and `x-dfo-studio-address`, on `/turn`, `/interrupt` and `/resume`. The harness believes these headers only when `STUDIO_API_TOKEN` is set, since the token is what vouches for the proxy. dfo-apis counts a turn's calls under the allowance of the caller named in `x-dfo-caller`. The [harness README](../services/harness/README.md#who-asked) gives their forms.

## Routes

| Route                          | Answers                                                         | Largest body    |
| ------------------------------ | --------------------------------------------------------------- | --------------- |
| `POST /api/studio/turn`        | a stream: starts a turn                                         | 6,356,992 bytes |
| `POST /api/studio/interrupt`   | a stream: answers a pause and continues the turn                | 641,536 bytes   |
| `POST /api/studio/resume`      | a stream: continues a turn whose client left                    | 4,096 bytes     |
| `POST /api/studio/cancel`      | 204, or 200 when the Stop named another turn                    | 4,096 bytes     |
| `POST /api/studio/composition` | the manifest after the edit                                     | 1,048,576 bytes |
| `GET /api/studio/state`        | the conversation as stored                                      |                 |
| `GET /api/studio/places`       | the places a card can change to                                 |                 |
| `POST /api/studio/erase`       | what was erased. Only for the website's server, never a browser | 262,144 bytes   |

A longer body gets a 413 `resource_exhausted` before it is parsed.

## Streams

`/turn`, `/interrupt` and `/resume` answer with Server-Sent Events. Each `data:` line is one frame, and its `event` names the frame's type. A line that starts with `:` is a heartbeat, sent about every 5 seconds while nothing else is. It has no `seq`. A page can read it as the sign that a quiet stream is still open.

Every stream names its turn in the `x-dfo-turn-index` response header, counted from 1. This is the index that a state read gives the turn. Key each prompt and reply on it, and do not count turns in the page. A refused request has no such header.

### How a stream ends

A stream has exactly one ending frame, and it is the last:

- `done`: the turn is complete.
- `plan.proposed` or `elicitation.request`: the turn is paused and waits for an answer on `/interrupt`.
- `error`: the stream failed. No `done` follows.

The server saves the conversation and releases it before it sends a `done` or a pause. If that save fails, an `error` with `transient_unavailable` comes in the frame's place. So a `done` or a pause that the page sees always matches the stored conversation, and a request sent after it does not meet the stream that just ended.

A stream that stops with no ending frame has dropped. Read the state and act on it, as [Reopening a conversation](#reopening-a-conversation) says.

### Sequence numbers

`seq` rises within a turn and orders its frames. A new turn starts at 0. Each later stream of the turn starts in a new block of 1,048,576 numbers, past every number an earlier stream could have sent, so a `seq` never repeats in a turn. Gaps are normal. Use `seq` only for order.

### One stream at a time

A conversation runs one stream at a time, on any server instance. The stream's owner renews a lease on the conversation every 5 seconds, and the lease lapses 45 seconds after the last renewal. A `/turn`, `/interrupt` or `/resume` sent while the lease is live gets a 409 `transient_unavailable` with `retry_after_seconds`. Wait that long and send it again, or stop the running turn.

`/composition`, `/state` and `/places` take no lease and answer while a turn streams. `/cancel` reaches a stream on any instance.

A stream whose instance lost the lease ends on `transient_unavailable`. Another instance then has the conversation, so read the state.

### When the client leaves

Closing the connection stops the work once the server notices, and leaves the turn open at the step it was running. A proxy can hide a closed connection, so use `/cancel` for a Stop button. One of these carries the turn on:

- `/resume`, with no answer.
- The same `/interrupt` body again, when the turn was carrying out that answer.

A new `/turn` closes the open turn as `abandoned` instead. It finishes a calculation that turn left running and lists its results. Only a Stop ends the calculation.

## Starting a turn

A `turn.request` has exactly one of `message`, `apply_choice`, `apply_unit` and `apply_change`. The last three are changes that the user makes with a control. None of them goes with `authored`, `seed_spec` or `component_ref`. A `message` to an unknown `conversation_id` starts the conversation. A request that refers to something the conversation should have, a card or a chip, gets a 404 `not_found` with `pointer` `/conversation_id`.

A new `/turn` on a paused conversation abandons the pause.

### Naming the turn it follows

Set `after_turn` when the page sends a question by itself, as it does with a closed turn's `new_question`. It is the index of the turn the request follows, 0 before the first. Two tabs can send the same question, and the server begins at most one turn for it. The other gets a 409 `edit_conflict` with `constraint_id` `turn_moved` and `pointer` `/after_turn`, and nothing is begun or written. Read the state, show the turns the page lacks, and do not send the question again.

While another stream runs, the answer is the busy 409 `transient_unavailable` instead. Wait and send again. If another page's turn began, that retry gets `turn_moved`.

### What the page can render

`client_features` lists what the page can show: `unit_question`, `multi_select` and `session_title`. Send the whole list on every `turn.request` and `interrupt.response`, with at most 16 entries. The conversation keeps the latest list it was sent, and a request without the member leaves it as it was. A new conversation starts with none.

Without `unit_question`, a unit question arrives as a `single_select` of whole units, with no free text. Without `multi_select`, a question that takes several answers arrives as a `single_select` with the same options. Without `session_title`, the server writes no title. A question keeps the form it was sent in, and its answer is checked against that form, whatever the answering request lists.

### Questions the page filled in

`prompt_source` marks a `message` that the page filled in for the user: `example` for a landing example, `availability` for the button that asks what data there is, and `search_example` for an example handed over from Search. Send it only on the turn whose text came from that click. It keeps such questions apart in the usage figures.

`authored` goes with a `message` that opens with a recap of an earlier conversation, as the first turn of a fork does. `message` in it is what the user typed now, and `earlier` lists the questions they typed before, oldest first, without the assistant's replies. The session's title is written from it, and the rest of the turn reads the outer `message`.

### Questions about one card

`component_ref` ties a message to a card.

- `follow_up` runs a normal turn with the card in view. The agent reads the card's latest revision. A card this conversation never had gets a 404 `not_found` with `pointer` `/component_ref/component_id`. So does any card sent with `authored` to a new conversation. Send the message again without the card. A card in a copy of someone else's conversation is such a card.
- `edit` changes the card as the message says, with no search and no plan. A control such as a chart-type switch can send a fixed message, for example "turn it into a bar chart". It cannot go with `seed_spec`.

An edit ends in one of three ways:

- `component.revised`, for a new title or a new selection of its data. The `component_id` stays and the revision rises.
- `component.created`, for a new type or window, which the platform cannot revise. The new card names the old one in `replaces` (see [A card that replaces another](#a-card-that-replaces-another)).
- a `message.complete` with no card, when the edit is impossible.

`composition.updated` follows only when the card was on the canvas.

### Datasets from Search

`seed_spec` is how a "... in Studio" action on the Search page hands over its results, one seed for each definite part, 1 to 6 in all. A seed is the `dataset` of a `/v2` part and its `steps`, copied as they are, with the members that `harness.wire.seed.SeedStep` names and no others. The harness reads every fact about the dataset from the Search API by its id, so the page sends nothing else.

An older Search page sends the version 1 form, `{spec, operations}`. The harness imports that dataset into its `/v2` form. It also accepts one `{spec_id, content_version}` object, which seeds nothing. The turn then runs from the question and shows a failed step.

The whole request gets a 422 when the list is empty, has more than six items, has an item that is not an object, or comes with an `edit`. Otherwise one bad seed fails alone, in a failed `activity.step` whose `step_id` is `seed-<n>`, counted from 0. A seed fails when it is in neither form, repeats an earlier seed's dataset, names a dataset Search refuses or describes as another, or cannot be looked up now. The step's `detail` says so to the user. The frame has no code for it. The turn goes on with the other seeds, or from the question when none is left.

On the `download` surface the agent fetches one dataset and plans nothing.

### Cards that stay off the canvas

With `auto_add` false, a turn's cards arrive as `component.created` and do not join the canvas. The page adds one later with an `add` operation on `/composition`.

## Pauses and answers

A turn can pause more than once. The agent asks the user at most twice in a turn, one to three questions each time. A plan can be amended or switched any number of times. Nothing is calculated during a pause.

Answer with `interrupt.response`, and copy `interrupt_id` from the frame that paused. It is opaque and new for each pause. The answer opens a new stream of the same turn.

### Sending an answer again

The server stores the answer before it resumes the turn. So when the page gets no response, it sends the identical body again:

- While the first attempt's stream still runs, the retry gets a 409 `transient_unavailable`. Wait and send it again.
- Once that stream is gone, the retry resumes the turn on a new stream.
- If the turn has paused again since, the retry's stream sends the later pause, with that pause's `interrupt_id`, and runs nothing twice.
- A different answer to the same pause gets a 409 `edit_conflict`, or a 404 `not_found` once the turn has paused on a later question. Read the state.

An approval is recorded once for each pause, however often it is sent.

### Answering questions

One `answer` carries `answers`, with every question id of the frame exactly once. Option ids belong to their question, so two questions can both offer `o1`.

- `single_select` takes one `option`, or `text` when the question sets `allow_free_text`.
- `multi_select` takes `options`, at least one and none twice, or `text`. A single `option` is refused.
- `unit` takes a `unit` inside the question's offer. Base years come in spans, and a year between two spans is refused.
- `text` takes `text`.
- A question with `skippable` also takes `skipped`. It leaves that choice to the agent, and the turn still resumes. A skipped unit question goes on with the unit its offer starts on.

When the frame itself sets `skippable`, `decision: "skip"` dismisses the whole pause. It ends the turn when the agent asked. When the planner asked, the planner goes on without a pick. Lone questions set the flag on the frame, and several questions set it on each question. Show `recommended` on its option, with the question's `rationale`.

An answer the pause does not accept gets a 422 `binding_invalid`. A `text` answer or an amendment is at most 16,000 characters. A longer one gets a 422 in FastAPI's form, with type `string_too_long`, so cap the composer there.

### Answering a plan

Nothing is calculated until the user approves, though the plan's data may already be loading. The choices are:

- **`approve`** runs the plan. Send `plan_revision` with it, the card's `revision`. Without it the server approves whatever plan is paused, so an approval from an out-of-date card cannot be caught. `plan.approved` comes before the first frame of the run.
- **`amend`** sends the user's words in `payload`. The stream sends `plan.versioned`, then a new `plan.proposed` to answer.
- **`switch`** moves one choice of the card to another of its options. It approves nothing.
- **`reject`** ends the turn with `message.complete` and `done`. Nothing was calculated.

A `switch` or an `approve` that names a revision other than the paused plan's gets a 409 with `constraint_id` `plan_revision_stale`. So does one sent to a card that a later card replaced. The body has `current_plan`, the `plan.proposed` frame that now waits. Replace the card with it, show `detail`, and let the user answer again. Leave that frame's `seq` out of the page's ordering. `current_plan` is absent only for a pause stored before the server kept cards.

### Reading the plan card

- Draw the card from each `plan.proposed`, and do not compare `version` numbers. A plan that the server could not read is drafted again from `version` 1, which can be lower than the one it replaces. The stream first says so in a message, then sends `plan.versioned` and `plan.proposed`. When no plan can be drafted, it ends with `message.complete` and `done`.
- `plan.versioned` names the card it replaces in `supersedes`. A card with `new_plan` starts a new plan in the same turn, with no `plan.versioned` before it. Drop the choice labels kept from the earlier plan.
- `revision` is the key of an approval. `version` is only for a badge.
- `plan.approved` can arrive more than once. A retried approval and a `/resume` send it again at the start of the stream, since the page may have missed it. Key it by turn and `revision`, ignore one the page has, and attach it to the message that stream produces.
- Show `sentence`, `summary`, `label` and `reason` as they are. Show `caveats` before the user can approve, and again with the approved plan.
- `asks` lists what the user asked for. Each is answered by the steps in `answered_by`, or `declined` with a reason. One with both is answered in part, and `not_computed` names the missing part.
- Step ids repeat between plans. Name a step by `plan_version_id` and its id together. `activity.step` lines, cards (`created_from`) and stored cards carry both or neither. A card has neither when no single plan step produced it, for example one drawn on data the agent fetched again.
- `step_ids` of a decision are the steps it affects, and `kind` is what it settles. A decision for the whole plan names every step.

### Switching a choice

A decision with a `choice_id` can be switched, to an option that is `available` or `partial` and is not the active one. Show an `unavailable` option as disabled, with its `reason`. The server lists `switch` in `actions` only when some decision has such an option. Any other target gets a 422 `constraint_violation` with `constraint_id` `switch_option_unavailable` and a `detail` to show.

Send `choice_id`, `option_id` and `plan_revision`. A `choice_id` stays the same on every plan of the conversation:

| `choice_id`                    | The row                                                          |
| ------------------------------ | ---------------------------------------------------------------- |
| `<requirement id>:<axis>`      | a scope choice                                                   |
| `<requirement id>:count`       | how a flow is counted, such as gross or net disbursements        |
| `decision/<slot>`              | a decision of the planner                                        |
| `decision/user_unit_<spec_id>` | the unit the user chose, with the units it can move to in `unit` |

On a unit row, show a unit picker if the page has one, and otherwise the row's `options`. To name any unit of the offer, send it in `unit`, and name the same unit in `option_id`, as `<currency>-current` or `<currency>-constant-<base year>`.

The new stream sends `plan.versioned` and `plan.proposed`. `moved` lists every other choice that the switch moved, with the reason.

When the switch does not apply, the same plan comes back under a new `interrupt_id`, with `switch_failed`. Show its `reason` on the row, and offer the same switch again only when `retryable` is true. A switch the user stopped comes back in the same way with `code` `switch_cancelled`. The user asked for that, so show the reason as a quiet note and not as an error.

### A new question typed on a plan

A user can type a new question into the plan's revise box, which the page sends as an `amend`. The planner decides which it is. For a new question the turn ends with the plan set aside: a `message.complete` says so, and `done` has the user's words in `new_question`. Close the card and send `new_question` as the next `/turn`, with `after_turn` set to the turn that just closed. It is a turn like any other and is metered as one. A late answer to the closed card gets a 404.

A page that lost the stream finds the same `new_question` on the closed turn in a state read. Send it only when the page has no later turn.

## Stopping a turn

`/cancel` stops the running stream, on any instance, within about 5 seconds, and closes a paused or left turn. It also ends the turn's calculations. It can be sent any number of times, and an idle or unknown conversation answers 204. A 503 `transient_unavailable` means that the turn is starting or ending, so send it again after `retry_after_seconds`.

Keep reading the stream after the call. It ends on an `error` whose code is `cancelled`, with no pause before it. A stream that is running a plan switch is different: the Stop ends the switch, and the stream ends on the unchanged plan, as above. A second `/cancel` ends the turn.

Name the turn in `turn_index`, from the stream's `x-dfo-turn-index` header, so that a Stop cannot reach a later turn that another tab began:

- When that turn is the latest, the answer is 204.
- When another turn is the latest, the answer is 200 with `{"code": "turn_moved", "turn_index": <latest>}`, and nothing is stopped. The page's turn has already ended.

Drop the index when the page sends a new `/turn`, since the header of the new stream is not there yet. A Stop in that window goes without `turn_index` and stops whatever turn runs. It can arrive before the new turn exists and answer 204 without stopping it, so send it again with the index once the header arrives.

A harness older than `turn_index` answers 422. Send the Stop again without it.

## Reopening a conversation

`GET /api/studio/state?conversation_id=<id>&since=<n>` answers the conversation as stored. `since` is the last turn the page has, 0 for none. Without it no closed turns are listed.

Each read lists at most 3 closed turns, oldest first. Read again with `since` set to the last `turn_index` until the page has `closed_total` of them. Then act on `turn`:

| `turn.status`         | `lease_live` | What the page does                                                                                                                |
| --------------------- | ------------ | --------------------------------------------------------------------------------------------------------------------------------- |
| `running`             | `true`       | Another stream has the turn. Read again after `retry_after_seconds`, until this changes.                                          |
| `running`             | `false`      | Send `/resume` with `turn.index`.                                                                                                 |
| `paused`              | `false`      | Feed the frames in `pause` to the handlers of live frames, and answer on `/interrupt`.                                            |
| any other, all closed | `false`      | Add the turns the page lacks. If the last one has a `new_question` and no turn follows it, send that question, with `after_turn`. |

`running` with no lease also covers an answer that was stored and not yet taken, and a pause that was not stored in full. `/resume` takes the answer or sends the pause again.

A turn can show an `error` on its stream and still read as `running` with no lease. The write that would have closed it failed, and the server cannot tell that from an instance that died. Follow the read and resume the turn.

What the read gives:

- `user_message` has a `(then: ...)` line for each amendment or answer. `reply` is the text of `message.complete`, or empty.
- A closed turn lists its cards at their latest revision, so a card that a later turn revised shows that revision. They have no `payload` or `provenance`. Read those from the presentation platform by `component_id`.
- `approved` has each plan the turn approved. Attach the ones the page lacks.
- `card_change` marks a turn that changed a card in place. Rebuild it as a change on that card. Its `reply` or `error` says how it ended.
- `error` is the code of a turn that did not end cleanly: `cancelled` for a Stop, `abandoned` for a turn that a newer one replaced, or another code for a failure.

An unknown conversation gets a 404 `not_found` with `pointer` `/conversation_id`.

### Resuming

`/resume` runs the step the turn stopped in again from its start. No `activity.step` lines come for the steps before it. The stream opens with the `plan.approved` of each plan the turn approved, then goes on and ends as any stream does.

| Case                                                          | Answer                                                        |
| ------------------------------------------------------------- | ------------------------------------------------------------- |
| a stream has the turn                                         | 409 `transient_unavailable`, with `retry_after_seconds`       |
| the turn is closed, is not the latest, or waits for an answer | 409 `edit_conflict`, `pointer` `/turn_index`. Read the state. |
| a Stop is waiting for the turn                                | the turn closes as `cancelled`, then the same 409             |
| the conversation is unknown                                   | 404 `not_found`                                               |

### Conversations from before `/v2` datasets

The first request on such a conversation, a read included, converts its records to `/v2` datasets, and every later answer names the `/v2` ids. A turn left open on an old dataset closes as `abandoned`, so the user asks again.

- 503 `transient_unavailable`, `constraint_id` `conversation_converting`: the conversion cannot finish yet. Nothing was changed. Send the same request again after `retry_after_seconds`.
- 503 `capability_unavailable`, `constraint_id` `conversation_unconvertible`: it never will. Start a new conversation.
- 422 `constraint_violation`, `constraint_id` `dataset_history_only`: the chip or card change names a dataset that could not be imported. Its old replies stay, and the user has to search for the data again.

## Messages and activity

`message.delta` adds to the message. `message.complete` has the full text and replaces the deltas. It can be empty when the cards are the answer, and a card change that lands sends none. The text is GitHub-flavoured Markdown. Render it with a renderer that sanitises it.

`activity.step` is the only progress the server reports:

- Match a step's later frames by `step_id`, which is unique in the turn. Steps can run at the same time, so position tells nothing.
- A step with no `tool` is a status line, such as "Reading your question". Show the label of the latest step that is still `running`. Keep the line's first label, and show a later `detail` as its summary.
- A running `detail` is at most 110 characters and starts with its point, so the page can cut it.
- A `failed` step does not end the turn. A `complete` frame can follow on the same `step_id` when a later try works.
- Treat `tool` as a label to show. `search` and `fetch` are the only values a page may match on.

`suggestions` holds two kinds of chip, or none. A chip with a `prompt` sends that text as the next message. A chip with `kind` `apply_choice` counts the last answer in another way.

### Clicking an `apply_choice` chip

Send `apply_choice` with the chip's `choice_id`, `option_id`, `turn` and `spec_id` copied. Show chips only under the latest answer. A `choice_id` that ends in `:count` switches how a flow is counted, and any other moves a scope choice. Both are sent in the same way.

A chip that no longer applies gets a 422 `constraint_violation` with `pointer` `/apply_choice` and a `detail` to show: `scope_choice_stale` when a later turn has answered or the data has been counted again since, and `switch_option_unavailable` when the option cannot be served.

### The session's title

`session.title` comes at most once in a turn, between any two frames, and only for a client that lists `session_title`. Show it in place of the first question, and replace an earlier title with it. Many turns send none.

`New session` means that no question has named the session yet. A later one can. During a stream, a state read's `title` is the one from before that stream, so keep the title the frame gave. The harness knows only the titles it wrote. Once the user has named the session, ignore both.

## Cards

Pass `payload` to the renderer as it is. It is the platform's resolved revision, which dfo-spec-kit's `envelope.schema.json` defines, with every drawn point in it, so no second request is needed to draw the card. `payload.provenance` is the authority for the card's sources. A date in `freshness` that is not known is an empty string. This contract does not restate `payload`, `description` or a unit object. Read the members the page knows, and ignore the rest.

`fact_summary` has the headline figures and the attribution, and the numbers in the assistant's message come from it. Its `period_*` and `latest_periods` members are on live frames only. For a stored card, the platform's component read has them.

A `component.revised` without `payload` changes only presentation. Keep the payload the page has and apply `changed`.

To offer the data behind a card, take `spec_id` and `content_version` from `payload.provenance.inputs[0]` and read `/v2/datasets/{spec_id}/versions/{content_version}/data?format=parquet` in apis. A note has no input. Follow the redirect at once, since the signed link lasts five minutes. The file can have more rows than the card draws. On an older card, an id that starts with `ops_` is a calculation. It answers 308 to its `/v2` dataset, which names a latest version to read, or 404 when it has none.

### A card that replaces another

A card cannot always be revised in place. A `component.created` with `replaces` is the same card to the user, under a new `component_id`. Put it in the old card's slot and move everything the page keeps for the old id, such as its place, size, pin and note, to the new one. In the manifest the new block keeps the old one's `pinned`, and its `meta` apart from the words the change makes wrong. The frame comes only after that swap is saved.

### A card's offers, warnings and description

A card says what the user can change on it with no question to the assistant: `unit_change` for its unit, and `card_changes` for its years (`window`) and places. An absent member means that the card cannot change in that way. A state read gives the offers the card has now, and only while it is on the canvas. Always read the next offer from the newest card.

On `component.revised`:

- `card_changes` absent: keep the offers of years and places. `null`: the card offers neither. Otherwise: replace them. The unit offer stays as it is.
- `warnings`: replace the card's warnings. Absent means none.
- `description`: replace the card's description. Absent means none. This holds also when `payload` is absent. A state read never has it.

### Changing a unit, years or places

Send `apply_unit` or `apply_change` with the card's `component_id` and the `spec_id` from its offer.

- A unit has a `base_year` exactly when its prices are `constant`, and the year must lie in one of the currency's spans. `turn` in `apply_unit` decides nothing, so a card from any earlier turn can change.
- Years must lie in `first_year` to `last_year` and must not all be in `missing_years`. For a card with `single`, send one year as both bounds.
- A change of places replaces that role's places and keeps the other roles'. Send at most `max`, and only one when `multiple` is false. Use `label` for the picker's heading where the data gives one, and the page's word otherwise.

When the user opens the picker, `GET /api/studio/places?conversation_id=...&component_id=...&role=...` lists the places with data in the years the card shows, up to 300, in label order. `truncated` says there were more. Show the `label` and send the `id`. The first read can take over a second, and a repeat within a minute is immediate.

A change that cannot apply is refused before the stream starts, with a `detail` written for the user. Leave the card and its controls as they were.

| Answer                                                   | When                                                                                                      |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| 422 `scope_choice_stale`                                 | the card left the canvas or reads another `spec_id`. On `/places`, also when it offers no change.         |
| 422 `unit_not_offered`                                   | the unit is outside the offer or already shown                                                            |
| 422 `change_not_offered`                                 | the years, places or role are outside the offer or already shown, or Search cannot list the role's places |
| 422 `change_no_data`                                     | the data has no figures for any of the years                                                              |
| 503 `transient_unavailable`, `place_options_unavailable` | Search's list of places could not be read in time. Retry after `retry_after_seconds`.                     |
| 503 `capability_unavailable`                             | apis serves no list of places. Cards then offer no places for a minute.                                   |

The 422s have the code `constraint_violation` and the value above in `constraint_id`.

Otherwise the change runs with no model call. The stream sends steps, the redrawn card with `replaces` and fresh offers, `composition.updated`, `suggestions` and `done`, and no message. Changes add up: a change of years keeps the unit and the places, and so on.

- A change turn that ends with a message was not carried out, and the message is the reason. Show it on the card, which keeps its slot and its offers. No other code marks the failure.
- Take the title from the new card. A title the page overrides moves with the card.
- A change of years or places drops the block's `subtitle` and `description`, and any axis label that names an old year or place. A unit change rewrites the old unit's name in them.
- A unit change takes the card out of a `comparison` layout hint, which aligns units. A change of years or places keeps it there.
- The change counts as a turn, but it answers no question. Do not hide earlier cards because of it.

## The canvas

Draw every manifest: those in `composition.updated` and `done`, in a `/composition` answer, and in a state read. Drop one whose `revision` is not newer than the last one drawn. Blocks are in the order the cards joined, with any `reorder` applied. `meta` belongs to the page: the server stores it and never reads `style`.

`/composition` edits the canvas, also while a turn streams, and both writers' changes are kept.

- `expected_revision` guards against a lost edit. A stale one gets a 409 `edit_conflict`. Draw the current manifest and try again.
- Operations apply all together or not at all.
- An edit that changes nothing answers the current manifest at the same revision. Adding a card that is already there is such an edit.
- Leave `composition_id` out to edit the current canvas. On a conversation with no canvas, a request with only `add` operations creates one. Any other gets a 404.
- `add` takes any card this conversation has streamed. A removed card stays readable and can be added again.

### Cards on their way

The `running` line of a drawing step can list `coming`, the cards it may draw. Draw a placeholder for each, of its `type` and `title`, and put the card whose `created_from.placeholder_id` names it in its place. The type will not change. The title can, and fewer cards can land. Drop a placeholder when its line closes, or when the stream ends or drops. No frame withdraws one, and a resumed turn sends new ones.

Before that, the turn's first status line can carry `expected_cards`, a guess at the types to come, on a second `running` frame. A turn may draw other cards, or none, so a page that holds places for them follows these rules:

- Keep no place when the turn has `auto_add` false, or for a question about one card when rows stand below that card's row, since its cards land there and would push them down. Other turns' cards land in a new last row.
- Keep them after the line closes. Drop them at the first `coming`, whose cards take their places in order, at the first `component.created`, or when the stream ends or drops.
- The turn's opening tells whether the agent is getting data. It is every `running` line with a `tool` that arrives before the first of those lines closes. If one is `search` or `fetch`, the page may move the view to the places. If one closes and none was, drop the places for the rest of the turn. A line without `tool`, or one sent only as `complete` or `failed`, does not count.
- After a conversation's first turn, the page may instead wait until the first `search` or `fetch`. A turn that runs neither is mostly about the cards already there.

### Holding a removal

The assistant can remove cards when the user asks, so a manifest can shrink or be empty. By default the `composition.updated` comes at once. When a turn removes cards to draw others, that leaves the canvas blank in between.

With `hold_removals` true, the stream holds the update until the first of these: just after a line that announces cards in `coming`, just before the next card that lands, or just before the ending frame, whatever that is. Several removals become one update. It applies to one stream, so send it on each `/turn`, `/interrupt` and `/resume`.

Without it, one removal can go unreported: when the stream ends before the server has read the removal's result. The turn's next stream can report it. If none does, the page learns of it from the next `done` or state read.

## Errors

A refusal from a Studio route is a `ToolError`, and so is the `error` of an `error` frame. Act on `error`, `retry`, `constraint_id` and `pointer`. `detail` and `fix` are text, and their words can change. Two kinds of answer have FastAPI's form: `{"detail": "..."}` for a 401 and for the refusals of `/erase`, and `{"detail": [...]}` for a 422 on a body that does not match the models.

| `retry`              | What the client does                                      |
| -------------------- | --------------------------------------------------------- |
| `correct_and_retry`  | Change the request as `fix` says. The same one will fail. |
| `refresh_then_retry` | Read the state first. The page is out of date.            |
| `retry_after_delay`  | Send it again after `retry_after_seconds`.                |
| `do_not_retry`       | Offer no retry.                                           |

Offer the user a retry button only for `retry_after_delay`.

The codes are closed in version 1. The platform has more codes than the contract. One that the contract lacks becomes `transient_unavailable` when a retry can help and `capability_unavailable` otherwise, with the reason in `detail`.

A failure of one step is a `failed` `activity.step`, and the turn goes on. An `error` frame ends the stream. `done` has the turn's `trace_id`, and the `detail` of a server fault names it. Show it, so that a user can report it.

## Erasing conversations

`POST /api/studio/erase` erases every copy the harness has of up to 100 conversations, for good. The website's server sends it for conversations whose account or saved copy was deleted. The proxy must never forward it from a browser, since every user shares the token.

Each conversation comes back in one list: `erased`, `absent` when nothing is stored under the id, or `busy` when a turn is running. A busy one is left whole, so send it again later. With `dry_run` true nothing is erased, and `erased` lists what would be. A request can be repeated, and one that failed part way is sent again whole.

The server refuses with 403 when `STUDIO_API_TOKEN` is unset, since any caller could then erase. It answers 503 while the archived ADK tables are restored, because an import could bring a conversation back from them.

The conversation's cards stay in dfo-apis, where a share or a page can still show them, and its traces stay in Langfuse.

## Trying it

`just studio-live` starts a harness on port 8080 against the real model. It needs `GOOGLE_API_KEY` in `.env` and a reachable apis, and every turn costs model spend. It uses a local Postgres in Docker unless `.env` sets `DATABASE_URL`. With `STUDIO_API_TOKEN` unset, any token works:

```sh
curl -N -X POST http://localhost:8080/api/studio/turn \
  -H 'Authorization: Bearer dev' -H 'Content-Type: application/json' \
  -d '{"kind": "turn.request", "schema_version": 1, "conversation_id": "conv_1", "message": "life expectancy in Kenya"}'
```

`just ask "<question>"` drives one turn from the shell. "Give me a comprehensive overview of health spending in Kenya" leads to a plan card.
