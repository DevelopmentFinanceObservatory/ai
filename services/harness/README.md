# harness

`harness` runs the agent behind DFO Studio. It serves the Studio wire contract over SSE, runs data-mcp, analysis-mcp and presentation-mcp in its process, serves them to outside MCP clients at `/mcp/`, and stores conversations in Postgres.

The code is in `src/harness`. The protocol is in [docs/studio-contract-v1.md](../../docs/studio-contract-v1.md) and the wider design in [docs/architecture.md](../../docs/architecture.md). The [orchestrator](src/harness/agents/orchestrator/README.md), the [planner](src/harness/agents/planner/README.md) and the [pipeline](src/harness/pipeline/README.md) have READMEs of their own.

## Decisions

### Turns and streams

- **Code decides the route and the model decides the content.** The turn graph (`harness.graph`) does routing, approval, retries and execution. The orchestrator asks for one action at a time, and every calculation goes through a plan that the user approves.
- **One task owns each stream.** No request can cancel the owner, so a client that leaves never cuts a write. The turn stays as its cursor was last written, for `/resume` or another request to continue.
- **The closing write comes before the ending frame.** A frame that says "paused" or "done" therefore matches the stored conversation, and the lease is already clear when the client replies. If the write fails, the stream ends on a retryable `transient_unavailable` instead.
- **A lease on the conversation's row allows one stream at a time, on any instance.** It lasts 45 s on the database's clock, so instances whose clocks differ agree when it ends. Every write of the stream is fenced on it. A presentation-platform write already in flight can still land after the lease is lost, which leaves an orphaned component.
- **A stream reserves a block of 2^20 frame numbers when it starts.** A stream that resumes after a crash then never repeats a `seq`. Gaps in `seq` are normal.
- **A card is edited with its write token.** The platform returns the token on create and the conversation stores it, so any instance can revise the card. A card with no stored token is created again in its slot.
- **Injected dependencies are async.** The MCP servers run on the turn's event loop, and a sync call would block them.

### What the models see

- **Models read digests, and rows stay in the frame store.** Code reads the structured answer of each tool and gives the model a summary. This keeps context small and stops a model from calculating from rows.
- **Text that changes from turn to turn comes after the instruction.** Gemini's implicit cache matches a prefix, so the instruction and tools must be the same on every request.
- **A search that settles one dataset starts its fetch early.** The fetch runs on a copy of the state, and a later `fetch` takes its answers only if it makes the same calls. A guest's search starts none, since a build would use one of the guest's few.
- **Data behind a plan card may be requested before approval.** This only warms dfo-apis. Nothing is calculated until the user approves.

### Charts

- **The harness checks a chart against dfo-apis' limits before it writes.** The limits come from the release that presentation-mcp loads at startup, so there is no second copy to update. Count series and periods exactly as dfo-apis does, or a chart is refused after the write.
- **A chart over a limit is cut only when one ranking can choose its members.** It needs one dimension to cut, one unit, source and method, and one period that the members share. Otherwise the chart is refused with the dimensions to narrow. The title of a cut chart says how many members it shows.
- **The harness never makes a second cut after a platform refusal.** The agent receives the refusal unchanged, because its `fix` names what the platform accepts.
- **A chart whose period moves with new data is not cut.** The largest members can change after the card is saved.

### The server at `/mcp/`

- **The limits for outside callers are separate from Studio's.** Middleware on the parent server runs only for calls that enter through it. Studio calls the same servers in process and meets none of these limits.
- **All callers share one rate limit per instance.** A holder of `MCP_API_TOKEN` can name any caller, so a limit per caller could be avoided by changing a header.
- **Calls over the in-flight cap are refused at once.** A queued call would spend its 45 s waiting.
- **A call stops at 45 s, and `get_data` stops itself at 42 s.** The 3 s let `get_data` return its own refusal, which tells the client how to continue.
- **Each child server is mounted as the same object that the app starts.** A second `FastMCP` with a child's lifespan would close the shared stores and clients twice.
- **An `internal_error` has fixed text.** An exception can name a bucket or a service account. The log has the traceback under the call's trace id.
- **Request logs leave out tool arguments and results, and shorten URIs.** A `dfo://artifact` URI is a credential.

### Who asked

- **The proxy's identity headers are believed only when `STUDIO_API_TOKEN` is set**, since the proxy that has the token vouches for them. `x-dfo-account` is the HMAC-SHA256 digest of a signed-in account id, as 64 hex characters. `x-dfo-caller` is `ip:<digest>` for a visitor or `user:<digest>` for an account, with a digest of 32 hex characters. A value of another form reads as absent.
- **A visitor token that cannot be sent on stops a component create** with `authentication_required`. Only a request that sends no token creates a component without an owner. The harness sends the token on only while more than 30 s of its life remain.
- **Work that several requests share names no caller and no turn.** It names the surface that started it, so it counts against no caller's allowance. The pin, export and card routes need a caller, so shared work never uses them.

### Database

- **Migrations only go forward.** The harness refuses to start when an applied file has changed, so a schema change is always a new file in `src/harness/db/migrations`.
- **A migration has 60 s for each statement and 10 s for each lock.** It gives up before it blocks live traffic for long, and startup tries again for 120 s. Cloud Run ends a start at 240 s. Run anything longer, such as an index on a large table, as a separate step outside startup.
- **An instance opens at most five connections**: two for sessions and three for lineage reads, which are separate so that they never delay a lease renewal. Four instances can run at once in a rollout, and infra reserves 20. Change `SESSION_STORE_POOL_SIZE` or `SESSION_STORE_MAX_OVERFLOW` together with that number.

## Traps in Gemini

- **A call can end on a function call that Gemini could not parse.** The harness sends it once more, unless the user has already read text from it. Each attempt counts against the request's limits and has its own log line.
- **Some calls take very long to start.** The first call of a request to wait 10 s is sent again to `STUDIO_FALLBACK_MODEL`, and the rest of the request stays there. A second wait is not retried, since a slow period at the provider defeats a retry.
- **A tool can run from a call that was cut.** Pydantic AI runs a tool as soon as its chunk arrives, so the harness keeps back every chunk from the first function call until the call ends.
- **Thought signatures belong to one model.** A conversation that another model wrote cannot be continued, so the turn opens from the digest.
- **The prompts are written for one model.** The harness refuses to start when `MODEL_NAME`, `PLANNER_MODEL_NAME`, the fallback or a title model is not one that `agents/models/surface.py` allows. Change the constant and run the evals to move to another model.
- **Cloud Run's front end answers `/healthz` itself.** Use `GET /status/telemetry` to read the telemetry state of a deployed service.

Before you raise the `pydantic-ai-slim` pin, run `tests/agents/planner/test_pydantic_ai_pins.py`, `tests/agents/host/test_minimal_planner.py`, `tests/agents/host/test_planner_events.py` and `tests/telemetry/test_planner_spans.py`. They test behaviour that the library does not promise.

## Settings

[`.env.example`](../../.env.example) explains the database, credentials, models and titles. `harness.settings.Settings` has the rest. These need a choice:

| Variable                                                                          | Effect                                                                                                                                                                       |
| --------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `STUDIO_API_TOKEN`                                                                | Set it on every server that others can reach. Without it, any non-empty bearer token is accepted and startup logs `STUDIO AUTH IS OPEN`.                                     |
| `STUDIO_HISTORY`, `STUDIO_HISTORY_FULL_SHARE`                                     | How a follow-up turn reads earlier turns. See below.                                                                                                                         |
| `EARLY_LOAD`                                                                      | `false` stops early fetches. Startup logs `early loads: on` or `early loads: off`.                                                                                           |
| `TURN_MODEL_TIME_S`, `TURN_MODEL_CALLS_MAX`, `TURN_WALL_S`                        | Limits for one request: 90 s of model time, 30 model calls and 600 s in all. Keep the last below Cloud Run's 900 s. A spent limit ends the turn with a sentence to the user. |
| `MODEL_FIRST_CHUNK_S`, `STUDIO_FALLBACK_MODEL`                                    | How long a call may take to start (10 s), and the model that takes over. A blank model sends the call to the same model again.                                               |
| `COMBINED_MCP_REQUESTS_PER_S`, `COMBINED_MCP_BURST`, `COMBINED_MCP_MAX_IN_FLIGHT` | Limits at `/mcp/` for each instance: 20, 60 and 16. One caller draws at most half of the first two.                                                                                                                          |
| `STUDIO_CORS_ORIGINS`                                                             | Browser origins, separated by commas, for a local page on another port. Leave it empty when deployed, since the website's proxy makes requests same-origin.                  |

### History arms

On the `digest` arm, each turn opens on a summary of the earlier turns. On the `full` arm, it opens on the previous turn's messages, which Gemini's cache can serve. It starts again from the digest when there is nothing usable to continue, or when the previous turn's largest call used more than 60,000 tokens.

`split`, the default, assigns each conversation an arm by a hash of its id and stores it. Changing the share moves no conversation that already has an arm. **To roll back the `full` arm, set `STUDIO_HISTORY=digest`.** Stored arms remain, so a return to `split` restores them. A turn keeps its arm across its pauses.

To compare the arms, use the conversations whose `history_assigned_turn` is 1 and whose `studio.turn` lines all have `history_mode=split`.

## Log lines that other repositories read

The fields of both lines are in `harness.turn.conversation.store.turn_lines` and `harness.turn.conversation.usage`. Renaming or removing one breaks its readers.

**`studio.turn`** is written once for each committed close and each committed pause. `DevelopmentFinanceObservatory/analytics` reads it in `dbt/models/intermediate/int_studio_turns.sql`. A reader keeps one line for each `trace_id`, in this order:

1. The latest `closed` line whose `error` is not `abandoned`.
1. The latest `closed` line.
1. The latest `paused` line, which is a turn that still waits on the user or that no close reached.

A line with no `status` counts as `closed`, and one with no `history` has an unknown arm. A connection that drops just after a commit can leave a stored turn with no line. Langfuse has the same outcomes as `turn` and `turn.pause` observations, and the same order applies, with the error in the metadata as `dfo.turn_error`.

**`studio.model_call`** is written for each model call attempt that reported usage, including attempts that were cut or sent again. The cost of a turn is the sum of its lines by `trace_id`. `cached_tokens` are part of `input_tokens`, and `thinking_tokens` are not part of `output_tokens`. Work that several requests share writes no line.

To count early loads, use the `early load:` and `early load claim:` log lines. Their Langfuse spans can be lost when the instance loses its CPU after the stream ends.

## When startup refuses

[When the service does not start](../../deploy/README.md#when-the-service-does-not-start) lists the faults of a deployed service. Locally, the usual fault is the database: set one of `DATABASE_URL` and `SESSION_STORE_*`, never both. With neither set, `just dev` starts a local Postgres (`just pg-up`).

An image older than the database's schema logs the newer migration and starts. Run one only where [deploy/README.md](../../deploy/README.md) says that it is safe. After such a rollback, `studio store: ignoring unknown turn state key` is a normal warning.
