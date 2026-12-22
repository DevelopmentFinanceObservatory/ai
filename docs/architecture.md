# Architecture

## What this repo is

dfo-ai is the AI layer of the Development Finance Observatory
(DFO). It's a uv workspace monorepo whose packages deploy together as
**one** Cloud Run service at launch.

**`services/harness`** runs the agent. It's built on Pydantic AI and
FastAPI, and powers the site's chat-and-canvas workspace (DFO Studio) over
an SSE event stream: the frozen wire contract in
`docs/studio-contract-v1.md`. A data turn runs one agent that calls its
own tools (`services/harness/src/harness/agents/orchestrator/README.md`) inside the turn
graph (`harness.graph`), whose nodes run on the harness's own turn loop
(`harness.turn`) and own routing, approval and execution; card edits, canvas
mutations, and cancellation are direct studio routes (see
`services/harness/README.md`). It runs data-mcp, analysis-mcp, and
presentation-mcp inside its own process and calls them in process, and
serves them to outside MCP clients through the combined server at `/mcp/`.

The agent keeps its message history across its runs in a turn
(`harness.agents.orchestrator.run.StoredHistory`), so each run reads its own earlier calls
and their results. Its `plan` and `ask_user` tools record a hand-off and end
its run; when the graph comes back, the `orchestrate` node
(`harness.graph.nodes.orchestrate`) answers the open call with a function response
under the call's id. The agent reads a plan's frames, step summaries, asks
and plan record, or the user's answers, as that call's result. The `seed`
node's hand-back, the runs and datasets a turn opens with, answers no call:
`harness.agents.orchestrator.run.run_orchestrator` sends it after the user's message on the
turn's first request.

**`harness.agents.planner`** is the Planner Agent: the agent that
drafts a methodological plan for a question, recording each decision it makes,
the alternatives it considered, and the evidence an acceptable answer rests on.
It holds the plan at the user's approval and knows nothing about execution. The DFO Studio runs the
modules described below, adapted for its workflow by
`harness.agents.host.adapter.PlannerAdapter`. The planner runs inside the turn's
`planner` node (`harness.graph.nodes.planning`) as a Pydantic AI run
(`harness.agents.planner.run.run_minimal_planner`) with a short instruction, a brief
rendered from the turn's state, and three tools: `plan`, which takes the whole
draft program, `ask_user` and `get_skill`. Its model calls go through
`harness.agents.models.gemini_model` over `harness.agents.models.gemini_wire`, and the adapter writes each response
and its tools' answers to the turn's transcript (`harness.agents.planner.session`).

The plan-approve-execute workflow spans four packages inside `harness`:
`harness.agents.planner`, `harness.pipeline.translation`, `harness.pipeline.compilation` and
`harness.pipeline.execution`. The planner settles
methodology with the user and records each choice as a `Decision` and what
evidence the answer rests on as `EvidenceRequirement`s, naming no tool. The
translator, code rather than an agent, finds the data each requirement needs
through a bounded, read-only discovery of data-mcp's `search`, and builds the
typed operation each requirement states.
The compiler, code rather than an agent, maps those operations to tools through
a hand-maintained capability table pinned to the live MCP schemas, writes every
tool argument, and checks the result against the plan before anyone approves
it. The planner states every calculation the answer needs as a typed
requirement (an aggregate, a growth, a comparison, and so on), alongside the
dataset requirements that feed them, and the planner's tools answer with a
typed result carrying a stable code, rather than an unstructured error string,
so a caller can branch on what stopped a call without parsing its message.
The server lowers each draft program to a plan (`harness.agents.planner.draft.lower.lower`) and
admits it as a `propose_plan` call (`harness.agents.planner.tools.propose_and_translate`),
which runs translation on the plan it recorded. The plan passes through session
state, and a draft that does not compile comes back to the model as a list of
problems in the draft's own words (`harness.agents.planner.prompt.refusals`).
Nothing runs until the user approves. A proposal whose translation
compiles declares the plan ready for the user's answer in code
(`harness.agents.planner.tools.declare_ready`). It approves nothing and executes nothing.
The gate is the workflow's approval interrupt, raised by its `approve` node and answered through `POST /api/studio/interrupt`, keyed
on the plan's revision rather than its version integer, so what runs is
exactly what was approved. The executor, also code, takes the
approved plan from there: `execute_approved_plan` refuses a plan whose content
no longer hashes to its approved revision or whose tools' schemas have changed,
runs the workflow step by step with each step's frame references bound from the
steps before it, re-runs the evidence checks on the manifests `get_data`
returns, and ends the plan `COMPLETED` once an `Accepted` run completes, with
each derived result published with its replay recipe, or `FAILED` on a
`Refused` outcome, a `MethodChoiceNeeded` that hands a choice back to the
planner, or a run whose publication failed. An `Accepted` run whose
publication is still unfinished leaves the plan `EXECUTING` until a later turn
completes it.
See `services/harness/src/harness/agents/planner/README.md` and
`services/harness/src/harness/pipeline/README.md`.

**`services/data-mcp`** is a FastMCP server over the Data API of the
`apis` repo: the Search API (served at `/api/search/*`) today, the
Datasets API (`/api/datasets/*`) next, both reading from the `dcp`
graph. Only agent-facing tool definitions belong here; the search and
dataset logic, ranking, and data access stay behind those HTTP APIs. This
wrapper exists so the harness gets a stable MCP-shaped interface without
duplicating that logic.

**`services/analysis-mcp`** is the Analysis Toolkit. It runs deterministic
computation over data the harness has already retrieved. Rather than asking
the model to compute a number directly, the model emits an op-spec against a
closed verb set (`aggregate`, `compare`, `growth`, `rank`, `share_of`,
`quotient_of`, `sum_of`, `join`, `filter`). Deterministic code executes that spec and returns a
frame reference, a summary, and a trace (instead of raw bulk data back into the model's
context). The public endpoint at `/mcp/` lists none of these verbs: an outside client runs
them as `run_steps` steps, where `compare` takes `sum_of`'s place with `operation="sum"`
and `share_of` takes `quotient_of`'s with `operation="quotient"`.

**`packages/common`** holds the small pieces of shared internals every
service needs: a settings base class, a logging setup, a telemetry
bootstrap, and the bearer-token verifier the MCP servers share
(`common.service.auth`). It's the analogue of a `_shared` package in a typical
monorepo. Nothing in it is deployed on its own.

Spec models, spec-id hashing, and the manifest and component-spec schemas
live in the `dfo-spec-kit` package, not this repo. Materialisation lives in
`packages/common/src/common/materialisation`, shared by data-mcp and
analysis-mcp.

## Architecture decisions

**Deployment topology.** Platform-wide at launch there are three Cloud Run
services: DFO DCP (the knowledge graph engine), the DFO website, and DFO `ai`
(this repo). This repo's workspace services (initially harness, data-mcp,
analysis-mcp, presentation-mcp) deploy together as that single `ai` Cloud
Run service.

Reasons for consolidating:

- **Min-instance cost.** One warm instance covers every workload instead of
  a separately-billed warm instance for each.
- **Cold starts.** Agent tool calls (harness → data-mcp / analysis-mcp /
  presentation-mcp) happen inside a single request. A cold-starting MCP
  service on the critical path would show up as latency in every chat turn
  that uses a tool.
- **No network hops.** Run in the harness's process, the MCP servers are
  called in process, with no transport between, rather than over a network
  call.

Each service stays its own uv workspace package with its own dependencies and
tests.

GitHub Actions builds one image (`ai`) and updates the Cloud Run dev
service on every merge to `dev` that touches its inputs. Production deploys on
every push to `main`. The `infra` repo owns the Cloud Run service
_definition_ (service account, scaling, secrets). This repo's CI only swaps
the image on the service `infra` already provisioned.

**Harness-to-MCP traffic.** Studio calls `data-mcp`, `analysis-mcp`, and
`presentation-mcp` in process, with no MCP transport between: the planner,
compiler and `execute` node through `harness.pipeline.surface.parent.ParentSurface`,
and `harness.studio.clients.resolver.McpResolver` and `harness.studio.clients.executor.McpExecutor` (search, fetch,
early mint, card writes), under the vouched argument profile, with each
tool's deadline, the caller, turn and `_meta` (`harness.pipeline.surface.parent.call_child`).
Live refresh's analysis verbs run through the same surface as Studio's. This
traffic never transits the public website's proxy. The three servers have no
path of their own: outside MCP clients reach them only through the combined
server at `/mcp/`, and `/mcp/presentation` serves presentation-mcp's theme
stylesheet alone.

**MCP auth.** The combined server at `/mcp/` requires a bearer token
(`FastMCP(auth=...)`, `common.service.auth`). Setting `MCP_API_TOKEN` makes that
token the one required. Left unset (the default), the harness mints one at
startup, so every caller is refused. `MCP_AUTH_DISABLED=true` turns the gate off, for a raw client
with no bearer token to present. It logs at error level and is never
appropriate on a deployment reachable beyond one machine. The gate is a
capability check: whoever holds the shared token gets in, and reads carry
no per-user ownership restriction (`common.materialisation.store`'s own
docstring).

**Structured tool results.** An MCP tool's response splits `content` (the
digest the tool renders for a model) from the envelope for downstream code,
which `search` carries in `_meta` and the other tools in `structuredContent`
(see "What a tool result carries"). The harness reads every envelope in code
and drops it at that point, so a model's boundary sits at a function's
return value.
`harness.studio.clients.resolver.McpResolver` and `harness.studio.clients.executor.McpExecutor` read a result's
`structuredContent` to decide an outcome and return the workflow's own
`frame_refs` and one-line `summary`, or a typed `refusal` merging the
refusal's `code`, `retry_mode` and `fix` into the workflow's grammar. A
successful `search` puts dfo-apis' `/v2` answer in the result's `_meta`
(`common.mcp.meta_keys.SEARCH_ANSWER_META_KEY`) and a small answer in
`structuredContent`; the harness reads the answer from `_meta`.
`harness.pipeline.translation.discovery.discover_source` reads a `search` answer
through `harness.plan.search.answer.outcome_from_answer` and answers with
`compact_source`'s own field set, and keeps one `definition` string per
source out of a `describe` answer. `harness.pipeline.execution.run` keeps each server's digest
text as its step's `StepRecord.digest`, which the workflow's `plan_done`
node hands to the agent as `step_summaries`. The planner's model reaches
these Python functions through its three declarations
(`harness.agents.planner.prompt.declaration`), so no `CallToolResult` dump is built for
them. data-mcp and analysis-mcp put the actionable recovery grammar of a
refusal in `structuredContent`, and the harness's own in-process consumers
read it there. The public server moves that envelope into `_meta`.

**Telemetry.** The harness records agent usage through its own Langfuse and
OpenTelemetry traces. The website proxy's analytics cover other usage, so
proxy-level metrics do not dilute the agent traces.

A deployed service with the Langfuse variables set sends Langfuse Cloud (EU
region) the text of each Studio question and the assistant's replies; the
orchestrator's prompt, which includes the canvas and conversation digests, the
planner's brief, and each model response, on Pydantic AI's `chat` spans; tool
arguments and results at digest level, on its `execute_tool` spans; and
refusal codes with the refusal fields recorded on the trace events below.
`common.telemetry.tracing.init_telemetry` sets
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY` when the
environment leaves it unset, which is what puts prompts, responses and tool
content on those spans; `NO_CONTENT` keeps them off. A streamed response
appears as one output message per chunk, and a thought summary appears as
unlabelled text. Everything above is sent unmasked. `LANGFUSE_SAMPLE_RATE`
and a Langfuse `mask` function limit it.

One studio turn is one trace, and each segment of the turn adds a `turn.segment`
span to it. The trace id is derived from the turn's wire `trace_id`. A
segment's owner (`harness.studio.stream.stream.own_segment`) opens the span when it
starts and ends it once, when the stream ends. The `/turn` stream and the
`/interrupt` stream that resumes the turn are separate requests, so a turn
that pauses has one span per segment, and each segment's agent, MCP and
`record_event` spans nest under its own `turn.segment` span on the shared
trace. The span's status is the way the stream ended (`done`, `paused`,
`failed`, `unclosed`, `cancelled`, `left` for a client that went while the
turn ran, `lost`, or `unsaved`), with `dfo.saved` and `dfo.client_gone` as
attributes, and it carries no input or output. A turn the client leaves stays
open for the next request to carry on. `done` and `paused` end at the default
level, `failed`, `unclosed` and `unsaved` at `ERROR`, and `cancelled`, `left`
and `lost` at `WARNING`.

A zero-duration observation on the same trace
(`common.telemetry.tracing.record_turn_outcome`) is written beside each `studio.turn`
log line: a `turn` for each turn close a `StudioStore` write commits, and a
`turn.pause` for each pause the turn's cursor write commits
(`harness.turn.store.TurnStore.pause`), so the line, the observation and the
stored record agree, and a reader that sees only names, as the Langfuse
BigQuery export does, never reads a pause as a close. It carries the user's
message as its input, the closing text as its output (on a pause, the text
streamed so far), and, for a turn closed with an error code, that code as its
status message, at level `WARNING` for a Stop's `cancelled` and a newer
turn's `abandoned` and `ERROR` for any other code. Its metadata holds
`dfo.external_id`, the error as `dfo.turn_error` when there is one, and
`dfo.turn_status` `paused` on a pause. Each segment and outcome of a turn
whose request named a `prompt_source` sets it on the trace's metadata under
that key. A turn that paused holds a
`turn.pause` observation for each pause beside its `turn`, which a reader
resolves by the rule the log line's dbt model uses: the latest close that is
not `abandoned`, else the latest close, else the latest pause.

Every studio stream calls `common.telemetry.tracing.flush_telemetry` after its segment span ends and before its response ends, so queued spans export while the request still has CPU. `POST /api/studio/cancel` calls it when it closes a paused turn, since no stream runs then.

**Evals.** `evals/` holds the planner's eval (`planner_entry`, which runs the planner one entry at a time against recorded data-mcp answers) and the studio's eval (`studio`, which drives the studio's HTTP surface). Runs that drive a real model need a live credential, and the judged cases need a judge model on top of that, so they are not run in CI. Each service's `tests/` directory holds the CI gates, which use no model, and `evals/README.md` says which part of each eval set CI runs.

## What a tool result carries

A tool result has three places for information: `content`, `structuredContent` and `_meta`. The services return all three to the harness, which reads their envelopes in process. The public server at `/mcp/` answers outside clients with model text and host `_meta` only (`harness.public_mcp.server.middleware.shape_result`).

- `content` is the text a model reads. `search` renders its digest again there from the envelope in `_meta`. `get_data` and `download_data` print the frame they name through `common.mcp.frame_line` (`Frame: spec_id=..., content_version=...`), and a `get_data` result and each frame a `run_steps` call returns end with a `Next:` line.
- `structuredContent` is stripped from every public result and `outputSchema` from `tools/list`. A `chart` success keeps it only while `presentation_mcp.tools.SHELL_IN_STRUCTURED_CONTENT` allows it, and the flag is off.
- `_meta` passes as an allow-list. `common.mcp.meta_keys` declares every key with its audience (`harness`, `host` or `request`), and the public server keeps the keys whose audience is host (`HOST_KEYS`). It drops every other key. A key no one declared is dropped and logged once per process.
- A refusal is an error result with no `structuredContent`. Its `content` is the message, which names the call to send next and states each id or value the fix carries in words. Its envelope (`code`, `retry_mode`, `fix`, and `retry_after_s` or `upstream_code` when set) sits in `_meta` under `REFUSAL_META_KEY`. Its `code` is one the code registry maps to `mcp.tools` (`harness.public_mcp.codes.PublicCode`). A child's code whose definition does not hold for a caller of a tool is replaced (`harness.public_mcp.ops.refusals.sent_code`) and kept as `upstream_code`.

The host keys include:

- `org.one.dfo/refusal` (`REFUSAL_META_KEY`), a refusal's envelope.
- `dfo/steps` (`STEPS_META_KEY`), which lists each step of a `run_steps` call as `{id, op, state, code, expansion, handle}`. The answer's `content` prints the whole digest of every step no other step reads.
- `org.one.dfo/view_shell` and `org.one.dfo/view_state` (`VIEW_SHELL_META_KEY`, `VIEW_STATE_META_KEY`), the layout and the bound values of an MCP App view, which the renderer page merges into the view's state.

The harness keys never reach an outside client. `org.one.dfo/search_answer` (`SEARCH_ANSWER_META_KEY`) holds dfo-apis' `/v2` answer from `search`, which `McpResolver`, translator discovery and `shape_result` read. `org.one.dfo/resolved_payload` (`RESOLVED_PAYLOAD_META_KEY`) holds the platform's resolved revision from `write_component` and `describe_component`.

Every figure in model text prints through `common.reading.figures`: `printed` and `printed_operands` format a value with its unit, and `difference`, `total`, `relative_change`, `annual_rate` and `share` derive a figure from printed operands, so the text and the amount behind it agree. A share below 100% that would round to 100% widens until it reads below it, and a rank digest leaves out a share of a part below its whole that still reads 100%. A rank digest prints its kept total from the exact sum beside the ranked total, the two widened until they differ, so the kept total need not equal the sum of the printed ranks above it.

`evals.model_view` records what a model reads from each tool call, per host (`just model-view`).

A view carries what it needs in its own result and makes no follow-up call, so it draws in hosts that open a new MCP session per request and on any revisit. Hosts keep the `ui://` address they first saw, so the server answers any `ui://presentation-mcp/renderer-{version}.html` with the current page.

## Conventions

Python `>=3.13`, pinned in `.python-version`. The workspace uses uv's
`uv_build` backend throughout. Lint and format are ruff, configured once at
the workspace root (`target-version = "py313"`, `line-length = 100`, rules
`E`, `W`, `F`, `I`, `N`, `UP`, `B`, `C4`, `SIM`, `PL`, `RUF`, `ERA`, `PERF`,
`ANN`). Types are checked
with `ty` (Astral). Tests are pytest with pytest-asyncio in `auto` mode.

Every service follows a src layout, `services/<name>/src/<pkg>/`, with tests
under `services/<name>/tests/`. Package names are `harness`, `data_mcp`,
`analysis_mcp`, `presentation_mcp`, and `common`. None carry a `dfo_` prefix, since this repo is
expected to move to a DFO GitHub org and be renamed `ai` later, and internal
names should stay org-agnostic until then.

Config uses `pydantic-settings`, subclassing `common.service.settings.BaseServiceSettings` and
driven entirely by environment variables. Each service has one `Settings`
class for the service itself; harness carries a second,
`harness.agents.models.settings.AgentSettings`, so the planner pins its own model without
a caller reading a model string having to import the service's session
backend. Recognised names include `DFO_APIS_URL`, `DFO_SITE_ORIGIN`
(required on Cloud Run), `PRESENTATION_PUBLIC_URL` (required), `MODEL_NAME`,
`PLANNER_MODEL_NAME`, `DATABASE_URL` or the `SESSION_STORE_*` family
(required: the harness's Postgres database, `postgresql+asyncpg://...`,
which `just pg-up` starts locally; see `services/harness/README.md`),
the `LANGFUSE_*` family, and `PORT`. Each
service exposes a console script (`harness-server`, `data-mcp`,
`analysis-mcp`, `presentation-mcp`) and a liveness check equivalent to
`/healthz`.

Style favours functions over classes where reasonable, keyword-only
arguments in public APIs, and no speculative abstractions. Build what the
current service needs, not what a hypothetical future one might.

## Failure vocabulary

Six failure concepts run through the planning, translation, compilation and
execution stack. Three answer to their own `ToolError`: `harness.wire.base.ToolError` on
the SSE contract, `harness.pipeline.results.ToolProblem` for the planner's and
translator's own tools, and the MCP refusal payload `harness.pipeline.execution.classify`
sorts, which is `harness.pipeline.execution.classify.ToolFailure`, a typed model. Each of the
other three carries a wider enum than any single failure name could:
`harness.pipeline.compilation.issues.CompileIssueCode` has 57 members, `harness.plan.terms.records.EvidenceIssueCode`
has 33, and `harness.pipeline.results.ProblemCode` has 53.

| Concept              | What it means                                                                                                                 | Live vocabulary                                                                                                                                                                                                                                                                                                                                                                       |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TranslationRefusal` | the plan cannot be expressed with the supported operations or the data on hand                                                | `harness.pipeline.results.ProblemCode`, carried on a `harness.pipeline.results.ToolProblem` the translator's own tools answer with                                                                                                                                                                                                                                                    |
| `CompilationError`   | the proposal has a broken reference, a cycle, an unsupported operation, an incompatible binding, or a stale tool contract     | `harness.pipeline.compilation.issues.CompileIssueCode`, carried on a `harness.pipeline.compilation.issues.CompileIssue`                                                                                                                                                                                                                                                               |
| `ApprovalMismatch`   | execution did not load exactly the approved workflow revision                                                                 | `harness.pipeline.execution.outcomes.RefusalKind.NOT_APPROVED`, `.STALE_REVISION` and `.SURFACE_CHANGED`, carried on `harness.pipeline.execution.outcomes.Refused`                                                                                                                                                                                                                    |
| `ToolError`          | a concrete MCP call failed or returned `isError`                                                                              | `harness.pipeline.execution.classify.ToolFailure`, parsed by `harness.pipeline.execution.classify.parse_tool_failure` from `data_mcp.refusals.codes.ToolErrorCode` and `analysis_mcp.errors.codes.ToolErrorCode`, and sorted by `harness.pipeline.execution.classify.classify_refusal`; the SSE-facing shape a client reads is the separate `harness.wire.base.ErrorCode`/`ToolError` |
| `EvidenceNotMet`     | the tool call succeeded but its result failed an evidence requirement                                                         | `harness.plan.terms.records.EvidenceIssueCode`, checked by `harness.pipeline.evidence.check.check_evidence` and carried on `harness.pipeline.execution.outcomes.Refused` as `RefusalKind.REQUIREMENT_UNMET` with its `issues`                                                                                                                                                         |
| `PlanRevisionNeeded` | resolving the failure would change the approved method, the selected source, or the tool arguments outside an approved policy | `harness.pipeline.execution.outcomes.MethodChoiceNeeded` and `harness.pipeline.execution.outcomes.RediscoveryNeeded`, the two `RunOutcome` variants that hand a refusal back for a new plan revision instead of stopping the run                                                                                                                                                      |
