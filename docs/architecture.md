# Architecture

## What this repo is

dfo-ai is the AI layer of the Development Finance Observatory
(DFO). It's a uv workspace monorepo whose packages deploy together as
**one** Cloud Run service at launch.

**`services/harness`** runs the agent. It's built on Pydantic AI and
FastAPI, and powers the site's chat-and-canvas workspace (DFO Studio) over
an SSE event stream: the frozen wire contract in
`docs/studio-contract-v1.md`. A data turn runs one agent that calls its
own tools (`services/harness/src/orchestrator/README.md`) inside the turn
graph (`harness.graph`), whose nodes run on the harness's own turn loop
(`harness.turn`) and own routing, approval and execution; card edits, canvas
mutations, and cancellation are direct studio routes (see
`services/harness/README.md`). It mounts data-mcp, analysis-mcp, and
presentation-mcp as FastMCP ASGI sub-apps inside its own process,
reachable over streamable HTTP at in-container loopback paths
(`/mcp/data`, `/mcp/analysis`, `/mcp/presentation`).

The agent keeps its message history across its runs in a turn
(`orchestrator.run.StoredHistory`), so each run reads its own earlier calls
and their results. Its `plan` and `ask_user` tools record a hand-off and end
its run; when the graph comes back, the `orchestrate` node
(`harness.graph.orchestrate`) answers the open call with a function response
under the call's id. The agent reads a plan's frames, step summaries, asks
and plan record, or the user's answers, as that call's result. The `seed`
node's hand-back, the runs and datasets a turn opens with, answers no call:
`orchestrator.run.run_orchestrator` sends it after the user's message on the
turn's first request.

**`services/harness/src/planner`** is the Planner Agent: the agent that
drafts a methodological plan for a question, recording each decision it makes,
the alternatives it considered, and the evidence an acceptable answer rests on.
It holds the plan at the user's approval, ships inside `harness` as a sibling
top-level module, and knows nothing about execution. The DFO Studio runs the
modules described below, adapted for its workflow by
`harness.planner_adapter.PlannerAdapter`. The planner runs inside the turn's
`planner` node (`harness.graph.planning`) as a Pydantic AI run
(`planner.minimal.agent.run_minimal_planner`) with a short instruction, a brief
rendered from the turn's state, and three tools: `plan`, which takes the whole
draft program, `ask_user` and `get_skill`. Its model calls go through
`planner.model` over `harness.gemini_wire`, and the adapter writes each response
and its tools' answers to the turn's transcript (`planner.session`).

The plan-approve-execute workflow spans four top-level modules beside it,
`planner`, `translator`, `compiler` and `executor`. The planner settles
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
The server lowers each draft program to a plan (`planner.draft.lower`) and
admits it as a `propose_plan` call (`planner.tools.propose_and_translate`),
which runs translation on the plan it recorded. The plan passes through session
state, and a draft that does not compile comes back to the model as a list of
problems in the draft's own words (`planner.minimal.refusals`).
Nothing runs until the user approves. A proposal whose translation
compiles declares the plan ready for the user's answer in code
(`planner.tools.declare_ready`). It approves nothing and executes nothing.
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
See `services/harness/src/planner/README.md`,
`services/harness/src/translator/README.md`,
`services/harness/src/compiler/README.md` and
`services/harness/src/executor/README.md`.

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
bootstrap, and the bearer-token verifier the three MCP mounts share
(`common.auth`). It's the analogue of a `_shared` package in a typical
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
- **Loopback instead of network hops.** Mounted in-process, the MCP servers
  are reachable over loopback HTTP rather than a real network call, cutting
  a hop out of every tool call.

Each service stays its own uv workspace package with its own dependencies and
tests, and the harness reaches them through `DATA_MCP_URL` /
`ANALYSIS_MCP_URL` / `PRESENTATION_MCP_URL` env vars that default to the
mounted loopback paths but can point anywhere.

GitHub Actions builds one image (`ai`) and updates the Cloud Run dev
service on every merge to `dev` that touches its inputs. Production deploys on
every push to `main`. The `infra` repo owns the Cloud Run service
_definition_ (service account, scaling, secrets). This repo's CI only swaps
the image on the service `infra` already provisioned.

**Harness-to-MCP traffic.** The harness talks to `data-mcp`,
`analysis-mcp`, and `presentation-mcp` over streamable HTTP, configured via
environment variables (`DATA_MCP_URL`, `ANALYSIS_MCP_URL`,
`PRESENTATION_MCP_URL`). At launch those default to the in-container
loopback paths of the mounted apps.
This traffic never transits the public website's proxy, loopback or
not.
`STUDIO_TOOL_TRANSPORT=in_process` takes Studio's own calls off HTTP: the
planner, compiler and `execute` node (`compiler.parent_surface.ParentSurface`)
and `harness.mcp_client`'s `McpResolver` and `McpExecutor` (search, fetch,
early mint, card writes) call the child servers this process mounts directly,
under the vouched argument profile, with the same per-tool deadlines, caller,
turn and `_meta` (`compiler.parent_surface.call_child`). Settings refuses it
when `DATA_MCP_URL`, `ANALYSIS_MCP_URL` or `PRESENTATION_MCP_URL` names a
server other than this process's own mount. Live refresh's analysis verbs follow the setting too, through the
same surface as Studio's.
The per-server mounts refuse any client off loopback with 403, apart from
their `/healthz` routes and presentation-mcp's theme stylesheet, so outside
MCP clients reach data-mcp, analysis-mcp and presentation-mcp only through the
combined server at `/mcp/`.

**MCP mount auth.** Each mounted FastMCP server requires a bearer token
(`FastMCP(auth=...)`, `common.auth`). fastmcp's auth wrapper covers only the
streamable-HTTP MCP route, so `custom_route` health probes like
`/mcp/data/healthz` are unaffected. Setting `MCP_API_TOKEN` makes that
token the one required. Left unset (the default), the harness mints one at
startup and hands it to its own `data-mcp` / `analysis-mcp` /
`presentation-mcp` clients, so self-calls work and every other caller is
refused. That default holds only as long as every mount shares the
harness's process, since nothing outside it can ever know a token minted
inside it. Pointing `DATA_MCP_URL` / `ANALYSIS_MCP_URL` /
`PRESENTATION_MCP_URL` off loopback with `MCP_API_TOKEN` still unset
refuses at startup rather than serving a split deployment that 401s on
every call. With `MCP_API_TOKEN` set, pointing those URLs off loopback
over anything but `https` refuses too: the harness attaches that shared
bearer to every request, and plain HTTP would put it on the wire in the
open. `MCP_AUTH_DISABLED=true` turns the gate off, for a raw client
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
`harness.mcp_client.McpResolver` and `McpExecutor` read a result's
`structuredContent` to decide an outcome and return the workflow's own
`frame_refs` and one-line `summary`, or a typed `refusal` merging the
refusal's `code`, `retry_mode` and `fix` into the workflow's grammar. A
successful `search` puts its upstream envelope in the result's `_meta`
(`data_mcp.search_result.SEARCH_ENVELOPE_META_KEY`) and a small answer in
`structuredContent`, so a host that hands `structuredContent` to a model
shows it a few hundred bytes; the harness reads the envelope from `_meta`.
`translator.discovery` reads a `search` envelope
through `compiler.sources.outcome_from_envelope` and answers with
`compact_source`'s own field set, and keeps one `definition` string per
source out of a `describe` answer. `executor.run` keeps each server's digest
text as its step's `StepRecord.digest`, which the workflow's `plan_done`
node hands to the agent as `step_summaries`. The planner's model reaches
these Python functions through its three declarations
(`planner.minimal.declaration`), so no `CallToolResult` dump is built for
them. Where a tool does answer with a
digest, a refusal's machine-readable detail rides the same call. data-mcp and
analysis-mcp put the actionable recovery grammar in `structuredContent`, and
the harness's own mounted consumers read it there.

**Telemetry.** The harness records agent usage through its own Langfuse and
OpenTelemetry traces. The website proxy's analytics cover other usage, so
proxy-level metrics do not dilute the agent traces.

A deployed service with the Langfuse variables set sends Langfuse Cloud (EU
region) the text of each Studio question and the assistant's replies; the
orchestrator's prompt, which includes the canvas and conversation digests, the
planner's brief, and each model response, on Pydantic AI's `chat` spans; tool
arguments and results at digest level, on its `execute_tool` spans; and
refusal codes with the refusal fields recorded on the trace events below.
`common.telemetry.init_telemetry` sets
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY` when the
environment leaves it unset, which is what puts prompts, responses and tool
content on those spans; `NO_CONTENT` keeps them off. A streamed response
appears as one output message per chunk, and a thought summary appears as
unlabelled text. Everything above is sent unmasked. `LANGFUSE_SAMPLE_RATE`
and a Langfuse `mask` function limit it.

One studio turn is one trace, and each segment of the turn adds a `turn.segment`
span to it. The trace id is derived from the turn's wire `trace_id`. A
segment's owner (`harness.studio_stream.own_segment`) opens the span when it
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
(`common.telemetry.record_turn_outcome`) is written beside each `studio.turn`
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

Every studio stream calls `common.telemetry.flush_telemetry` after its segment span ends and before its response ends, so queued spans export while the request still has CPU. `POST /api/studio/cancel` calls it when it closes a paused turn, since no stream runs then.

**Evals.** `evals/` holds the planner's eval (`planner_entry`, which runs the planner one entry at a time against recorded data-mcp answers), the studio's eval (`studio`, which drives the studio's HTTP surface), and the rolling-anchor counts (`rolling_anchor`). Runs that drive a real model need a live credential, and the judged cases need a judge model on top of that, so they are not run in CI. Each service's `tests/` directory holds the CI gates, which use no model, and `evals/README.md` says which part of each eval set CI runs.

## What a tool result carries

A tool result has three places for information, and each has its own reader.

`content` is the text a model reads. `structuredContent` is a small structured answer a model can use, because some hosts, ChatGPT among them, put it in model context. data-mcp's `search` returns `data_mcp.digest.render_answer` there: the envelope's status and, per part, a label, a status, the `spec_id`s a model can pass to `get_data`, and warnings, beside the ids of the skills the digest lists. presentation-mcp's app tools return the view's layout and words there, with no data value.

The result's `_meta` carries machinery for code and views, and hosts keep it from the model.

- `org.one.dfo/search_envelope` (`data_mcp.search_result.SEARCH_ENVELOPE_META_KEY`) holds the full upstream resolve envelope from `search`. The harness's `McpResolver` and translator discovery read it from the data-mcp mount. The combined server at `/mcp/` drops it, with `structuredContent`, before a result reaches an outside client. It passes an MCP App tool's result whole, found by the `_meta.ui.resourceUri` the tool declares in `tools/list`, so `chart` keeps the view `write_component` returns in `structuredContent` and `_meta`.
- `org.one.dfo/resolved_payload` (`presentation_mcp.platform_contract.RESOLVED_PAYLOAD_META_KEY`) holds the platform's resolved revision from `write_component` and `describe_component`.
- `org.one.dfo/view_state` (`presentation_mcp.platform_contract.VIEW_STATE_META_KEY`) holds the values the view binds. The renderer page's script merges it into the view's state.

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

Config uses `pydantic-settings`, subclassing `common.settings.BaseServiceSettings` and
driven entirely by environment variables. Each service has one `Settings`
class for the service itself; harness carries a second,
`planner.settings.AgentSettings`, so the planner pins its own model without
a caller reading a model string having to import the service's MCP URLs and
session backend. Recognised names include `DFO_APIS_URL`, `DFO_SITE_ORIGIN`
(required on Cloud Run), `DATA_MCP_URL`, `ANALYSIS_MCP_URL`,
`PRESENTATION_MCP_URL`, `PRESENTATION_PUBLIC_URL` (required), `MODEL_NAME`,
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

Six failure concepts run through the planner/translator/compiler/executor
stack. Three answer to their own `ToolError`: `harness.wire.ToolError` on
the SSE contract, `planner.tool_results.ToolProblem` for the planner's and
translator's own tools, and the MCP refusal payload `executor.classify`
sorts, which is `executor.classify.ToolFailure`, a typed model. Each of the
other three carries a wider enum than any single failure name could:
`compiler.compile.CompileIssueCode` has 38 members, `planner.records.EvidenceIssueCode`
has 27, and `planner.tool_results.ProblemCode` has 26.

| Concept              | What it means                                                                                                                 | Live vocabulary                                                                                                                                                                                                                                                                                                        |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TranslationRefusal` | the plan cannot be expressed with the supported operations or the data on hand                                                | `planner.tool_results.ProblemCode`, carried on a `planner.tool_results.ToolProblem` the translator's own tools answer with                                                                                                                                                                                             |
| `CompilationError`   | the proposal has a broken reference, a cycle, an unsupported operation, an incompatible binding, or a stale tool contract     | `compiler.compile.CompileIssueCode`, carried on a `compiler.compile.CompileIssue`                                                                                                                                                                                                                                      |
| `ApprovalMismatch`   | execution did not load exactly the approved workflow revision                                                                 | `executor.outcomes.RefusalKind.NOT_APPROVED`, `.STALE_REVISION` and `.SURFACE_CHANGED`, carried on `executor.outcomes.Refused`                                                                                                                                                                                         |
| `ToolError`          | a concrete MCP call failed or returned `isError`                                                                              | `executor.classify.ToolFailure`, parsed by `executor.classify.parse_tool_failure` from `data_mcp.tool_errors.ToolErrorCode` and `analysis_mcp.tool_errors.ToolErrorCode`, and sorted by `executor.classify.classify_refusal`; the SSE-facing shape a client reads is the separate `harness.wire.ErrorCode`/`ToolError` |
| `EvidenceNotMet`     | the tool call succeeded but its result failed an evidence requirement                                                         | `planner.records.EvidenceIssueCode`, checked by `compiler.evidence.check_evidence` and carried on `executor.outcomes.Refused` as `RefusalKind.REQUIREMENT_UNMET` with its `issues`                                                                                                                                     |
| `PlanRevisionNeeded` | resolving the failure would change the approved method, the selected source, or the tool arguments outside an approved policy | `executor.outcomes.MethodChoiceNeeded` and `executor.outcomes.RediscoveryNeeded`, the two `RunOutcome` variants that hand a refusal back for a new plan revision instead of stopping the run                                                                                                                           |
