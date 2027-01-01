# Architecture

dfo-ai is the AI layer of the Development Finance Observatory (DFO). It is a uv workspace whose packages deploy together as one Cloud Run service.

| Package                     | What it is for                                                                                   |
| --------------------------- | ------------------------------------------------------------------------------------------------ |
| `services/harness`          | The agent behind the website's Studio, and the public MCP server at `/mcp/`                      |
| `services/data-mcp`         | Finds and retrieves data through the APIs of the `apis` repository                               |
| `services/analysis-mcp`     | Calculates over data that was already retrieved                                                  |
| `services/presentation-mcp` | Draws charts, tables and other cards                                                             |
| `packages/common`           | What every service shares: settings, logging, telemetry, the MCP token check and the frame store |

Spec models, spec ids, and the manifest and component schemas are in `dfo-spec-kit`, a package of the `apis` repository.

## How a question is answered

The website sends a question to the harness and reads the answer as a stream of events. [The Studio wire contract](studio-contract-v1.md) has the rules between the two.

One agent, the orchestrator, runs each turn and calls tools to search, retrieve and draw. When a question needs a calculation, it hands over to the plan path:

1. The planner, an agent, settles the method with the user. It records each choice and the evidence the answer needs, and names no tool.
1. The translator finds the data for each requirement through data-mcp and turns the requirement into a typed operation.
1. The compiler maps each operation to a tool, writes the tool's arguments, and checks the result against the plan.
1. The user approves the plan. Nothing is calculated before that.
1. The executor runs the approved plan step by step, and checks the evidence again on the data that comes back.

Steps 2, 3 and 5 are code. The [harness](../services/harness/README.md), [planner](../services/harness/src/harness/agents/planner/README.md) and [pipeline](../services/harness/src/harness/pipeline/README.md) READMEs explain each part.

## Decisions

- **One Cloud Run service.** One warm instance covers every workload, no tool call waits for another service to start, and the harness calls the MCP servers in process with no network between. Each service is still a separate package with separate dependencies and tests.
- **The model never calculates.** It states an operation from a closed set, and analysis-mcp runs it. The model gets back a summary and a reference to the result, and the rows stay in the frame store.
- **MCP servers do not repeat the APIs.** data-mcp has only the tool definitions an agent needs. Search, ranking and data access stay behind the HTTP APIs.
- **An approval is for a revision.** It is keyed on a hash of the plan's content and not on its version number. The executor refuses a plan whose content or whose tools' schemas have changed since, so what runs is what the user approved.
- **The public MCP server is the only door for outside clients.** The three servers have no separate path, apart from the theme stylesheet at `/mcp/presentation`. Studio calls them in process and never through the website's proxy.
- **The MCP token is a capability.** Whoever has `MCP_API_TOKEN` gets in, and reads have no check of ownership. When it is unset, the harness makes one up at startup, so every caller is refused. `MCP_AUTH_DISABLED=true` turns the check off. Use it only on a machine that nothing else can reach.
- **Package names have no `dfo_` prefix**, so that the repository can be renamed without touching imports.
- **`AgentSettings` is separate from the harness's `Settings`**, so code that only needs a model's name does not import the database configuration.

## What a tool result carries

A tool result has three parts, and each has its reader:

- `content` is the text a model reads.
- `structuredContent` is the envelope that the harness's code reads in process. The public server removes it, and removes `outputSchema` from `tools/list`.
- `_meta` has values for code, under the keys that `common.mcp.meta_keys` declares. Each key has an audience. The public server passes on the keys for the `host` and drops every other, so a new key must be declared there before a client can see it. `search` puts its whole answer in `_meta`, for the harness alone.

A refusal to an outside client is an error result whose text names the call to make next. Its envelope (`code`, `retry_mode`, `fix`) is in `_meta` under `org.one.dfo/refusal`, and the code is one that the shared registry lists for MCP tools (`harness.public_mcp.codes.PublicCode`).

Figures in model text print only through `common.reading.figures`, which derives a difference, a total or a share from the printed operands. So the text and the amount behind it agree.

An MCP App view has everything it draws in the one result and makes no later call, because some hosts open a new session for each request. Hosts keep the `ui://` address they first saw, so the server answers any version of the renderer's address with the current page.

`just model-view` records what a model reads from each tool call.

## Kinds of failure

Each stage has a type for its failures, so a caller can act on what stopped it without reading the message.

| What happened                                                                | Type                                                                                               |
| ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| The plan cannot be expressed with the operations or the data there are       | `harness.pipeline.results.ToolProblem`                                                             |
| The workflow has a broken reference, a cycle or a stale tool contract        | `harness.pipeline.compilation.issues.CompileIssue`                                                 |
| What was loaded is not what the user approved                                | `harness.pipeline.execution.outcomes.Refused`: `NOT_APPROVED`, `STALE_REVISION`, `SURFACE_CHANGED` |
| An MCP call failed                                                           | `harness.pipeline.execution.classify.ToolFailure`                                                  |
| The call worked, but the data does not meet the plan's evidence              | `harness.pipeline.execution.outcomes.Refused`: `REQUIREMENT_UNMET`                                 |
| Going on would change the method or the source, so the plan needs a revision | `harness.pipeline.execution.outcomes.MethodChoiceNeeded`, `RediscoveryNeeded`                      |
| A Studio client is told of a failure                                         | `harness.wire.base.ToolError`                                                                      |

## Telemetry

A deployed service with the Langfuse variables set sends Langfuse Cloud, in the EU, the text of each Studio question and reply, the prompts and model responses, and the arguments and results of tools. Nothing is masked. To keep prompts, responses and tool content off the spans, set `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=NO_CONTENT`. The input and output of each turn are still sent. `LANGFUSE_SAMPLE_RATE` limits how many traces are sent.

One Studio turn is one trace. It has a `turn.segment` span for each stream, a `turn` observation when the turn closes, and a `turn.pause` for each pause. To read how a turn ended, take the latest `turn` that is not `abandoned`, else the latest `turn`, else the latest `turn.pause`.
