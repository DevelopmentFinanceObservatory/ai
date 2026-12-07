# evals/

Evals for this repo's agents. Runs that drive a real model need a live
credential and **never run in CI**. CI's gates use no model: the service
`tests/` directories and `evals/tests/` hold them.

`evals` is a uv workspace member. Its code lives in `evals/src/evals/` and its tests in
`evals/tests/`, and every command runs through `uv run --package evals python -m evals.<module>`.

| Package               | What it holds                                                            |
| --------------------- | ------------------------------------------------------------------------ |
| `evals.studio`        | the studio eval (harness-studio-orchestrator-v1)                         |
| `evals.planner_entry` | the planner eval (harness-planner-entry-v1)                              |
| `evals.tools`         | `evals.tools.ask`, the CLI behind `just ask` and `just ask-dev`          |
| `evals.model_view`    | what a public MCP client's model reads, call by call (`just model-view`) |

`evals.studio` evals the studio's HTTP surface with its own runner. Its deterministic
contract layer runs in CI (`evals/tests/studio/test_studio_orchestrator_eval.py`), its judged
layer never does. `just eval-studio-contract` runs the contract layer and `just eval-studio`
the live cases with the rubric judge. See `evals/src/evals/studio/README.md`.

`evals.planner_entry` has its own runner too. It runs the planner one entry at a time over its
task set, with data-mcp answering from recordings, and pairs an arm against the planner as
served, locally or through a baseline stored in Langfuse. Only its validation runs in CI
(`evals/tests/planner_entry/test_planner_entry_eval.py`). It is the planner's eval. The justfile
recipes are `eval-planner-entry`, `eval-planner-entry-validate`, `eval-planner-entry-record` and
`eval-planner-entry-push`. See `evals/src/evals/planner_entry/README.md`.

## Run it

For a live turn rather than an eval run, start `just studio-live` in one
terminal and send a question with `just ask "<question>"` from another.
The MCP servers send every search, describe and presentation call to the
apis platform at `DFO_APIS_URL`, `http://localhost:8083` by default. Run
`just apis-proxy` in a third terminal to serve the dev deployment there, or
start a local apis on that port. `just studio-live` refuses to start when
nothing answers. `just dev` starts anyway, logs a failed
`/api/presentation/release` at startup, and every data call fails.
