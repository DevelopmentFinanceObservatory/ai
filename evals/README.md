# Evals

Evals of this repository's agents. CI runs only the parts that call no model, which are in `evals/tests/`. Every run with a real model is started by hand, needs `GOOGLE_API_KEY`, and costs model spend.

| Package               | What it does                                                          | Recipes                                                |
| --------------------- | --------------------------------------------------------------------- | ------------------------------------------------------ |
| `evals.studio`        | Evals Studio over HTTP ([README](src/evals/studio/README.md))         | `just eval-studio-contract`, `just eval-studio`        |
| `evals.planner_entry` | Evals the planner alone ([README](src/evals/planner_entry/README.md)) | `just eval-planner-entry` and those that start with it |
| `evals.tools`         | Asks Studio one question from a terminal                              | `just ask`, `just ask-dev`                             |
| `evals.model_view`    | Records what the model of a public MCP client reads                   | `just model-view`                                      |

To ask a local Studio, run each of these in its own terminal:

```bash
just apis-proxy      # dev's API on localhost:8083
just studio-live     # stops at once when nothing answers there
just ask "<question>"
```
