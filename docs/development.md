# Maintainer notes

These steps need access to the `dev-fin-observatory` Google Cloud project. [CONTRIBUTING.md](../CONTRIBUTING.md) has the steps that need none, and [deploy/README.md](../deploy/README.md) covers deploys.

## Local setup with cloud access

You need [`just`](https://github.com/casey/just), [`uv`](https://docs.astral.sh/uv/), the `gcloud` CLI, and Docker for the local Postgres.

```bash
gcloud auth login
gcloud auth application-default login
just setup        # env file, dependencies, Chromium, pre-commit hooks; safe to repeat
just apis-proxy   # in a second terminal: dev's API on localhost:8083
just dev          # harness on localhost:8080
```

The proxy signs each request as your `gcloud` account, which needs `roles/run.invoker` on `dfo-dev-apis`. `just dev` in an `apis` checkout serves the same port instead. `just doctor` checks the setup and prints the command that mends each fault.

### Running against another API

To use another deployment, put its proxy on the same port:

```bash
gcloud run services proxy <service> --region <region> --project <project> --port 8083
```

Your account needs `roles/run.invoker` there. That deployment stores every dataset and version that a turn makes, and its limits count the calls. A chart made in a local Studio is refused `unauthenticated`, because only the website can name the visitor that it needs.

The harness must prove itself to the API in one of two ways, and refuses to start with neither:

- **By secret.** `LIVE_REFRESH_PRINCIPAL` and `DATASETS_FIRST_PARTY_PRINCIPAL` must equal the deployment's values. `just env` fills in dev's.
- **By account.** Set `APIS_SERVICE_ACCOUNT` to a service account that the deployment admits to its `/internal/` routes, and `APIS_ID_TOKEN_AUDIENCE` to its `run.app` origin with `https://`. The account needs `roles/run.invoker` on the service, and you need `roles/iam.serviceAccountTokenCreator` on the account. The `just` recipes load `.env`, and a bare command needs `uv run --env-file .env`.

Leave `DFO_CALLER_PRINCIPAL` blank unless it equals the deployment's, since `/v2` answers a wrong one with 401.

## Configuration

`just env` builds `.env` from `.env.example`, which describes each setting. It takes a value from `.env` first, then from the shell, then from Secret Manager in `dev-fin-observatory`. So a new default in `.env.example` does not replace an old value in your `.env`. After a change of model, set `MODEL_NAME` and `PLANNER_MODEL_NAME` by hand. The harness refuses to start on a model that it does not know.

To rotate a credential, add a version to the secret in Secret Manager, delete the line from your `.env`, and run `just env`.

To add a setting:

1. Add it to `.env.example`, with a default unless it is a secret.
1. Add the field to `BaseServiceSettings` (`packages/common`) if every service reads it, or else to the service's own `Settings`.
1. For a secret, create `dfo-dev-<name>` in Secret Manager and add a `resolve` line to the `env` recipe in the `justfile`.

`STUDIO_HISTORY` decides how a follow-up turn reads the earlier ones. The default, `split`, gives each conversation one of two arms for a comparison. Setting it to `digest` on the service stops the `full` arm for new turns. `just studio-live` runs `digest` unless the shell or `.env` names another.

## Committed baselines

`just context-baseline` records again what the planner's model is given (`services/harness/tests/fixtures/agents/context_baseline.json`). Run it after a deliberate change to the planner's instructions, tools or history, and review the diff.

## Moving the API pin

The workspace installs `dfo-analysis-engine` and three `dfo-spec-kit` packages from one commit of `apis`, and several fixtures are copied or recorded from the same commit. Do these steps in order. `W` is this checkout, `A` a clean `apis` checkout at the new commit, and `NEW` that commit, which must be pushed.

1. Put `NEW` in the `rev` of every `apis` source in the six `pyproject.toml` files that name one. Then lock and sync. CI refuses two different pins, and a pin that the target branch of `apis` does not contain.

   ```sh
   cd $W && uv lock --upgrade-package dfo-spec-kit --upgrade-package dfo-spec-kit-client-contract \
       --upgrade-package dfo-spec-kit-frame-grammar --upgrade-package dfo-analysis-engine
   uv sync --frozen --all-packages
   cd $A && uv sync --frozen --extra engine --extra eval --extra datasets --extra graph
   ```

1. Copy the two forms of the `/v2` contract. The tests hold every reply of an API double to the closed form, `openapi.strict.json`.

   ```sh
   cp $A/src/dfo_apis/v2/openapi.json $A/contract/v2/openapi.strict.json $W/services/data-mcp/tests/contract-v2/
   ```

   A recorded answer that the new contract refuses is recorded again or corrected. To list every refused reply in one local run, set `STUB_TRANSPORT_REPORT=<file>`. Also read the replies marked `off_contract`, which no test checks.

1. Copy the identity schemas and vectors:

   ```sh
   for f in definition.schema.json derived.schema.json vectors.json; do
     cp $A/contract/identity-v2/$f $W/packages/testkit/src/testkit/identity_v2/$f
   done
   ```

   Then set `SOURCE_REV` in `packages/testkit/src/testkit/identity_v2/__init__.py` to `NEW`, and write `engine.json` beside it again. Its `source_rev` is `NEW`, and each pair's `engine` is what `engine_definition` in `dfo_apis.stores.specs.definition` returns for it. Add a pair for each new vector that states no `steps`. No check compares this file with `apis`.

1. Copy the chart count vectors, and check every copy against `apis`:

   ```sh
   cd $W && python3 - $A/tests/fixtures/chart_count_vectors.json services/harness/tests/fixtures/chart_count_vectors.json $NEW <<'PY'
   import json, pathlib, sys
   source, copy, commit = sys.argv[1:]
   note = f"dfo-apis tests/fixtures/chart_count_vectors.json at {commit[:9]}, as tests/assembler/count_vectors.py writes it; copy it again whenever that file changes"
   body = {"copied_from": note, **json.loads(pathlib.Path(source).read_text())}
   pathlib.Path(copy).write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n")
   PY
   just fixture-copies
   ```

1. Capture the graph fixture of the planner's eval:

   ```sh
   cp $W/evals/tests/planner_entry/graph_v2_capture.py $A/tests/apis/v2/test_ai_graph_capture.py
   cd $A && GRAPH_V2_FIXTURE=$W/evals/src/evals/planner_entry/graph_v2_fixture.json \
       PYTHONPATH=. uv run --no-sync pytest tests/apis/v2/test_ai_graph_capture.py -p no:randomly -o addopts=""
   rm $A/tests/apis/v2/test_ai_graph_capture.py
   ```

1. Record the planner's cases and the calculations against a deployment that serves the pinned contract. A pin whose contract no deployment serves waits for one. These commands store datasets and cards there, so name the deployment on purpose. The chart parity recorder reads that deployment's `LIVE_REFRESH_PRINCIPAL` and `DFO_CALLER_PRINCIPAL` from the shell, which `just` does not fill from `.env`.

   ```sh
   just eval-planner-entry-record                # see evals/src/evals/planner_entry/README.md
   just record-calculations <proxy URL>          # what the fixtures lack; --fresh records the chart parity rows again
   ```

   Edit a planner case only through `load_recording` and `save_recording`, since its file names are hashes of the content.

## Branches

`dev` is the trunk. Its ruleset requires the checks `test`, `lint` and `docker`, and `test` passes only when every job does. A release is a pull request from `dev` into `main`.

## Dependency release age

`uv` skips releases newer than 3 days, and Dependabot waits 7 days. To take a security fix sooner, follow the comment above `exclude-newer` in `pyproject.toml`. The packages from `apis` are moved by hand, as above.
