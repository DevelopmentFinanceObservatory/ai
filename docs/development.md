# Maintainer notes

Setup, configuration, and upgrade notes for ONE maintainers. These steps need access to the `dev-fin-observatory` Google Cloud project. Contributor guidance is in [CONTRIBUTING.md](../CONTRIBUTING.md), and deploys are covered in [deploy/README.md](../deploy/README.md).

## Local setup with cloud access

You need [`just`](https://github.com/casey/just), [`uv`](https://docs.astral.sh/uv/), the `gcloud` CLI, and access to the `dev-fin-observatory` project.

```bash
gcloud auth login
gcloud auth application-default login
just setup    # env file, dependencies, pre-commit hooks
just dev      # harness on :8080
```

Recipes that call `apis` (`just dev`, `just studio-live`, `just eval-planner-entry-record`, `just graph-schema`) reach it at `DFO_APIS_URL`, `http://localhost:8083` by default. Cloud Run IAM guards the dev deployment, so serve it on that port from a second terminal:

```bash
just apis-proxy   # gcloud run services proxy dfo-dev-apis --region northamerica-northeast1 --project dev-fin-observatory --port 8083
```

The proxy signs each request as your gcloud account, which needs `roles/run.invoker` on `dfo-dev-apis`. A local `apis` checkout's `just dev` serves the same port instead.

`just setup` is safe to re-run and skips what is already done. It checks prerequisites, builds `.env`, syncs the workspace members into the shared `.venv`, and installs pre-commit hooks. `just doctor` checks tooling, gcloud auth, which config keys resolved, and whether the workspace is synced, and prints the command that fixes anything it finds.

### Running against a `/v2` API

Calculations are computed by dfo-apis' `/v2` routes, so trying one in Studio needs a deployment that serves them. Its proxy takes the place of `just apis-proxy` on port 8083, and the harness needs no other address:

```bash
gcloud run services proxy <service> --region <region> --project <project> --port 8083
V2_GRAPH_ENABLED=true V2_PRESENTATION_ENABLED=true just dev   # from a second terminal
```

Your gcloud account needs `roles/run.invoker` on that service. Every dataset, version and card a turn makes is stored in that deployment, and its limits count the calls. `just record-calculations http://localhost:8083` records through the same proxy (step 6 of [Moving the API pin](#moving-the-api-pin)).

Three flags, all off by default, move reads and writes from `/api` to the newer routes:

- `V2_GRAPH_ENABLED` reads names, labels and source documentation from `/internal/graph/`. With it off they come from `/api/graph/`.
- `V2_PRESENTATION_ENABLED` reads the chart catalogue from `/internal/presentation/catalogue`. With it off it comes from `/api/presentation/release`, and a dataset's facts and drawing from `/api/presentation/frames/`, which holds no calculated dataset. A calculation is then computed and cannot be charted.
- `V2_COMPONENTS_ENABLED` stores charts as `/v2/components` and reads their drawings from `/internal/presentation/`. With it off they are stored as `/api/presentation/components`. A component needs a visitor whom the website names, so a chart made in a local Studio with this flag on is refused `unauthenticated`. Leave it off locally.

Each flag needs `LIVE_REFRESH_PRINCIPAL`, which must equal the deployment's own value, since dfo-apis admits an `/internal/` read only with it. The harness refuses to start with a flag on and the variable blank. With all three off, plans, calculations and charts of retrieved datasets work without it.

Every plan needs `DATASETS_FIRST_PARTY_PRINCIPAL`, whatever the flags: the planner reads the scope words of the question through a route that admits only its holder. The harness refuses to start without a value, and with another deployment's value each plan ends on that read. `just env` fills in the dev deployment's. Leave `DFO_CALLER_PRINCIPAL` blank unless it equals the deployment's, since `/v2` answers a wrong one with `401 unauthenticated`. Without it your calls count against your own address.

## Configuration

Local config lives in `.env` at the workspace root. It is generated and gitignored, and `just env` builds it from `.env.example`. Two kinds of value live there.

Secrets come from Secret Manager in `dev-fin-observatory`:

| Key                                          | Secret                                                       |
| -------------------------------------------- | ------------------------------------------------------------ |
| `GOOGLE_API_KEY`                             | `dfo-dev-gemini-api-key` (shared with `dcp` and `apis`)      |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | `dfo-dev-langfuse-public-key`, `dfo-dev-langfuse-secret-key` |
| `LIVE_REFRESH_PRINCIPAL`                     | `dfo-dev-live-refresh-principal`                             |

Everything else (`MODEL_NAME`, `DFO_APIS_URL`, `LANGFUSE_BASE_URL`, `PORT`) is a committed default in `.env.example`, so git distributes it. `just env` carries new keys into an existing `.env` on the next run, and `just doctor` reports when yours has fallen behind.

Each key resolves in order: a value already in `.env`, then an exported shell variable, then Secret Manager. Existing values survive, so re-running `just env` after an edit is safe, and a one-off override needs no file edit. `MODEL_NAME` and `PLANNER_MODEL_NAME` both name `gemini-helium`, and the harness refuses to start on any other model. Because `just env` keeps existing `.env` values, a `.env` that names another model keeps it: set both `MODEL_NAME` and `PLANNER_MODEL_NAME` to `gemini-helium` in it by hand.

`just dev` runs Studio under `STUDIO_HISTORY=split`, the code default, so a new conversation takes the `digest` or the `full` history arm by a hash of its id. `just studio-live` runs `digest` unless the shell or `.env` sets `STUDIO_HISTORY`. Set `STUDIO_HISTORY=digest` or `full` to run one arm; [services/harness/README.md](../services/harness/README.md) describes both arms and the setting.

With any Langfuse credential missing, the run starts anyway. Traces go to `OTEL_EXPORTER_OTLP_ENDPOINT` when it is set, and tracing is off otherwise. `/healthz` reports the resolved state as `telemetry: langfuse`, `otel` or `off`.

To rotate a credential, add a new version to the secret in Secret Manager, delete that line from your `.env`, and run `just env`.

### Adding a config key

1. Add it to `.env.example`. Give it a default value if it is not a secret.
1. Add the field to `BaseServiceSettings` (`packages/common`) if every service reads it, or to that service's own `Settings` subclass if one does.
1. For a secret, create it in Secret Manager as `dfo-dev-<name>` and add a `resolve` line to the `env` recipe in the `justfile`.

## Committed baselines

`analysis-mcp`'s digest corpus (`services/analysis-mcp/tests/support/digest_corpus.py`) measures the model-facing character cost of its aggregate digests against a committed baseline and a per-case budget. The budgets fail only when a case grows past its budget. A deliberate digest change that moves the recorded numbers means running `just analysis-digest-baseline`, so the committed record stays current, and reviewers read the regenerated baseline's diff.

`services/harness/tests/fixtures/agents/context_baseline.json` records what the planner model is handed. Regenerate it with `just context-baseline` after a deliberate change to the planner's instructions, tool surface, or history handling.

## Moving the API pin

Four workspace dependencies come from the dfo-apis repository at one commit: `dfo-analysis-engine`, `dfo-spec-kit`, `dfo-spec-kit-frame-grammar` and `dfo-spec-kit-client-contract`. Several fixtures are copied, projected or recorded from dfo-apis at that commit, and each names it or must match it. A pin move runs the steps below in order. `W` is this checkout, `A` a clean dfo-apis checkout detached at the new commit `NEW`, and `S` a scratch directory.

1. Replace the old commit with `NEW` in the `rev` of every dfo-apis source in the six `pyproject.toml` files that name one (`packages/common`, `packages/testkit`, `services/analysis-mcp`, `services/data-mcp`, `services/harness` and `services/presentation-mcp`), then lock and sync. The lint job checks the lock with `uv lock --check`, and its "Verify the API pin" step runs `services/analysis-mcp/tests/runner_record/pins.py`, which refuses two pins, and checks that the dfo-apis target branch contains the pin.

    ```sh
    cd $W && uv lock --upgrade-package dfo-spec-kit --upgrade-package dfo-spec-kit-client-contract \
        --upgrade-package dfo-spec-kit-frame-grammar --upgrade-package dfo-analysis-engine
    uv sync --frozen --all-packages
    cd $A && uv sync --frozen --extra engine --extra eval --extra datasets --extra graph
    ```

2. Copy both forms of the `/v2` contract. `testkit.v2_contract` reads `openapi.strict.json`, the closed form, and the root `conftest.py` holds every reply dfo-ai's dfo-apis clients receive in the suites to it (`testkit.apis_clients`), so a double that states a member or a value the new contract lacks fails its test. `openapi.json` is the published form, whose replies are open: the fixture projection of step 3 is stamped with its digest, dfo-apis' `scripts.check_consumer_fixtures` compares it with the pin, and four test modules read its routes and schemas. `STUB_TRANSPORT_REPORT=<file>` lists every refused reply in one local run; a run with `CI` set refuses the variable. Read the replies marked `off_contract` again too: they are served unchecked, and the new contract can list a code or a member the old one lacked. `test_every_refusal_code_a_child_writes_is_one_mcp_can_send[presentation-mcp]` (`services/harness/tests/public_mcp/test_combined.py`) fails at a pin whose registry lacks a code presentation-mcp states for itself.

    ```sh
    cp $A/src/dfo_apis/v2/openapi.json $A/contract/v2/openapi.strict.json $W/services/data-mcp/tests/contract-v2/
    ```

    Copy the scenario answers the harness tests read too. Each file under `services/harness/tests/fixtures/answers_v2/` is dfo-apis' of the same name in `contract/client/scenarios-v2/`.

    ```sh
    cd $W/services/harness/tests/fixtures/answers_v2 && find . -name '*.json' | while read -r f; do
      cp $A/contract/client/scenarios-v2/$(basename $f) $f
    done
    ```

    Copy the version 2 identity schemas and vectors, set `SOURCE_REV` in `packages/testkit/src/testkit/identity_v2/__init__.py` to `NEW`, and write `engine.json` again: `source_rev` is `NEW`, and each pair's `engine` is what dfo-apis' `dfo_apis.stores.specs.definition.engine_definition` returns for the pair's `definition`, or for the vector of its name. Add a pair for each new vector that states no `steps`. No check compares `engine.json` with dfo-apis, since it has no source file there.

    ```sh
    for f in definition.schema.json derived.schema.json vectors.json; do
      cp $A/contract/identity-v2/$f $W/packages/testkit/src/testkit/identity_v2/$f
    done
    ```

    Then copy the chart count vectors, which keep a `copied_from` note of their own. The lint job runs `just fixture-copies`, which fetches both forms of the contract, the identity files, the scenario answers and the vectors from dfo-apis at the pinned commit and refuses a copy that differs, so `NEW` must be pushed.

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

3. Project `services/data-mcp/tests/fixtures-v2/` with dfo-apis' projector. The projector reads the v1 planner-entry recordings, which `check_consumer_fixtures` takes from dfo-ai commit `89f078c6161ee580d2c4ad91fb64f6ca0ec667d3` (`_AI_V1`), so the projection runs over a root that holds this checkout's consumer paths (`check_consumer_fixtures._PATHS["ai"]`) with those recordings laid over them. `check_consumer_fixtures` checks the result against a dfo-ai commit, and the pytest shards read it.

    ```sh
    R=$S/ai-root && mkdir -p $R
    for p in evals packages/common/tests packages/testkit services/data-mcp/tests/fixtures \
        services/data-mcp/tests/fixtures-v2 services/data-mcp/tests/contract-v2 services/harness/tests; do
      mkdir -p $R/$(dirname $p) && cp -R $W/$p $R/$p
    done
    git -C $W archive 89f078c6161ee580d2c4ad91fb64f6ca0ec667d3 -- evals/src/evals/planner_entry/cases \
        services/harness/tests/fixtures/cards/chart_parity_replies.json \
        evals/tests/planner_entry/planner_entry_data/us-oda-kenya-scope.json \
        evals/tests/planner_entry/planner_entry_data/growth-uk-oda-kenya.json | tar -x -C $R
    ln -s $A/contract $R/contract
    cd $A && .venv/bin/python scripts/project_consumer_fixtures.py --out $R --repo ai=$R --consumer ai
    rsync -a --delete $R/services/data-mcp/tests/fixtures-v2/ $W/services/data-mcp/tests/fixtures-v2/
    ```

4. Record the analysis fixtures. The recording edits fixtures and syncs its environment as it runs, so it works in `C`, a copy of this checkout with an environment of its own, and the fixtures are copied back. `services/analysis-mcp/tests/opspec/test_fixtures.py` refuses a fixture or replies file stamped with another commit, and the lint job's "Verify the API pin" step runs `check_renderings.py` inside dfo-apis at the pin.

    ```sh
    export SEARCH_GRAPH_BASE=https://graph.offline.invalid
    C=$S/ai-copy && rsync -a --exclude .venv $W/ $C/ && (cd $C && uv sync --frozen --all-packages)
    F=services/analysis-mcp/tests/fixtures && R4=$C/services/analysis-mcp/tests/runner_record
    cd $A && PYTHONPATH=. uv run --no-sync python $R4/check_renderings.py
    PYTHONPATH=. uv run --no-sync python $R4/bounded_summaries.py $C/$F/bounded_summaries.json $NEW
    cd $C && DIGEST_FACTS_RECORD=$S/digest_req.json uv run --package analysis_mcp \
        pytest services/analysis-mcp/tests -q -p no:cacheprovider
    rm $C/$F/digest_engine_facts.json
    cd $A && PYTHONPATH=. uv run --no-sync python $R4/engine_facts.py \
        $S/digest_req.json $C/$F/digest_engine_facts.json $NEW
    cd $C && uv run --package analysis_mcp python $R4/record.py $A $S/rec-analysis
    rsync -a $C/$F/ $W/$F/
    ```

5. Capture the planner-entry graph fixture from dfo-apis' graph TestClient, as `evals/tests/planner_entry/graph_v2_capture.py` describes. `test_planner_entry_eval.py` replays it through data-mcp's typed node and members reads.

    ```sh
    cp $W/evals/tests/planner_entry/graph_v2_capture.py $A/tests/apis/v2/test_ai_graph_capture.py
    cd $A && GRAPH_V2_FIXTURE=$W/evals/src/evals/planner_entry/graph_v2_fixture.json \
        PYTHONPATH=. uv run --no-sync pytest tests/apis/v2/test_ai_graph_capture.py -p no:randomly -o addopts=""
    rm $A/tests/apis/v2/test_ai_graph_capture.py
    ```

6. Record the planner-entry cases and the chart parity fixture against a deployed dfo-apis that serves the pinned contract. `just eval-planner-entry-record` records the cases (`evals/src/evals/planner_entry/README.md`), and `services/harness/tests/support/cards/record_chart_parity.py --origin <proxy URL> --fresh`, naming the deployment's proxy, records the chart parity fixture. The recorder writes to that origin and has no default for it. Leave `V2_GRAPH_ENABLED` off for both: the tests replay the names from `/api/graph/`. The planner-entry cases are content-addressed, so an edit to one goes through `load_recording` and `save_recording`. The pytest shards replay both, and the chart parity replay holds every `/v2`, `/v` and `/internal` reply to the contract copy. `just record-calculations <proxy URL>` sends only what the fixture lacks, or every request with `--fresh`, with the `testkit.derives` recordings `forms` stands for (`testkit.derives.record`), and exits 1 naming what dfo-apis did not build. `record_chart_parity.py` is the one way to make the chart parity fixture, so a pin whose contract no deployment serves waits for one that does. It first stores the datasets its frames read, under the ids they have in `services/data-mcp/tests/fixtures-v2/imports.json`.

7. Record the harness runner replies last, since they replay requests the earlier fixtures shape. Each round reruns the listed test files and answers the requests it found unanswered; a test whose requests depend on earlier answers adds one round per step, so a pin move takes about six rounds. The files below send every request in the fixture. They take about 20 minutes in all; the whole harness suite takes two to three hours at two workers. If the new key set misses a request that the old one has, a test file outside the list sends it: add that file and record again. Until the recording at the new pin lands, `test_runner_replies_are_recorded_at_the_engine_pin[harness]` fails locally and in CI. Compare the new key set with the old one: a request that loses its reply passes the suite and fails only when that test next runs live. The pytest shards replay the fixture, and `test_fixtures.py` refuses one stamped with another commit.

    ```sh
    rsync -a --exclude .venv $W/ $C/
    H=services/harness/tests
    cd $C && uv run --package harness python services/analysis-mcp/tests/runner_record/record.py $A $S/rec-harness \
        --package harness --fixture services/harness/tests/fixtures/runner_replies.json \
        $H/pipeline/execution/test_wide_frame.py \
        $H/cards/rolling/test_cards.py \
        $H/test_converted_frame_pins.py \
        $H/tools/test_orchestrator_tools.py \
        $H/public_mcp/test_combined.py \
        $H/studio/routes/test_routes.py \
        $H/public_mcp/tools/test_macros.py \
        $H/pipeline/execution/test_recording_surface.py \
        $H/studio/clients/test_executor.py \
        $H/pipeline/surface/test_parent.py \
        $(git ls-files "$H/test_legacy_*.py" "$H/**/test_legacy_*.py" | sort -u)
    cp $C/services/harness/tests/fixtures/runner_replies.json $W/services/harness/tests/fixtures/
    ```

## Definition store in deployment

`data-mcp`'s definition store persists the definitions `search` mints until the first `get_data` registers them permanently. With `DEFINITION_STORE_BUCKET` unset it uses an in-memory store instead of GCS. That is fine for local development and for a single Cloud Run instance. With several instances behind one service, every other instance refuses `get_data` with `definition_not_held` for an id this instance minted, so the lifespan in `server.py` logs a warning when the bucket is unset and `K_SERVICE` (Cloud Run's service marker) is set.

## Branches and deploys

`dev` is the trunk. CI runs `lint`, `pytest` (four shards), `browser`, `docker`, and `workflow-lint` on every ready pull request into `dev` or `main`, and an aggregate `test` job that passes only when all of them do. The dev ruleset requires `test`, `lint`, and `docker`. CI has no push trigger of its own. `deploy-dev.yml` and `deploy-prod.yml` each call `ci.yml` on every push to `dev` or `main`, and deploy only once it passes. A release is a pull request from `dev` into `main`. Deploys run one at a time in push order. Each push deploys only when the commit of the image the service's latest ready revision serves lacks a change to a file the image or the deploy steps use; changes only to docs, tests, evals, scripts and other files outside the image do not deploy, and `.github/scripts/deploy_needed.sh` holds that list. The comparison runs between the two commits, so a push that replaced a waiting run deploys that run's changes too, and a re-run of an older run cannot roll the service back. A manual dispatch always deploys. No deploy config sets `STUDIO_HISTORY`, so each service runs the code default, `split`; setting `STUDIO_HISTORY=digest` on the service stops the `full` arm for every new turn and keeps each conversation's stored arm.

CI builds one image and updates the existing Cloud Run service. The `infra` repository owns the service definition, including its runtime secrets. The `.env` flow above is for local development only. [deploy/README.md](../deploy/README.md) has the full division of responsibilities and the GitHub Environment setup.

## Dependency release age

`uv` skips any release newer than 3 days (`exclude-newer` in the root `pyproject.toml`), and Dependabot waits 7 days before it opens a pull request, so a version arrives only after `uv` admits it. To take a fresh security fix sooner, follow the comment above `exclude-newer` in `pyproject.toml`. The two git-rev dependencies are bumped by hand.
