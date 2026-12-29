# dfo-ai — Developer Commands
# Run 'just' or 'just --list' to see all available targets.
#
# Override defaults from the command line:
#   just PORT=9000 dev
#   just GCP_PROJECT=other-project env

# Passes recipe parameters to a recipe's shell as "$1", "$2", ... besides
# {{...}} text substitution. Recipes forward their arguments as "$@", which
# keeps each one whole and leaves shell metacharacters inert. `{{args}}` joins
# them with spaces for the shell to split again, which breaks a quoted
# argument such as a Langfuse experiment name.
set positional-arguments := true

# Configuration (override any of these from the command line)
ENV_FILE    := ".env"
ENV_SAMPLE  := ".env.example"
GCP_PROJECT := "dev-fin-observatory"

# Host port for the harness dev server. Also written into .env by `just env`.
PORT := "8080"

# The local Postgres `just pg-up` starts: one container, bound to 127.0.0.1,
# holding the harness's own tables and a schema per test.
PG_CONTAINER := "dfo-ai-pg"
PG_PORT      := "55432"
PG_URL       := "postgresql+asyncpg://postgres:postgres@127.0.0.1:" + PG_PORT + "/postgres"

# The database the test recipes point the Postgres-backed fixtures at
# (testkit.postgres, testkit.harness.fixtures, services/harness/tests/conftest.py).
# Set it to use another one.
export HARNESS_TEST_DATABASE_URL := env("HARNESS_TEST_DATABASE_URL", PG_URL)

# The dfo-apis local runs call. `just apis-proxy` serves the dev deployment on
# this port, authenticated as your gcloud account, since Cloud Run IAM guards
# it. A dfo-apis checkout's `just dev` serves a local one on the same port.
APIS_PORT    := "8083"
DFO_APIS_URL := "http://localhost:" + APIS_PORT

# The deployed dev harness `ask-dev` targets, so asking it needs no --url
# typed by hand. Pinned as a literal rather than resolved with `gcloud run
# services describe` on every call: `ask-dev` is interactive and a Cloud Run
# URL is stable across ordinary deploys, only changing if the service is
# torn down and recreated, so a slow gcloud round trip on every question
# isn't worth paying -- update this line if that happens.
STUDIO_DEV_URL := "https://dfo-dev-ai-zms5lj4zhq-nn.a.run.app"

# Show available commands (default)
_default:
    @just --list --unsorted

# ── Setup & Configuration ────────────────────────────

# First-time setup: check prerequisites, create the env file, sync deps, install Chromium, install hooks
setup: _check-prerequisites env
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Syncing dependencies..."
    uv sync --all-packages
    echo ""
    # presentation-mcp's browser tests draw the view page in headless Chromium.
    echo "Installing headless Chromium for the browser tests..."
    uv run playwright install --only-shell chromium
    echo ""
    # The hooks run `just typecheck`, which resolves imports against .venv -- so
    # the workspace has to be synced before the hooks are installed, not after.
    echo "Installing pre-commit hooks..."
    uv run pre-commit install
    echo ""
    echo "Setup complete. Run 'just dev' to start the harness, or 'just doctor' to check the environment."

# Create the local env file, filling secret-backed keys from Secret Manager
env:
    #!/usr/bin/env bash
    set -euo pipefail
    TARGET="{{ENV_FILE}}"
    SAMPLE="{{ENV_SAMPLE}}"
    if [ ! -f "$SAMPLE" ]; then
        echo "Error: $SAMPLE not found. Cannot create env file."
        exit 1
    fi
    if [ ! -f "$TARGET" ]; then
        echo "Copying $SAMPLE -> $TARGET..."
        cp "$SAMPLE" "$TARGET"
        chmod 600 "$TARGET"
        echo ""
    fi
    current() {
        grep -s "^${1}=" "$TARGET" | head -1 | cut -d= -f2-
    }
    write() {
        # Fill the empty KEY= line the sample ships, or append if there is none.
        #
        # Done in bash rather than with `sed -i`, for two reasons: a secret
        # passed as a sed argument is visible to `ps` for the life of the process,
        # and `sed -i.bak` leaves a plaintext copy of the file behind if the run is
        # interrupted between the edit and the cleanup. Here the value only ever
        # lives in a shell variable, and the rewrite lands atomically via mv.
        local key="$1" value="$2" tmp found=0
        tmp=$(mktemp "${TARGET}.XXXXXX")
        chmod 600 "$tmp"
        # `|| [ -n "$line" ]` so a final line with no trailing newline survives.
        while IFS= read -r line || [ -n "$line" ]; do
            if [ "$line" = "${key}=" ]; then
                printf '%s=%s\n' "$key" "$value" >> "$tmp"
                found=1
            else
                printf '%s\n' "$line" >> "$tmp"
            fi
        done < "$TARGET"
        [ "$found" -eq 1 ] || printf '%s=%s\n' "$key" "$value" >> "$tmp"
        mv "$tmp" "$TARGET"
    }
    # key:secret-name:requirement[:blank-message]. Anything not listed here
    # is a non-secret default that ships filled in .env.example and needs no
    # resolution. blank-message explains what staying unset costs for that
    # key specifically -- printing the Langfuse consequence for a key that
    # isn't Langfuse's would be wrong.
    resolve() {
        local key="$1" secret="$2" required="$3"
        local blank_message="${4:-tracing stays off until it is set}"
        local value
        if [ -n "$(current "$key")" ]; then
            echo "  $key already set."
            return
        fi
        # An exported shell variable wins over Secret Manager, so a one-off
        # override works without editing anything: GOOGLE_API_KEY=... just env
        # Prefix that with a space to keep the key out of your shell history.
        value="${!key:-}"
        if [ -n "$value" ]; then
            write "$key" "$value"
            echo "  $key taken from the environment."
            return
        fi
        value=$(just _secret "$secret")
        if [ -n "$value" ]; then
            write "$key" "$value"
            echo "  $key from Secret Manager ($secret)."
        elif [ "$required" = required ]; then
            read -rp "  $key (enter to skip): " value || true
            write "$key" "$value"
            if [ -n "$value" ]; then
                echo "  Set $key."
            else
                echo "  $key left blank -- the harness will not answer until it is set."
            fi
        else
            echo "  $key left blank ($blank_message)."
        fi
    }
    # Carry over keys added to the sample since this .env was written, with the
    # sample's default. This is what keeps a committed non-secret default --
    # like a new MODEL_NAME -- flowing to everyone on a git pull instead of
    # being announced by hand. Commented-out lines are excluded, so optional
    # keys stay opt-in.
    added=0
    while IFS= read -r line; do
        key="${line%%=*}"
        grep -q "^${key}=" "$TARGET" 2>/dev/null && continue
        printf '%s\n' "$line" >> "$TARGET"
        echo "  Added $key from $SAMPLE."
        added=$((added + 1))
    done < <(grep -E '^[A-Z_0-9]+=' "$SAMPLE")
    [ "$added" -gt 0 ] && echo ""

    echo "Checking environment variables..."
    resolve GOOGLE_API_KEY      dfo-dev-gemini-api-key       required
    resolve LANGFUSE_PUBLIC_KEY dfo-dev-langfuse-public-key  optional
    resolve LANGFUSE_SECRET_KEY dfo-dev-langfuse-secret-key  optional
    resolve STUDIO_API_TOKEN    dfo-dev-studio-api-token     optional "studio auth stays open to any non-empty token until it is set"
    resolve MCP_API_TOKEN       dfo-dev-mcp-api-token        optional "the harness mints a per-process token and every external MCP client gets a 401"
    resolve DATASETS_FIRST_PARTY_PRINCIPAL dfo-dev-datasets-first-party-principal optional "Studio's cards spend one shared card allowance"
    resolve LIVE_REFRESH_PRINCIPAL dfo-dev-live-refresh-principal optional "dfo-apis' /internal/ reads and frame refreshes are refused until it is set"
    echo ""
    echo "$TARGET is ready. Run 'just dev' to start the harness."

# Prints the value to stdout (empty if it cannot be resolved); progress and hints
# go to stderr, so this composes as `value=$(just _secret <name>)`. When the exact
# name misses, it retries against the generated-suffix shape some secrets carry
# (dfo-dev-dc-google-maps-api-key-f1c75504), and refuses to guess between two.
#
# Read one secret from Secret Manager
[private]
_secret NAME:
    #!/usr/bin/env bash
    set -euo pipefail
    # stderr goes to a file, not /dev/null, so PERMISSION_DENIED can be told
    # apart from NOT_FOUND.
    err=$(mktemp)
    trap 'rm -f "$err"' EXIT
    if value=$(gcloud secrets versions access latest --secret="{{NAME}}" --project={{GCP_PROJECT}} 2>"$err"); then
        printf '%s' "$value"
        exit 0
    fi
    if grep -q PERMISSION_DENIED "$err"; then
        account=$(gcloud config get-value account 2>/dev/null || true)
        # Secret Manager returns PERMISSION_DENIED instead of NOT_FOUND on
        # purpose, so a caller without access can't probe which secrets exist.
        echo "  Access denied reading {{NAME}} in {{GCP_PROJECT}} as ${account:-the active account} -- a permissions problem, not a naming one." >&2
        echo "  -> ask an owner to run:" >&2
        echo "       gcloud secrets add-iam-policy-binding {{NAME}} --member='user:${account:-YOU@one.org}' --role='roles/secretmanager.secretAccessor' --project={{GCP_PROJECT}}" >&2
        exit 0
    fi
    echo "  {{NAME}} not found by exact name in {{GCP_PROJECT}}. Trying a suffixed match..." >&2
    if ! all=$(gcloud secrets list --project={{GCP_PROJECT}} --format="value(name)" 2>"$err"); then
        if grep -q PERMISSION_DENIED "$err"; then
            # secretAccessor grants versions.access, not secrets.list -- a
            # correctly-provisioned developer still can't list.
            echo "  Can't list secrets in {{GCP_PROJECT}} either -- accessor-only access doesn't include list, which is normal." >&2
            echo "  If '{{NAME}}' really is misnamed, ask someone with broader access to check." >&2
        else
            echo "  gcloud could not list secrets:" >&2
            sed 's/^/    /' "$err" >&2
            echo "  -> run 'gcloud auth login' and confirm access to {{GCP_PROJECT}}, then retry." >&2
        fi
        exit 0
    fi
    # Anchored, and only to the generated-suffix shape. A bare substring match
    # would happily resolve one credential's name to a different secret that
    # merely contains it, and write that value into .env without anyone noticing.
    matches=$(printf '%s\n' "$all" | grep -E "^{{NAME}}(-[A-Za-z0-9]+)?$" || true)
    count=$(printf '%s' "$matches" | grep -c . || true)
    if [ "$count" -eq 0 ]; then
        echo "  No secret matching '{{NAME}}'. Available secrets:" >&2
        printf '%s\n' "$all" | sed 's/^/    /' >&2
        exit 0
    fi
    if [ "$count" -gt 1 ]; then
        echo "  '{{NAME}}' is ambiguous -- $count secrets match:" >&2
        printf '%s\n' "$matches" | sed 's/^/    /' >&2
        echo "  Resolve by hand rather than guess; set the value in .env yourself." >&2
        exit 0
    fi
    name="$matches"
    value=$(gcloud secrets versions access latest --secret="$name" --project={{GCP_PROJECT}} 2>/dev/null || true)
    [ -n "$value" ] && echo "  Matched $name." >&2
    printf '%s' "$value"

# ── Development ──────────────────────────────────────

# google-genai reads GOOGLE_API_KEY straight from the process environment rather
# than through pydantic-settings, so .env has to be exported into the process.
# That's what `uv run --env-file` does here.
#
# The harness runs on the database `_local-database-url` picks.
#
# Run the harness locally, with the MCP services running in its process
dev: _check-env
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -z "$(grep -s '^GOOGLE_API_KEY=' {{ENV_FILE}} | cut -d= -f2-)" ]; then
        echo "ERROR: GOOGLE_API_KEY is blank in {{ENV_FILE}} -- run 'just env' to fill it." >&2
        exit 1
    fi
    echo "Harness → http://localhost:{{PORT}}/healthz"
    echo "  combined MCP     → http://localhost:{{PORT}}/mcp/"
    echo "    (presentation-mcp fetches its release once at startup and registers no tools"
    echo "     unless an apis instance with DFO_PRESENTATION_SURFACE=1 answers)"
    database_url="$({{just_executable()}} --justfile {{justfile()}} _local-database-url)"
    if [ -n "$database_url" ]; then
        export DATABASE_URL="$database_url"
    fi
    PORT={{PORT}} PRESENTATION_PUBLIC_URL=http://localhost:{{PORT}}/mcp/presentation \
        PRESENTATION_RELEASE_REQUIRED=false uv run --env-file {{ENV_FILE}} harness-server

# The database `dev` and `studio-live` run the harness on. Prints nothing when
# the environment or {{ENV_FILE}} configures one, through DATABASE_URL or the
# Cloud SQL Connector's SESSION_STORE_INSTANCE_CONNECTION_NAME, and Docker is
# then not needed. Otherwise it starts `just pg-up`'s Postgres and prints its URL.
_local-database-url:
    #!/usr/bin/env bash
    set -euo pipefail
    configured() {
        [ -n "${!1:-}" ] || [ -n "$(grep -s "^$1=" {{ENV_FILE}} | cut -d= -f2-)" ]
    }
    if configured DATABASE_URL || configured SESSION_STORE_INSTANCE_CONNECTION_NAME; then
        exit 0
    fi
    {{just_executable()}} --justfile {{justfile()}} pg-up >&2
    printf '%s' "{{PG_URL}}"

# Start the local Postgres (postgres:18-alpine on 127.0.0.1 only) and wait until it answers. Safe to repeat.
pg-up:
    #!/usr/bin/env bash
    set -euo pipefail
    if ! docker inspect {{PG_CONTAINER}} >/dev/null 2>&1; then
        docker run -d --name {{PG_CONTAINER}} \
            -e POSTGRES_PASSWORD=postgres \
            -p 127.0.0.1:{{PG_PORT}}:5432 \
            -v {{PG_CONTAINER}}:/var/lib/postgresql \
            postgres:18-alpine >/dev/null
    elif [ "$(docker inspect -f '{{{{.State.Running}}}}' {{PG_CONTAINER}})" != "true" ]; then
        docker start {{PG_CONTAINER}} >/dev/null
    fi
    for _ in $(seq 1 60); do
        if docker exec {{PG_CONTAINER}} pg_isready -U postgres -h 127.0.0.1 >/dev/null 2>&1; then
            echo "Postgres → {{PG_URL}}"
            exit 0
        fi
        sleep 1
    done
    echo "Error: Postgres did not answer within 60 s; see 'docker logs {{PG_CONTAINER}}'." >&2
    exit 1

# Stop the local Postgres and delete its data
pg-down:
    -docker rm -f -v {{PG_CONTAINER}}
    -docker volume rm {{PG_CONTAINER}}

# Leave running in its own terminal while local runs call dfo-apis. Needs
# roles/run.invoker on dfo-dev-apis for your gcloud account.
# Serve the dev dfo-apis on localhost:8083, authenticated as you
apis-proxy:
    gcloud run services proxy dfo-dev-apis --region northamerica-northeast1 \
        --project {{GCP_PROJECT}} --port {{APIS_PORT}}

# Serve the studio surface against the real model and the real platform.
# Needs GOOGLE_API_KEY in {{ENV_FILE}} and dfo-apis at DFO_APIS_URL (`just
# apis-proxy`), and runs on the database `_local-database-url` picks. Costs
# model spend on every turn.
# A plan whose steps include an analysis verb runs and narrates its answer,
# then cannot render a card: the platform refuses a frame_ref an analysis verb
# minted. The turn still reaches `done` with the figures in prose.
studio-live: _check-env _check-apis
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -z "$(grep -s '^GOOGLE_API_KEY=' {{ENV_FILE}} | cut -d= -f2-)" ]; then
        echo "ERROR: GOOGLE_API_KEY is blank in {{ENV_FILE}} -- run 'just env' to fill it." >&2
        exit 1
    fi
    echo "Live studio → http://localhost:{{PORT}}/api/studio/turn (any Bearer token)"
    echo "  platform   → {{DFO_APIS_URL}}"
    echo "  startup takes 15-20s while presentation-mcp fetches its release"
    database_url="$({{just_executable()}} --justfile {{justfile()}} _local-database-url)"
    if [ -n "$database_url" ]; then
        export DATABASE_URL="$database_url"
    fi
    # Every conversation runs the digest history unless the shell or the env
    # file sets STUDIO_HISTORY, so `just eval-studio` live cases stay on
    # one arm. The value exported here would otherwise hide the file's.
    file_history="$(uv run python -c 'import sys; from dotenv import dotenv_values; print(dotenv_values(sys.argv[1]).get("STUDIO_HISTORY") or "")' {{ENV_FILE}})"
    studio_history="${STUDIO_HISTORY:-$file_history}"
    DFO_APIS_URL={{DFO_APIS_URL}} SEED_FIXTURE_FRAMES=true PORT={{PORT}} \
        STUDIO_HISTORY="${studio_history:-digest}" \
        PRESENTATION_PUBLIC_URL=http://localhost:{{PORT}}/mcp/presentation \
        uv run --env-file {{ENV_FILE}} harness-server

# Ask the harness one question from a terminal: POST /api/studio/turn,
# render every frame, and prompt through any plan or elicitation pause --
# no interrupt_id to copy by hand. Works against studio-live or dev (same
# contract, same port). Pass --yes to skip prompts.
# ARGS reaches the script as "$@" (positional-arguments, set above), never
# through {{ARGS}} text substitution -- a question containing shell
# metacharacters (';', quotes, ...) must stay inert, not run as a second
# command. Loads {{ENV_FILE}} when present, matching studio-live, so a real
# STUDIO_API_TOKEN there reaches this script instead of the CLI falling back
# to a token the live server would reject.
ask *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -f "{{ENV_FILE}}" ]; then
        uv run --package evals --env-file {{ENV_FILE}} python -m evals.tools.ask "$@"
    else
        uv run --package evals python -m evals.tools.ask "$@"
    fi

# Ask the deployed dev harness ({{STUDIO_DEV_URL}}) instead of a local one --
# no --url to type or remember. `--url` is its own argv entry placed ahead
# of "$@", not text-substituted into it, so it can't be swallowed by
# `question`'s nargs="+" or reinterpreted as part of the question. Requires
# {{ENV_FILE}} (via _check-env) because the deployed server enforces
# STUDIO_API_TOKEN and rejects the CLI's placeholder with a 401.
ask-dev *ARGS: _check-env
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -z "$(grep -s '^STUDIO_API_TOKEN=' {{ENV_FILE}} | cut -d= -f2-)" ]; then
        echo "ERROR: STUDIO_API_TOKEN is blank in {{ENV_FILE}} -- run 'just env' to fill it; the deployed dev harness enforces it and rejects the CLI's placeholder token." >&2
        exit 1
    fi
    uv run --package evals --env-file {{ENV_FILE}} python -m evals.tools.ask --url {{STUDIO_DEV_URL}} "$@"

# Plain `uv sync` only syncs the (virtual) workspace root -- use this instead.
#
# Install every workspace member into the shared .venv
sync:
    uv sync --all-packages

# ── Evals ────────────────────────────────────────────
#
# Never run in CI: these drive the real agent through the real model, so they
# need a live credential. See evals/README.md.
#
# The real workflow and the served planner run with scripted models, and every model
# request is recorded and checked. Cases marked xfail hold a known gap (see
# evals/src/evals/studio/README.md). CI runs the same battery via
# evals/tests/studio/test_studio_orchestrator_eval.py.
# The studio's model-free contract: deterministic, in-process, no key.
eval-studio-contract: pg-up
    uv run --package evals python -m evals.studio.run --mode scripted

# Start the harness with `just studio-live` first; needs the model key. See
# evals/src/evals/studio/README.md.
# The studio's live cases with the rubric judge.
eval-studio: _check-env
    uv run --env-file {{ENV_FILE}} --package evals python -m evals.studio.run \
        --mode live --url http://localhost:{{PORT}} --judge

# Calls the live planner model; see evals/src/evals/planner_entry/README.md. `arm` names
# one in evals/src/evals/planner_entry/arms.py.
# Run a planner arm against the baseline on every task and write a summary
eval-planner-entry arm *args: _check-env
    uv run --env-file {{ENV_FILE}} --package evals python -m evals.planner_entry.run "$@"

# No model and no network. CI runs the same check via
# evals/tests/planner_entry/test_planner_entry_eval.py.
# Check every planner-entry task's plans and the set's coverage
eval-planner-entry-validate *args:
    uv run --package evals python -m evals.planner_entry.validate "$@"

# No model and no network. Run after a change to what a reference plan compiles to. Exits 1
# and writes nothing when a plan does not compile, naming the reason, such as an unset setting.
# Write the reference plans' calculations that data-mcp's tests compile
eval-planner-entry-calculations:
    uv run --package evals python -m evals.planner_entry.plan_calculations

# Needs a v2 API at DFO_APIS_URL and LIVE_REFRESH_PRINCIPAL in the environment file.
# Record search and skill answers for planner-entry tasks lacking a current recording
eval-planner-entry-record *args: _check-env _check-apis
    V2_GRAPH_ENABLED=true V2_COMPONENTS_ENABLED=true V2_PRESENTATION_ENABLED=true \
    DFO_APIS_URL={{DFO_APIS_URL}} uv run --env-file {{ENV_FILE}} --package evals \
        python -m evals.planner_entry.record "$@"

# `origin` is a proxy to a dfo-apis whose `/v2` takes every form a verb compiles to, and
# has no default, since the recording stores datasets and cards there. Paced under fifteen
# requests a minute, and exits 1 naming what dfo-apis did not build or answer. The calculations
# are recorded again each time. The parity rows send what their fixture lacks, or with `--fresh`
# every request, after deleting the fixture.
# Record the calculations and the chart parity rows the fixtures lack
record-calculations origin *args:
    #!/usr/bin/env bash
    set -uo pipefail
    failed=0
    DFO_APIS_URL={{origin}} uv run --package testkit python -m testkit.derives.record forms || failed=1
    uv run --package harness python \
        services/harness/tests/support/cards/record_chart_parity.py --origin {{origin}} {{args}} || failed=1
    exit $failed

# Needs the LANGFUSE_* keys in .env; see evals/src/evals/planner_entry/README.md.
# Push a planner-entry run directory's records to Langfuse
eval-planner-entry-push run: _check-env
    uv run --env-file {{ENV_FILE}} --package evals python -m evals.planner_entry.langfuse_store push "$@"

# No model. `capture --url <base> --journeys all --out <dir> [--profile all]` runs the
# journeys in evals/src/evals/model_view/journeys/ against <base>/mcp/ with
# MCP_API_TOKEN from {{ENV_FILE}}; `diff <before> <after>` compares two captures.
# Record what a public MCP client's model reads from each tool call
model-view *ARGS: _check-env
    uv run --env-file {{ENV_FILE}} --package evals python -m evals.model_view "$@"

# ── Quality ──────────────────────────────────────────

# Lint (no fixes) + format check, across the whole workspace
lint:
    uv run ruff check .
    uv run ruff format --check .

# Check the import contracts between workspace distributions
lint-imports:
    uv run lint-imports

# Lint and format, applying fixes
fix:
    uv run ruff check --fix .
    uv run ruff format .

# Type check every workspace member, and the evals, with ty
# (services/harness/src covers both harness and planner -- see
# services/harness/pyproject.toml's tool.uv.build-backend.module-name)
typecheck:
    uv run ty check packages/common/src
    uv run ty check packages/testkit/src
    uv run ty check services/harness/src
    uv run ty check services/data-mcp/src
    uv run ty check services/analysis-mcp/src
    uv run ty check services/presentation-mcp/src
    uv run ty check evals/src

# Root pyproject.toml's [tool.pytest.ini_options] lists each member's testpaths
# and sets --import-mode=importlib so same-named test modules across
# packages/services (e.g. test_settings.py) don't collide.
#
# Run every workspace member's test suite in one invocation from the root
test: pg-up
    uv run pytest -n auto

# Confirm the fixtures copied from dfo-apis match dfo-apis at the pinned rev
fixture-copies:
    uv run python .github/scripts/check_apis_copies.py

# Lint the workflow files with the actionlint image and zizmor version CI pins
workflow-lint:
    docker run --rm --volume "$PWD:/repo" --workdir /repo rhysd/actionlint:1.7.12@sha256:b1934ee5f1c509618f2508e6eb47ee0d3520686341fec936f3b79331f9315667 -color
    uvx zizmor==1.33.1 --offline .github

# CI runs one more job than `check`, the image build, which `docker-build`
# runs locally.
#
# The lint, test and workflow-lint jobs CI runs, one after another. Green
# predicts green
check: lint lint-imports typecheck fixture-copies workflow-lint test

# Build context is the repo root, so the Dockerfile's paths resolve from there.
#
# Build the Cloud Run image the way CI's docker job does
docker-build:
    docker buildx build -f deploy/Dockerfile.ai -t dfo-ai:local .

# --- Per-package test shortcuts ---
#
# The workspace root's pyproject.toml carries the only [tool.pytest.ini_options]
# table in the tree, so pytest's rootdir is always the workspace root, whatever
# path or package these point at (including a bare `pytest services/X/tests`
# run directly). That keeps the workspace conftest.py, the one that isolates the
# suite from a local .env, in scope for every invocation. Coverage flags live
# here rather than in each member's pyproject.toml so that table stays absent.
# A `[tool.pytest.ini_options]` table there would shadow the root one for any
# pytest invocation that resolves to it, dropping the workspace conftest.py
# silently. test_single_workspace_pytest_config.py guards against that.

test-common:
    uv run --package common pytest packages/common -v \
        --cov=packages/common/src/common --cov-report=term --cov-report=xml

test-harness: pg-up
    uv run --package harness pytest services/harness/tests -v \
        --cov=services/harness/src/harness \
        --cov-report=term --cov-report=xml

test-data-mcp:
    uv run --package data_mcp pytest services/data-mcp/tests -v \
        --cov=services/data-mcp/src/data_mcp --cov-report=term --cov-report=xml

test-analysis-mcp:
    uv run --package analysis_mcp pytest services/analysis-mcp/tests -v \
        --cov=services/analysis-mcp/src/analysis_mcp --cov-report=term --cov-report=xml

test-presentation-mcp:
    uv run --package presentation_mcp pytest services/presentation-mcp/tests -v \
        --cov=services/presentation-mcp/src/presentation_mcp --cov-report=term --cov-report=xml

# Peak memory and wall time of the frame path at 50k, 60k and 250k rows, and the frame row
# budget they imply at `--memory-mib` (default 2048). Pass `--out FILE` to keep the JSON,
# `--rows N` or `--steps a,b` to narrow it (see packages/common/benchmarks/bench_frames.py)
bench-frames *args:
    uv run python packages/common/benchmarks/bench_frames.py "$@"

# Regenerate data-mcp's Graph API wire models from the committed schema snapshot
graph-models:
    GRAPH_WIRE_UPDATE=1 uv run pytest services/data-mcp/tests/upstream/test_graph_wire.py -q

# Reads DFO_APIS_URL (`just apis-proxy`) unless given a url.
# Refresh the Graph v2 contract from the service's OpenAPI document.
graph-schema url=DFO_APIS_URL: (_check-apis url)
    curl -fsS "{{url}}/v2/openapi.json" | python3 services/data-mcp/scripts/snapshot_graph_contract.py > services/data-mcp/tests/fixtures/upstream/graph_v2_openapi.json

# Keep the independently generated v1 models available while legacy reads remain in service.
graph-schema-v1 url=DFO_APIS_URL: (_check-apis url)
    curl -fsS "{{url}}/api/graph/json-schema" | python3 -c 'import json, sys; print(json.dumps(json.load(sys.stdin), indent=2, sort_keys=True))' > services/data-mcp/tests/fixtures/upstream/graph_api_schema.json
    curl -fsS "{{url}}/api/graph/capabilities" | python3 -c 'import json, sys; print(json.dumps(json.load(sys.stdin), indent=2, sort_keys=True))' > services/data-mcp/tests/fixtures/upstream/graph_api_capabilities.json

# Re-measure analysis-mcp's aggregate digest corpus and rewrite its committed baseline
analysis-digest-baseline:
    DIGEST_BASELINE_UPDATE=1 uv run pytest services/analysis-mcp/tests/digest/test_digest_budget.py -q

# Re-measure what the served planner's model is handed and rewrite the committed
# composition baseline. Run after any deliberate change to the planner's
# instruction, its tool declarations, its brief or the history a run sends. The
# diff of services/harness/tests/fixtures/agents/context_baseline.json is the review artifact.
context-baseline:
    CONTEXT_BASELINE_UPDATE=1 uv run pytest services/harness/tests/agents/host/test_context_budget.py --confcutdir=. -q

# ── Diagnostics ──────────────────────────────────────

# Check the local environment: tooling, gcloud auth, env file, workspace, hooks
doctor:
    #!/usr/bin/env bash
    echo "Tooling:"
    for tool in uv gcloud gh git; do
        if command -v "$tool" >/dev/null 2>&1; then
            echo "  ok    $tool"
        else
            echo "  MISS  $tool"
        fi
    done
    echo ""
    echo "GCP ({{GCP_PROJECT}}):"
    account=$(gcloud config get-value account 2>/dev/null || true)
    if [ -n "$account" ] && [ "$account" != "(unset)" ]; then
        echo "  ok    authenticated as $account"
    else
        echo "  MISS  not authenticated -- run 'gcloud auth login'"
    fi
    if [ -f "$HOME/.config/gcloud/application_default_credentials.json" ]; then
        echo "  ok    application default credentials"
    else
        echo "  MISS  no ADC -- run 'gcloud auth application-default login'"
    fi
    # secretAccessor doesn't grant secrets.list, so gating on that call would
    # flag a correctly-provisioned developer. Probe specific secrets instead.
    check_secret() {
        local name="$1" required="$2"
        if gcloud secrets versions access latest --secret="$name" --project={{GCP_PROJECT}} >/dev/null 2>&1; then
            echo "  ok    $name"
        elif [ "$required" = required ]; then
            echo "  MISS  $name -- not readable (missing grant, or 'just env' needs it)"
        else
            echo "  off   $name -- not readable (tracing stays off; grant is optional)"
        fi
    }
    check_secret dfo-dev-gemini-api-key      required
    check_secret dfo-dev-langfuse-public-key optional
    check_secret dfo-dev-langfuse-secret-key optional
    echo ""
    echo "Env file ({{ENV_FILE}}):"
    if [ ! -f "{{ENV_FILE}}" ]; then
        echo "  MISS  not found -- run 'just env'"
    else
        # Required to answer a question at all; the Langfuse pair only gates tracing.
        for key in GOOGLE_API_KEY DFO_APIS_URL MODEL_NAME; do
            if [ -n "$(grep -s "^${key}=" {{ENV_FILE}} | head -1 | cut -d= -f2-)" ]; then
                echo "  ok    $key"
            else
                echo "  MISS  $key -- run 'just env'"
            fi
        done
        for key in LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_BASE_URL; do
            if [ -n "$(grep -s "^${key}=" {{ENV_FILE}} | head -1 | cut -d= -f2-)" ]; then
                echo "  ok    $key"
            else
                echo "  off   $key (tracing disabled)"
            fi
        done
        # A key added to the sample after a developer's .env was written would
        # otherwise sit unnoticed until the code that reads it fails.
        missing=$(comm -23 \
            <(grep -oE '^[A-Z_0-9]+=' {{ENV_SAMPLE}} | sort -u) \
            <(grep -oE '^[A-Z_0-9]+=' {{ENV_FILE}} | sort -u))
        if [ -n "$missing" ]; then
            echo "  NOTE  keys in {{ENV_SAMPLE}} but not in {{ENV_FILE}}:"
            printf '%s\n' "$missing" | sed 's/=$//; s/^/          /'
            echo "        run 'just env' to add them"
        fi
    fi
    echo ""
    echo "Workspace:"
    if [ -d .venv ]; then
        echo "  ok    .venv present"
    else
        echo "  MISS  no .venv -- run 'just sync'"
    fi
    if [ -f .git/hooks/pre-commit ]; then
        echo "  ok    pre-commit hooks installed"
    else
        echo "  MISS  hooks not installed -- run 'uv run pre-commit install'"
    fi

# ── Internal ─────────────────────────────────────────

_check-env:
    #!/usr/bin/env bash
    if [ ! -f "{{ENV_FILE}}" ]; then
        echo "Error: {{ENV_FILE}} not found."
        echo "Run 'just setup' or 'just env' first."
        exit 1
    fi

_check-apis url=DFO_APIS_URL:
    #!/usr/bin/env bash
    if ! curl -s -o /dev/null --max-time 5 "{{url}}"; then
        echo "Error: nothing answers at {{url}}." >&2
        echo "Run 'just apis-proxy' in another terminal, or start dfo-apis locally on that port." >&2
        exit 1
    fi

_check-prerequisites:
    #!/usr/bin/env bash
    set -euo pipefail
    missing=()
    for tool in uv gcloud; do
        command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
    done
    if [ ${#missing[@]} -gt 0 ]; then
        echo "Error: missing prerequisites: ${missing[*]}"
        echo "  uv:     https://docs.astral.sh/uv/getting-started/installation/"
        echo "  gcloud: https://cloud.google.com/sdk/docs/install"
        exit 1
    fi
    account=$(gcloud config get-value account 2>/dev/null || true)
    if [ -z "$account" ] || [ "$account" = "(unset)" ]; then
        echo "Error: gcloud is not authenticated. Run 'gcloud auth login'."
        exit 1
    fi
    echo "Prerequisites ok (gcloud: $account)."
