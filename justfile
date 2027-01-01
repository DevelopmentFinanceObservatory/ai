# Run `just` to list the recipes. Override a default as in `just PORT=9000 dev`.

# Recipes forward their arguments as "$@", which keeps a quoted argument whole and shell
# characters inert. `{{args}}` would split it.
set positional-arguments := true

ENV_FILE    := ".env"
ENV_SAMPLE  := ".env.example"
GCP_PROJECT := "dev-fin-observatory"

PORT := "8080"

PG_CONTAINER := "dfo-ai-pg"
PG_PORT      := "55432"
PG_URL       := "postgresql+asyncpg://postgres:postgres@127.0.0.1:" + PG_PORT + "/postgres"

# Set it to run the tests on another database.
export HARNESS_TEST_DATABASE_URL := env("HARNESS_TEST_DATABASE_URL", PG_URL)

APIS_PORT    := "8083"
DFO_APIS_URL := "http://localhost:" + APIS_PORT

# Changes only if the service is deleted and made again.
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
    echo "Installing headless Chromium for the browser tests..."
    uv run playwright install --only-shell chromium
    echo ""
    # The hooks run `just typecheck`, which needs the synced .venv.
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
        # In bash and not `sed -i`, which would show a secret to `ps` and could leave a copy of
        # the file behind.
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
    # key, secret name, required or optional, and what a blank value costs.
    resolve() {
        local key="$1" secret="$2" required="$3"
        local blank_message="${4:-tracing stays off until it is set}"
        local value
        if [ -n "$(current "$key")" ]; then
            echo "  $key already set."
            return
        fi
        # An exported shell variable wins over Secret Manager.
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
    # Adds the keys that .env.example has gained. Commented-out keys stay opt-in.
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
    resolve DATASETS_FIRST_PARTY_PRINCIPAL dfo-dev-datasets-first-party-principal optional "the harness refuses to start until it or APIS_SERVICE_ACCOUNT is set"
    resolve LIVE_REFRESH_PRINCIPAL dfo-dev-live-refresh-principal optional "the harness refuses to start until it or APIS_SERVICE_ACCOUNT is set"
    echo ""
    echo "$TARGET is ready. Run 'just dev' to start the harness."

# Prints only the value to stdout. Some secrets have a generated suffix, so it tries that
# form too, and refuses to choose between two.
#
# Read one secret from Secret Manager
[private]
_secret NAME:
    #!/usr/bin/env bash
    set -euo pipefail
    err=$(mktemp)
    trap 'rm -f "$err"' EXIT
    if value=$(gcloud secrets versions access latest --secret="{{NAME}}" --project={{GCP_PROJECT}} 2>"$err"); then
        printf '%s' "$value"
        exit 0
    fi
    if grep -q PERMISSION_DENIED "$err"; then
        account=$(gcloud config get-value account 2>/dev/null || true)
        echo "  Access denied reading {{NAME}} in {{GCP_PROJECT}} as ${account:-the active account} -- a permissions problem, not a naming one." >&2
        echo "  -> ask an owner to run:" >&2
        echo "       gcloud secrets add-iam-policy-binding {{NAME}} --member='user:${account:-YOU@one.org}' --role='roles/secretmanager.secretAccessor' --project={{GCP_PROJECT}}" >&2
        exit 0
    fi
    echo "  {{NAME}} not found by exact name in {{GCP_PROJECT}}. Trying a suffixed match..." >&2
    if ! all=$(gcloud secrets list --project={{GCP_PROJECT}} --format="value(name)" 2>"$err"); then
        if grep -q PERMISSION_DENIED "$err"; then
            echo "  Can't list secrets in {{GCP_PROJECT}} either -- accessor-only access doesn't include list, which is normal." >&2
            echo "  If '{{NAME}}' really is misnamed, ask someone with broader access to check." >&2
        else
            echo "  gcloud could not list secrets:" >&2
            sed 's/^/    /' "$err" >&2
            echo "  -> run 'gcloud auth login' and confirm access to {{GCP_PROJECT}}, then retry." >&2
        fi
        exit 0
    fi
    # Anchored, so that no other secret whose name contains this one can match.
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

# Print the local database's URL, or nothing when .env or the shell configures one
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

# Needs roles/run.invoker on dfo-dev-apis.
# Serve the dev dfo-apis on localhost:8083, authenticated as you
apis-proxy:
    gcloud run services proxy dfo-dev-apis --region northamerica-northeast1 \
        --project {{GCP_PROJECT}} --port {{APIS_PORT}}

# Serve Studio against the real model and API; needs `just apis-proxy` and costs model spend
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
    # One history arm, so that the eval's cases compare.
    file_history="$(uv run python -c 'import sys; from dotenv import dotenv_values; print(dotenv_values(sys.argv[1]).get("STUDIO_HISTORY") or "")' {{ENV_FILE}})"
    studio_history="${STUDIO_HISTORY:-$file_history}"
    DFO_APIS_URL={{DFO_APIS_URL}} SEED_FIXTURE_FRAMES=true PORT={{PORT}} \
        STUDIO_HISTORY="${studio_history:-digest}" \
        PRESENTATION_PUBLIC_URL=http://localhost:{{PORT}}/mcp/presentation \
        uv run --env-file {{ENV_FILE}} harness-server

# Ask the local harness one question and answer its plans and questions; --yes skips them
ask *ARGS:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -f "{{ENV_FILE}}" ]; then
        uv run --package evals --env-file {{ENV_FILE}} python -m evals.tools.ask "$@"
    else
        uv run --package evals python -m evals.tools.ask "$@"
    fi

# Ask the deployed dev harness one question
ask-dev *ARGS: _check-env
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -z "$(grep -s '^STUDIO_API_TOKEN=' {{ENV_FILE}} | cut -d= -f2-)" ]; then
        echo "ERROR: STUDIO_API_TOKEN is blank in {{ENV_FILE}} -- run 'just env' to fill it; the deployed dev harness enforces it and rejects the CLI's placeholder token." >&2
        exit 1
    fi
    uv run --package evals --env-file {{ENV_FILE}} python -m evals.tools.ask --url {{STUDIO_DEV_URL}} "$@"

# Install every workspace member into the shared .venv
sync:
    uv sync --all-packages

# ── Evals ────────────────────────────────────────────

# The studio's model-free contract: deterministic, in-process, no key.
eval-studio-contract: pg-up
    uv run --package evals python -m evals.studio.run --mode scripted

# The studio's live cases with the rubric judge; start `just studio-live` first
eval-studio: _check-env
    DFO_APIS_URL={{DFO_APIS_URL}} uv run --env-file {{ENV_FILE}} --package evals \
        python -m evals.studio.run \
        --mode live --url http://localhost:{{PORT}} --judge

# Calls the live planner model. `arm` names one in evals/src/evals/planner_entry/arms.py.
# Run a planner arm against the baseline on every task and write a summary
eval-planner-entry arm *args: _check-env
    uv run --env-file {{ENV_FILE}} --package evals python -m evals.planner_entry.run "$@"

# Check every planner-entry task's plans and the set's coverage
eval-planner-entry-validate *args:
    uv run --package evals python -m evals.planner_entry.validate "$@"

# Run it after a change to what a reference plan compiles to.
# Write the reference plans' calculations that data-mcp's tests compile
eval-planner-entry-calculations:
    uv run --package evals python -m evals.planner_entry.plan_calculations

# Needs a v2 API at DFO_APIS_URL and LIVE_REFRESH_PRINCIPAL or APIS_SERVICE_ACCOUNT in the environment file.
# Record search and skill answers for planner-entry tasks lacking a current recording
eval-planner-entry-record *args: _check-env _check-apis
    DFO_APIS_URL={{DFO_APIS_URL}} uv run --env-file {{ENV_FILE}} --package evals \
        python -m evals.planner_entry.record "$@"

# `origin` has no default, since the recording stores datasets and cards there. `--fresh`
# deletes the parity fixture and records every row again.
# Record the calculations and the chart parity rows the fixtures lack
record-calculations origin *args:
    #!/usr/bin/env bash
    set -uo pipefail
    failed=0
    DFO_APIS_URL={{origin}} uv run --package testkit python -m testkit.derives.record forms || failed=1
    uv run --package harness python \
        services/harness/tests/support/cards/record_chart_parity.py --origin {{origin}} {{args}} || failed=1
    exit $failed

# Push a planner-entry run directory's records to Langfuse; needs the LANGFUSE_* keys
eval-planner-entry-push run: _check-env
    uv run --env-file {{ENV_FILE}} --package evals python -m evals.planner_entry.langfuse_store push "$@"

# `capture --url <base> --journeys all --out <dir>`, then `diff <before> <after>`.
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
typecheck:
    uv run ty check packages/common/src
    uv run ty check packages/testkit/src
    uv run ty check services/harness/src
    uv run ty check services/data-mcp/src
    uv run ty check services/analysis-mcp/src
    uv run ty check services/presentation-mcp/src
    uv run ty check evals/src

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

# The checks CI runs, one after another, but the image build
check: lint lint-imports typecheck fixture-copies workflow-lint test

# Build the Cloud Run image the way CI's docker job does
docker-build:
    docker buildx build -f deploy/Dockerfile.ai -t dfo-ai:local .

# ── Tests of one package ─────────────────────────────
#
# Coverage flags are here because a pytest table in a member's pyproject.toml would hide the
# root one, and with it the root conftest.py.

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

# `--out FILE` keeps the JSON, and `--rows N` or `--steps a,b` narrows it.
# Measure the frame path's memory and time, and the row budget they imply
bench-frames *args:
    uv run python packages/common/benchmarks/bench_frames.py "$@"

# Regenerate data-mcp's Graph API wire models from the committed schema snapshot
graph-models:
    GRAPH_WIRE_UPDATE=1 uv run pytest services/data-mcp/tests/upstream/test_graph_wire.py -q

# Reads DFO_APIS_URL (`just apis-proxy`) unless given a url.
# Refresh the Graph v2 contract from the service's OpenAPI document.
graph-schema url=DFO_APIS_URL: (_check-apis url)
    curl -fsS "{{url}}/v2/openapi.json" | python3 services/data-mcp/scripts/snapshot_graph_contract.py > services/data-mcp/tests/fixtures/upstream/graph_v2_openapi.json

# Run it after a deliberate change to the planner's instructions, tools or history, and
# review the diff.
# Rewrite the baseline of what the planner's model is handed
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
    # secretAccessor does not grant secrets.list, so probe each secret.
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
