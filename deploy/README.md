# Deploy

GitHub Actions in this repo builds the `ai` image (the harness plus the
data-mcp, analysis-mcp, and presentation-mcp FastMCP servers it runs in
process) and swaps it onto an existing Cloud Run service. It never creates or
reconfigures a service. Every deploy calls `ci.yml` first and runs only once
it passes, except a push to `v2` whose tree already passed on its pull request
(see "Skipping repeated CI on v2"). Dev deploys on every push to `dev`, production on every push to
`main`, and the `v2` environment on every push to `v2`, when the commit the
service serves lacks a change to a file the image or the deploy steps use.
Changes only to docs, tests, evals, scripts and other files that never reach
the image do not deploy; the list lives in `.github/scripts/deploy_needed.sh`.
Dev and production also deploy on manual dispatch. All three run the same
steps from `build-deploy.yml`. The sibling `infra` repo owns the Cloud Run service
definition (service account, scaling, secrets, env vars) that these workflows
target.

The workspace services (harness, data-mcp, analysis-mcp,
presentation-mcp) deploy as ONE Cloud Run service. See docs/architecture.md for the full rationale.

Until infra defines the Cloud Run service and someone sets the repo
variables below, the deploy workflows will fail at the "resolve image ref"
or `auth` step. `ci.yml` needs none of this and works today.

## Image naming

```
${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/dfo-ai:<tag>
```

`<tag>` is the git SHA the image was built from. Deploys run one at a
time in push order. The step "Decide whether the serving image needs this
commit" in `build-deploy.yml` (`.github/scripts/deploy_needed.sh`) reads the
commit from the `org.opencontainers.image.revision` label of the image the
service's latest ready revision runs (Cloud Run reports that image by digest,
without its tag) and builds and deploys only when that commit lacks a change this commit carries to a file
the image or the deploy steps use. It compares the two commits' trees, so a
push that replaced a waiting run deploys that run's changes too, and it
skips a commit the serving commit contains, so a re-run of an older run
cannot roll the service back. When a newer revision failed to start, a push
after it deploys even with no such change, so that the jobs and the template
leave the failed image. It ignores the service template, which names
the image of a newer revision that failed to start. A serving commit the
repository lacks fails the step. A manual dispatch always deploys.

## Skipping repeated CI on v2

`deploy-v2.yml` skips `ci.yml` when `.github/scripts/passed_on_pull_request.py`
finds that the pushed tree already passed it. All of these must hold:

- One merged pull request into `v2` has the pushed commit as its merge commit.
- Its head commit has the same tree as the pushed commit, and contains the
  commit `v2` was at before the merge.
- No other pull request has the same head commit.
- The newest `pull_request` run of `ci.yml` on that head succeeded and is under
  7 days old.

A direct push, a pull request merged while behind `v2`, an API error or any
other doubt runs `ci.yml` in full. The `tested` job's log gives the reason.

The `outside-tree` job runs on every push, because its answers can change while
the tree stays the same. It checks the `v2` hold and that the `v2` branch of
`apis` contains the pinned revision. The deploy needs it to pass.

## GitHub vars and secrets

`build-deploy.yml` reads these from a GitHub Environment matching the
deploy target (`dev`, `v2`, later `staging`, `production`). Configure the same variable
and secret _names_ in each environment with per-environment values. The
workflow YAML doesn't change between environments. Only the environment it
targets does.

| Name                       | Kind   | Example value                                                                                                           | Who provides it                                                   |
| -------------------------- | ------ | ----------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `WIF_PROVIDER`             | secret | `projects/123456789/locations/global/workloadIdentityPools/github/providers/github-actions`                             | the infra repository's handoff (WIF pool/provider)                |
| `WIF_SA`                   | secret | `dfo-ai-deployer@dev-fin-observatory.iam.gserviceaccount.com`                                                           | the infra repository's handoff (deployer service account)         |
| `REGION`                   | var    | `northamerica-northeast1` (dev), `europe-west1` (production)                                                            | the infra repository's handoff                                    |
| `PROJECT_ID`               | var    | `dev-fin-observatory` (dev); the prod project ID in production                                                          | the infra repository's handoff                                    |
| `AR_REPO`                  | var    | `datacommons`                                                                                                           | the infra repository's handoff (Artifact Registry repo)           |
| `SERVICE_AI`               | var    | `dfo-dev-ai`                                                                                                            | the infra repository's handoff, once the Cloud Run service exists |
| `JOB_LANGFUSE_EXPORT`      | var    | `dfo-prod-langfuse-export` (production only)                                                                            | the infra repository's handoff, once the job exists               |
| `JOBS_HARNESS_MAINTENANCE` | var    | `dfo-prod-ai-plan-rewrite dfo-prod-ai-price-key-rewrite dfo-prod-ai-conversion-restore dfo-prod-ai-cited-frames-export` | the infra repository's handoff, once the jobs exist               |

`JOBS_HARNESS_MAINTENANCE` names the Cloud Run Jobs of the harness's one-off tools, separated by spaces. Each deploy points them at its image before it moves the service, with `.github/scripts/move_maintenance_jobs.sh`, and executes none. An Environment without the variable moves none, and the step says so. After adding the variable, or a job to it, dispatch a deploy by hand: a push that changes neither the image nor the deploy skips the step, and the jobs keep the image they had. A named job that is missing, or that the deployer may not update, stops the deploy before the service moves. The deployer needs `roles/run.developer` on each job and `roles/iam.serviceAccountUser` on the service account the jobs run as.

The Cloud Run service itself also needs `STUDIO_API_TOKEN` mounted as a
secret (infra, in the service definition next to `GOOGLE_API_KEY`). It
is the shared secret the frontend's proxy presents on studio requests. A
service without it accepts any non-empty bearer token and logs
`STUDIO AUTH IS OPEN` at startup.

The service takes `LIVE_REFRESH_PRINCIPAL` as a second secret (infra
generates it in the apis stack and mounts one value on apis and this service).
It is the principal this service presents to apis' frame refresh and `/internal/`
routes. presentation-mcp, running in the same process, reads the same variable to
rebuild a lost summed or cut frame for a public `/mcp` client. Without it such a
frame refuses `rendering_not_recorded`. Startup fails when it equals `STUDIO_API_TOKEN`, and when it is unset with `V2_GRAPH_ENABLED`, `V2_PRESENTATION_ENABLED` or `V2_COMPONENTS_ENABLED` on, since those read apis' `/internal/` routes with it.

`DATASETS_FIRST_PARTY_PRINCIPAL` is the principal apis grants publish to, and
must equal apis' own value. presentation-mcp sends it when it publishes a
derived frame, and on the card creates and revises of Studio conversations,
which the harness makes in process. apis exempts a principal
holding the publish grant from the per-caller card allowance, so Studio's
cards spend none. A card an external MCP client writes through `/mcp` never
carries it.

`DFO_CALLER_PRINCIPAL` is the secret apis shares with the website, and must equal apis' and the website's value. The website names each `/mcp` client in `x-dfo-caller` as `ip:<digest>`. data-mcp and analysis-mcp send the secret and that caller with each dfo-apis call, beside `x-dfo-surface: mcp`, the client's `User-Agent` as `x-dfo-user-agent` and the name in its `clientInfo` as `x-dfo-mcp-client` (`invalid` for a name outside printable ASCII without quotes or backslashes, up to 128 characters; absent when the call carries no `clientInfo`, as a 2025-11-25 client's tool calls do, where analytics falls back to `x-dfo-user-agent`), and presentation-mcp sends them with each card an external client creates or revises, so apis counts the client's own allowance. For a Studio call, whose caller is `conversation:<digest>`, data-mcp and analysis-mcp send the secret, the caller, and the turn's id as `x-dfo-turn`, with no surface and no user agent, as does the harness for the dfo-apis calls its graph makes in process. Work several requests share, such as the read of a card's window or a series-statistics fetch, names no caller: it sends the secret and `x-dfo-surface` as the surface that started it (`studio` or `mcp`), which dfo-apis logs with no caller, and sends nothing to the pin, export and card doors, which refuse a vouched request without a caller. Unset, none sends a caller, so calls are not attributed to a client, and every external client's cards spend the one allowance of the address apis sees for this service. Deploy this harness only to an environment whose dfo-apis accepts a `conversation:` caller beside the principal and logs deliveries by caller and turn. An earlier dfo-apis answers 400 `request_invalid` to every Studio analysis, `download_data` and pin call, since infra mounts `DFO_CALLER_PRINCIPAL` on this service in dev and prod and the harness then names the conversation on each of them.

`MCP_API_TOKEN` is the bearer the combined server at `/mcp/` requires
(`common.service.auth`). Left unset, the harness mints a token at startup that
nothing outside the process holds. Studio calls data-mcp, analysis-mcp and
presentation-mcp in process and needs no token.

The workspace pins the `dfo-spec-kit` packages and `dfo-analysis-engine` to
one revision of the public `DevelopmentFinanceObservatory/apis` repository.
`ci.yml`, `build-deploy.yml`, and
`deploy/Dockerfile.ai` need no token to install them. `apis` must stay public
for those builds to stay tokenless.

The service name value above is a placeholder for illustration. infra
names the actual service, and whatever they pick goes in this var verbatim.

infra sets every variable and secret in the Environment: `SERVICE_AI`,
`JOB_LANGFUSE_EXPORT` (production), `JOBS_HARNESS_MAINTENANCE`, `WIF_PROVIDER`, `WIF_SA`, `REGION`, `PROJECT_ID`, and `AR_REPO`. Run
`just ENV=dfo-dev handoff ai` from the infra repo for the `dev`
Environment, and `just ENV=dfo-prod handoff ai` for `production`. The
script also sets the deployment branch policy. The values stay reproducible
and the Environment has one writer.

## Release pairing check

An apis release reaches prod before the ai release that reads it, so for a while prod's ai serves against the new apis. Before merging an apis release to `main`, once dev apis serves the release commit, run `uv run --package harness python deploy/release_pair_check.py --expect-apis <apis release sha>` from the repo root. The `.env` it reads (`--env-file`, default the main checkout's) must hold `DFO_CALLER_PRINCIPAL`: the harness derives chart write tokens from it and refuses to start without it, and apis refuses a principal it does not hold, so the check stops with exit 2 when it is blank. `just env` leaves it blank, so set it by hand to the value `just _secret dfo-dev-caller-principal` prints. It checks that dev apis reports that build, runs the one ai commit dfo-prod-ai's serving revisions run locally against dev apis through a gcloud proxy and a fresh database in `just pg-up`'s Postgres, checks that every apis response the harness gets carries that build in `x-dfo-commit`, and calls search, get_data and each analysis verb that commit's public `/mcp` offers, requiring growth, aggregate, rank, share_of, compare and filter. It then fetches France's gross ODA for 1990 to 2022, a frame of more than 20 periods, and sums it by period with `total_by`, or with `aggregate` where that commit's tools or `run_steps` do not offer `total_by`; that digest must count 21 sums or more (`LONG_SERIES_SUMS`) and state the series' first, latest, lowest and highest points, each with a value and a year. A verb's digest counts as a figure when a line matches either the raw-number wording or the scaled-money wording (`FIGURE_SHAPES`), which `tests/test_release_pair_check_figures.py` pins on recorded digests. The run writes to dev apis as any client does: get_data's `POST /api/datasets` mints a dataset version, and each verb's `POST /api/datasets/analysis` stores a derived frame and recipe. The scratch database isolates only the harness's own tables. Exit 1 means prod's ai cannot serve the apis release: a call errored or returned no figure, the long series misses a point, a required verb is missing, or its harness would not start. Merging the apis release would break those calls in prod until ai deploys, so release ai first or keep the old response shape in apis for one more release. Exit 2 means the check could not judge: a setup step failed, prod serves more than one ai commit, dev apis serves another build or changed build mid-run, the control against deployed dev ai failed, the proxy dropped, or the run was interrupted; the printed message says which. A run killed with SIGKILL leaves its proxy, harness and `pair_*` database behind.

## GCP prerequisites (infra)

Before the first real deploy, infra needs to set up, per environment:

- A Workload Identity Federation pool and provider trusting this repo's
  GitHub Actions OIDC issuer (no JSON service account keys).
- A deployer service account, impersonable through that provider, with:
  - `roles/run.developer` (update Cloud Run services)
  - `roles/artifactregistry.writer` (push images)
  - `roles/iam.serviceAccountUser` (act as the Cloud Run runtime SA, which is
    a dedicated identity on the `ai` service)
  - in production, `roles/run.developer` on the Langfuse export job, to
    point it at each new image, and `roles/iam.serviceAccountUser` on the
    job's service account
- ONE Cloud Run service for the `ai` image (the harness process that
  runs data-mcp, analysis-mcp, and presentation-mcp in process, per
  docs/architecture.md),
  including its runtime service account, scaling config, env vars, and
  secrets. This repo's workflows only ever update the `--image` on the
  service that already exists.
- Model credentials on that service. The harness uses the Gemini developer API
  key, `GOOGLE_API_KEY`, which google-genai reads from the process environment, so
  wire it into the service definition as a secret. The harness refuses to build
  the planner when its Gemini model would call Vertex AI, which rejects the
  planner's tool declarations. google-genai decides that from
  `GOOGLE_GENAI_USE_ENTERPRISE` when it is set (`true` or `1`, in any case), and
  otherwise from the deprecated `GOOGLE_GENAI_USE_VERTEXAI`, read the same way.
- `DFO_APIS_URL` on that service, pointing at apis, the FastAPI app that
  serves both the Search and Datasets surfaces. The data-mcp component
  running in the harness reads it to reach that API and falls back to a
  `http://localhost:8083` default without it, so the deployed service can't
  search until it's set. The value depends on the apis dev deployment
  existing. The Datasets surface additionally needs the apis service's
  `DFO_DATASETS_SURFACE` flag set, since that gates whether it mounts at all.
- `DFO_SITE_ORIGIN` on that service, set to the website's public origin
  (scheme and host, no path). The artifact download links data-mcp hands to
  models sit on it, since the website proxies `/api/datasets/*` to dfo-apis
  with its own ID token and dfo-apis refuses callers without one. The harness
  fails at startup, naming the variable, when it is unset on Cloud Run.
- `PRESENTATION_PUBLIC_URL` on that service, set to the service's own public
  `https` URL plus `/mcp/presentation`. Every presentation view's payload
  names its theme stylesheet under it, and the renderer's CSP admits its
  origin. It has no default. The harness fails at startup, naming the
  variable, when it is unset or not a valid absolute `http(s)` URL with no
  query, fragment, or credentials, so a revision without it never serves
  views a browser would render unstyled.
- The Artifact Registry repo named by `AR_REPO` in each environment's
  project (`datacommons` in dev).
- In production, the Cloud Run job named by `JOB_LANGFUSE_EXPORT` on the
  `ai` image, triggered hourly with an 1800-second task timeout and no task
  retries, running as its own service account with `roles/bigquery.jobUser`
  on the project and `roles/bigquery.dataEditor` on the export dataset, and
  with the settings listed under "Langfuse export".

## Repo-side prerequisites

- A `dev` GitHub Environment with `dev` as its only deployment branch, and a
  `production` GitHub Environment with `main` as its only deployment branch
  and `release` as required reviewers.
- The vars/secrets table above, populated per environment.
- A `v2` GitHub Environment with `v2` as its only deployment branch, for the
  `v2-fin-observatory` project. It holds `WIF_PROVIDER` and `WIF_SA` as
  secrets and `REGION`, `PROJECT_ID`, `AR_REPO` and `SERVICE_AI` as vars; it sets no
  `JOB_LANGFUSE_EXPORT`.
  `deploy-v2.yml` deploys to it only while the repository variable
  `DEPLOY_V2` equals `true`, which a repository admin sets once the
  environment is complete. While the variable is unset, a push to `v2` runs its
  checks and skips the deploy. `deploy-v2.yml` has no manual trigger.
- Staging is unbuilt. infra has no staging Terraform tree or GCP
  project, and standing one up means a new `infra/<env>/` directory with
  its own backend and state prefix. Once it exists, a `staging` GitHub
  Environment and a `staging` entry in `deploy-dev.yml`'s `deploy` job
  `environment` list are the only changes needed on this side.

## Switching the API readers

Set `V2_GRAPH_ENABLED`, `V2_PRESENTATION_ENABLED`, and `V2_COMPONENTS_ENABLED` together. All three default to off. A mixed configuration fails at startup. With all three on, the harness makes four reads at startup, and does not start when one fails. It reads a stated scope with `DATASETS_FIRST_PARTY_PRINCIPAL` and a saved recipe that does not exist with `LIVE_REFRESH_PRINCIPAL`. It then sends one invalid request to the graph routes and one to the component routes, which the API refuses before reading any data. An API with either group off (`DFO_V2_MOUNT_GRAPH`, `DFO_V2_MOUNT_COMPONENTS`) answers `not_found` instead, and the harness does not start. Before them, presentation-mcp reads the presentation catalogue with `LIVE_REFRESH_PRINCIPAL`, and fails startup too while `PRESENTATION_RELEASE_REQUIRED` is on. Both credentials must match the API deployment.

Startup does not check that the API takes chart writes. Confirm that `DFO_V2_COMPONENT_WRITES` is on at the API before switching.

While both generations are available, roll back the website first, then the assistant, then the API. Check a search, a saved version, and a chart before moving to the next service. After deletion, restore the API first and verify the v1 routes before restoring the assistant and then the website. Switching the clients back first would send calls to missing routes.

### Rehearsing removal

Run `uv run --no-sync python .github/scripts/check_v1_deletion.py` from a synced workspace. It applies the removal to a temporary copy, checks types, imports the service modules, and runs shared tests. The native MCP journey and its negative controls must all pass.

To prepare a draft in a clean, separate worktree, use the same command with `--write`. Review the changes to the reader selection points and the removals listed in `v1-folders.txt` and `v1-tests.txt`. Run the check again without `--write` to test the resulting tree. This process leaves stored plans, mint records, and migration jobs intact.

CI also runs every retained test against the same deletion. Use `--suite shared` with the test database to run the non-browser suite or `--suite browser` with Chromium installed.

## Rolling back the v2 environment

A deploy to `v2` replaces the Cloud Run service's image, so the previous
revision still exists. To go back, send the service's traffic to it:

```bash
gcloud run services update-traffic "$SERVICE_AI" \
  --to-revisions="$PREVIOUS_REVISION=100" \
  --region="$REGION" --project="$PROJECT_ID"
```

`gcloud run revisions list --service="$SERVICE_AI"` names the revisions. Traffic stays on that revision, and later deploys create new revisions
that serve nothing. `deploy_needed.sh` compares a push with the newest ready
revision, whether or not it serves, so a push that changes nothing in the image
since that revision skips its deploy. To serve the newest one again, run the
same command with `--to-latest` in place of `--to-revisions`.

Traffic is the whole of the change only between two `/v2` images. Going back to an
image from before Studio read `/v2` also leaves conversations that image does not
read in full, and triggers its turn writes can deadlock on. Follow "Rolling back
from `/v2`" below for it.

## Splitting a service out later

The one-Cloud-Run-service model is a starting point, not a permanent
constraint. Each workspace package (harness, data_mcp, analysis_mcp,
presentation_mcp) stays a separate uv package with its own pyproject.toml, so pulling one back
out into its own Cloud Run service is additive, not a rewrite:

1. Add a `Dockerfile.<service>` to `deploy/` for it, following
   `deploy/Dockerfile.ai`'s two-stage uv pattern: a builder stage that
   copies in the workspace manifest and the member `pyproject.toml` files
   the split-out service actually needs, runs `uv sync --frozen --no-dev --no-install-workspace --package <service>` for the dependency-only
   layer, then copies in `src/` and runs `uv sync --frozen --no-dev --no-editable --package <service>` for the full build; and a slim
   runtime stage that copies only `/app/.venv` from the builder.
1. Add a build and deploy step for it in `build-deploy.yml` pointing at its
   own `vars.SERVICE_<NAME>`.
1. Give the harness a client for the split-out service's `https` URL. The
   harness calls data-mcp, analysis-mcp and presentation-mcp in process
   (`harness.pipeline.surface.parent.ParentSurface`, `harness.studio.clients.executor`), so this
   is a code change: a surface for `harness.agents.host.surface.build_studio_surface` and
   a caller for `harness.studio.clients.resolver.InProcessCalls` that reach the service
   over streamable HTTP.
1. Provision `MCP_API_TOKEN` as a shared secret on both the harness and the
   split-out service, and send it only over `https`.

The triggers for actually doing this: external MCP traffic (through the
website proxy) interfering with chat-session latency on the shared
instance, or the search/analysis and harness workloads needing to scale
independently of each other.

## Conversation import

This image reads saved Studio conversations from the harness's own tables (`harness/db/migrations`) only. A deployment whose serving revision stores conversations in ADK's session tables (app `dfo_analyst_graph.ledger` in the `sessions` table) copies them across with the `python -m harness.adk_import` job on the image of the revision that added the tables, and that image's `deploy/README.md` gives the cutover steps. Its cutover's import is complete in an environment before this image merges there: `import --apply` and `import --verify` exit 0 with no conversation in conflict, `gate` exits 0, the previous revision is deleted, and `gate` exits 0 again. The start that applies `0003_turns.sql` refuses with SQLSTATE `DFA02` while any ledger session is uncleared, and startup does not retry it. Once 0003 is recorded the check does not run again. That job clears the second on the previous image: `import --apply` copies a session ADK moved since its last copy, `import --apply --prefer-adk PRINCIPAL/CONVERSATION_ID` takes ADK's copy of a diverged one, `import --apply --keep-tables PRINCIPAL/CONVERSATION_ID` keeps the tables' copy of one they hold, `import --apply --discard PRINCIPAL/CONVERSATION_ID` gives up a refused one they do not hold, and `gate` then confirms.

That job's `close-open-turns --apply` must have exited 0 before this image merges, while the release before this one, which applied `0003_turns.sql` and `0004_card_lineage.sql` and runs turns without ADK, held all traffic. That release's `deploy/README.md` gives the step. It runs again after the revision deletes below, with the `DRAINED_AT` they print, and refuses until then. This image applies `0005_rename_adk_tables.sql`, which archives `adk_ledger_imports` and ADK's tables, and from its first start every verb of the job but `gate --adk-archived` exits 4 (`adk_archive_adk_ledger_imports` resolves), so `close-open-turns` cannot run once it has started. A turn the tables record as open with no turn behind it is a turn the release that ran turns on ADK left paused. This image closes such a turn as `abandoned` on the conversation's next turn, with what the conversation holds, which lacks the source blocks `close-open-turns` keeps from the turn's ADK session. An answer this image receives to such a pause finds no turn to resume.

## Renaming the ADK tables

Migration `0005_rename_adk_tables.sql` renames ADK's `sessions`, `events`, `app_states`, `user_states` and `adk_internal_metadata` tables and the import job's `adk_ledger_imports` to `adk_archive_<name>`, in the schema each is in, and renames each table's indexes and owned sequences the same way. It drops nothing and changes no row. A renamed table keeps its rows, keys and foreign keys, and `adk_archive_events` still references `adk_archive_sessions`. The runtime user needs ownership of the tables and `CREATE` on their schema. A table is ADK's when it has the columns of ADK's tables, and tables resolve through `search_path`. Startup applies the migration, so deploying the image that carries it runs it.

No revision that reads ADK's tables may exist once the migration commits. An instance of such an image that starts afterwards recreates empty ADK tables and serves an empty conversation list. Its new rows then sit in neither the harness tables nor the archive, and its fresh tables stop `restore` below. A revision with no share of traffic can still start instances, since Cloud Run's session-affinity cookie takes precedence over traffic splitting, so the cutover below deletes every such revision before this image merges.

Each check below stops startup with its own SQLSTATE, which startup does not retry, and renames nothing:

- `DFA01`: a table of an ADK name lacks ADK's columns while another carries them. Rename the foreign table by hand, or take a backup and discard ADK's tables with `drop-adk --apply --backup BACKUP_ID`, as the archive job below describes, creating the job first as the cutover below does. `0005_rename_adk_tables.sql`'s own message names `drop-adk --apply` alone; the job needs `--backup BACKUP_ID` with it. With no ADK table at all, tables of those names are left alone without a message.
- `DFA02`: a ledger session, a row of ADK's `sessions` of app `dfo_analyst_graph.ledger`, is neither imported nor kept as of its last ADK write. A session is imported when `adk_ledger_imports` holds its row with `source_updated_at` equal to the session's `update_time`, not diverged, with `imported_digest` set, and `conversations` holds the conversation. It is kept when that current row has `kept_tables` set. With no `adk_ledger_imports` or no `conversations` table, no session is cleared. Startup and `archive` print the code and fixed text, and no key: a conversation's public id opens a guest's conversation, and a job's output and the service's log are kept. The query under "Conversations a refusal counts" lists the sessions. A database that applies `0003_turns.sql` and this migration in one start refuses at `0003`'s check of the same predicate first, so at startup this one fires when `0003` was applied earlier and an ADK-reading revision wrote sessions since. After a manual `restore --apply` the migration stays recorded, so startup refuses with `DFA05` instead, and `DFA02` comes from the `archive --apply` that renames the restored tables again. Run the import job of the release that added the conversation tables: `import --apply` copies them, `import --apply --prefer-adk PRINCIPAL/CONVERSATION_ID` takes ADK's copy of a conflict, and `import --apply --keep-tables PRINCIPAL/CONVERSATION_ID` keeps the tables' copy of one they hold, and `import --apply --discard PRINCIPAL/CONVERSATION_ID` gives up a refused one they do not hold. Then run its `gate`, and restart once it exits 0. To discard ADK's conversations instead, take a backup and run `drop-adk --apply`, as the archive job below describes, creating the job first as the cutover below does.
- `DFA03`: a table to rename is not owned by the user the migration runs as, or that user lacks `CREATE` on its schema. Run it as the owner or grant `CREATE`.
- `DFA04`: for a table, index or sequence to rename, `adk_archive_<name>` would pass PostgreSQL's 63-byte identifier limit, which would truncate it, or a relation or type of that name exists in the schema; or, for a table to rename, a relation named `adk_archive_<table>` resolves through `search_path` in any schema. Rename the object to a shorter name, or rename or drop the one in the way. After the migration each `adk_archive_<table>` therefore resolves to the table it archived, and `restore` gives each object its own name back.
- `DFA05`: after the migrations, every start of this image checks whether any of ADK's five tables resolves through `search_path` under its own name with ADK's columns, and refuses while one does, since an image that reads them may be serving. The message names each such table and whether its own `adk_archive_<name>` resolves beside it, whether the archive resolves, each table of an archive name without the archive's columns, and whether `adk_ledger_imports` resolves under its own name. The check guards startup only and renames nothing. An instance of this image already running keeps serving whatever the tables do later, but no new instance starts, so the service cannot scale out or replace an instance until the step below runs. Tables of those names without ADK's columns are another service's and are left alone. The step depends on what the message names:
  - A live table beside its own `adk_archive_<name>`, or with no archive, no table of an archive name and no `adk_ledger_imports`, as `drop-archive` leaves the database: an image that reads ADK's tables started after the archive and created the table afresh, so it holds what that image wrote since. Find and delete that revision first. Only `drop-adk` or a move out of `search_path` clears these rows, since the import job cannot read them. Once no revision that reads ADK's tables is left, run `drop-adk` as a dry run and read the count of conversations, the ledger sessions of `sessions`, which tells a few stray conversations from the whole history, take a backup, then run `drop-adk --apply --backup BACKUP_ID`, which loses those writes, and restart. To keep the rows for a recovery by hand, move each table out of `search_path` instead with `ALTER TABLE ... SET SCHEMA`, which carries its indexes, owned sequences and the `events` foreign key.

  - Live tables without their `adk_archive_<name>` and with `adk_ledger_imports` under its own name, as after a manual `restore --apply`: the live tables are ADK's restored history. Once no ADK-reading revision is left, run the import job of the release that added the conversation tables to clear `DFA02` (`import --apply`, `import --verify`, `gate`), then its guarded `close-open-turns --apply` until it exits 0, as that release's `deploy/README.md` gives it, with `NEXT` the serving revision and `DRAINED_AT` the time the delete of the last ADK-reading revision printed, since `archive` refuses with `DFA07` while a turn the restored release paused is open, then run `archive --apply`, which reruns the migration's four checks and renames the tables, then restart.

    If the release that added the conversation tables deleted its import job, recreate it on the image the job ran on, the image reference its README says to record before the deletion, as `IMAGE`, with the service's identity, network and the three `SESSION_STORE_*` variables, which it reads into `SA` and `ENV` as that README's job-creation step does:

    ```
    gcloud run jobs deploy "$SERVICE_AI-adk-import" --image="${IMAGE:?set it to the recorded image}" --region="$REGION" --project="$PROJECT_ID" \
      --service-account="$SA" --network="$SERVICE_AI-psc" --subnet="$SERVICE_AI-psc-subnet" \
      --vpc-egress=private-ranges-only --set-env-vars="$ENV" --max-retries=0 --task-timeout=1800s \
      --command=python --args=-m,harness.adk_import,import
    ```

  - Any other mix, as after an archive table was renamed or dropped by hand, or a restore forced with `--allow-missing`: put each table back under one name, all archived or all restored, and follow the matching case. A restore forced with `--allow-missing` from an archive without `adk_ledger_imports` leaves the first case's state, live tables with no archive and no `adk_ledger_imports`, but its rows are ADK's restored history, which no stray revision wrote. With no import records the import job cannot clear them, so either move the tables out of `search_path` to keep them, or take a backup and run `drop-adk --apply --backup BACKUP_ID`, which discards ADK's copy. The harness tables hold every conversation as of the cutover.

### The archive job

`python -m harness.db.adk_archive` acts on these tables from this image. Each verb runs in one transaction and prints the statements it ran. The transaction takes the migrations' advisory lock and statement and lock timeouts, so a verb never runs beside a starting instance's migrations. Without `--apply` it rolls the transaction back, so a dry run checks everything the verb would do and changes nothing. It connects with the settings the service uses, `DATABASE_URL` or the three `SESSION_STORE_*` variables over IAM auth, and exits 0 when it ran or found nothing to do, 1 when it or the database refused, and 2 on a usage error, a drop with `--apply` and no numeric `--backup`, or with no or an invalid database configuration.

`gcloud run jobs execute --wait` exits 1 for every non-zero status of a job. The job's own status is its task's `status.lastAttemptResult.exitCode`, which this prints for the newest execution of the job named `JOB`, and prints nothing for 0:

```
gcloud run jobs executions tasks list --region="$REGION" --project="$PROJECT_ID" \
  --execution="$(gcloud run jobs executions list --job="${JOB:?set it to the job name}" --region="$REGION" --project="$PROJECT_ID" --limit=1 --format='value(metadata.name)')" \
  --format='value(status.lastAttemptResult.exitCode)'
```

```
uv run --package harness python -m harness.db.adk_archive archive        # dry run, the default
uv run --package harness python -m harness.db.adk_archive archive --apply
uv run --package harness python -m harness.db.adk_archive restore [--allow-missing] [--apply]
uv run --package harness python -m harness.db.adk_archive drop-adk [--apply --backup BACKUP_ID]
uv run --package harness python -m harness.db.adk_archive drop-archive [--apply --backup BACKUP_ID]
```

- `archive` first refuses with SQLSTATE `DFA07` while a conversation holds a turn left open on ADK, an open turn whose ADK turn session exists and that `turn_cursors` holds no row for, since renaming would lose the source blocks the import job's `close-open-turns` closes it with. It prints their count and the query that lists them, which "Conversations a refusal counts" below holds too. When the user it runs as cannot read a column of `conversations`, `sessions` or `turn_cursors` that check reads, as with column grants that cover only what the migration reads, it refuses with SQLSTATE `42501` and renames nothing; grant that user `SELECT` on `conversations` (`id`, `principal`, `conversation_id`, `turn_state`), `sessions` (`app_name`, `user_id`, `id`) and `turn_cursors` (`conversation`, `turn_index`), or run the job as a user that holds it. Then it runs `0005_rename_adk_tables.sql` itself, so its checks hold, and records the migration in `harness_schema_migrations` as applied when it is not recorded yet. A second run finds nothing to rename.
- `restore` is a manual recovery tool outside the supported rollback. It renames every `adk_archive_<name>` table back, with its indexes and owned sequences, for an image that reads ADK's tables, and must run before such an image starts so that the image finds its tables and creates none. The restored tables lack every write to the harness tables since the cutover to the release that added the conversation tables, and anything a harness-reading revision writes while serving. It leaves the migration recorded in `harness_schema_migrations`, so a start of this image beside the restored tables refuses with `DFA05` (the restored-history case above) until `archive --apply` renames them again. It prints which of ADK's five tables the archive holds and refuses when it holds anything but not all five and `adk_archive_adk_ledger_imports`, the import ledger alone included: an image that reads ADK's tables would create a missing one empty, and restored history without the ledger has no import records for the import job to clear it with. `--allow-missing` restores the rest anyway. With nothing archived it finds nothing to do, so a rerun after a restore changes nothing. It refuses before renaming anything when an `adk_archive_<name>` table lacks the columns of the table it archived, as another service's table earlier on `search_path` would, or when a name it would restore exists in the object's schema, or, for a table, resolves through `search_path`, as fresh tables an ADK-reading image created do. After renaming it checks that each restored name resolves to the restored table and rolls back otherwise.
- `drop-adk` drops ADK's five tables, each that resolves through `search_path` and has ADK's columns, which discards ADK's copy of the conversations. It prints the count of conversations, the ledger sessions of `sessions` (app `dfo_analyst_graph.ledger`), before the `DROP`, in a dry run too. The count is a snapshot taken before the `DROP`.
- `drop-archive` drops every `adk_archive_<name>` table, once ADK's copy is no longer needed. It refuses, and drops nothing, when a table of such a name lacks the columns of the table it would archive, as another service's table earlier on `search_path` would.

Both drops name every table in one `DROP TABLE` statement without `CASCADE`, so the foreign key from `events` to `sessions` resolves within the statement. When anything else depends on one of the tables, such as a view, PostgreSQL refuses the statement, the job drops nothing and exits 1 with SQLSTATE `2BP01`. It does not print PostgreSQL's detail, which names the dependent object; `SELECT pg_describe_object(classid, objid, objsubid) FROM pg_depend WHERE refclassid = 'pg_class'::regclass AND refobjid = 'TABLE'::regclass AND deptype = 'n'` lists what depends on a table. Drop or change that object by hand, then run the verb again.

The drops cannot be undone, and Cloud SQL's automated backups keep only their retention window, so take an on-demand backup before each one. With `--apply` each drop exits 2 before it connects unless `--backup BACKUP_ID` gives that backup's numeric id, and prints it with the statements it ran. The job cannot read the backup list, so the command below is the check: it reads the instance from the service's `SESSION_STORE_INSTANCE_CONNECTION_NAME`, points the job at the service's image, since the job keeps the image it was created on and an image older than `--backup` rejects it, or at `ARCHIVE_IMAGE` when set: after a rollback to the release before this one, whose image lacks the job's module, set it to this release's image, creates the backup and waits for it, and prints its id only once Cloud SQL reports it `SUCCESSFUL`. It needs `cloudsql.backupRuns.create` on the instance (`roles/cloudsql.editor`). Set `VERB` to `drop-adk` or `drop-archive`:

```
CONNECTION=$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" --format=json \
  | jq -er '[(.spec.template.spec.containers[0].env // [])[] | select(.name == "SESSION_STORE_INSTANCE_CONNECTION_NAME") | .value]
    | if length == 1 and (.[0] | split(":") | length) == 3 then .[0] else error("no single instance connection name") end') \
&& SQL_PROJECT=${CONNECTION%%:*} && INSTANCE=${CONNECTION##*:} \
&& IMAGE=${ARCHIVE_IMAGE:-$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
  --format='value(spec.template.spec.containers[0].image)')} \
&& gcloud run jobs update "$SERVICE_AI-adk-archive" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID" \
&& DESCRIPTION="before ${VERB:?set it to drop-adk or drop-archive} $(date -u +%FT%TZ)" \
&& gcloud sql backups create --instance="$INSTANCE" --project="$SQL_PROJECT" --description="$DESCRIPTION" \
&& BACKUP_ID=$(gcloud sql backups list --instance="$INSTANCE" --project="$SQL_PROJECT" \
  --filter="description=\"$DESCRIPTION\" AND status=SUCCESSFUL" --format='value(id)') \
&& [ -n "$BACKUP_ID" ] && [ "$(printf '%s\n' "$BACKUP_ID" | wc -l)" -eq 1 ] \
&& echo "backup $BACKUP_ID" \
&& gcloud run jobs execute "$SERVICE_AI-adk-archive" --region="$REGION" --project="$PROJECT_ID" --wait \
  --args=-m,harness.db.adk_archive,"$VERB",--apply,--backup,"$BACKUP_ID"
```

On dev and production the database is reachable only from the service's PSC network, as the runtime service account, so the job runs as a Cloud Run job on this image with the service's identity, network and database settings, as the conversation import job does. A workstation cannot reach it.

### Conversations a refusal counts

Run these in a SQL session on the environment's database and nowhere whose output is kept, since a public id opens a guest's conversation. Each `conversation` is the `PRINCIPAL/CONVERSATION_ID` the import job takes. For `DFA02`, where no `adk_ledger_imports` table exists every ledger session is uncleared, so leave the `NOT EXISTS` out:

```sql
SELECT s.user_id || '/' || s.id AS conversation
FROM sessions s
WHERE s.app_name = 'dfo_analyst_graph.ledger'
  AND NOT EXISTS (SELECT 1 FROM adk_ledger_imports i
    WHERE i.principal = s.user_id AND i.conversation_id = s.id
      AND i.source_updated_at = s.update_time
      AND (i.kept_tables OR (NOT i.diverged AND i.imported_digest IS NOT NULL
        AND EXISTS (SELECT 1 FROM conversations c
          WHERE c.principal = s.user_id AND c.conversation_id = s.id))))
ORDER BY 1;
```

For `DFA07`:

```sql
SELECT c.principal || '/' || c.conversation_id AS conversation, c.turn_state ->> 'turn_index' AS turn
FROM conversations c
JOIN sessions s ON s.app_name = 'dfo_analyst_graph' AND s.user_id = c.principal
  AND s.id = c.conversation_id || '#t' || (c.turn_state ->> 'turn_index')
WHERE coalesce(c.turn_state -> 'turn_recorded', 'false') <> 'true'
  AND c.turn_state ->> 'turn_index' <> '0'
  AND NOT EXISTS (SELECT 1 FROM turn_cursors t
    WHERE t.conversation = c.id AND t.turn_index::text = c.turn_state ->> 'turn_index')
ORDER BY 1;
```

### Cutover

Set the environment's values. For dev:

```
REGION=$(gh variable get REGION --env dev)
PROJECT_ID=$(gh variable get PROJECT_ID --env dev)
SERVICE_AI=$(gh variable get SERVICE_AI --env dev)
```

For production, the same with `--env production`.

Before this image merges in an environment, delete every revision of the service whose image is not the serving release's: the revisions of the release that added the conversation tables, which read ADK's tables, and any revision a rollback redeployed. One at 0% traffic still serves a client whose session-affinity cookie routes it there. The release before this one reads the harness tables only, so its revisions stay. On the normal path the release before it already deleted every other one, so nothing is deleted. A release deployed between the two, or a rerun of a deploy that built a second image, leaves revisions of other digests, which the command deletes, and the drain check then waits out their timeout. List the revisions, newest first, with their images:

```
gcloud run revisions list --service="$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
  --sort-by=~metadata.creationTimestamp --format='table(metadata.name,metadata.creationTimestamp,status.imageDigest)'
```

Set `KEEP` to the serving revision of the release before this one and `KEEP_DIGEST` to the digest the guarded `close-open-turns --apply` printed when it last exited 0 with `NEXT` set to that revision, which this image's merge requires (above). The command refuses unless each revision `KEEP` names runs `KEEP_DIGEST`. It deletes every revision of the service whose image digest (`status.imageDigest`) is another, oldest first, any revision a rollback redeployed included. It refuses before any delete when one of them holds traffic, or is the service's latest revision (`status.latestCreatedRevisionName`), which Cloud Run does not delete: redeploy the kept image with `--no-traffic` first. Where traffic followed the latest revision, that pins it to the serving revision, so once the delete succeeds restore it with `gcloud run services update-traffic "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" --to-latest`. It prints each revision as it deletes it, with its image and timeout, confirms that no revision of another image is left, and prints three values to set in the shell for the check: `DELETED`, the names it deleted; `DELETED_AT`, the time before the first delete; and `DRAINED_AT`, the latest of each delete's time plus its revision's timeout (`spec.timeoutSeconds`) plus 10 seconds. The 10 seconds are the shutdown grace Cloud Run gives an instance after SIGTERM. CPU is throttled outside requests, so a write that a request cut at its timeout still makes runs in that grace at the latest. When every revision runs `KEEP_DIGEST` it deletes nothing and prints `DRAINED_AT` as the time it ran. When a delete fails it prints the values for the revisions already deleted: rerun it, then set `DELETED` to both runs' names and `DRAINED_AT` to the later of the two. A rollback to a deleted revision is a redeploy of its image by digest:

```
(
  set -euo pipefail
  : "${KEEP:?set it to the serving revision of the release before this one}" "${KEEP_DIGEST:?set it to the digest the guarded close printed}"
  REVS=$(gcloud run revisions list --service="$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" --format=json)
  KEPT=$(jq -c --arg keep "$KEEP" --arg digest "${KEEP_DIGEST##*@}" '($keep | split(" ") | map(select(length > 0)) | unique) as $k
    | [.[] | select(.metadata.name as $n | $k | index($n))] as $r
    | if ($r | length) != ($k | length) then error("KEEP names a revision the service does not hold")
      elif any($r[]; (.status.imageDigest // "" | split("@") | last) != $digest) then
        error("a revision KEEP names does not run \($digest): \($r | map({(.metadata.name): .status.imageDigest}) | add)")
      else $r | map(.status.imageDigest) | unique end' <<<"$REVS")
  SERVICE=$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" --format=json)
  SERVED=$(jq -c '[.status.traffic[] | select((.percent // 0) > 0) | .revisionName]' <<<"$SERVICE")
  LATEST=$(jq -r '.status.latestCreatedRevisionName' <<<"$SERVICE")
  OLD=$(jq -r --argjson kept "$KEPT" --argjson served "$SERVED" --arg latest "$LATEST" '[.[] | select((.status.imageDigest // "") as $i | $kept | index($i) | not)]
    | sort_by(.metadata.creationTimestamp)
    | if any(.[]; .metadata.name as $n | $served | index($n)) then error("a revision to delete holds traffic")
      elif any(.[]; .metadata.name == $latest) then
        error("\($latest), the latest revision, is to be deleted, which Cloud Run refuses: redeploy the image KEEP runs with --no-traffic first, and restore --to-latest after the delete where traffic followed the latest revision")
      else .[] | "\(.metadata.name) \(.spec.timeoutSeconds // 300) \(.status.imageDigest // "none")" end' <<<"$REVS")
  NAMES="" DELETED_AT=$(date -u +%FT%TZ) UNTIL=$(date -u +%s)
  report() {
    printf 'DELETED="%s" DELETED_AT=%s DRAINED_AT=%s\n' "${NAMES# }" "$DELETED_AT" \
      "$(jq -rn --argjson s "$UNTIL" '$s | todateiso8601')"
  }
  while read -r REV LIMIT DIGEST; do
    [ -n "$REV" ] || continue
    gcloud run revisions delete "$REV" --region="$REGION" --project="$PROJECT_ID" --quiet </dev/null \
    || { echo "the delete of $REV failed; after a rerun, set DELETED to both runs' names and DRAINED_AT to the later time:" >&2; report >&2; exit 1; }
    END=$(( $(date -u +%s) + LIMIT + 10 ))
    if [ "$END" -gt "$UNTIL" ]; then UNTIL=$END; fi
    NAMES="$NAMES $REV"
    echo "deleted $REV, image $DIGEST, timeout ${LIMIT}s"
  done <<<"$OLD"
  LEFT=$(gcloud run revisions list --service="$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" --format=json \
    | jq -r --argjson kept "$KEPT" '[.[] | select((.status.imageDigest // "") as $i | $kept | index($i) | not) | .metadata.name] | join(" ")')
  [ -z "$LEFT" ] || { echo "revisions of another image remain: $LEFT" >&2; report >&2; exit 1; }
  if [ -z "$NAMES" ]; then echo "every revision runs an image KEEP names, so none was deleted; set these for the check:"
  else echo "deleted every revision of another image; set these for the check:"; fi
  report
)
```

Then check that the deleted revisions drained. A request a revision held at its delete ends within that revision's timeout, so the check refuses until `DRAINED_AT`. It then requires Cloud Run's audit log to record a successful delete of each name in `DELETED`, a record of each delete that outlasts the shell, and prints, for reference, the requests the deleted revisions logged after `DELETED_AT`. With `DELETED` empty it checks the time only. It needs `roles/logging.viewer` and `roles/run.viewer`:

```
(
  set -euo pipefail
  : "${DELETED?set it to the names the delete printed}" "${DELETED_AT:?set it to the time the delete printed}" \
    "${DRAINED_AT:?set it to the time the delete printed}"
  [ "$(date -u +%s)" -ge "$(jq -rn --arg t "$DRAINED_AT" '$t | fromdateiso8601')" ] \
  || { echo "a request of a deleted revision can run until $DRAINED_AT; rerun then" >&2; exit 1; }
  if [ -z "$DELETED" ]; then echo "the delete removed no revision"; exit 0; fi
  AUDIT=$(gcloud logging read "logName=\"projects/$PROJECT_ID/logs/cloudaudit.googleapis.com%2Factivity\" AND protoPayload.methodName:\"DeleteRevision\" AND timestamp>=\"$(jq -rn --arg t "$DELETED_AT" '$t | fromdateiso8601 - 3600 | todateiso8601')\"" \
    --project="$PROJECT_ID" --format=json) \
  || { echo "gcloud logging read failed: check roles/logging.viewer and PROJECT_ID" >&2; exit 1; }
  jq -er --arg d "$DELETED" '($d | split(" ")) - [.[] | select((.protoPayload.status.code // 0) == 0) | (.protoPayload.resourceName // "") | split("/") | last]
    | if length == 0 then "the audit log records every delete" else error("no audit log entry records a delete of \(join(", "))") end' <<<"$AUDIT"
  echo "requests the deleted revisions logged after the delete, for reference:"
  gcloud logging read "logName=\"projects/$PROJECT_ID/logs/run.googleapis.com%2Frequests\" AND resource.labels.revision_name=($(jq -rn --arg d "$DELETED" '$d | split(" ") | map("\"\(.)\"") | join(" OR ")')) AND receiveTimestamp>=\"$DELETED_AT\"" \
    --project="$PROJECT_ID" --format='value(receiveTimestamp,resource.labels.revision_name,httpRequest.status,httpRequest.requestUrl)' \
  || echo "the request log could not be read" >&2
)

```

Then run the guarded `close-open-turns --apply` of the import job of the release that added the conversation tables until it exits 0, as that release's `deploy/README.md` gives it, with `NEXT` set to the serving revision of the release before this one and `DRAINED_AT` to the time the delete printed. It refuses until `DRAINED_AT`. Its exit 0 is the evidence that the deleted revisions left nothing open. It fails while a turn is live on ADK, which only a stream of a deleted revision still running could hold, while a ledger session holds a live `studio:segment` lease, and while a ledger session moved since its import, which `import --apply` then copies before the next run. Each path of the release that added the conversation tables that opens, pauses or resumes a turn on ADK commits with the conversation's lease, and so does each such path of the release before it, whose canvas edits and Stops move the ledger session's `update_time`. Writes fence on the lease's id alone, so a lapsed lease shows only that no renewal landed in 45 seconds. The drain, which ends every request of a deleted revision, is what shows that no stream runs.

Then deploy this image as usual: its startup applies the migration. In each environment, as soon as the release has started and taken traffic, create the job and execute the `restore` dry run. Its exit status 0 and the ADK tables it lists, all five, are the evidence that the archive holds every table a manual restore would need: `restore` refuses when the archive lacks any of them. Keep the job: a manual recovery uses it.

Create the job on the serving image. The `jq` step refuses unless the service holds exactly the three `SESSION_STORE_*` variables, each as a literal value, and the job is created only when it succeeds:

```
IMAGE=$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
  --format='value(spec.template.spec.containers[0].image)')
SA=$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
  --format='value(spec.template.spec.serviceAccountName)')
ENV=$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" --format=json \
  | jq -er '[(.spec.template.spec.containers[0].env // [])[] | select(.name | startswith("SESSION_STORE_"))]
    | if length != 3 then error("the service holds \(length) SESSION_STORE_* variables, not 3")
      elif any(has("valueFrom") or (.value | type) != "string") then error("a SESSION_STORE_* variable is not a literal value")
      else map("\(.name)=\(.value)") | join(",") end') \
&& gcloud run jobs deploy "$SERVICE_AI-adk-archive" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID" \
  --service-account="$SA" --network="$SERVICE_AI-psc" --subnet="$SERVICE_AI-psc-subnet" \
  --vpc-egress=private-ranges-only --set-env-vars="$ENV" --max-retries=0 --task-timeout=600s \
  --command=python --args=-m,harness.db.adk_archive,restore
gcloud run jobs execute "$SERVICE_AI-adk-archive" --region="$REGION" --project="$PROJECT_ID" --wait
```

Each later verb is an execution of the same job with its own arguments, for example `--args=-m,harness.db.adk_archive,restore,--apply`. A drop runs through the backup command above. Read the output in the execution's log. Once a later release no longer carries the job's module, delete the job: `gcloud run jobs delete "$SERVICE_AI-adk-archive" --region="$REGION" --project="$PROJECT_ID" --quiet`.

### Rollback

The only supported rollback target is the release before this one. It reads conversations from the harness tables only, and reads neither ADK's tables nor `adk_ledger_imports`, so it serves with the archive in place. Its startup logs `0007_rewrite_record_tables.sql`, `0008_conversation_last_write_xid.sql` and `0009_conversation_id_index.sql` as applied by a later release and carries on. It finds a conversation only under the current `STUDIO_API_TOKEN`, so after a rotation it hides those stored under the earlier token until this image serves again; rotate the token only when a rollback is no longer planned. It opens a conversation converted to or born on `/v2` and loses part of it, as the table under "Rolling back from `/v2`" gives, and its turn writes can deadlock on the triggers `0008` made, so moving back to it takes the steps there. That release's deploy runs its own recipe gate, since this image states no recipe level, so dfo-apis' reference gate job (`JOB_DATASETS_REFERENCE_GATE`) must still exist, or the deploy names the environment in `recipe_gate_override`. A move of traffic to one of its revisions runs no gate.

An image refuses to start with `MigrationChecksumError` when an applied file's bytes changed, which no release does, or when the database recorded a migration file the image lacks whose name sorts at or below the image's own newest file. A recorded file that sorts above the image's newest is logged and ignored. This image also refuses with `DFA05` beside ADK's live tables (above). The image that added the conversation tables holds 0001 and 0002, the release before this one 0001 to 0006, and this image 0001 to 0009. So every rollback starts:

| Rollback to                                    | Database              | Starts                             | Step                                                                                                 |
| ---------------------------------------------- | --------------------- | ---------------------------------- | ---------------------------------------------------------------------------------------------------- |
| The release before this one                    | 0001 to 0008 recorded | yes, logs 0007 and 0008            | restore the converted conversations, then drop the triggers of 0008 (below)                          |
| An earlier revision of this image              | 0001 to 0008 recorded | yes                                | none                                                                                                 |
| The release that added the conversation tables | 0001 to 0008 recorded | yes, logs 0003 to 0008             | unsupported: it reads ADK's tables, which 0005 archived, so `restore --apply` must run first (above) |
| The revision before the import                 | any                   | yes, it runs no harness migrations | unsupported, as above                                                                                |

#### Rolling back from `/v2`

An image older than `0008_conversation_last_write_xid.sql` keeps that migration's triggers, since migrations only go forward, but fences a turn write with `FOR SHARE`. Each trigger updates the conversation row, so two turn writes racing on one conversation can deadlock, and Postgres aborts one of them with `deadlock_detected` (SQLSTATE 40P01) where the current image raises `CursorStale`. The triggers also set `conversations.last_write_xid`, the one record of a write made after a conversation's conversion, so they stay until the restore has run. Every command below that runs a job runs it from the `/v2` image, named by digest, since the previous image has no `harness.db.conversion_restore`.

What the previous image does with each conversation, before the restore job and after it:

| Conversation                                          | Before the restore                                                                                                                     | After the restore          |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| Never converted                                       | opens in full                                                                                                                          | the same                   |
| Converted, not written to since                       | opens; its datasets have `/v2` ids, which dfo-apis' `/api` data path refuses                                                           | opens in full              |
| Converted while paused on a question or a plan card   | opens with that turn closed `abandoned`                                                                                                | opens with the pause open  |
| Converted, then written to, by a turn on either image | opens as one born on `/v2` does                                                                                                        | the same (`written_since`) |
| Born on `/v2`                                         | opens with its text, cards and canvas; cards offer no unit switch, and a later turn starts without the earlier readings                | the same (`v2_born`)       |
| Born on `/v2`, paused on a question                   | the question is open, a unit question as a pick of its whole units; an answer can end the turn in an error, and the next message works | the same                   |
| Born on `/v2`, paused on a plan card                  | the card is open, with no unit switch; approval starts the plan, and dfo-apis' `/api` data path refuses its datasets                   | the same                   |

The previous image does not read a pick on a unit question that was open at the rollback: it answers the question with the unit the question started on, and tells the reader's agent that the choice was left to it. It also cannot read the base years the `/v2` image stored for a currency, so those datasets offer no change of unit while it serves; the stored rows stay whole, and the offers return with the `/v2` image.

A turn the previous image runs on a converted conversation before the restore makes the conversation `written_since`, so no restore puts it back. It also leaves the conversation's conversion stamp in place, so when `/v2` returns, neither the sweep nor a load converts the version 1 datasets that turn stored. So Studio closes before the restore, and opens on the previous image only once the conversations are restored and the triggers are gone. It stays closed for at least 21 minutes, and for the jobs and the move of the image besides.

The steps, in order:

1. Record the `/v2` image's digest ("Conversion restore" below), while its revision is still the latest created.

1. Turn off the website switches that "Going back from v2" in dfo-website's `docs/development.md` names, and leave dfo-apis and its v2 settings as they are. The previous image searches and builds through `/api`, which gives out version 1 definitions whatever `DFO_V2_IDENTITY` says.

1. Close the service. Removing `allUsers` refuses every request with 403, and takes about two minutes to reach every front end. The block probes the public URL until 300 seconds have passed since the removal and the last 120 seconds held nothing but 403. It then waits 960 seconds, which is longer than the service's 900 second request timeout and Cloud Run's 10 second shutdown grace, so every request that was running has ended and none still writes or converts a conversation:

   ```
   URL=$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" --format='value(status.url)')
   gcloud run services remove-iam-policy-binding "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
     --member=allUsers --role=roles/run.invoker &&
   REMOVED=$(date +%s) && LAST_OPEN=$REMOVED &&
   until [ $(( $(date +%s) - REMOVED )) -ge 300 ] && [ $(( $(date +%s) - LAST_OPEN )) -ge 120 ]; do
     [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/status/telemetry")" = 403 ] || LAST_OPEN=$(date +%s)
     sleep 10
   done &&
   sleep 960
   ```

   Until the reopen, apply no dfo-infra change to the `ai` stack or to a module it calls, since an apply puts the `allUsers` grant back and opens Studio.

1. Check that the restore job names the `/v2` image, read its dry run, then restore with `--args=-m,harness.db.conversion_restore,--apply` ("Conversion restore"). Run the `--apply` again while it exits 3. Exit 1 stops the rollback until its summary line is read. The `/v2` image still holds the traffic, so the rollback can be given up here: reopen the service with the last step's command, and turn the website's switches back on. The image converts each restored conversation again when it is opened.

1. Drop the triggers and their functions, with a dry run first. Run either again while it exits 3:

   ```
   gcloud run jobs execute "$SERVICE_AI-conversion-restore" --region="$REGION" --project="$PROJECT_ID" --wait \
     --args=-m,harness.db.conversion_restore,--drop-triggers
   gcloud run jobs execute "$SERVICE_AI-conversion-restore" --region="$REGION" --project="$PROJECT_ID" --wait \
     --args=-m,harness.db.conversion_restore,--drop-triggers,--apply
   ```

1. Once the drop's `--apply` has exited 0, serve the previous image, by digest. `gcloud run revisions list` under "Cutover" above prints each revision's. Where traffic is pinned to a revision, send it to the new one with `update-traffic --to-latest`:

   ```
   gcloud run services update "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
     --image="${PREVIOUS_IMAGE:?set it to the previous revision's image, named by digest}"
   ```

1. Check that the new revision is ready and holds all traffic, then delete every `/v2` revision: each one created since the turn-on whose image digest is not `PREVIOUS_IMAGE`'s. `gcloud run revisions list` under "Cutover" above prints them with their images. Cloud Run refuses to delete the latest revision, which is the one the step above made. A revision at 0% traffic still serves a client whose session-affinity cookie routes it there, and that client's turns would convert conversations again once the service is open. The jobs run from the image, which stays in the registry. For each one:

   ```
   gcloud run revisions delete "${V2_REVISION:?set it to the revision}" --region="$REGION" --project="$PROJECT_ID" --quiet
   ```

1. Reopen the service:

   ```
   gcloud run services add-iam-policy-binding "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
     --member=allUsers --role=roles/run.invoker
   ```

`--drop-triggers` refuses with exit 1 and changes nothing while any converted conversation could still be restored, and lists them in its line's `restorable`. A conversation `written_since`, `v2_born` or `no_backup` does not hold it. One the restore reports `error` does, until it is restored or, seven days after its conversion, its before-images are released (`plan_rewrite --release-backup`, "Plan rewrite job"). It refuses too when `plan_rewrite_backup` holds rows and `plan_rewrite_conversations`, or its `written_xid` column, is missing, since what could be restored cannot be read, and lists what is missing in `missing_records`. `--create-triggers` below puts a missing column back. No command puts that table back, since an empty one would let `--drop-backup` delete before-images it must keep. The `conversations.last_write_xid` column stays, and the previous image ignores it.

With any of the triggers missing or disabled, `conversion_restore` refuses with exit 1, in a dry run too. The database still records `0008` as applied, so a start of the `/v2` image does not make them again. Before rolling forward, close the service with the block above, then put them back with the same job, still on the `/v2` image. Deploy the `/v2` release after that, and reopen once its revision is ready and holds all traffic:

```
gcloud run jobs execute "$SERVICE_AI-conversion-restore" --region="$REGION" --project="$PROJECT_ID" --wait \
  --args=-m,harness.db.conversion_restore,--create-triggers
gcloud run jobs execute "$SERVICE_AI-conversion-restore" --region="$REGION" --project="$PROJECT_ID" --wait \
  --args=-m,harness.db.conversion_restore,--create-triggers,--apply
```

`--create-triggers` runs the image's own `0008_conversation_last_write_xid.sql`, which also adds `written_xid`, with its default, where the previous image made `plan_rewrite_conversations` again without it. It creates no table. With the triggers, the column and its default all in place, as on a second run, it changes nothing (`nothing_to_do`). A conversation converted while the triggers were missing reads `written_since`. So does one that could be restored when they are put back, which happens only where something other than `--drop-triggers` removed them: a write in between left no trace, so the command marks it written and lists it in its line's `marked_written`. It refuses with exit 1 on a database that does not record `0008`, since a start of the image applies it.

Both commands, dry runs included, lock `conversations` and the four tables that hold its turns, components, cursors and card lineage. They wait at most 0.1 seconds for each table, then let go, pause for a second, and try again, up to 25 times in about 30 seconds. So a turn waits up to half a second while they take the locks, then for the change itself, whose statements are each stopped at 5 seconds, and they give way before PostgreSQL's deadlock check, at its default `deadlock_timeout` of 1 second, could end a live request. When no attempt gets every lock they change nothing and exit 3: run them again. Each prints one line (`event` `conversion_restore_triggers`) with its `outcome` and whether it `committed`, also when it refuses. `run_locked` (exit 1) means another of these jobs is running, and `error` (exit 1) names a database error.

The harness admits the chart limits that dfo-apis' `/api/presentation/release` states once, at startup. A dfo-apis release that moves the presentation `capability_version` is therefore followed by a new revision of this image. With `PRESENTATION_RELEASE_REQUIRED` on, as every deployment runs, the harness refuses to start against a dfo-apis release whose `/api/presentation/release` lacks `limits`, which dfo-apis added in DevelopmentFinanceObservatory/apis#623. So dfo-apis must not be rolled back past that change while this image serves.

## What a failed job prints

The one-off jobs (`python -m harness...`) print no error message of the database or of a library, since it can quote a stored row. A failure prints the class of each exception in its chain, the SQLSTATE and the schema, table, column and constraint a database error names, and each stack as file, line and function (`common.service.failure.describe_failure`). A job's own refusals print their full text, and so do the migrations' refusals, whose SQLSTATE begins `DFA`, except that `DFA02` names no session. A log line of a job keeps its fixed text and numbers and shows any other value as its type, such as `<str>`, a conversation's public id included, and a library's log line shows only its logger and the place it was written.

A job names a conversation by its row id (`conversations.id`), since the public id opens a guest's conversation. To get public ids from row ids, run `SELECT id, conversation_id FROM conversations WHERE id IN (...)` in a SQL session, or the plan rewrite job's `--count --ids-to gs://BUCKET/NAME` with one `--conversation` for each row id ("Plan rewrite job"), and delete the object after use.

In the service, startup and its migrations included, a database error states its SQLSTATE and the names above in place of its message (`harness.db.errors`), wherever it is logged, traced or stored. Every other exception keeps its message, one raised while a connection is dialled included.

## Plan rewrite job

`python -m harness.db.plan_rewrite` rewrites the plan revisions a conversation stores when a release changes the stored form of a plan, a run submission or a run record (`harness.db.plan_rewrite.Targets`), with every token, prefix, digest and key derived from them. Each conversation is one transaction, taken only while its lease is lapsed or unset; a conversation it cannot verify stays as it is and is listed in the summary's `remainder` by reason. In this release the target form is the stored form, so every mode must report `revisions_moving` 0.

- `--count` reads every conversation read-only and locks no row. Like every mode it takes the tool's own advisory lock and, per conversation, the migrations' advisory lock, so it waits while a starting instance migrates. It prints numbers alone: no conversation has a line, and the summary's `remainder` counts the conversations left by reason. The dry run prints each one's row id.

- `--ids-to PATH`, with `--count` alone, writes the conversations' lines to a new local file, readable by its owner only, or a new `gs://BUCKET/NAME` object, each line with the conversation's row id and its public id (`conversation_id`). A public id opens a guest's conversation, so no mode prints one, and the file is to be deleted after use. In a Cloud Run job a local file is lost when the execution ends, so name an object in a bucket the job's service account can create objects in and that only operators can read. To find one conversation by its row id, add `--conversation PK`: each conversation named gets a line, `unchanged` when the count found nothing in it. The run exits 2 when `PATH` exists as a local file, and 1 when the file or object cannot be written, an object that exists included.

- With no mode it runs a dry run: every write, then `SET CONSTRAINTS ALL IMMEDIATE`, then a rollback.

- `--apply` commits. In each conversation's transaction it records the conversation and the targets' name in `plan_rewrite_conversations`, its old-to-new revision map (empty when only shapes moved) in `plan_rewrite_maps`, and each changed row's before-image in `plan_rewrite_backup`. Before it writes a changed conversation, it checks the rows it will write. Every stored plan must hash to the revision the map gives it, every run, `run_plans` row, and spec digest must verify, and no text may name a moved revision or its prefix. A disagreement is `revision_mismatch`, and the conversation is rolled back.

- `--drop-backup` drops `plan_rewrite_backup`, `plan_rewrite_maps` and `plan_rewrite_conversations`, one release after the apply on prod. It takes no `--conversation`, and it refuses with exit 1 while any conversation is not stamped converted to `/v2` datasets. It keeps every row of a conversation whose latest `/v2` conversion is younger than seven days (`ROLLBACK_WINDOW_DAYS`), counted from when its before-image was taken (`plan_rewrite_backup.taken_at`), and of a conversation whose conversion refused a dataset, at any age, since that before-image is the one place the refused dataset's blocks survive. When it keeps any, it deletes only the other conversations' `plan_rewrite_backup` and `plan_rewrite_maps` rows, keeps `plan_rewrite_conversations` whole, prints one line per kept conversation (`"outcome": "backup_kept"`, `reason` `rollback_window` or `conversion_refusals`, `converted_at`, `window_ends_at` (seven days after `converted_at`), `in_window`, and `droppable_at`, null for `conversion_refusals`), lists them in the summary's `remainder`, says on stderr how many it kept, how many of those were converted within seven days whatever the reason, and when the first window ends, and exits 1. It reads and writes under a SHARE ROW EXCLUSIVE lock on the three tables, so no conversion writes them while it decides; when a table's lock is not granted within 10 seconds (`DROP_LOCK_TIMEOUT_S`, per table, so up to about 30 seconds for the three), or the database ends it as a deadlock, it changes nothing and exits 3, and the runbook runs it again. No flag overrides the hold. A `rollback_window` hold ends at its `droppable_at`; rerun it then. A `conversion_refusals` hold has no end date: it lasts until an operator has exported each dataset the conversion refused from the conversation's before-image, or accepted its loss, and then releases that conversation with `--release-backup`.

- `--release-backup PK` deletes the `plan_rewrite_maps` and `plan_rewrite_backup` rows of one conversation, by its row id (the `conversation` of the line `--drop-backup` prints), in one transaction. It is a dry run, rolled back, unless `--apply` is given too. It refuses with exit 1 and changes nothing until the conversation's latest conversion is more than seven days old, its `window_ends_at` passed, counting the conversion's before-images alone as `--drop-backup` does, and when no conversion's before-image is held for that row id. Its line gives the rows deleted from each table in `deleted`; the `plan_rewrite_maps` count is usually 0, since a conversion records no revision map. It takes the locks `--drop-backup` takes and exits 3 as it does. It keeps the conversation's `plan_rewrite_conversations` row, so a restore names it `no_backup`. After a rollback from `/v2` the previous image has no such flag, so first point the job at the `/v2` image, which the conversion restore job still holds:

  ```
  V2_IMAGE=$(gcloud run jobs describe "$SERVICE_AI-conversion-restore" --region="$REGION" --project="$PROJECT_ID" \
    --format='value(spec.template.spec.template.spec.containers[0].image)')
  gcloud run jobs update "$SERVICE_AI-plan-rewrite" --image="${V2_IMAGE:?the conversion restore job names no image}" \
    --region="$REGION" --project="$PROJECT_ID"
  ```

  Read the dry run, then apply:

  ```
  gcloud run jobs execute "$SERVICE_AI-plan-rewrite" --region="$REGION" --project="$PROJECT_ID" --wait \
    --args=-m,harness.db.plan_rewrite,--release-backup,"${PK:?set it to the conversation}"
  gcloud run jobs execute "$SERVICE_AI-plan-rewrite" --region="$REGION" --project="$PROJECT_ID" --wait \
    --args=-m,harness.db.plan_rewrite,--release-backup,"${PK:?set it to the conversation}",--apply
  ```

- `--conversation PK`, repeatable, limits the dry run, `--count` and `--apply`. A repeated PK is processed once.

The job has no restore. Fix a faulty apply forward: ship a corrected image and rerun `--apply`. `plan_rewrite_conversations` and `plan_rewrite_maps` record what each apply wrote, and `plan_rewrite_backup` holds every row it changed as it was before, the conversation's row and each bumped cursor's included, for inspection only.

It prints a start line (`event` `plan_rewrite_start`) naming the mode and the `rewrite_id` before it touches a conversation, one JSON line per conversation with a change or a problem (except under `--count`), and one summary line (`event` `plan_rewrite_summary`), which Cloud Run logs as `jsonPayload`. An error on stderr is named by its class and SQLSTATE, since its message can quote a stored value. A conversation's line counts its problems by reason in `problems` and lists up to 20 of them in `details`, with `details_omitted` counting the rest. Each entry has its `reason` and, where one row holds the problem, the `table`, the row `key`, and the `column`. An `unreadable` entry adds the read error's `code` and field `path`, and a `model_drift` entry adds the `hash` that drifted (`plan_revision`, `graph_digest` or `submission_digest`) with the 12-character prefixes of its `stored` and `live` values. A path names only the fields the validating model declares, writes list indexes as `[i]` and every other part as `[key]`, and reads `[?]` when the error has no readable shape, so no line holds plan text or a user's words. A `revision_mismatch` entry lists, in `found_after`, what the rows the rewrite would write failed on. It exits 0 when nothing is left over, 1 when the database refused or a conversation was left for a reason other than `busy`, 3 when only `busy` conversations remain, and 2 on a usage error or with no or an invalid database configuration. `error` names an exception a target or the analysis raised, or a database error, and the sweep goes on. A lost connection ends the sweep and lists the conversations it never reached as `not_reached`. If the connection was lost during a commit, the conversation is `commit_unknown`, because the commit may have landed. A `plan_rewrite_conversations` row for the run's `rewrite_id` and that pk means it did, since the row is written in the same transaction. Then rerun the dry run with `--conversation` on that pk to see what is left. The summary prints in every case. Read the job's own status with the `executions tasks list` command under "The archive job".

Create the job on the serving image, with `IMAGE`, `SA` and `ENV` read as the archive job's creation step reads them:

```
gcloud run jobs deploy "$SERVICE_AI-plan-rewrite" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID" \
  --service-account="$SA" --network="$SERVICE_AI-psc" --subnet="$SERVICE_AI-psc-subnet" \
  --vpc-egress=private-ranges-only --set-env-vars="$ENV" --max-retries=0 --task-timeout=1800s \
  --command=python --args=-m,harness.db.plan_rewrite,--count
gcloud run jobs execute "$SERVICE_AI-plan-rewrite" --region="$REGION" --project="$PROJECT_ID" --wait
```

Where `JOBS_HARNESS_MAINTENANCE` names the job, each deploy points it at the serving image. Elsewhere, do so before each later run with `gcloud run jobs update "$SERVICE_AI-plan-rewrite" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID"`. After a rollback from `/v2`, the job runs the `/v2` image instead, as `--release-backup` above shows. Each mode is an execution with its own arguments, for example `--args=-m,harness.db.plan_rewrite,--apply`. Delete the job once a release no longer carries the module.

### Legacy plan retire

`python -m harness.db.retire_legacy_plans` retires the plans and run submissions earlier releases stored in forms this release refuses, which the plan rewrite job leaves over. It deletes each such `run_plans` row, sets each such `runs.submission` to NULL, sets each such plan in a turn's state to null, and sets to NULL the `node_input` of a closed turn (`done`, `failed`, `cancelled` or `abandoned`) when every plan it holds, at any depth, is such a plan, such as a plan card or `approve`'s input to `amend`. These are the forms the app already reads as no plan; the turn store never resumes a closed turn. Turn and approval records, components, transcripts and run records stay. It retires a conversation only when every problem the rewrite finds in it is a declared cause, `bound_refs_map`, `sector_whole`, `rolling_past_data` or `drift`, and when the rows it leaves pass the rewrite's checks under the current targets and under a target that moves every plan. A conversation it cannot retire stays byte-equal and is listed in the summary's `remainder` by reason: `off_list`, `unshaped`, `in_card` (the plan sits in a card a running or paused turn holds; each detail names the column, `node_input` or `pause_payload`, and the turn's status), `left_over`, `not_round_trip`, `busy`, `gone` or `error`.

- `--count` reads each conversation read-only and reports what would be retired, by cause. It prints numbers alone: no conversation has a line, `retiring` is the number it would retire, and `blocking` counts the conversations left by reason and by whether a turn of theirs is paused (`null` for ones it did not read). `--ids-to PATH` writes their lines, public ids included, as the plan rewrite job's does. A conversation whose read failed is `error`; when the failure ended the connection, every conversation not yet read is `error` too, and stderr has a `refused` line. With `--expect`, `mismatch` names each cause whose count differs, with the expected and counted numbers.
- With no mode it runs a dry run: it surveys as `--count` does, lists by row id the conversations it would retire in its summary's `candidates` and each one left in `blocking`, and, when the survey leaves no conversation, retires every selected conversation in one transaction and rolls it back.
- `--apply` commits that transaction. It requires `--expect`.
- `--expect CAUSE=N`, repeatable, states how many retired conversations hold each cause; a cause left out states 0.
- `--time-limit SECONDS`, 60 by default, bounds the retire transaction.
- `--conversation PK`, repeatable, limits the run to the conversations it names. `--expect` then counts those conversations only.

Any conversation left writes nothing: one the survey leaves, busy or refused, stops the dry run and the apply before the retire transaction starts, and one that is busy, gone, refused or holds nothing left to retire (`changed`) when the transaction locks it rolls the transaction back. So does a count other than `--expect` states, an exception before the commit (`error`), or the time limit passing (`timed_out`).

The retire transaction holds each selected conversation's row lock and the migrations' advisory lock until it ends, so a turn on one of those conversations, or a starting instance's migration, waits for it. It waits at most 2 seconds for a lock and 10 seconds for a statement, and rolls back at the time limit. Do not run the job while a deploy rolls out.

It shares the rewrite job's session lock and per-conversation locking, and it writes each changed or deleted row's before-image to `plan_rewrite_backup` and each retired conversation to `plan_rewrite_conversations` under the run's `rewrite_id`, with targets `retire_legacy_plans`. It prints a start line (`retire_legacy_plans_start`), one line per conversation retired or left (except under `--count`), and a summary line (`retire_legacy_plans_summary`) holding `causes`, `retired` by column, `expected`, `expect_met`, `mismatch`, `committed` and `remainder`. It exits 0 when every selected conversation is retired or would be, 3 when only `busy` conversations are left, and 2 on a usage error. It exits 1 when a conversation is left for any other reason, the counts differ or the database refused. A commit the server refused is `error`, and one whose outcome is unknown is `commit_unknown`: a `plan_rewrite_conversations` row for the run's `rewrite_id` means it landed. A failed unlock after the run is logged and keeps the run's status.

Run it on the plan rewrite job's image with its own arguments. Run `--count` first. When it exits 0, run the dry run with `--expect` set from the count, then `--apply` with the same `--expect`. `gcloud` refuses a flag repeated inside `--args` ("cannot be specified multiple times"), so pass a run's arguments through Python, keeping them in a shell variable:

```bash
ARGS="--apply --expect bound_refs_map=41 --expect sector_whole=5 --conversation 32 --conversation 109"
gcloud run jobs execute "$SERVICE_AI-plan-rewrite" --region="$REGION" --project="$PROJECT_ID" --wait \
  "--args=^|||^-c|||import sys,runpy;sys.argv=['retire_legacy_plans']+'$ARGS'.split();runpy.run_module('harness.db.retire_legacy_plans',run_name='__main__')"
```

The job's command is `python`, so `-c` runs the module with those arguments. Rerun a step that exits 3. Then run the plan rewrite job's `--count`, which must exit 0. The module is deleted once prod is retired.

When `--count` exits 1, read its summary's `blocking`. A conversation `in_card` with `paused` true waits on its user: its turn holds the card until the user answers or starts a new turn, which closes it. Run the dry run with no `--conversation`, which writes nothing and lists the row ids. Then run the dry run and `--apply` with one `--conversation` for each of its `candidates`, and `--expect` set from the count, and leave the paused conversation for a later run once its turn has closed. Until that run, the plan rewrite job's `--count` counts that conversation in `remainder` and exits 1; it must count no other. Stop on any other entry in `blocking`, `in_card` with `paused` false included (a running turn whose lease lapsed, which waits on recovery), and read that conversation's line in the dry run first. Stop when `blocking` names `error`, when stderr has a `refused` line, or when `mismatch` is not empty.

Every run surveys each conversation it covers, and one that is busy stops even a dry run with exit 3. On prod a user mid-turn in any conversation can hold an unscoped run back; a run with one `--conversation` for each of the dry run's `candidates` surveys only those, and a busy one among them still exits 3.

### Price decision key rewrite

`python -m harness.db.price_key_rewrite` moves the keys of the price decisions a conversation stores (`turn_price_decisions` in `conversations.turn_state`, `price_decisions` in each `conversation_turns.record`, and `orchestrator:price_decisions` and the prior ledger's `price_decisions` in each `turn_cursors.state`) from the part keys earlier releases computed to the keys `harness.cards.units.price_decisions.part_key_of_record` computes. It finds each spec_id's blocks and definitions on record in the conversation, computes the old key with a frozen copy of the earlier key, and moves every decision held under it. Each conversation is one transaction, taken only while its lease is lapsed or unset, and it shares the plan rewrite job's session lock. The job converts four conversations at once over one database connection, which their reads and writes take in turn.

- With no mode it runs a dry run: every write, then a rollback.
- `--apply` commits. It records the conversation in `plan_rewrite_conversations` under targets `price_key_rewrite`, `v2_conversion` when the run converted it to `/v2` datasets, or `v2_conversion_with_refusals` when that conversion refused one or more datasets, and the before-image of the conversation's row and each changed row in `plan_rewrite_backup`. `plan_rewrite --drop-backup` drops both, subject to its seven-day rule.
- `--at-once N` converts N conversations side by side, 1 to 32. A describe takes seconds of processor time on dfo-apis, so a number its servers cannot carry makes each describe slower until it passes dfo-apis's 90 s limit and is lost.
- `--conversation PK`, repeatable, limits the run.

A decision that several datasets shared moves to the new key of each. A key no spec_id on record maps (`unmapped`), or none of whose spec_ids has a new key (`no_new_key`), stays and is reported. Two keys that land on one keep a `user` decision over any other, else the first held (`merged`). A rerun after an apply changes nothing. A conversation whose conversion refused a dataset is converted, its readings of that dataset kept as history stubs: its line lists `refused_datasets`, the summary counts such conversations in `converted_with_refusals`, and a line of its own before the summary (`"event": "price_key_rewrite_refusals"`) gives their count and row ids, in a dry run as in an apply. Such conversions leave the exit status alone, so read that line after each run: `gcloud run jobs execute --wait` reports any exit above 0 as a failed run. Exit status: 0 when nothing is left, 1 when a conversation is refused or errs, 3 when only busy conversations remain, or when an apply over every conversation ends with any the database does not hold as converted, which the summary counts in `unconverted`. A rerun finds a conversation with refusals stamped and does not list it again, and a load that converts one is listed by no run. `plan_rewrite --drop-backup` is the control that holds its before-image, whichever path converted it.

Run it as the plan rewrite job runs, with `--args=-m,harness.db.price_key_rewrite` and then `--args=-m,harness.db.price_key_rewrite,--apply`, once the release whose part keys it writes serves.

The job needs `LIVE_REFRESH_PRINCIPAL`, the secret the service mounts, since dfo-apis imports a version 1 dataset only for its holder. Without it the job exits 2 before it reads a conversation.

Its calls to dfo-apis carry the job's own service account, `<namespace>-ai-run`, so dfo-apis counts them against the first-party allowance once `DATASETS_PRINCIPAL_SOURCE` there is `account` and `DATASETS_SERVICE_TOKEN_AUDIENCE` is the job's `DFO_APIS_URL`. With `secret`, or another audience, they count against the anonymous allowance of 20 imports a minute and 500 a day, so set `account` before the run. The job holds at most two imports, describes, and card reads in flight for each conversation it is converting, and at most two currency reads beside them. It waits up to 600 seconds from the start of a conversation's conversion for its currencies, since a conversation converted without them stays without them until a later turn reads the dataset.

The same job converts each conversation stored before Studio read `/v2` datasets, and it is the primary conversion path at the `/v2` turn-on: once the turn-on release serves, run it with `--apply` until it exits 0. A load converts a conversation the run has not stamped, holding at most eight dfo-apis calls in flight across the process and refusing the request `conversation_converting` past its 30 second budget, so a large history waits for the job.

### Conversion restore

`python -m harness.db.conversion_restore` puts each conversation the conversion wrote back to the before-images in `plan_rewrite_backup`, for a rollback to a release that reads version 1 datasets. For seven days after the `/v2` turn-on, the way back from `/v2` is to close the service, run this job, drop the triggers, and then serve the previous image, in the order "Rolling back from `/v2`" gives. It restores only a converted conversation that nothing has written to since its conversion, a conversion with refusals included. The previous image has no `harness.db.conversion_restore`, and its `plan_rewrite --drop-backup` drops all three record tables with no check, so run both jobs from the `/v2` image that was rolled back from, named by digest, and never run `--drop-backup` from the previous image. This is the one exception to a job running the serving image. The jobs `JOBS_HARNESS_MAINTENANCE` names already hold it: each `/v2` deploy points them at its image, serving the previous image by hand moves no job, and a deploy of a commit without `harness.db.conversion_restore` leaves them as they are. Record the digest before the rollback, while the `/v2` revision is the latest one created, whether or not it became ready:

```
V2_IMAGE=$(gcloud run revisions describe "$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
  --format='value(status.latestCreatedRevisionName)')" --region="$REGION" --project="$PROJECT_ID" --format='value(status.imageDigest)')
```

Infra defines the job `"$SERVICE_AI-conversion-restore"`, whose default arguments are this dry run. Once the service is closed and its last requests have ended ("Rolling back from `/v2`" gives the wait), make sure the job names the `/v2` image and execute the dry run. The update changes nothing where the deploy has moved the job:

```
gcloud run jobs update "$SERVICE_AI-conversion-restore" --image="${V2_IMAGE:?record it before the rollback}" \
  --region="$REGION" --project="$PROJECT_ID"
gcloud run jobs execute "$SERVICE_AI-conversion-restore" --region="$REGION" --project="$PROJECT_ID" --wait
```

Then execute it with `--args=-m,harness.db.conversion_restore,--apply`.

- A conversation no conversion reached is still version 1 and is left as it is (`not_converted`). The rolled-back release reads it.
- A conversation born on `/v2` has no before-image and is left as it is (`v2_born`). A converted conversation whose before-images `--drop-backup` dropped is left as it is too (`no_backup`): the run found no backup table, or `plan_rewrite_conversations` still records the conversion, as a `--drop-backup` that kept other conversations leaves it. The rolled-back release opens either without its readings ("Rolling back from `/v2`").
- A conversation written after its conversion is left as it is (`written_since`), since its before-images hold none of that write. Triggers set `conversations.last_write_xid` to the writing transaction on every write of a row the restore puts back, and the conversion's record in `plan_rewrite_conversations` holds its own transaction in `written_xid`; the two differ once anything wrote after the conversion. That includes a turn on `/v2` or on the rolled-back release, a `plan_rewrite`, `price_key_rewrite` or `retire_legacy_plans` run that changed the conversation, and SQL run by hand. Such a conversation needs restoring by hand. The dry run lists each one as a line with `"outcome": "written_since"` and its row id (`conversation`), and the summary line counts them. A conversion recorded before `0008_conversation_last_write_xid.sql` holds no `written_xid` and counts as no conversion, so its conversation is `v2_born`.
- A conversation whose restore raises is rolled back and reported `error` with the exception's class and, for a database error, its `sqlstate` and the `schema`, `table`, `column` and `constraint` it names, and the run goes on to the next.
- After the last `--drop-backup` dropped the record tables, a rewrite job that runs later creates them again, empty, and a restore then names a converted conversation `v2_born`. That restore falls outside the rollback window the last drop waits out.
- A restored conversation is no longer stamped, so the next `/v2` release converts it again. A rerun changes nothing. Exit status: 0 when nothing is left, 1 when a conversation errs or a trigger of `0008_conversation_last_write_xid.sql` is missing, 3 when only busy conversations remain.

`plan_rewrite --drop-backup` drops the before-images. It keeps those of every conversation converted within the last seven days, and of every conversation whose conversion refused a dataset, so the rollback stays possible for each conversation for seven days after its own conversion.

## Cited-frame export

`python -m harness.cited_frames_export --bucket BUCKET` writes the frame pairs the stored conversations cite to `gs://BUCKET/exports/conversation-frames/v1/<UTC timestamp>.jsonl`, create-only, for dfo-apis' cited-frame backfill, which reads it pinned by its SHA-256. It reads every card's lineage (`conversation_card_lineage`), every open turn's frame lineage (`turn_frame_lineage`) and the frames registry each turn's state keeps, closed turns included, in one read-only transaction. The first line is a header (`export_version`, `generated_at`, `conversations`, `pairs`), and each later line is one pair: `spec_id`, `content_version`, `roles` (`served`, `requested`, `member` or `fetched`), `conversations` and `last_seen`. The export holds no principal, conversation id or message text. It prints the object's URL, the pair count and the SHA-256. A row it cannot decode is printed to stderr by its table, its key and the kind of fault, with no stored value, and refuses the run with exit 1, and nothing is written. At the cutover the serving image has no `harness.cited_frames_export`, so it runs from the image of the `/v2` release, beside the old service, as the Cloud Run job `<namespace>-ai-cited-frames-export`, with the service's database settings, under an identity with object create on the frame bucket's `exports/conversation-frames/` prefix.

## Identity reference export

`python -m harness.identity_references_export --release RELEASE --out OUT` writes every dataset reference the harness's database stores, as the `ai` part of dfo-apis' identity snapshot, which its import rehearsal reads. `RELEASE` is the `release` of the cutover taxonomy packaged with dfo-apis. `OUT` is a new local file or a new `gs://BUCKET/NAME` object, and an existing one refuses the run. The format is defined in dfo-apis (`dfo_apis.maintenance.identity_parts`), and `scripts/identity_assemble.py` there joins this part with those of dfo-apis and the website.

It reads one snapshot of the database in a read-only transaction, as the role the service uses. The part holds dataset ids, content versions, identity documents, column names and counts, with no message text, principal, conversation id or token. Each id a column holds is one line, so a dataset a conversation names forty times has forty lines.

The command stops, and writes nothing, when the database has a column that neither `SOURCES` nor `UNREAD` in `harness.identity_references_export` declares and whose type can hold an id, a table outside the harness's schema that is no archived ADK table, a column the role cannot read, or a column whose ids the database counts differently from the extraction. A row policy that would hide rows stops it too. A migration that adds a text or JSON column therefore adds it to one of the two. `UNREAD` holds the columns no reference is taken from, each with its reason. The one source whose table may be missing is `plan_rewrite_backup.row`, since `plan_rewrite --drop-backup` drops the table.

The last line of the part is its trailer:

- `counts`: the references of each source, counted by the database apart from the extraction.
- `collections`: the references of each source that name a retired collection.
- `other_ids`: the references of each source that name anything else that is no dataset id, such as a damaged one. The assembler refuses each count until the operator accepts it.
- `absent`: the source whose table is missing, `plan_rewrite_backup.row`, with the reason.
- `schemas` and `columns`: every schema and column of the database, and whether the column is read, unread with a reason, or of a type that cannot hold an id.
- `text_ids`: the ids in the text of each read and unread column. Its `unextracted` lists those no line names, and the assembler refuses each until the operator accepts it.
- `unextracted_versions`: the content versions in the same text that no line names, as `<id>@<version>` where the text states the version straight after an id, and otherwise the version alone. A version listed for a source's column can mean a pair was read without its version, so look at it before accepting it. A version that stands alone counts as named when any line has that version, whichever id the line has, so a pair in a form the command does not know is missed when another dataset's line has the same version. A computed frame's `frame_content_version` is a digest of its bytes and is not listed. Nor is the digest that a combined dataset's trace states for each component, under `trace.components[].content_version`: no store holds a frame under it. The command's printed summary counts those by column as `component_digests`.
- `version_columns`: the columns each entry of `unextracted_versions` was found in, which the assembler's refusal names.
- `definitions_withheld`: the ids that have a definition in the database, none of which hashes to the id, so the part leaves it out. Every identity version 2 id with a definition is one, and the assembler leaves out those dfo-apis records at version 2.
- `read_at`: when the reads began and ended.

The command prints one JSON line. It repeats `counts`, `collections`, `other_ids` and `absent`, and adds:

- `ids` and `defined`: the distinct ids the lines name, and how many have a definition.
- `unextracted` and `unextracted_versions`: how many of each the trailer lists, by column.
- `definitions_withheld`: how many the trailer lists.
- `damaged_in_text`: by column, the `spec_id` members that name no dataset id inside a JSON document stored as a string, such as a plan. The part does not hold this count, so look into any before using the part.
- `sha256`: the SHA-256 of the part.

A failure prints one JSON line to stderr instead: a refusal's reason, or, for any other error, its class, the SQLSTATE and the names a database error gives, and the stack as file, line and function. Its message is left out because it can quote a stored row. Exit status: 0 when the part was written, 1 when the run refused or failed, 2 on a usage error or with no or an invalid database configuration.

The serving image has no `harness.identity_references_export` before the `/v2` release, so it runs from that release's image as a Cloud Run job, with the service's database settings, under an identity with object create on the bucket of `OUT`.

## Langfuse export

`python -m harness.langfuse_export` loads the Langfuse observations of one environment into the BigQuery table `observations`, day-partitioned on `start_time`. It runs as the Cloud Run job named by `JOB_LANGFUSE_EXPORT` on this image, and `build-deploy.yml` points that job at each new image in an Environment that sets the var. It reads these settings from the environment or `.env` and exits 2 naming any that is unset:

| Setting                       | Use                                               |
| ----------------------------- | ------------------------------------------------- |
| `LANGFUSE_PUBLIC_KEY`         | the Langfuse project's public key                 |
| `LANGFUSE_SECRET_KEY`         | its secret key                                    |
| `LANGFUSE_BASE_URL`           | the Langfuse origin, `https://cloud.langfuse.com` |
| `LANGFUSE_EXPORT_ENVIRONMENT` | the Langfuse environment to export, `dfo-prod-ai` |
| `EXPORT_BQ_PROJECT`           | the BigQuery project holding the dataset          |
| `EXPORT_BQ_DATASET`           | the dataset, `langfuse_export`                    |

Each run replaces every day from the latest loaded day minus one through today (UTC), and every day from 2026-10-05 on whose Langfuse observation count differs from its partition's row count, one load job per day writing that day's partition with `WRITE_TRUNCATE`. The counts come from `GET /api/public/v2/metrics` queries grouped by day, one for each 900 days since 2026-10-05, each asking for Langfuse's maximum of 1,000 rows; a query that answers 1,000 rows may be cut and fails the run. The day before the latest loaded day is read every run because Langfuse updates an observation's end time, usage and cost in place, which changes no count. A day's rows are keyed by observation id, so an observation two pages both hold loads once, as the copy with an end time, or the later-seen copy when neither or both have one. A replace never shrinks a partition: a day that reads fewer rows than its partition holds, none included, keeps the partition and prints both counts. A day that reads fewer rows than its partition holds or than Langfuse counts fails the run: the other days still load, then the run exits 1 naming every such day with its counts, and the day stays in later runs until the counts match. A day whose partition holds rows Langfuse no longer counts, such as an observation deleted in the Langfuse UI, fails every run until its rows are deleted from the table, after which the next run reloads it: `` bq query --use_legacy_sql=false 'DELETE FROM `PROJECT.DATASET.observations` WHERE DATE(start_time) = "YYYY-MM-DD"' ``. When the count query fails, the run still loads the days from the latest loaded day minus one through today under the never-shrink rule, then exits 1 with the query's error, which also names any day that read fewer rows than its partition holds. When every day of the run reads no rows, the run exits 1 naming the days and `LANGFUSE_EXPORT_ENVIRONMENT`, whether or not the count query failed, since a wrong environment or keys for another project read as empty and prod has had turns every day since 2026-10-05. Each day prints a line as it is replaced or kept, and a failure prints the day it stopped on. An empty table is backfilled from 2026-10-05. The job creates the table when it is absent, and a load adds any column the table lacks, which rows loaded earlier hold as NULL until their day is replaced. Its identity needs `roles/bigquery.jobUser` on the project and `roles/bigquery.dataEditor` on the dataset.

The rows hold ids, trace and session ids, names, type, level, environment, model, start and end time, latency, time to first token, tokens and cost. `input_tokens` is Langfuse's `inputUsage`, which includes cached input, and `cached_input_tokens` is `usageDetails.input_cached_tokens`, NULL on an observation without that key. The job never requests the `io` or `metadata` field groups and leaves out `statusMessage` and `userId`. The dfo organisation's Langfuse Cloud Pro plan shows 3 years of data, which reaches back past 2026-10-05, and sets the request limits the job keeps under. Langfuse requests go out at most one every 0.1 seconds, 600 a minute, and observation pages count against the General API bucket of 1,000 requests a minute. Metrics queries draw from the separate Metrics API bucket of 500 queries an hour and make at most two attempts: each hourly run spends one query and at most two through 2029-03-22, and two queries and at most four through 2031-09-08, and each `--check-day` spends two to four. A request error ends the run, with these rules: a 429 waits when its `Retry-After`, in seconds or as an HTTP date, is at most 60 seconds, or backs off for 15, 30, then 60 seconds, one step for each 429 in a row, when the header is missing or unusable, and ends the run when it asks for longer, as an exhausted Metrics bucket can, or when the attempts run out; a 5xx or a transport error is retried with backoff; any other 4xx ends the run. A refused run ends well inside the job's 1800-second timeout. A failed request's error names the path and the HTTP status, and leaves Langfuse's answer out because it can quote an observation.

`--check-day DAY` reads one day and compares its row count, summed cost and summed cached input tokens with `GET /api/public/v2/metrics` for the same day and environment. It needs only the Langfuse settings, writes nothing, and exits 1 on a difference. When Langfuse refuses the `usageByType` measure that sums cached input tokens, the check fails naming that measure.

```
uv run --package harness python -m harness.langfuse_export --check-day 2026-10-20
```

`--from DAY` adds every day from DAY through today to the run's days, under the rules above, so a column added to the table reaches history. Days run oldest first. Nothing before 2026-10-05, the first day exported, is read. Run it after a release adds a column. On the production job:

```
gcloud run jobs execute "$JOB_LANGFUSE_EXPORT" --region="$REGION" --project="$PROJECT_ID" \
  --args=-m,harness.langfuse_export,--from,YYYY-MM-DD --wait
```

A `--from` run that exits non-zero has replaced the days it reached and left the others as they were. The hourly runs do not repair the others, since their counts already match, so rerun it from the first day its execution's log reports neither `replaced` nor `partition kept` for. Each day prints its line as it finishes, so the log shows how far the run got. Rerunning from the original DAY would replace the same leading days again and, for a run that outlived the job's 1800-second task timeout, stop at about the same day. Every replace is whole-day and never shrinks, so a rerun is safe. For a long backfill, give that execution a longer deadline with `--task-timeout`:

```
gcloud run jobs execute "$JOB_LANGFUSE_EXPORT" --region="$REGION" --project="$PROJECT_ID" \
  --task-timeout=7200s --args=-m,harness.langfuse_export,--from,FIRST-DAY-NOT-REACHED --wait
```

Start it a few minutes after the hour, because the hourly trigger's run shares Langfuse's request budget.
