# Deploy

GitHub Actions builds one image, `dfo-ai`, which runs the harness with the data-mcp, analysis-mcp and presentation-mcp servers in its process, and moves an existing Cloud Run service onto it. The `infra` repository defines the service, its settings, its secrets and the Cloud Run jobs. The workflows here change images only.

A push to `dev` deploys dev (`deploy-dev.yml`), a push to `v2` the v2 environment (`deploy-v2.yml`), and a push to `main` production (`deploy-prod.yml`). Each runs `ci.yml` first and then `build-deploy.yml`. A release is a pull request from `dev` into `main`. Dev and production also deploy on manual dispatch, which always deploys.

The `infra` repository's `docs/switch-to-v2.md` gives the order across services for the switch to `/v2`. While `.github/v2-hold` exists, CI fails every pull request into `dev` or `main` and every deploy other than a push to `v2`. The turn-on release deletes the file.

## Decisions

- **One service for all packages.** One warm instance serves every tool call with no network hop. Split a package out when external MCP traffic slows chat sessions, or when two workloads must scale apart. That is a code change too, since the harness calls them in its process.
- **A push deploys only what the image lacks.** `.github/scripts/deploy_needed.sh` compares the commit with the one that the newest ready revision serves, and skips when only files outside the image differ. So a push that replaced a waiting run also deploys that run's change, and a re-run of an old run cannot roll the service back. After a revision that failed to start, a push deploys even with no difference, so that the jobs and the template leave the failed image. A new path deploys until the script lists it.
- **A push to `v2` skips CI that its pull request already passed.** `.github/scripts/passed_on_pull_request.py` skips it only when the merged tree is the one that passed within 7 days. Any doubt runs CI in full, and the log of the `tested` job gives the reason.
- **The `apis` repository stays public.** The workspace installs `dfo-spec-kit` and `dfo-analysis-engine` from it at one pinned commit, and the builds have no token.
- **Migrations only go forward.** A rollback leaves them in place, so an older image must start on the newer tables.

## GitHub vars and secrets

`build-deploy.yml` reads these from the GitHub Environment:

| Name                       | Kind   | Value                                                                                               |
| -------------------------- | ------ | --------------------------------------------------------------------------------------------------- |
| `WIF_PROVIDER`             | secret | Workload identity provider for GitHub Actions                                                       |
| `WIF_SA`                   | secret | Deployer service account                                                                            |
| `REGION`, `PROJECT_ID`     | var    | Where the service runs                                                                              |
| `AR_REPO`                  | var    | Artifact Registry repository                                                                        |
| `SERVICE_AI`               | var    | Cloud Run service                                                                                   |
| `JOB_LANGFUSE_EXPORT`      | var    | Production only. The Langfuse export job. Unset skips its step                                      |
| `JOBS_HARNESS_MAINTENANCE` | var    | Names of the one-off jobs, separated by spaces. Each deploy moves them to its image and starts none |

Only `infra` writes them. Run `just ENV=dfo-dev handoff ai` there for dev, and `just ENV=dfo-prod handoff ai` for production. It also sets the branch that may deploy. Set those of `v2` by hand, as the README of its `ai` root there says. The `v2` deploy runs only while the repository variable `DEPLOY_V2` is `true`.

`production` admits `main` alone and has `release` as its required reviewers. `dev` and `v2` admit the branch of the same name.

After adding a job to `JOBS_HARNESS_MAINTENANCE`, dispatch a deploy by hand, since a push that changes nothing in the image skips the step. A job that is missing, or that the deployer may not update, stops the deploy before the service moves.

The deployer needs `roles/run.developer` on the service and on each job, `roles/artifactregistry.writer`, and `roles/iam.serviceAccountUser` on the accounts that the service and the jobs run as.

## Service settings

`infra` sets these on the service. `.env.example` describes the rest, `GOOGLE_API_KEY` and `MCP_API_TOKEN` included.

| Setting                                                                | What to know                                                                                                                                                                                                                                                                                                                                              |
| ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `STUDIO_API_TOKEN`                                                     | Shared with the website. Without it the service accepts any bearer token and logs `STUDIO AUTH IS OPEN`. A new value hides no conversation. The release before this one finds only those stored under the current value, so change it once no rollback is planned.                                                                                        |
| `LIVE_REFRESH_PRINCIPAL`, `DATASETS_FIRST_PARTY_PRINCIPAL`             | Each must equal the API's value, and the first must differ from `STUDIO_API_TOKEN`. On Cloud Run either may be unset, and then the service's ID token proves the call to an API that decides by account.                                                                                                                                                  |
| `DFO_CALLER_PRINCIPAL`                                                 | Must equal the value of the API and the website. The harness refuses to start without it while `PRESENTATION_RELEASE_REQUIRED` is on. The API must accept `conversation:` callers, or it answers Studio's calls with 400.                                                                                                                                 |
| `APIS_PUBLIC_ADDRESS`, `APIS_ID_TOKEN_AUDIENCE`                        | `true`, and the API's `DATASETS_SERVICE_TOKEN_AUDIENCE`, where `DFO_APIS_URL` is the API's public address. First release an API that reads `DFO_PUBLIC_EDGE`, since an older one counts every visitor's call as this service's. Set both on the price key job too. Behind Cloudflare Access, add `APIS_ACCESS_CLIENT_ID` and `APIS_ACCESS_CLIENT_SECRET`. |
| `DFO_APIS_URL`, `DFO_SITE_ORIGIN`, `PRESENTATION_PUBLIC_URL`           | Required on Cloud Run. The last is the service's public `https` URL with `/mcp/presentation`.                                                                                                                                                                                                                                                             |
| `V2_GRAPH_ENABLED`, `V2_PRESENTATION_ENABLED`, `V2_COMPONENTS_ENABLED` | This build ignores them. Keep all three `true` while a rollback could serve an image that reads them, since a rollback leaves the settings as they are and that image takes a missing one as off.                                                                                                                                                         |
| `DEFINITION_STORE_BUCKET`, `DEFINITION_STORE_CACHE_MAX_ENTRIES`        | Keep them and the bucket while a rollback could serve an image that reads version 1.                                                                                                                                                                                                                                                                      |

## Release pairing check

An API release reaches production before the assistant that reads it. Before merging an API release into `main`, and once dev's API serves that commit, run this from the repository root:

```bash
uv run --package harness python deploy/release_pair_check.py --expect-apis <apis release sha>
```

It runs production's assistant on your machine against dev's API, and checks that search, `get_data` and each analysis verb still answer with figures.

You need `gcloud` access to both projects, Docker for `just pg-up`, and a `.env` with dev's `DFO_CALLER_PRINCIPAL`, which you copy by hand from the secret `dfo-dev-caller-principal`. It also needs `LIVE_REFRESH_PRINCIPAL`, or `APIS_SERVICE_ACCOUNT` with `APIS_ID_TOKEN_AUDIENCE`, which an API that takes the service token alone requires. The run stores datasets in dev's API. Stop it with Ctrl-C and wait for the cleanup, since `kill -9` leaves its servers running and its `pair_*` database behind.

| Exit | Meaning                                                                                                                                                                                                                                                                     |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0    | Production's assistant works with the release.                                                                                                                                                                                                                              |
| 1    | It does not. Release the assistant first, or keep the old response in the API for one more release.                                                                                                                                                                         |
| 2    | The check could not judge, and the message says why: a setting is missing, a setup step failed, production serves more than one commit (name one with `--ai-ref`), dev's API serves another build or changed during the run, or the control against dev's assistant failed. |

## When the service does not start

The harness checks these at startup. A revision that fails takes no traffic.

| Fault                                                    | What to do                                                                                                                                                                                                                  |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A read of the API is refused                             | A principal that is set must equal the API's. Where it is unset, the API must admit this service's account.                                                                                                                 |
| A graph or component route answers `not_found`           | Turn on `DFO_V2_MOUNT_GRAPH` and `DFO_V2_MOUNT_COMPONENTS` at the API.                                                                                                                                                      |
| The presentation catalogue is missing, or lacks `limits` | Check the API and its release. The harness reads the chart limits once, so after an API release that changes the presentation `capability_version`, start a new revision.                                                   |
| `MigrationChecksumError`                                 | An applied migration file was edited, or the database has one that sorts at or below this image's newest and that the image lacks. Serve an image that has the same files. A recorded file that sorts later is only logged. |
| SQLSTATE `DFA01` to `DFA05`                              | See [the ADK archive](#refusals).                                                                                                                                                                                           |

Startup does not check that the API takes new charts. Confirm that `DFO_V2_COMPONENT_WRITES` is on there.

## Roll back

Set these for every command below, with `--env production` or `--env v2` for the others:

```bash
REGION=$(gh variable get REGION --env dev)
PROJECT_ID=$(gh variable get PROJECT_ID --env dev)
SERVICE_AI=$(gh variable get SERVICE_AI --env dev)
```

List the revisions, newest first:

```bash
gcloud run revisions list --service="$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
  --sort-by=~metadata.creationTimestamp --format='table(metadata.name,metadata.creationTimestamp,status.imageDigest)'
```

**Between two images that read `/v2`**, move the traffic:

```bash
gcloud run services update-traffic "$SERVICE_AI" --to-revisions="$PREVIOUS_REVISION=100" \
  --region="$REGION" --project="$PROJECT_ID"
```

Later deploys then create revisions that serve nothing, until the same command runs with `--to-latest`. A push that changes nothing in the image since the newest ready revision skips its deploy, whether or not that revision serves.

**To an image that reads version 1**, follow the next section. First restore an API that serves version 1's routes, if the API has been moved past them, and check those routes. Then go back with the assistant, and after it the website. Only the release directly before `/v2` is supported. An older one reads ADK's tables, which are archived.

### Close and reopen the service

Closing refuses every request with 403. This takes about two minutes to reach every front end, so the block probes until nothing but 403 has come back for 120 seconds. It then waits 960 seconds, longer than the service's 900-second request timeout, so that no running request still writes a conversation.

```bash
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

Until the reopen, apply nothing in `infra` to the `ai` stack or a module it calls, because an apply opens the service.

```bash
gcloud run services add-iam-policy-binding "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
  --member=allUsers --role=roles/run.invoker
```

### Rolling back from `/v2`

Studio is closed for at least 21 minutes, and for the jobs besides. Do not change the order. A turn that the previous image runs before the restore makes that conversation impossible to restore, and the previous image's turns can deadlock (SQLSTATE `40P01`) on the triggers that migration `0008` made.

1. Freeze the released branch and disable its deploy workflow, since any push would deploy the `/v2` image again.

1. Record the digest of the `/v2` image and of the previous one while the `/v2` revision is still the latest created. Every job below runs from the `/v2` image, because the previous one has no `harness.db.conversion_restore`.

   ```bash
   V2_IMAGE=$(gcloud run revisions describe "$(gcloud run services describe "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
     --format='value(status.latestCreatedRevisionName)')" --region="$REGION" --project="$PROJECT_ID" --format='value(status.imageDigest)')
   ```

1. Turn off the website switches that "Going back from v2" in `dfo-website`'s `docs/development.md` names. Leave the API and its v2 settings as they are.

1. [Close the service](#close-and-reopen-the-service).

1. Point the restore job at the `/v2` image, and read its dry run:

   ```bash
   gcloud run jobs update "$SERVICE_AI-conversion-restore" --image="${V2_IMAGE:?record it before the rollback}" \
     --region="$REGION" --project="$PROJECT_ID"
   gcloud run jobs execute "$SERVICE_AI-conversion-restore" --region="$REGION" --project="$PROJECT_ID" --wait
   ```

   Then run it with `--args=-m,harness.db.conversion_restore,--apply`, and again while it exits 3. On exit 1, stop and read [Conversion restore](#conversion-restore). Until here you can give up the rollback: reopen the service and turn the website's switches back on.

1. Drop the triggers, dry run first. Run either again while it exits 3.

   ```bash
   gcloud run jobs execute "$SERVICE_AI-conversion-restore" --region="$REGION" --project="$PROJECT_ID" --wait \
     --args=-m,harness.db.conversion_restore,--drop-triggers
   gcloud run jobs execute "$SERVICE_AI-conversion-restore" --region="$REGION" --project="$PROJECT_ID" --wait \
     --args=-m,harness.db.conversion_restore,--drop-triggers,--apply
   ```

1. Once that `--apply` has exited 0, serve the previous image. Where traffic is pinned to a revision, also run `update-traffic --to-latest`.

   ```bash
   gcloud run services update "$SERVICE_AI" --region="$REGION" --project="$PROJECT_ID" \
     --image="${PREVIOUS_IMAGE:?set it to the previous image, named by digest}"
   ```

1. Check that the new revision is ready and has all traffic. Then delete every `/v2` revision, which is each one created since the turn-on with another digest. One at 0% still serves a client whose session cookie names it, and would convert conversations again.

   ```bash
   gcloud run revisions delete "${V2_REVISION:?set it to the revision}" --region="$REGION" --project="$PROJECT_ID" --quiet
   ```

1. [Reopen the service](#close-and-reopen-the-service).

To deploy the previous release through its workflow instead of by image, dispatch it with `recipe_gate_override` set to the environment's name, unless the API still has its reference gate job.

What readers find on the previous image:

- A conversation that was restored, or never converted, opens in full.
- One that someone wrote to after its conversion, or that began on `/v2`, opens with its text, cards and canvas. It has no change of unit, and a later turn starts without the earlier readings. The API's `/api` routes refuse its datasets.

### Return to `/v2`

Put the triggers back before the `/v2` image serves. Starting the image does not make them, since the database records `0008` as applied, and without them no conversation can be restored later.

1. [Close the service](#close-and-reopen-the-service).
1. Run the restore job, still on the `/v2` image, with `--args=-m,harness.db.conversion_restore,--create-triggers`, and then with `,--apply` added. Run either again while it exits 3.
1. Turn the deploy workflow on and dispatch it, once the gate of the switch plan's step 17 has passed.
1. Reopen once the new revision is ready and has all traffic.

A conversation that is converted without the triggers, or that could still be restored when they are put back, counts as written to from then on. The command lists those in `marked_written`.

### Conversion restore

`conversion_restore` puts back each conversation that the conversion to `/v2` changed and that nothing has written to since. That is possible for seven days after the conversion, and longer only while `plan_rewrite --drop-backup` has not run. Each conversation has one of these outcomes:

| Outcome                | Meaning                                                                                                                                   |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `not_converted`        | It is still version 1 and needs no restore.                                                                                               |
| `written_since`        | A turn, another job or SQL by hand changed it after the conversion. Only a person could restore it, by hand.                              |
| `v2_born`, `no_backup` | It began on `/v2`, or its earlier rows were dropped. It stays as it is.                                                                   |
| `busy`                 | A turn is running. Run the job again.                                                                                                     |
| `error`                | The line names the exception. Until it is restored, or released with `--release-backup` after seven days, the triggers cannot be dropped. |

It exits 0 when nothing is left, 3 when only busy conversations are, and 1 when one failed or a trigger is missing or disabled.

The two trigger commands print one line, `conversion_restore_triggers`, with the `outcome` and whether it `committed`. They wait for running turns for about 30 seconds and then exit 3 with nothing changed. `--drop-triggers` exits 1 while a conversation could still be restored (`restorable`), or while a record table or its `written_xid` column is missing (`missing_records`). `--create-triggers` puts that column back, and nothing puts back the table. `run_locked` means that another of these jobs is running.

**Never run `plan_rewrite --drop-backup` from the previous image.** It drops the records that the restore reads, with no check.

## One-off jobs

The jobs below run as `<service>-plan-rewrite`, `<service>-price-key-rewrite`, `<service>-conversion-restore` and `<service>-cited-frames-export`. `infra` defines them with the service's account, network and database settings. The database cannot be reached from a workstation. An execution without `--args` changes nothing.

Before a run, check that the job has the image you mean. Where `JOBS_HARNESS_MAINTENANCE` names it, each deploy moves it. Elsewhere, and to run a new release's job beside the old service, move it by hand:

```bash
gcloud run jobs update "$SERVICE_AI-plan-rewrite" --image="$IMAGE" --region="$REGION" --project="$PROJECT_ID"
```

`--args` replaces the default arguments whole, so it names the module again:

```bash
gcloud run jobs execute "$SERVICE_AI-plan-rewrite" --region="$REGION" --project="$PROJECT_ID" --wait \
  --args=-m,harness.db.plan_rewrite,--apply
```

`gcloud` refuses a flag repeated inside `--args`, such as a second `--conversation`. Pass such a run through Python:

```bash
ARGS="--apply --expect bound_refs_map=41 --expect sector_whole=5 --conversation 32 --conversation 109"
gcloud run jobs execute "$SERVICE_AI-plan-rewrite" --region="$REGION" --project="$PROJECT_ID" --wait \
  "--args=^|||^-c|||import sys,runpy;sys.argv=['retire_legacy_plans']+'$ARGS'.split();runpy.run_module('harness.db.retire_legacy_plans',run_name='__main__')"
```

`gcloud run jobs execute --wait` exits 1 for every failure. Read the job's exit status with this, which prints nothing for 0:

```bash
gcloud run jobs executions tasks list --region="$REGION" --project="$PROJECT_ID" \
  --execution="$(gcloud run jobs executions list --job="${JOB:?set it to the job name}" --region="$REGION" --project="$PROJECT_ID" --limit=1 --format='value(metadata.name)')" \
  --format='value(status.lastAttemptResult.exitCode)'
```

The database jobs print a summary line and exit 0 when nothing is left, 3 when only busy conversations are (run it again), 1 when one is left for another reason or the database refused, and 2 on a wrong argument or setting. Without `--apply` they make every change and roll it back. `--conversation ID` limits a run. An outcome `commit_unknown` means that the connection was lost: the change was written if `plan_rewrite_conversations` has a row for that conversation under the run's `rewrite_id`.

**What the output shows.** A public conversation id opens a guest's conversation, and an error message can quote a stored row. So the jobs name a conversation by its row id (`conversations.id`), and a database error by its class, SQLSTATE and the table or constraint. To find a public id, run `SELECT id, conversation_id FROM conversations WHERE id IN (...)` in a SQL session whose output is not kept. Without one, run `plan_rewrite` with `--count --ids-to gs://BUCKET/NAME` and one `--conversation` for each row id. The bucket must be readable by operators only. Delete the object after use.

### Price decision key rewrite

`harness.db.price_key_rewrite` converts each conversation stored before Studio read `/v2`, and moves its stored choices of prices to their new keys. A conversation that it has not reached is converted when its reader opens it, and is refused with `conversation_converting` when that takes over 30 seconds.

1. Check that the API has `DATASETS_PRINCIPAL_SOURCE` set to `account`, and that its `DATASETS_SERVICE_TOKEN_AUDIENCE` equals the job's `APIS_ID_TOKEN_AUDIENCE`, or the origin of the job's `DFO_APIS_URL` where that is unset. Otherwise the API refuses each import that has no principal it takes, and the job exits 3 with the conversations `transient`.
1. Once the release serves, run `--args=-m,harness.db.price_key_rewrite`. This dry run also imports datasets into the API.
1. Run it with `,--apply` until it exits 0. It exits 3 while any conversation is `unconverted`.
1. After each run, read the line `price_key_rewrite_refusals`. It lists the conversations that lost the readings of a dataset the API refused. They count as converted and do not change the exit status. No run lists one that a reader's opening converted, so count them all in `plan_rewrite_conversations` by the target `v2_conversion_with_refusals`.

`--at-once N` converts 1 to 32 conversations side by side, 4 by default. Each costs the API seconds of processor time, and a description that passes the API's 90-second limit is lost, so lower the number when the API slows down.

A run outside Cloud Run needs `LIVE_REFRESH_PRINCIPAL` or `APIS_SERVICE_ACCOUNT`, and exits 2 without either.

### Plan rewrite job

`harness.db.plan_rewrite` rewrites stored plans when a release changes their stored form. This release changes none, so `--count` must report `revisions_moving` 0. There is no restore for `--apply`: mend a fault with a new release and run it again.

Its other use is to remove the rows that [Conversion restore](#conversion-restore) needs, once nobody will go back to version 1:

1. Run `--args=-m,harness.db.plan_rewrite,--drop-backup`. It has no dry run. Exit 3 means that a table was locked and nothing changed, so run it again. It exits 1 and changes nothing while a conversation is not converted.
1. Exit 1 with lines `backup_kept` means that it removed the others' rows and kept these. For `rollback_window`, run it again after `droppable_at`. For `conversion_refusals`, the kept rows are the only copy of readings that the API refused. Export them or accept the loss, then release each conversation.
1. To release one, run `--args=-m,harness.db.plan_rewrite,--release-backup,ID`, and then with `,--apply` added. It refuses until seven days after the conversion. After a rollback from `/v2`, first point this job at the `/v2` image, which the restore job still names.

### Legacy plan retire

`harness.db.retire_legacy_plans` removes plans and run submissions in forms that this release refuses and that `plan_rewrite` leaves over. Run it on the plan rewrite job's image, and never while a deploy rolls out, since it can hold back a starting instance.

1. Run `--args=-m,harness.db.retire_legacy_plans,--count`, which gives the number of conversations for each cause.
1. Run the dry run, and then `--apply`, each with one `--expect CAUSE=N` for each cause from the count. A cause left out means 0. Any other count, a busy conversation, or the time limit (`--time-limit`, 60 seconds) rolls the whole run back.
1. Run `plan_rewrite --count`, which must exit 0.

When the count exits 1, read `blocking`. For `in_card` with `paused` true, a plan waits for its user's answer. Run the dry run without `--conversation` to list the others as `candidates`, and retire those with one `--conversation` each and an `--expect` for them alone. Take the paused one later, once its turn has closed. Until then `plan_rewrite --count` exits 1 for that conversation and must count no other. Stop on any other entry, on a `refused` line, and on a `mismatch` that is not empty.

## Cited-frame export

`--args=-m,harness.cited_frames_export,--bucket,BUCKET` writes the dataset versions that stored conversations cite to a new object, `gs://BUCKET/exports/conversation-frames/v1/<UTC timestamp>.jsonl`. The API's `admin backfill-cited-frames` and `admin cited-frames-gate` read it. It prints the URL, the count and the SHA-256, which those commands take.

Before the `/v2` release serves, run it from that release's image. A row that it cannot read stops the run with exit 1, and nothing is written. `apis` `deploy/README.md` ("Cited frames") has the order.

## Identity reference export

`--args=-m,harness.identity_references_export,--release,RELEASE,--out,OUT` writes every dataset id that the database stores, as the `ai` part of the API's identity snapshot. `RELEASE` is the release of the cutover taxonomy in the API. `OUT` is a new file or a new `gs://` object, and the account must be able to create it. The API's `scripts/identity_assemble.py` joins the parts, and `apis` `deploy/README.md` ("Identity map") gives the order. Before the `/v2` release serves, run it from that release's image.

Exit 1 means that it wrote nothing. It refuses a text or JSON column that neither `SOURCES` nor `UNREAD` in the module names, so a migration that adds one adds it there too. It also refuses a table outside the harness's schema, a column or row that its role cannot read, and a count that disagrees with the database's.

Read the printed summary before you use the part. The assembler refuses each of the first three until you accept it.

| Field                  | What to check                                                                                                |
| ---------------------- | ------------------------------------------------------------------------------------------------------------ |
| `other_ids`            | References that are no dataset id, such as a damaged one.                                                    |
| `unextracted`          | Ids found in the text of a column that no line names.                                                        |
| `unextracted_versions` | Versions found the same way. One in a column of `SOURCES` can mean that a pair was read without its version. |
| `damaged_in_text`      | Damaged ids inside JSON stored as text. The part does not list them, so look into each one first.            |

## Langfuse export

`python -m harness.langfuse_export` runs every hour in production as the job in `JOB_LANGFUSE_EXPORT`, and copies the ids, times, tokens and cost of Langfuse observations into the BigQuery table `observations`. It never requests prompts or answers. Each run replaces the partitions from the day before the latest loaded day through today, and every other day whose count differs from Langfuse's.

It needs `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`, `LANGFUSE_EXPORT_ENVIRONMENT`, `EXPORT_BQ_PROJECT` and `EXPORT_BQ_DATASET`, and exits 2 naming one that is unset.

| A run exits 1 and says                       | What to do                                                                                                                                                                                                                                                        |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A day read fewer rows than Langfuse counts   | Later runs take the day again until the counts match.                                                                                                                                                                                                             |
| A day read fewer rows than its partition has | The partition is kept. If someone deleted observations in Langfuse, this repeats until you delete the day: `` bq query --use_legacy_sql=false 'DELETE FROM `PROJECT.DATASET.observations` WHERE DATE(start_time) = "YYYY-MM-DD"' ``. The next run loads it again. |
| Every day read no rows                       | Check `LANGFUSE_EXPORT_ENVIRONMENT` and that the keys belong to the right project.                                                                                                                                                                                |
| The count query failed, or a request did     | The recent days still load when only the count failed. The next run tries again.                                                                                                                                                                                  |

To compare one day with Langfuse, run `uv run --package harness python -m harness.langfuse_export --check-day YYYY-MM-DD`. It needs the Langfuse settings alone and writes nothing.

After a release adds a column, fill it for earlier days. Start a few minutes after the hour, since the hourly run shares Langfuse's request limit. Nothing before 2026-10-05 is exported.

```bash
gcloud run jobs execute "$JOB_LANGFUSE_EXPORT" --region="$REGION" --project="$PROJECT_ID" \
  --task-timeout=7200s --args=-m,harness.langfuse_export,--from,YYYY-MM-DD --wait
```

If it fails, run it again from the first day that its log reports neither `replaced` nor `partition kept` for. The hourly runs do not repair those days.

## The archive job

Migration `0005_rename_adk_tables.sql` renamed the tables in which Google's ADK once stored conversations to `adk_archive_<name>`. `harness.db.adk_archive` acts on them, in one transaction that is rolled back without `--apply`:

| Verb           | Effect                                                                                                                                                                                                        |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `archive`      | Renames the tables, as the migration does.                                                                                                                                                                    |
| `restore`      | Renames them back, for an image that reads them. This is a last resort: they lack everything written since, and this image then refuses to start (`DFA05`). `--allow-missing` restores an incomplete archive. |
| `drop-adk`     | Drops tables under ADK's own names. The dry run prints how many conversations they have.                                                                                                                      |
| `drop-archive` | Drops the archive, once nobody needs ADK's copy.                                                                                                                                                              |

The job is `<service>-adk-archive`. If it does not exist, create it on the serving image. Its default is the dry run of `restore`, which exits 0 and lists five tables when the archive is complete. Delete the job once a release no longer has the module.

```bash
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

A drop cannot be undone, and `--apply` refuses one without `--backup` and the id of an on-demand backup. This block points the job at the serving image (or at `ARCHIVE_IMAGE`, when the serving one lacks the module), takes the backup, and drops only when it succeeded. Run the dry run first. It needs `roles/cloudsql.editor`. Set `VERB` to `drop-adk` or `drop-archive`.

```bash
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

SQLSTATE `2BP01` means that something else, such as a view, depends on a table, and nothing was dropped. Find it with `SELECT pg_describe_object(classid, objid, objsubid) FROM pg_depend WHERE refclassid = 'pg_class'::regclass AND refobjid = 'TABLE'::regclass AND deptype = 'n'`, remove it, and run the verb again.

### Refusals

Each refusal below changes nothing. `DFA05` comes at startup and stops new instances only, while running ones go on serving. The others come from `archive`, or from the first start on a database without the migration.

| SQLSTATE | Cause and action                                                                                                                                                                                          |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `DFA01`  | Another service's table has one of ADK's names. Rename it, or discard ADK's tables with `drop-adk`.                                                                                                       |
| `DFA02`  | A conversation in ADK's tables was not copied to the harness's. Copy it with the import job (below), or discard ADK's copy with `drop-adk`.                                                               |
| `DFA03`  | The user does not own a table, or lacks `CREATE` on its schema. Run as the owner, or grant it.                                                                                                            |
| `DFA04`  | An archive name is taken or too long. Rename the object in the way.                                                                                                                                       |
| `DFA05`  | ADK's tables exist under their own names, so an image that reads them may be serving. Find and delete every such revision, one at 0% traffic included. Then follow the case below that the message names. |
| `DFA07`  | A conversation has a turn left open in ADK. Close it with the import job's `close-open-turns`.                                                                                                            |
| `42501`  | The user cannot read a column that the check for `DFA07` needs. Grant `SELECT` on `conversations`, `sessions` and `turn_cursors`.                                                                         |

The cases of `DFA05`:

- **A live table beside its archive, or live tables with no archive and no `adk_ledger_imports`.** An old image started and made the tables afresh. Read the count in the dry run of `drop-adk`, then drop them. To keep the rows, move each table out of `search_path` with `ALTER TABLE ... SET SCHEMA`. After a `restore --allow-missing` without the ledger the tables are the old history instead, and the same two choices apply.
- **Live tables with `adk_ledger_imports` and no archive, as after `restore --apply`.** Run the import job's `import --apply`, `import --verify`, `gate` and `close-open-turns --apply`. Then run `archive --apply` and restart.
- **Any other mix.** Put every table back under one kind of name, and follow the matching case.

The import job, `harness.adk_import`, is not in this image. Run it from commit `117fa9eec` on `main`, and build that commit if the registry has deleted its image. That commit's `deploy/README.md` ("Conversation import" and "Cutover") gives its commands and the job to create for them.

`import --apply` lists the conversations that it refuses and those that changed on both sides. For each one, `import --apply --prefer-adk PRINCIPAL/CONVERSATION_ID` takes ADK's copy and loses what the harness wrote since, and `--keep-tables` in its place keeps the harness's copy and gives up ADK's. `DFA02` is clear when `gate` exits 0. Run `close-open-turns --apply` once every revision that reads ADK's tables is deleted and its streams have ended, and again until it exits 0.

These queries list the conversations that `DFA02` and `DFA07` count. Run them only where the output is not kept, since each row has a public id. Without an `adk_ledger_imports` table, leave the `NOT EXISTS` out of the first.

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
