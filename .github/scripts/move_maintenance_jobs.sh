#!/usr/bin/env bash
# Points the harness's maintenance Cloud Run Jobs at the image of this commit.
# build-deploy.yml runs it before it moves the service, so a job that cannot
# move stops the deploy while the service still lacks this commit, and a re-run
# tries again. The jobs run one-off tools (harness.db.conversion_restore and
# the others infra's harness_maintenance_jobs.tf lists), and nothing here
# executes one.
#
# - JOBS is empty: say so and change nothing.
# - The checkout has no harness.db.conversion_restore: say so and change
#   nothing. Such a commit is from before Studio read /v2, and a rollback to it
#   restores conversations with the job, which must keep the last /v2 image.
# - Otherwise every job named moves, and one that does not exist fails the run.
#
# Env:
#   JOBS         job names, separated by spaces (vars.JOBS_HARNESS_MAINTENANCE)
#   IMAGE        image ref to run -- required
#   REGION       Cloud Run region (vars.REGION) -- required
#   PROJECT_ID   GCP project id (vars.PROJECT_ID) -- required
set -euo pipefail

: "${IMAGE:?IMAGE names the image to run}"
: "${REGION:?REGION names the Cloud Run region}"
: "${PROJECT_ID:?PROJECT_ID names the project}"

read -r -a jobs <<< "${JOBS:-}"
if [ "${#jobs[@]}" -eq 0 ]; then
  echo "vars.JOBS_HARNESS_MAINTENANCE is not set in this GitHub Environment, so no maintenance job moves."
  exit 0
fi

if [ ! -f services/harness/src/harness/db/conversion_restore.py ]; then
  echo "::notice::This commit has no harness.db.conversion_restore, so the maintenance jobs keep their image: ${jobs[*]}"
  exit 0
fi

for job in "${jobs[@]}"; do
  if ! gcloud run jobs update "$job" \
    --image="$IMAGE" \
    --region="$REGION" \
    --project="$PROJECT_ID" \
    --quiet; then
    echo "::error::Cloud Run job $job did not move to $IMAGE, so this run does not deploy. vars.JOBS_HARNESS_MAINTENANCE names it, so infra must hold it and let the deployer update it."
    exit 1
  fi
done
echo "Moved ${#jobs[@]} maintenance job(s) to $IMAGE: ${jobs[*]}"
