#!/usr/bin/env bash
# Points the Cloud Run jobs named in JOBS at IMAGE. It executes none.
#
# It runs before the service moves, so a job that cannot move stops the deploy and a re-run
# tries again. A commit without harness.db.conversion_restore moves none: a rollback to it
# restores conversations with the job, which must keep the last /v2 image.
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
