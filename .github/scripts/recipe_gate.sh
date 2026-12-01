#!/usr/bin/env bash
# Refuses a deploy that would move an environment onto an image that replays
# recipe schema version 2 alone, unless every image serving there already does,
# or dfo-apis' reference gate passes there first. build-deploy.yml runs it
# before the step that points Cloud Run at the new image.
#
# An image's recipe reader level is the one recipe schema version it replays:
# the integer in deploy/recipe-reader-version at the commit it was built from,
# or 1 for a commit without the file. Level 1 replays version 1 alone, level 2
# version 2 alone; no image replays both. build-deploy.yml stamps the level on
# the image as the label `org.developmentfinance.ai.recipe-reader-version` and
# passes it here as TARGET_LEVEL. The images serving now are those of every
# revision `status.traffic` gives more than 0 percent, each read from its own
# revision, which Cloud Run records by digest; the latest revision counts only
# when it takes traffic. Each one's level is read from its label, and an image
# without the label, built before the label existed, reads 1.
#
# - TARGET_LEVEL is 1: the image replays what the release before the cutover
#   wrote. The script passes while no serving image reads level 2. Deployed
#   after the cutover, as a rollback, it would refuse every migrated recipe
#   (deploy/README.md), so the script fails when any serving image reads level
#   2, and also when the serving images or their levels cannot be read, since it
#   cannot then tell a rollback from a deploy before the cutover. Either refusal
#   names `recipe_gate_override`.
# - TARGET_LEVEL is above 2: the script fails, since dfo-apis' reference gate
#   proves the version 2 floor alone and no job proves a newer one yet.
# - The service describes no `status.traffic`: the script fails, since it
#   cannot tell which revisions serve.
# - Every serving image reads level 2: the environment has cut over, and the
#   script passes.
# - Otherwise, including when a serving revision, its image or its label
#   cannot be read, it executes dfo-apis' reference gate job, which runs
#   `datasets-maintenance reference-gate` and nothing else, and passes only
#   when the execution succeeds, which it does only when the task exits 0. The
#   job holds its own command and the exceptions it accepts, so the execution
#   carries no override and this script passes no exception.
#
# OVERRIDE equal to ENVIRONMENT skips every check with a `::warning::`. It is
# the `recipe_gate_override` input of a `workflow_dispatch` run, which a push
# cannot carry.
#
# Env:
#   ENVIRONMENT               GitHub Environment deployed to -- required
#   OVERRIDE                  `recipe_gate_override`, or empty
#   TARGET_LEVEL              recipe reader level of the image being deployed
#                             -- required
#   SERVICE_AI                Cloud Run service (vars.SERVICE_AI) -- required
#   REGION                    Cloud Run region (vars.REGION) -- required
#   PROJECT_ID                GCP project id (vars.PROJECT_ID) -- required
#   JOB_DATASETS_REFERENCE_GATE
#                             dfo-apis' reference gate job
#                             (vars.JOB_DATASETS_REFERENCE_GATE) -- required
#                             when the gate runs
#
# Reads image labels with `docker buildx imagetools inspect`, so the registry
# login must come first. Exits 0 when the deploy may go on, 1 when it may not,
# with an `::error::` naming the cause.

set -euo pipefail

: "${ENVIRONMENT:?ENVIRONMENT is required}"
: "${TARGET_LEVEL:?TARGET_LEVEL is required}"
: "${SERVICE_AI:?SERVICE_AI is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"
OVERRIDE="${OVERRIDE:-}"
JOB_DATASETS_REFERENCE_GATE="${JOB_DATASETS_REFERENCE_GATE:-}"

LEVEL_LABEL=org.developmentfinance.ai.recipe-reader-version

if [ -n "$OVERRIDE" ]; then
  if [ "$OVERRIDE" = "$ENVIRONMENT" ]; then
    echo "::warning::recipe_gate_override names '$ENVIRONMENT', so this deploy skips the recipe gate. Run dfo-apis' reference gate job by hand (deploy/README.md)."
    exit 0
  fi
  echo "::notice::recipe_gate_override names '$OVERRIDE', not '$ENVIRONMENT', so the recipe gate runs."
fi

# Prints one serving image per line, one for each revision the traffic split
# gives more than 0 percent. Returns 2 when the service describes no
# `status.traffic`, and 1 when the service or a serving revision cannot be read.
serving_images() {
  local described revisions revision image rc=0
  described="$(gcloud run services describe "$SERVICE_AI" \
    --region="$REGION" --project="$PROJECT_ID" --format=json)" || return 1
  revisions="$(python3 -c '
import json, sys
status = json.loads(sys.argv[1]).get("status") or {}
if "traffic" not in status:
    sys.exit(2)
named = {}
for entry in status["traffic"] or []:
    if (entry.get("percent") or 0) > 0:
        named[entry.get("revisionName") or "-"] = None
print("\n".join(named))
' "$described")" || rc=$?
  [ "$rc" -eq 0 ] || return "$rc"
  [ -n "$revisions" ] || return 1
  while read -r revision; do
    [ "$revision" != - ] || return 1
    image="$(gcloud run revisions describe "$revision" \
      --region="$REGION" --project="$PROJECT_ID" \
      --format='value(spec.containers[0].image)' </dev/null)" || return 1
    [ -n "$image" ] || return 1
    echo "$image"
  done <<<"$revisions"
}

# Prints the recipe reader level image `$1` states in its label, or 1 for an
# image without it. Returns 1, printing nothing, when the image's config cannot
# be read or the label holds no integer.
level_of() {
  local labels
  labels="$(docker buildx imagetools inspect "$1" \
    --format '{{json .Image.Config.Labels}}' </dev/null)" || return 1
  python3 -c '
import json, sys
labels = json.loads(sys.argv[1]) or {}
level = labels.get(sys.argv[2], "1")
if not level.isdigit():
    sys.exit(1)
print(int(level))
' "$labels" "$LEVEL_LABEL"
}

# Prints `<level> <image>` for each image serving now. Returns 2 when the
# service describes no traffic split, and 1, with a line saying why, when an
# image or its level cannot be read.
serving_levels() {
  local images image level counted=0 rc=0
  images="$(serving_images)" || rc=$?
  if [ "$rc" -eq 2 ]; then
    return 2
  fi
  if [ "$rc" -ne 0 ]; then
    echo "Could not read the images '$SERVICE_AI' serves." >&2
    return 1
  fi
  while read -r image; do
    counted=$((counted + 1))
    if ! level="$(level_of "$image")"; then
      echo "Could not read the recipe reader level of serving image $image." >&2
      return 1
    fi
    echo "$level $image"
  done <<<"$images"
  [ "$counted" -gt 0 ] || return 1
}

# Returns 0 when every image serving now reads level `$1`, 2 when the service
# describes no traffic split, and 1 when an image reads another level or when
# that cannot be established.
cut_over() {
  local levels level image counted=0 rc=0
  levels="$(serving_levels)" || rc=$?
  [ "$rc" -eq 0 ] || return "$rc"
  while read -r level image; do
    counted=$((counted + 1))
    if [ "$level" -ne "$1" ]; then
      echo "Serving image $image reads recipe level $level, not $1."
      return 1
    fi
  done <<<"$levels"
  echo "Every serving image ($counted) reads recipe level $1."
}

# Exits 1 when an image serving now reads recipe level 2 or more, or when the
# serving images' levels cannot be read: a level 1 image deployed then is a
# rollback that would refuse every migrated recipe.
refuse_rollback() {
  local levels level image rc=0
  levels="$(serving_levels)" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "::error::The recipe gate cannot read the recipe reader level of every image '$SERVICE_AI' serves, so it cannot tell whether this recipe level 1 image is a rollback past the cutover, which would refuse every migrated recipe. Check the service, or deploy with recipe_gate_override (deploy/README.md)."
    exit 1
  fi
  while read -r level image; do
    if [ "$level" -ge 2 ]; then
      echo "::error::Serving image $image reads recipe level $level, so '$ENVIRONMENT' has cut over, and this recipe level 1 image would refuse every migrated recipe. Deploy a level 2 image, or roll back deliberately with recipe_gate_override (deploy/README.md)."
      exit 1
    fi
  done <<<"$levels"
}

if ! [[ "$TARGET_LEVEL" =~ ^[0-9]+$ ]]; then
  echo "::error::TARGET_LEVEL '$TARGET_LEVEL' is no integer, so the recipe gate cannot tell what this image replays."
  exit 1
fi
if [ "$TARGET_LEVEL" -le 1 ]; then
  refuse_rollback
  echo "This image replays recipe version 1 alone, and no serving image reads level 2, so '$ENVIRONMENT' has not cut over and the recipe gate passes."
  exit 0
fi
if [ "$TARGET_LEVEL" -gt 2 ]; then
  echo "::error::This image declares recipe reader level $TARGET_LEVEL, and the recipe gate cannot yet prove a recipe floor above 2: dfo-apis' reference gate job checks the version 2 floor alone."
  exit 1
fi
rc=0
cut_over "$TARGET_LEVEL" || rc=$?
if [ "$rc" -eq 0 ]; then
  echo "'$ENVIRONMENT' serves recipe level $TARGET_LEVEL images alone, so the recipe gate does not apply."
  exit 0
fi
if [ "$rc" -eq 2 ]; then
  echo "::error::'$SERVICE_AI' describes no status.traffic, so the recipe gate cannot tell which revisions serve. Check the service, or deploy with recipe_gate_override after running dfo-apis' reference gate job by hand (deploy/README.md)."
  exit 1
fi

if [ -z "$JOB_DATASETS_REFERENCE_GATE" ]; then
  echo "::error::Missing vars.JOB_DATASETS_REFERENCE_GATE in the '$ENVIRONMENT' GitHub Environment, so the recipe gate cannot run dfo-apis' reference gate job."
  exit 1
fi
echo "Executing $JOB_DATASETS_REFERENCE_GATE, which runs dfo-apis' reference-gate with the exceptions its own definition holds."

errors="$(mktemp)"
rc=0
gcloud run jobs execute "$JOB_DATASETS_REFERENCE_GATE" \
  --region="$REGION" --project="$PROJECT_ID" --wait 2>"$errors" || rc=$?
cat "$errors" >&2
if [ "$rc" -eq 0 ]; then
  echo "dfo-apis' reference gate exited 0 in '$ENVIRONMENT', so the recipe gate passes."
  exit 0
fi
if grep -qiE 'PERMISSION_DENIED|permission' "$errors"; then
  echo "::error::The deploy identity may not run or watch $JOB_DATASETS_REFERENCE_GATE (gcloud exit $rc), so the recipe gate cannot pass. deploy/README.md names the grant it needs."
else
  echo "::error::dfo-apis' reference gate did not exit 0 in '$ENVIRONMENT' (gcloud exit $rc). Exit 1 names references neither served nor excepted, or recipe rows no sweep has settled; exit 2 a run that could not finish, a malformed exception, or a job image that does not know the task. The execution's logs say which."
fi
exit 1
