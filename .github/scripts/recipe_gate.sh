#!/usr/bin/env bash
# Refuses a deploy that would move an environment from an image that replays
# recipe versions 1 and 2 onto one that replays version 2 alone, unless
# dfo-apis' live-reference gate passes there first. build-deploy.yml runs it
# before the step that points Cloud Run at the new image.
#
# An image's recipe reader level is the integer in deploy/recipe-reader-version
# at the commit it was built from, or 1 for a commit without the file: 2
# replays version 2 alone, 1 replays versions 1 and 2. build-deploy.yml stamps
# it on the image as the label `org.developmentfinance.ai.recipe-reader-version`
# and passes it here as TARGET_LEVEL. The images serving now are those of every
# revision that `status.traffic` gives more than 0 percent, which Cloud Run
# records by digest; each one's level is read from its label, and an image
# without the label, built before the label existed, reads 1.
#
# - TARGET_LEVEL is 1: nothing crosses, and the script passes.
# - Every serving image reads TARGET_LEVEL or above: the environment has cut
#   over, and the script passes.
# - Otherwise, including when a serving revision or its image cannot be read,
#   it executes dfo-apis' maintenance job as `list-frame-references` with an
#   `--accept` for each disposition in RECIPE_GATE_ACCEPTS, and passes only when
#   the execution succeeds, which it does only when the listing exits 0.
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
#   JOB_DATASETS_MAINTENANCE  dfo-apis' maintenance job
#                             (vars.JOB_DATASETS_MAINTENANCE) -- required when
#                             the listing runs
#   RECIPE_GATE_ACCEPTS       dispositions the owner has accepted, separated by
#                             commas or spaces: recipe_frozen, artifact_missing,
#                             artifact_expired (vars.RECIPE_GATE_ACCEPTS)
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
JOB_DATASETS_MAINTENANCE="${JOB_DATASETS_MAINTENANCE:-}"
RECIPE_GATE_ACCEPTS="${RECIPE_GATE_ACCEPTS:-}"

LEVEL_LABEL=org.developmentfinance.ai.recipe-reader-version
# The dispositions the gate may accept. `recipe_missing` and
# `recipe_unmigrated` name cards the strict image refuses, so accepting either
# would pass the gate on exactly what it guards.
ACCEPTABLE="recipe_frozen artifact_missing artifact_expired"

if [ -n "$OVERRIDE" ]; then
  if [ "$OVERRIDE" = "$ENVIRONMENT" ]; then
    echo "::warning::recipe_gate_override names '$ENVIRONMENT', so this deploy skips the recipe gate. Run dfo-apis' list-frame-references by hand (deploy/README.md)."
    exit 0
  fi
  echo "::notice::recipe_gate_override names '$OVERRIDE', not '$ENVIRONMENT', so the recipe gate runs."
fi

# Prints one serving image per line. Returns 1 when the service or a serving
# revision cannot be read.
serving_images() {
  local described revisions revision image
  described="$(gcloud run services describe "$SERVICE_AI" \
    --region="$REGION" --project="$PROJECT_ID" --format=json)" || return 1
  revisions="$(python3 -c '
import json, sys
traffic = (json.loads(sys.argv[1]).get("status") or {}).get("traffic") or []
for entry in traffic:
    if (entry.get("percent") or 0) > 0:
        print(entry.get("revisionName") or "-")
' "$described")" || return 1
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

# Returns 0 when every image serving now reads at least level `$1`, and 1 when
# one reads less or when that cannot be established.
cut_over() {
  local images image level counted=0
  if ! images="$(serving_images)"; then
    echo "Could not read the images '$SERVICE_AI' serves."
    return 1
  fi
  while read -r image; do
    counted=$((counted + 1))
    if ! level="$(level_of "$image")"; then
      echo "Could not read the recipe reader level of serving image $image."
      return 1
    fi
    if [ "$level" -lt "$1" ]; then
      echo "Serving image $image reads recipe level $level, below $1."
      return 1
    fi
  done <<<"$images"
  [ "$counted" -gt 0 ] || return 1
  echo "Every serving image ($counted) reads recipe level $1 or above."
}

if ! [[ "$TARGET_LEVEL" =~ ^[0-9]+$ ]]; then
  echo "::error::TARGET_LEVEL '$TARGET_LEVEL' is no integer, so the recipe gate cannot tell what this image replays."
  exit 1
fi
if [ "$TARGET_LEVEL" -le 1 ]; then
  echo "This image replays recipe versions 1 and 2, so the recipe gate does not apply."
  exit 0
fi
if cut_over "$TARGET_LEVEL"; then
  echo "'$ENVIRONMENT' already serves a recipe level $TARGET_LEVEL image, so the recipe gate does not apply."
  exit 0
fi

if [ -z "$JOB_DATASETS_MAINTENANCE" ]; then
  echo "::error::Missing vars.JOB_DATASETS_MAINTENANCE in the '$ENVIRONMENT' GitHub Environment, so the recipe gate cannot run dfo-apis' list-frame-references."
  exit 1
fi
args=list-frame-references
accepted=0
IFS=$', \t\n' read -r -a accepts <<<"$RECIPE_GATE_ACCEPTS"
for disposition in ${accepts[@]+"${accepts[@]}"}; do
  if [[ " $ACCEPTABLE " != *" $disposition "* ]]; then
    echo "::error::vars.RECIPE_GATE_ACCEPTS names '$disposition'; the recipe gate accepts only $ACCEPTABLE."
    exit 1
  fi
  args="$args,--accept=$disposition"
  accepted=$((accepted + 1))
done
echo "Running $JOB_DATASETS_MAINTENANCE with $args ($accepted accepted dispositions)."

errors="$(mktemp)"
rc=0
gcloud run jobs execute "$JOB_DATASETS_MAINTENANCE" \
  --region="$REGION" --project="$PROJECT_ID" \
  --wait --args="$args" 2>"$errors" || rc=$?
cat "$errors" >&2
if [ "$rc" -eq 0 ]; then
  echo "dfo-apis' list-frame-references exited 0 in '$ENVIRONMENT', so the recipe gate passes."
  exit 0
fi
if grep -qiE 'PERMISSION_DENIED|permission' "$errors"; then
  echo "::error::The deploy identity may not run or watch $JOB_DATASETS_MAINTENANCE (gcloud exit $rc), so the recipe gate cannot pass. deploy/README.md names the grant it needs."
else
  echo "::error::dfo-apis' list-frame-references did not exit 0 in '$ENVIRONMENT' (gcloud exit $rc). Exit 1 lists references neither served nor accepted, exit 2 a run that could not finish or a job image that does not know the task. The execution's logs say which."
fi
exit 1
