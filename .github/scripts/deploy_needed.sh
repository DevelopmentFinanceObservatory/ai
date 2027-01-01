#!/usr/bin/env bash
# Writes `deploy=true` or `deploy=false` to GITHUB_OUTPUT: whether the service lacks a
# change of this commit to a file that the image or the deploy steps use.
#
# It compares the whole trees of this commit and the serving one, so a run that replaced a
# waiting run deploys that run's change too. A serving commit that contains this one skips,
# so a re-run of an old run cannot roll the service back.
#
# The serving commit is the revision label that build-deploy.yml puts on the image of the
# latest ready revision. It is read from the registry, since Cloud Run names a revision's
# image by digest, without the tag. The service template is not read, since it names the image
# of a newer revision that failed to start. Equal trees still deploy after such a failure,
# since the failed deploy moved the jobs and the template to its image.
#
# Needs a checkout with the full history, and docker logged in to the registry.

set -euo pipefail

: "${EVENT:?EVENT is required}"
: "${SERVICE_AI:?SERVICE_AI is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"
: "${GITHUB_SHA:?GITHUB_SHA is required}"
: "${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"

# Paths that never reach the image or the deploy steps. A new path deploys until it is
# listed here. `glob` makes `*` stop at `/`, so Markdown under src/ still deploys.
EXCLUDED=(
  ':(exclude,glob)docs/**'
  ':(exclude,glob)mkdocs.yml'
  ':(exclude,glob)*.md'
  ':(exclude,glob)evals/**'
  ':(exclude,glob)packages/common/benchmarks/**'
  ':(exclude,glob)deploy/release_pair_check.py'
  ':(exclude,glob)packages/*/tests/**'
  ':(exclude,glob)packages/testkit/**'
  ':(exclude,glob)services/*/tests/**'
  ':(exclude,glob)tests/**'
  ':(exclude,glob)packages/*/README.md'
  ':(exclude,glob)services/*/README.md'
  ':(exclude,glob)conftest.py'
  ':(exclude,glob)justfile'
  ':(exclude,glob)CODEOWNERS'
  ':(exclude,glob)LICENSE'
  ':(exclude,glob).pre-commit-config.yaml'
  ':(exclude,glob).gitignore'
  ':(exclude,glob).gitattributes'
  ':(exclude,glob).env.example'
  ':(exclude,glob).python-version'
  ':(exclude,glob)deploy/README.md'
  ':(exclude,glob).github/workflows/ci.yml'
  ':(exclude,glob).github/workflows/deploy-prod.yml'
  ':(exclude,glob).github/dependabot.yml'
  ':(exclude,glob).github/scripts/check_apis_copies.py'
  ':(exclude,glob).github/pull_request_template.md'
)

# An image index maps each platform to a config. A single manifest is one config.
label_commit() {
  docker buildx imagetools inspect "$1" --format '{{json .Image}}' |
    jq -r '(if has("config") then . else .["linux/amd64"] // {} end)
      | .config.Labels["org.opencontainers.image.revision"] // ""'
}

decide() {
  echo "deploy=$1" >>"$GITHUB_OUTPUT"
  exit 0
}

if [ "$EVENT" = workflow_dispatch ]; then
  echo "A manual dispatch always deploys."
  decide true
fi

revision="$(gcloud run services describe "$SERVICE_AI" \
  --region="$REGION" --project="$PROJECT_ID" \
  --format='value(status.latestReadyRevisionName)')"
if [ -z "$revision" ]; then
  echo "::notice::'$SERVICE_AI' has no ready revision, so this run deploys."
  decide true
fi

image="$(gcloud run revisions describe "$revision" \
  --region="$REGION" --project="$PROJECT_ID" \
  --format='value(spec.containers[0].image)')"
if ! commit="$(label_commit "$image" || { sleep "${RETRY_SECONDS:-10}"; label_commit "$image"; })"; then
  echo "::error::Could not read $image, which revision $revision serves, from the registry, so the run cannot tell whether $GITHUB_SHA is newer. Run it again. If the image is gone, dispatch the workflow, or on v2, which has no dispatch, point the service at a newer image by hand."
  exit 1
fi
if ! [[ "$commit" =~ ^[0-9a-f]{40}$ ]]; then
  echo "::notice::Revision $revision serves $image, whose label names no commit, so this run deploys."
  decide true
fi

cd "$(git rev-parse --show-toplevel)"
if ! git cat-file -e "$commit^{commit}" 2>/dev/null; then
  # A failed fetch leaves the check below to refuse.
  git fetch --no-tags origin "$commit" || true
fi
if ! git cat-file -e "$commit^{commit}" 2>/dev/null; then
  echo "::error::Revision $revision serves commit $commit, which this repository does not hold, so the run cannot tell whether $GITHUB_SHA is newer. Dispatch the workflow to deploy anyway."
  exit 1
fi

rc=0
git merge-base --is-ancestor "$GITHUB_SHA" "$commit" || rc=$?
if [ "$rc" -eq 0 ]; then
  echo "::notice::Revision $revision serves $commit, which contains $GITHUB_SHA, so this run does not deploy."
  decide false
fi
[ "$rc" -eq 1 ] || exit "$rc"

rc=0
git diff --quiet "$commit" "$GITHUB_SHA" -- . "${EXCLUDED[@]}" || rc=$?
if [ "$rc" -eq 0 ]; then
  created="$(gcloud run services describe "$SERVICE_AI" \
    --region="$REGION" --project="$PROJECT_ID" \
    --format='value(status.latestCreatedRevisionName)')"
  if [ "$created" != "$revision" ]; then
    echo "::notice::Revision $created is newer than $revision and did not start, so this run deploys."
    decide true
  fi
  echo "::notice::Revision $revision serves $commit, and nothing the image or the deploy steps use changed between it and $GITHUB_SHA, so this run does not deploy."
  decide false
fi
[ "$rc" -eq 1 ] || exit "$rc"
echo "Files the image or the deploy steps use changed between the serving commit $commit and $GITHUB_SHA, so this run deploys."
decide true
