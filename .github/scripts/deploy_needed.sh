#!/usr/bin/env bash
# Decides whether a deploy run moves the service onto the image of this
# commit, against the commit the service serves now. build-deploy.yml runs it
# after the Google Cloud login and before the build, and runs the later steps
# only when it writes `deploy=true` to GITHUB_OUTPUT.
#
# The serving commit is the `org.opencontainers.image.revision` label of the
# image of the service's latest ready revision
# (`status.latestReadyRevisionName`), the newest revision that started.
# build-deploy.yml sets the label. It is read from the registry, because Cloud
# Run names a revision's image by digest, without the tag. The service template
# is not read: when a newer revision fails to start, the template names its
# image while the older one serves.
#
# - EVENT is workflow_dispatch: deploy.
# - No ready revision, or a serving image whose label is no 40-character
#   commit, as on an image from before the label: deploy.
# - The serving commit contains this commit (the same commit included): skip,
#   so a re-run of an older run cannot roll the service back.
# - Otherwise compare the trees of the serving commit and this commit. Skip
#   when they differ only in paths outside the image and the deploy steps (the
#   excluded paths below), and deploy otherwise. The comparison spans every
#   push since the serving commit, so a run that replaced a pending run still
#   deploys the image change that run carried. Equal trees still deploy when a
#   newer revision failed to start, since that deploy moved the jobs and the
#   service template to its image, and a revert of it must move them back.
#
# Env:
#   EVENT        github.event_name -- required
#   SERVICE_AI   Cloud Run service (vars.SERVICE_AI) -- required
#   REGION       Cloud Run region (vars.REGION) -- required
#   PROJECT_ID   GCP project id (vars.PROJECT_ID) -- required
#   GITHUB_SHA   commit being deployed -- required
#   GITHUB_OUTPUT  file the decision is appended to -- required
#
# Needs docker logged in to the registry. Runs in a clone holding the history
# of both commits (checkout with fetch-depth: 0), and fetches the serving
# commit when the clone lacks it.
# Exits 1, with an `::error::`, when the serving commit cannot be found, and
# fails on any gcloud, registry or git error.

set -euo pipefail

: "${EVENT:?EVENT is required}"
: "${SERVICE_AI:?SERVICE_AI is required}"
: "${REGION:?REGION is required}"
: "${PROJECT_ID:?PROJECT_ID is required}"
: "${GITHUB_SHA:?GITHUB_SHA is required}"
: "${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"

# Paths that never reach the image or the deploy steps. Each stays out of
# deploy/Dockerfile.ai's COPY lines: the image takes pyproject.toml, uv.lock
# and each member's pyproject.toml and src/, and .dockerignore shapes the
# build context, so all of those deploy. A path added to the repository
# deploys until it is listed here. `glob` makes `*` stop at `/`, so `*.md`
# names root Markdown files alone and Markdown under src/ deploys.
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

# The commit an image's config names. An image index maps each platform to a
# config, and a single manifest is one config.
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
