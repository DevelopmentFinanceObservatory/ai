#!/usr/bin/env bash
# Holds Studio's /v2 reads off dev and main while .github/v2-hold exists. ci.yml's
# v2-hold job runs it from the checkout's root, with EVENT the run's event name and
# TARGET the pull request's base branch, or the branch the run is on.
#
# ci.yml runs on a pull request or on a deploy workflow's call (deploy-dev.yml,
# deploy-prod.yml, deploy-v2.yml), whose event is the caller's push or dispatch.
# With the file present:
# - a pull request into dev or main fails, and one into any other branch passes,
#   so CI on the held branches runs as before;
# - a push to v2 passes, since deploy-v2.yml's call deploys to the v2 environment,
#   which Studio's /v2 reads are meant to reach;
# - every other run fails, since each is a deploy call, whether a push to dev or
#   main or a dispatch from any branch, the held one included.
# Without the file every run passes. The turn-on release deletes it.
set -euo pipefail

: "${EVENT:?EVENT names the event of the run}"
: "${TARGET:?TARGET names the target branch of the run}"

[ -e .github/v2-hold ] || exit 0
echo "event: $EVENT, target branch: $TARGET"
if [ "$EVENT" = pull_request ]; then
  case "$TARGET" in
    dev | main) ;;
    *) exit 0 ;;
  esac
  reason="a pull request into $TARGET"
elif [ "$EVENT" = push ] && [ "$TARGET" = v2 ]; then
  exit 0
else
  reason="a deploy run ($EVENT on $TARGET)"
fi
echo "::error file=.github/v2-hold::Studio's /v2 reads are held off dev and main until the turn-on release deletes .github/v2-hold; this is $reason."
exit 1
