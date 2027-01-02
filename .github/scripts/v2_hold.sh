#!/usr/bin/env bash
# While .github/v2-hold exists, fails pull requests into dev or main and every deploy
# except a push to v2. The turn-on release deletes the file.
#
# In a deploy, EVENT is the calling workflow's push or dispatch, and TARGET its branch.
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
