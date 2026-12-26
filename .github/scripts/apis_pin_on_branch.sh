#!/usr/bin/env bash
# Fails unless a branch of the apis repository contains the pinned apis revision.
#
#   apis_pin_on_branch.sh CLONE PIN BRANCH
#
# CLONE is a clone of the apis repository, with or without its files checked out.
# ci.yml's lint job runs this for its target branch, and deploy-v2.yml for v2 on
# every push, because the answer can change while this repository's tree does not.
set -euo pipefail

clone="${1:?CLONE is required}" pin="${2:?PIN is required}" branch="${3:?BRANCH is required}"

git -C "$clone" merge-base --is-ancestor "$pin" "origin/$branch" || {
  echo "::error::apis $branch does not contain $pin"
  exit 1
}
git -C "$clone" cat-file -e "origin/$branch:packages/spec-kit/pyproject.toml"
