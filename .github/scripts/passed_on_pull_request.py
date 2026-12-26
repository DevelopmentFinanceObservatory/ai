"""Say whether the pushed commit's tree already passed ci.yml on its merged pull request.

    GITHUB_REPOSITORY=... GITHUB_SHA=... GITHUB_OUTPUT=... python3 passed_on_pull_request.py

deploy-v2.yml runs it on a push to v2 and skips ci.yml when it writes `passed=true` to
GITHUB_OUTPUT. It reads the GitHub API through `gh`, which takes GH_TOKEN. Any error, and any
answer short of proof, writes `passed=false`, so ci.yml runs.

A `pull_request` run tests the head merged into the base of that moment. That merge has the
head's own tree when the head contains the base, so the script asks for a head that contains
the commit v2 was at before the merge, as well as for equal trees. A run does not name its
pull request, so a head that two pull requests share proves nothing.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

BASE = "v2"
MAX_AGE = timedelta(days=7)


def gh(path: str) -> Any:
    """The JSON the GitHub API answers for a path under this repository."""
    done = subprocess.run(
        ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return json.loads(done.stdout)


def doubt(get: Callable[[str], Any], sha: str, now: datetime) -> str | None:
    """Why ci.yml must run on `sha`, or None when its pull request's run covers it."""
    merged = [
        pull
        for pull in get(f"commits/{sha}/pulls?per_page=100")
        if pull["merged_at"] and pull["merge_commit_sha"] == sha and pull["base"]["ref"] == BASE
    ]
    if len(merged) != 1:
        return f"{len(merged)} pull requests into {BASE} merged as this commit"
    head = merged[0]["head"]["sha"]

    pushed = get(f"commits/{sha}")
    if get(f"commits/{head}")["commit"]["tree"]["sha"] != pushed["commit"]["tree"]["sha"]:
        return f"the pull request's head {head} has another tree"
    if get(f"compare/{pushed['parents'][0]['sha']}...{head}")["behind_by"] != 0:
        return f"the pull request's head {head} was behind {BASE}"
    sharing = {
        pull["number"]
        for pull in get(f"commits/{head}/pulls?per_page=100")
        if pull["head"]["sha"] == head
    }
    if sharing != {merged[0]["number"]}:
        return f"pull requests {sorted(sharing)} have the head {head}"
    return run_doubt(get, head, now)


def run_doubt(get: Callable[[str], Any], head: str, now: datetime) -> str | None:
    """Why the newest pull request run of ci.yml on `head` proves nothing, or None."""
    query = f"head_sha={head}&event=pull_request&per_page=100"
    runs = get(f"actions/workflows/ci.yml/runs?{query}")["workflow_runs"]
    if not runs:
        return f"ci.yml has no pull request run on {head}"
    newest = max(runs, key=lambda run: run["run_number"])
    if (newest["status"], newest["conclusion"]) != ("completed", "success"):
        return f"run {newest['id']} is {newest['status']}, {newest['conclusion']}"
    if now - datetime.fromisoformat(newest["created_at"]) >= MAX_AGE:
        return f"run {newest['id']} started at {newest['created_at']}"
    return None


def main() -> None:
    try:
        reason = doubt(gh, os.environ["GITHUB_SHA"], datetime.now(UTC))
    except Exception as error:
        reason = f"the lookup failed: {error!r}"
    if reason is None:
        print("::notice::This tree passed CI on its pull request, so CI is not repeated.")
    else:
        print(f"::notice::CI runs: {reason}.")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"passed={'true' if reason is None else 'false'}\n")


if __name__ == "__main__":
    main()
