"""Fail a pull request from `v2` into `dev` or `main` whose body lacks the ticked release 11 checklist.

`v2` holds Studio reading `/v2` datasets with no setting to turn it off, so its merge into
`dev` or `main` is the turn-on in production. That merge waits for dfo-apis' releases it
depends on and for the conversion's back-out to be drilled. The body must hold the heading
`CHECKLIST_HEADING` and, under it, every item of `ITEMS` ticked (`- [x] ` and the item's text
as written here). Any other pull request, and any event that is not a pull request, passes.

Usage: `python3 .github/scripts/release_checklist_gate.py [EVENT_JSON]`, the event payload's
path defaulting to `$GITHUB_EVENT_PATH`. Exit status 0 passes, 1 fails with the missing items
and the block to paste, 2 on a missing or unreadable payload.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Final

HEAD: Final = "v2"
BASES: Final = frozenset({"dev", "main"})
CHECKLIST_HEADING: Final = "## Release 11 checklist"
ITEMS: Final = (
    "Release 1, mounts on: DFO_V2_MOUNT_DATASETS and DFO_V2_MOUNT_SEARCH on in production",
    "Release 7, identity version 2: DFO_V2_IDENTITY on in production",
    "Release 9, data path: dfo-apis serves the /v2 data path in production",
    "DATASETS_FIRST_PARTY_PRINCIPAL set in production",
    "Conversion sweep dry run over production conversations read, refusals counted by code",
    "Restore drilled on the v2 environment: tip deployed, one conversation converted, one "
    "started, previous image deployed, restore run, both loaded",
)
_HEADING: Final = re.compile(r"^#{1,6}\s")
_TICKED: Final = re.compile(r"^\s*[-*]\s+\[[xX]\]\s+(?P<text>.+?)\s*$")


def checklist(body: str) -> list[str]:
    """The ticked items under `CHECKLIST_HEADING` in `body`, up to the next heading."""
    ticked: list[str] = []
    inside = False
    for line in body.splitlines():
        if _HEADING.match(line):
            inside = line.strip() == CHECKLIST_HEADING
            continue
        if inside and (match := _TICKED.match(line)):
            ticked.append(match["text"])
    return ticked


def missing(event: dict[str, Any]) -> list[str] | None:
    """The items the pull request `event` names leaves unticked, or `None` when the
    event needs no checklist."""
    pull = event.get("pull_request")
    if not isinstance(pull, dict):
        return None
    if pull["head"]["ref"] != HEAD or pull["base"]["ref"] not in BASES:
        return None
    ticked = set(checklist(pull.get("body") or ""))
    return [item for item in ITEMS if item not in ticked]


def _block() -> str:
    return "\n".join([CHECKLIST_HEADING, "", *(f"- [x] {item}" for item in ITEMS)])


def main(argv: list[str]) -> int:
    """Check the event payload at `argv[0]`, else at `$GITHUB_EVENT_PATH`."""
    path = argv[0] if argv else os.environ.get("GITHUB_EVENT_PATH")
    if not path:
        print("release_checklist_gate: no event payload; set GITHUB_EVENT_PATH", file=sys.stderr)
        return 2
    try:
        event = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"release_checklist_gate: cannot read {path}: {exc}", file=sys.stderr)
        return 2
    left = missing(event)
    if not left:
        return 0
    print(
        f"::error::A pull request from {HEAD} into {event['pull_request']['base']['ref']} "
        f"turns on Studio's /v2 reads in production and needs every item of "
        f"'{CHECKLIST_HEADING}' ticked in its body. Unticked: {'; '.join(left)}"
    )
    print(f"Paste this block into the body once each item holds:\n\n{_block()}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
