"""The frozen notes the X1 gate runs under: the pre-registration and its addenda.

Each note's second line states the sha256 of every byte after it. A note whose
body no longer matches that line has been edited since it was frozen, and no stage
runs or is decided under it. Each stage's manifest records every note's whole-file
sha256 (`digests`), and `decide.py` refuses records from a stage that names others.
Stage 0 ran under the first two notes; stages 1 and 2 run under all three.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

STAGE_ZERO_NAMES = ("x1-prereg.md", "x1-prereg-addendum.md")
NAMES = (*STAGE_ZERO_NAMES, "x1-prereg-addendum-2.md")

_FROZEN = re.compile(r"sha256 of every byte after this line: (?P<digest>[0-9a-f]{64})\s*$")


class ThawedNoteError(SystemExit):
    """A note is missing, states no freeze, or has changed since it was frozen."""


def names_for(stage: str) -> tuple[str, ...]:
    """The notes `stage` runs and is decided under."""
    return STAGE_ZERO_NAMES if stage in {"pilot", "0"} else NAMES


def digests(directory: Path, names: tuple[str, ...] = NAMES) -> dict[str, str]:
    """Each note's whole-file sha256 by file name.

    Raises:
        ThawedNoteError: Where a note is missing or its body no longer matches the
            sha256 its second line states.
    """
    found = {}
    for name in names:
        path = directory / name
        if not path.exists():
            raise ThawedNoteError(f"{path} is missing")
        raw = path.read_bytes()
        _, stated, body = [*raw.split(b"\n", 2), b"", b""][:3]
        match = _FROZEN.search(stated.decode())
        if match is None or hashlib.sha256(body).hexdigest() != match["digest"]:
            raise ThawedNoteError(f"{path} has changed since it was frozen")
        found[name] = hashlib.sha256(raw).hexdigest()
    return found
