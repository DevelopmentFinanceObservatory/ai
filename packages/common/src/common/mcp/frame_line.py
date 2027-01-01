"""The line that names a frame to the model."""

from __future__ import annotations

import re

_FRAME_LINE = re.compile(r"Frame: spec_id=(?P<spec_id>\w+), content_version=(?P<cv>\w+)")


def frame_line(*, spec_id: str, content_version: str) -> str:
    return f"Frame: spec_id={spec_id}, content_version={content_version}"


def parse_frame_line(text: str) -> tuple[str, str] | None:
    """The first pair `frame_line` wrote into `text`."""
    found = _FRAME_LINE.search(text)
    return (found["spec_id"], found["cv"]) if found else None
