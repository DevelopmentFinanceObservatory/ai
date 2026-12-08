"""The line that names a frame to the model."""

from __future__ import annotations

import re

_FRAME_LINE = re.compile(r"Frame: spec_id=(?P<spec_id>\w+), content_version=(?P<cv>\w+)")


def frame_line(*, spec_id: str, content_version: str) -> str:
    """The line naming a frame's `spec_id` and `content_version`, the pair a later call
    passes as `frame_ref`: "Frame: spec_id=..., content_version=...". It has no
    trailer."""
    return f"Frame: spec_id={spec_id}, content_version={content_version}"


def parse_frame_line(text: str) -> tuple[str, str] | None:
    """The first `(spec_id, content_version)` pair `frame_line` wrote into `text`, or
    None when no such line is there."""
    found = _FRAME_LINE.search(text)
    return (found["spec_id"], found["cv"]) if found else None
