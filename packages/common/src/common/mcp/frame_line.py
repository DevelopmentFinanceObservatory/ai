"""The line that names a frame to the model."""

from __future__ import annotations


def frame_line(*, spec_id: str, content_version: str) -> str:
    """The line naming a frame's `spec_id` and `content_version`, the pair a later call
    passes as `frame_ref`: "Frame: spec_id=..., content_version=...". It has no
    trailer."""
    return f"Frame: spec_id={spec_id}, content_version={content_version}"
