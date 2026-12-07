"""`common.mcp.frame_line`."""

from __future__ import annotations

from common.mcp.frame_line import frame_line


def test_frame_line_names_the_pair_with_no_trailer() -> None:
    assert frame_line(spec_id="spec_1", content_version="cv_2") == (
        "Frame: spec_id=spec_1, content_version=cv_2"
    )
