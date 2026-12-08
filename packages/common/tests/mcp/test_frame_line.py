"""`common.mcp.frame_line`."""

from __future__ import annotations

from common.mcp.frame_line import frame_line, parse_frame_line


def test_frame_line_names_the_pair_with_no_trailer() -> None:
    assert frame_line(spec_id="spec_1", content_version="cv_2") == (
        "Frame: spec_id=spec_1, content_version=cv_2"
    )


def test_parse_frame_line_reads_back_what_frame_line_wrote() -> None:
    spec_id, content_version = "spec_" + "0a" * 16, "cv_3f9a"
    text = f"Lead.\n{frame_line(spec_id=spec_id, content_version=content_version)}\nMore."

    assert parse_frame_line(text) == (spec_id, content_version)
    assert parse_frame_line("Lead with no frame line.") is None
