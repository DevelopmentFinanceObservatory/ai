"""`MaterialisationTrace`, the trace a stored frame carries.

The `StoredFrameTrace` Protocol is checked against a real `analysis_mcp.frames.trace.Trace`
in analysis-mcp's own `test_trace.py`, since `common` cannot import `analysis_mcp`.
"""

from __future__ import annotations

from common.materialisation.trace import MaterialisationTrace


def test_materialisation_trace_frame_content_version_is_its_own_content_version() -> None:
    trace = MaterialisationTrace(
        upstream_trace={"graph_revision": "gr_1"},
        spec_id="spec_" + "a" * 32,
        content_version="cv_" + "b" * 32,
    )

    assert trace.frame_content_version == "cv_" + "b" * 32
