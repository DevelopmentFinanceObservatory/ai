"""Behaviour of the rollback readers."""

from __future__ import annotations

from analysis_mcp.runner import verbs
from harness.pipeline.surface.arguments import (
    op_spec_errors,
)


async def test_a_frame_named_by_another_id_alone_is_refused_as_the_tool_refuses_it() -> None:
    """A frame argument naming an id other than a `spec_` id without its
    `content_version` is refused before any op-spec is built, in the tool's words."""
    written = {"frame_ref": {"spec_id": "ops_" + "c" * 32}, "predicates": []}

    errors = op_spec_errors(tool="filter", arguments=written)
    refused = await verbs.filter_verb(**written)

    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "frame_ref_incomplete"
    assert errors == [refused.structured_content["message"]]
