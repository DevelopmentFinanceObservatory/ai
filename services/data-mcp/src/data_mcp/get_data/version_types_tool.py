"""The `read_version_types` tool: one stored version of a dataset, with its places' types.

The harness calls it to read the types of the members of a frame a chart cuts, whose
rows carry none (`harness.cards.charts.rows.member_kinds`). It reads the version the
chart draws, by its pair, through the version read (`GET /v2/datasets/{id}/versions/{cv}`,
route 10) and the version's Parquet and CSV files (route 11), and registers the frame
with the enrichment columns (`version_path.with_place_types`). A version is immutable,
so the types are those of the rows the chart draws, whatever version is latest now.

It is the harness's: the combined server outside clients reach lists only its public
tools (`harness.public_mcp.combined.PUBLIC_TOOLS`), which leave it out.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from common.service.call_limit import CallDeadline
from fastmcp.tools import ToolResult
from pydantic import Field

from data_mcp.definitions.writes import SPEC_ID_PATTERN
from data_mcp.get_data.version_path import read_typed_version
from data_mcp.settings import settings
from data_mcp.upstream.deadline import current_call_budget

TOOL = "read_version_types"

# A stored version's id, as route 10 names it.
CONTENT_VERSION_PATTERN = r"^cv_[0-9a-f]{32}$"


class VersionRef(TypedDict):
    """The version to read: the dataset's `spec_id` and the version's `content_version`."""

    spec_id: Annotated[str, Field(pattern=SPEC_ID_PATTERN)]
    content_version: Annotated[str, Field(pattern=CONTENT_VERSION_PATTERN)]


async def read_version_types(frame_ref: VersionRef) -> ToolResult:
    """Read the stored version `frame_ref` names with its places' types, and register
    the frame. The structured content holds the registered frame's pair as
    `frame_ref`."""
    budget_s = current_call_budget().deadline_s
    deadline = CallDeadline.after(settings().get_data_deadline_s if budget_s is None else budget_s)
    return await read_typed_version(
        dataset_id=frame_ref["spec_id"],
        content_version=frame_ref["content_version"],
        deadline=deadline,
    )
