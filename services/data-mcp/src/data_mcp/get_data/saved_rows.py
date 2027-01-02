"""Read and register the rows of an exact dataset version certified by dfo-apis."""

from common.materialisation.frame_ref import FrameRef
from common.service.call_limit import CallDeadline
from fastmcp.tools import ToolResult

from data_mcp.get_data.version_path import read_typed_version

__all__ = ["read_saved_rows"]


async def read_saved_rows(
    frame: FrameRef, *, deadline: CallDeadline, place_types: bool = True
) -> ToolResult:
    """Register exact rows and return either their canonical or place-type rendering ref."""
    return await read_typed_version(
        dataset_id=frame.spec_id,
        content_version=frame.content_version,
        deadline=deadline,
        exact=True,
        place_types=place_types,
    )
