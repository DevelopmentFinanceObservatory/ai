"""The `download_data` tool: the link to a file a dfo-apis `/v2` dataset version holds.

The tool takes the `{spec_id, content_version}` pair a `get_data` result or a calculation
names and answers the link to the file of the `/v2` version that holds the frame, as
`data_mcp.export.version_file` reads it. Every call to dfo-apis it makes is a read: it
pins no file, starts no version build and spends no allowance.

A bare `spec_id` refuses `frame_ref_incomplete` before any call, since the newest
version of a dataset can need a build. An `ops_` frame, a result computed before
`/v2` stored calculations, has no stored file, and a `spec_` pair no `/v2` version holds, such as one fetched before the `/v2`
cutover, has none either: both refuse `frame_not_held`, whose message names the next
step.

The result's text names the link once, how long it opens and the version the file holds
as the frame line (`common.mcp.frame_line`), so a model can cite the snapshot. Its
`_meta` names the link as a `resource_link` block, the pair the caller passed and the
version exported (`EXPORT_META_KEY`), which reach the host through the public parent.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, NotRequired, TypedDict

from common.service.call_limit import (
    EXTERNAL_CALL_LIMIT_S,
    EXTERNAL_CALL_MARGIN_S,
    CallDeadline,
    current_call_deadline,
)
from fastmcp.tools import ToolResult
from pydantic import ConfigDict, Field, with_config

from data_mcp.export.version_file import version_export
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result

# The reads must answer before the combined server cancels an outside call
# (`EXTERNAL_CALL_LIMIT_S`).
_READ_DEADLINE_S = EXTERNAL_CALL_LIMIT_S - EXTERNAL_CALL_MARGIN_S


def _require_both(schema: dict[str, Any]) -> None:
    schema["required"] = ["spec_id", "content_version"]


@with_config(ConfigDict(extra="forbid", json_schema_extra=_require_both))
class ExportFrameRef(TypedDict):
    """The frame whose file to link: the `{spec_id, content_version}` pair. The schema
    requires both. Validation still takes a bare `spec_id`, which the tool refuses
    `frame_ref_incomplete` with a message saying where the pair comes from, so a client
    that ignores the schema gets that answer and not a validation error."""

    spec_id: str
    content_version: NotRequired[str]


async def download_data(
    frame_ref: Annotated[
        ExportFrameRef,
        Field(
            description=(
                "The frame, as the {spec_id, content_version} pair a get_data result or a "
                "calculation names."
            )
        ),
    ],
    format: Annotated[
        Literal["csv", "xlsx", "parquet"], Field(description="The file format.")
    ] = "csv",
    bundle: Annotated[
        bool,
        Field(
            description=(
                "Link the zip that holds the CSV with README.md, datapackage.json, "
                "CITATION.cff, SOURCES.md and codes.csv."
            )
        ),
    ] = False,
) -> ToolResult:
    """Return a download link to a file of a dataset version DFO already holds, as CSV,
    xlsx or Parquet.

    Pass the frame a get_data result or a calculation names. The link needs no key and
    works until the version expires; the result gives the date, or says the version is kept.
    """
    spec_id = frame_ref["spec_id"]
    content_version = frame_ref.get("content_version")
    if not content_version:
        return to_tool_result(
            ToolRefusal.frame_ref_incomplete(argument="frame_ref", spec_id=spec_id)
        )
    deadline = current_call_deadline() or CallDeadline.after(_READ_DEADLINE_S)
    result = await version_export(
        spec_id=spec_id,
        content_version=content_version,
        export_format=format,
        bundle=bundle,
        deadline=deadline,
    )
    if result is None:
        return to_tool_result(
            ToolRefusal.frame_not_held(spec_id=spec_id, content_version=content_version)
        )
    return result
