"""Manifests and files of saved version 1 analysis results."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.apis.parsers import problem_json
from common.materialisation.frame_ref import FrameRef

from analysis_mcp.errors.codes import ToolErrorCode
from analysis_mcp.errors.refusal import ToolRefusal
from analysis_mcp.runner.derived import DerivedUnread, _derived_unread, runner_holder

DERIVED_PATH = "/api/datasets/derived/{spec_id}/{content_version}"
DERIVED_FILE_PATH = f"{DERIVED_PATH}/file"
# The derived file query that answers the frame's rows as one Parquet file.
DERIVED_FILE_QUERY: Mapping[str, str] = {"format": "parquet", "bundle": "false"}


def _derived_path(path: str, ref: FrameRef) -> str:
    return path.format(spec_id=ref.spec_id, content_version=ref.content_version)


async def read_derived_manifest(ref: FrameRef) -> Mapping[str, Any]:
    """The manifest dfo-apis serves for the derived frame `ref`
    (`GET /api/datasets/derived/{spec_id}/{content_version}`): its `recipe`, with
    `replay_key` and `tree`, its `anchor`, its `roots` and the rest.

    Raises:
        DerivedUnread: dfo-apis holds no such frame (`snapshot_not_found`), its
            stored frame has expired (`artifact_expired`), or the read failed.
    """
    answer = await runner_holder.get().get(_derived_path(DERIVED_PATH, ref))
    if isinstance(answer, ToolRefusal) or not answer.is_success:
        raise _derived_unread(answer)
    body = problem_json(answer)
    if body is None:
        raise DerivedUnread(
            code=ToolErrorCode.UPSTREAM_ERROR.value,
            retryable=False,
            detail="the derived manifest is no JSON object",
        )
    return body


async def read_derived_file(ref: FrameRef) -> bytes:
    """The rows of the derived frame `ref` as one Parquet file
    (`GET /api/datasets/derived/{spec_id}/{content_version}/file`).

    Raises:
        DerivedUnread: As `read_derived_manifest`.
    """
    answer = await runner_holder.get().get(
        _derived_path(DERIVED_FILE_PATH, ref), params=DERIVED_FILE_QUERY
    )
    if isinstance(answer, ToolRefusal) or not answer.is_success:
        raise _derived_unread(answer)
    return answer.content
