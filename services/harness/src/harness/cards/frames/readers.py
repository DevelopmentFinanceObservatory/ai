"""Read saved calculations in the selected API generation."""

from __future__ import annotations

from typing import Any

from analysis_mcp.runner.derived import DerivedUnread
from common.apis.errors import ApisCallError
from common.apis.frame_reference import read_saved_recipe
from common.materialisation.frame_ref import FrameRef
from data_mcp.upstream.holder import get_client as data_client


async def derived_recipe(ref: FrameRef) -> dict[str, Any] | None:
    client = data_client()
    try:
        return await read_saved_recipe(client, ref)
    except ApisCallError as exc:
        raise DerivedUnread(
            code=exc.code or "upstream_error",
            retryable=exc.retryable,
            detail=exc.detail or "The saved recipe could not be read.",
        ) from exc
