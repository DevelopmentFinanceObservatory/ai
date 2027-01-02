"""Read saved calculations in the selected API generation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_mcp.runner.derived import DerivedUnread
from common.apis.errors import ApisCallError
from common.apis.frame_reference import read_saved_recipe
from common.materialisation.frame_ref import FrameRef
from data_mcp.upstream.holder import get_client as data_client

if TYPE_CHECKING:
    from harness.cards.frames.legacy.derived import DerivedFile


async def derived_file(ref: FrameRef) -> DerivedFile:
    from harness.cards.frames.legacy.derived import derived_file as read  # noqa: PLC0415 -- load the legacy reader only on its own path

    return await read(ref)


async def derived_recipe(ref: FrameRef) -> dict[str, Any] | None:
    client = data_client()
    if client.api_readers.native:
        try:
            return await read_saved_recipe(client, ref)
        except ApisCallError as exc:
            raise DerivedUnread(
                code=exc.code or "upstream_error",
                retryable=exc.retryable,
                detail=exc.detail or "The saved recipe could not be read.",
            ) from exc
    from harness.cards.frames.legacy.derived import derived_recipe as read  # noqa: PLC0415 -- load the legacy reader only on its own path

    return await read(ref)


async def derived_warnings(ref: FrameRef) -> list[dict[str, Any]]:
    from harness.cards.frames.legacy.derived import derived_warnings as read  # noqa: PLC0415 -- load the legacy reader only on its own path

    return await read(ref)
