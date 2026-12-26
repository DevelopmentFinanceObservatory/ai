"""Read saved calculations where a caller explicitly selects the legacy frame reader."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from common.materialisation.frame_ref import FrameRef

if TYPE_CHECKING:
    from harness.cards.frames.legacy.derived import DerivedFile


async def derived_file(ref: FrameRef) -> DerivedFile:
    from harness.cards.frames.legacy.derived import derived_file as read  # noqa: PLC0415 -- load the legacy reader only on its own path

    return await read(ref)


async def derived_recipe(ref: FrameRef) -> dict[str, Any] | None:
    from harness.cards.frames.legacy.derived import derived_recipe as read  # noqa: PLC0415 -- load the legacy reader only on its own path

    return await read(ref)


async def derived_warnings(ref: FrameRef) -> list[dict[str, Any]]:
    from harness.cards.frames.legacy.derived import derived_warnings as read  # noqa: PLC0415 -- load the legacy reader only on its own path

    return await read(ref)
