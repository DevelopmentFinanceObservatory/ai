"""The `Executor` the turn graph's nodes run their own calls through."""

from __future__ import annotations

from typing import Any, Protocol

from harness.pipeline.surface.tool_surface import ProgressCallback


class Executor(Protocol):
    """Runs one plan step against data-mcp or analysis-mcp.

    Returns `{"outcome": "ok", "frame_refs", "store_refs"?, "summary"?}` or `{"outcome": "refusal",
    "refusal": {code, retry_mode, fix, message, origin?, ...}}`. `store_refs`, parallel to
    `frame_refs`, is the pair each frame is stored under, which differs for a retrieval with a
    `groupby` or extra columns.

    An executor may also define `land_component(component)` and `supersede_write(result)`, which
    `make_charts` finds with `getattr` and calls right after a write returns, with no `await`
    between. Without `land_component`, no write lands on the canvas.
    """

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]: ...
