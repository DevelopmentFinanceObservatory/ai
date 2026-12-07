"""The `Executor` the turn graph's nodes run their own calls through."""

from __future__ import annotations

from typing import Any, Protocol

from harness.pipeline.surface.tool_surface import ProgressCallback


class Executor(Protocol):
    """Runs one plan step against the data layer (data-mcp / analysis-mcp).

    Returns `{"outcome": "ok", "frame_refs": [...], "store_refs": [...]?,
    "summary": str?}` (the optional summary is a one-line human result for
    the Activity feed) or
    `{"outcome": "refusal", "refusal": {code, retry_mode, fix, message,
    origin?, advice?, retry_after_s?}}` -- the refusal grammar's shape, minus
    transport. `harness.studio.clients.executor.McpExecutor` retries a `retry_after_delay`
    refusal itself before returning it.
    `origin` is `"service"` when an MCP service refused and `"harness"` when
    the executor itself withheld or misrouted the call; an executor that
    states none is read as unattributed.

    `frame_refs` names each frame by the pair it is described and drawn by.
    A `get_data` outcome's `store_refs`, parallel to it, names each by the
    pair the materialisation store holds it under, which differs for a
    retrieval minted with a `groupby` or extra columns. An executor that
    states none has its frames read from the store by `frame_refs`
    (`harness.turn.slots.frames.frame_store_ref`).

    A concrete executor may also define `land_component(self, component:
    dict[str, Any]) -> None`, an optional, synchronous capability `make_charts`
    (`harness.tools.charts`) probes with `getattr`. It is called right
    after the write it belongs to returns, with no `await` in between, to
    stamp (never decide or mutate) that write's own record for landing on the
    canvas. The landing itself happens at drain time (`harness.studio.translate.translator`'s
    `_component_frames`). Its absence means no write this
    turn ever lands.

    It may also define `supersede_write(self, result: dict[str, Any]) -> None`,
    another optional, synchronous capability `make_charts` probes with
    `getattr`. It is called right after a refused `write_component` returns,
    with no `await` in between, when the card is written once more without
    the change the platform refused, to mark that refused write's own record
    as standing for nothing the user sees.
    """

    async def __call__(
        self, *, tool: str, args: dict[str, Any], on_progress: ProgressCallback | None = None
    ) -> dict[str, Any]:
        """Run `tool`; `on_progress`, when given, hears the call's progress reports."""
        ...
