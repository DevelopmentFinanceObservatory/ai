"""The `Next:` line the public parent appends to a frame's digest.

data-mcp's `get_data` and every analysis verb put the moves their result's frame admits
in the result's `_meta` under `common.mcp.meta_keys.MOVES_META_KEY` and write no line. The
public parent registers a `NextLine` with an `Offer`, which projects a result's moves
into the operations the parent offers (`harness.public_mcp.tools.steps.next_projection`). For a
successful result carrying moves, `NextLine`:

- projects the moves through the parent's `Offer`;
- asks Jev to order them for the call's `goal`, reading the digest the child carries
  beside its moves (`common.moves.rules.FrameMoves.digest`), else the result's text,
  waiting at most `common.moves.jev.JEV_TIMEOUT_S` and never past the call's deadline
  (`common.service.call_limit.current_call_deadline`);
- appends the line to the digest, the result's first text block, and drops the moves
  from `_meta`.

`offered_line` renders one line from a result's `_meta`, for `NextLine` and for a caller
that renders lines itself: `run_steps`, through which alone the analysis verbs are reached,
renders one per returned frame.

The line is advice on a call that already succeeded, so a fault while rendering it
gives no line and one `NEXT_LINE_FAILED` warning, and the call answers without it. A
call cancelled while the line waits for Jev ends the line (`PendingLine.abandon`), so
the exchange's in-flight slot frees.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, override

from common.mcp.meta_keys import MOVES_META_KEY
from common.moves.jev import start_next_line
from common.moves.rules import FrameMoves, Move, frame_moves
from common.service.call_limit import current_call_deadline
from common.service.logging import JSON_FIELDS
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult
from mcp import types as mt

logger = logging.getLogger(__name__)

# The warning logged when a fault leaves a result without its `Next:` line.
NEXT_LINE_FAILED = "next_line_failed"


# The moves a parent offers for the moves a result carries, in the order its line
# offers them before Jev reorders them.
type Offer = Callable[[FrameMoves], Awaitable[Sequence[Move]]]


class NextLine(Middleware):
    """Renders the `Next:` line of a result's moves for the public parent.

    Args:
        offer: The moves the parent offers for the moves a result carries.
    """

    def __init__(self, *, offer: Offer) -> None:
        self._offer = offer

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        result = await call_next(context)
        meta = result.meta or {}
        content = list(result.content)
        first = content[0] if content else None
        if MOVES_META_KEY not in meta:
            return result
        if result.is_error or not isinstance(first, mt.TextContent):
            return _with(result, content=content, meta=_without_moves(meta))
        line = await offered_line(
            meta,
            offer=self._offer,
            goal=(context.message.arguments or {}).get("goal"),
            body=first.text,
            tool=context.message.name,
        )
        if line is not None:
            content[0] = first.model_copy(update={"text": f"{first.text}\n\n{line}"})
        return _with(result, content=content, meta=_without_moves(meta))


async def offered_line(
    meta: Mapping[str, Any] | None,
    *,
    offer: Offer,
    goal: object,
    body: str,
    tool: str,
) -> str | None:
    """The `Next:` line of the moves `meta` carries, as `offer` offers them, ordered by
    Jev for `goal` within the call's deadline; `None` when `meta` carries no moves or
    none is offered, and `None` with one `NEXT_LINE_FAILED` warning on a fault. A call
    cancelled while the line waits for Jev ends the line (`PendingLine.abandon`).

    Args:
        meta: The result's `_meta`.
        offer: The parent's `Offer`.
        goal: The call's `goal` argument as sent; anything but a string is no goal.
        body: The digest the line follows, which Jev reads unless `meta` carries the
            digest it reads (`common.moves.rules.FrameMoves.digest`).
        tool: The tool the line belongs to, for the log.
    """
    try:
        carried = frame_moves(meta)
        if carried is None:
            return None
        pending = await start_next_line(
            await offer(carried),
            goal=goal if isinstance(goal, str) else None,
            body=body if carried.digest is None else carried.digest,
            tool=tool,
            deadline=current_call_deadline(),
        )
    except Exception as exc:
        _log_failed(tool, exc)
        return None
    try:
        return await pending.line()
    except asyncio.CancelledError:
        await pending.abandon()
        raise
    except Exception as exc:
        _log_failed(tool, exc)
        return None


def _log_failed(tool: str, exc: Exception) -> None:
    """Log one `NEXT_LINE_FAILED` warning."""
    logger.warning(
        NEXT_LINE_FAILED,
        extra={JSON_FIELDS: {"tool": tool, "error": type(exc).__name__}},
        exc_info=exc,
    )


def _without_moves(meta: Mapping[str, Any]) -> dict[str, object]:
    return {key: value for key, value in meta.items() if key != MOVES_META_KEY}


def _with(
    result: ToolResult, *, content: list[mt.ContentBlock], meta: dict[str, object]
) -> ToolResult:
    """`result` with `content`, and `meta` or no `_meta` when it is empty."""
    return ToolResult(
        content=content,
        structured_content=result.structured_content,
        meta=meta or None,
        is_error=result.is_error,
    )
