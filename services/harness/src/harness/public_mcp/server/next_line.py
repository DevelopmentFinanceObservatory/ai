"""The `Next:` line the public parent appends to a frame's digest.

The line is advice on a call that already succeeded, so a fault while rendering it gives no line and
one `NEXT_LINE_FAILED` warning.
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

NEXT_LINE_FAILED = "next_line_failed"


# The moves a parent offers for the moves of a result, in order before Jev reorders them.
type Offer = Callable[[FrameMoves], Awaitable[Sequence[Move]]]


class NextLine(Middleware):
    """Appends the `Next:` line to a result's first text block, and drops the moves from `_meta`."""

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
    """The `Next:` line of the moves in `meta`, ordered by Jev within the call's deadline.

    `None` when no move is offered or on a fault. Jev reads `body` unless `meta` has the digest to
    read. A call cancelled while it waits abandons the line, which frees Jev's in-flight slot.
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
    return ToolResult(
        content=content,
        structured_content=result.structured_content,
        meta=meta or None,
        is_error=result.is_error,
    )
