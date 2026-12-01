"""The `Next:` line a public parent appends to a frame's digest.

data-mcp's `get_data` and every analysis verb put the moves their result's frame admits
in the result's `_meta` under `common.next_moves.MOVES_META_KEY` and write no line. Each
public parent registers a `NextLine` with its own catalogue, keyed by operation
(`common.next_moves.Operation`), so two parents in one process each render the line in
their own vocabulary and check each complete call against their own schemas. For a
successful result carrying moves, `NextLine`:

- projects the moves through the catalogue (`common.next_moves.project`): each
  operation written under its catalogue name, each complete call checked against that
  operation's input schema, and an operation the catalogue lacks left out;
- asks Jev to order them for the call's `goal`, waiting at most
  `common.next_moves.JEV_TIMEOUT_S` and never past the call's deadline
  (`common.call_limit.current_call_deadline`);
- appends the line to the digest, the result's first text block, and drops the moves
  from `_meta`.

The `/mcp` parent lists every operation as a tool of its own name, so its catalogue
(`listed_catalogue`) is each listed tool's public input schema under its own name.

The line is advice on a call that already succeeded, so a fault while rendering it
gives no line and one `NEXT_LINE_FAILED` warning, and the call answers without it. A
call cancelled while the line waits for Jev ends the line (`PendingLine.abandon`), so
the exchange's in-flight slot frees.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import override

from common.call_limit import current_call_deadline
from common.logging import JSON_FIELDS
from common.next_moves import (
    MOVES_META_KEY,
    Operation,
    identity_operations,
    start_offered_line,
)
from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import Tool, ToolResult
from mcp import types as mt

logger = logging.getLogger(__name__)

# The warning logged when a fault leaves a result without its `Next:` line.
NEXT_LINE_FAILED = "next_line_failed"

type Catalogue = Callable[[], Awaitable[Mapping[str, Operation]]]


def listed_catalogue(server: FastMCP, *, public: Callable[[Tool], Tool]) -> Catalogue:
    """The catalogue of a parent that lists each operation as a tool of its own name:
    every tool `server` lists, under its name, with its input schema as `public` lists
    it. The list is read on first use, once every mounted child has its tools, and kept,
    since a parent's tool list does not change while it runs."""
    listed: dict[str, Operation] | None = None

    async def catalogue() -> Mapping[str, Operation]:
        nonlocal listed
        if listed is None:
            tools = await server.list_tools(run_middleware=False)
            listed = identity_operations({tool.name: public(tool).parameters for tool in tools})
        return listed

    return catalogue


class NextLine(Middleware):
    """Renders the `Next:` line of a result's moves for one public parent.

    Args:
        surface: The parent's name for the `next_line` log, such as `mcp`.
        catalogue: The parent's operations, keyed by operation.
    """

    def __init__(self, *, surface: str, catalogue: Catalogue) -> None:
        self._surface = surface
        self._catalogue = catalogue

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        result = await call_next(context)
        meta = result.meta or {}
        if MOVES_META_KEY not in meta:
            return result
        kept = {key: value for key, value in meta.items() if key != MOVES_META_KEY}
        content = list(result.content)
        first = content[0] if content else None
        if result.is_error or not isinstance(first, mt.TextContent):
            return _with(result, content=content, meta=kept)
        name = context.message.name
        line = await self._line(
            meta,
            tool=name,
            goal=(context.message.arguments or {}).get("goal"),
            body=first.text,
        )
        if line is not None:
            content[0] = first.model_copy(update={"text": f"{first.text}\n\n{line}"})
        return _with(result, content=content, meta=kept)

    async def _line(
        self, meta: Mapping[str, object], *, tool: str, goal: object, body: str
    ) -> str | None:
        """The line of the moves `meta` carries, or `None` with one warning on a fault."""
        try:
            pending = await start_offered_line(
                meta,
                operations=await self._catalogue(),
                goal=goal if isinstance(goal, str) else None,
                body=body,
                tool=tool,
                surface=self._surface,
                deadline=current_call_deadline(),
            )
        except Exception as exc:
            self._log_failed(tool, exc)
            return None
        if pending is None:
            return None
        try:
            return await pending.line()
        except asyncio.CancelledError:
            # A call cancelled while the line waits for Jev still ends the line.
            await pending.abandon()
            raise
        except Exception as exc:
            self._log_failed(tool, exc)
            return None

    def _log_failed(self, tool: str, exc: Exception) -> None:
        logger.warning(
            NEXT_LINE_FAILED,
            extra={
                JSON_FIELDS: {"tool": tool, "surface": self._surface, "error": type(exc).__name__}
            },
            exc_info=exc,
        )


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
