"""The `Next:` line a public parent appends to a frame's digest.

data-mcp's `get_data` and every analysis verb put the moves their result's frame admits
in the result's `_meta` under `common.next_moves.MOVES_META_KEY` and write no line. Each
public parent registers a `NextLine` with its own `Offer`, which projects a result's
moves into the moves that parent offers, so two parents in one process each render the
line in their own vocabulary and check each complete call against their own schemas.
For a successful result carrying moves, `NextLine`:

- projects the moves through the parent's `Offer`;
- asks Jev to order them for the call's `goal`, reading the digest the child carries
  beside its moves (`common.next_moves.FrameMoves.digest`), else the result's text,
  waiting at most `common.next_moves.JEV_TIMEOUT_S` and never past the call's deadline
  (`common.call_limit.current_call_deadline`);
- appends the line to the digest, the result's first text block, and drops the moves
  from `_meta`.

A child can hand its moves over before it returns (`common.next_moves.MovesTaker`), so
the line starts, and Jev ranks the moves, while the child finishes: `get_data` during its
breakdown-label read, an analysis verb during its Spec-read records and label read.

The `/mcp` parent lists every operation as a tool of its own name, so its catalogue
(`listed_catalogue`) is each listed tool's public input schema under its own name, and
its `Offer` (`catalogue_offer`) is `common.next_moves.project` over that catalogue: each
operation written under its catalogue name, each complete call checked against that
operation's input schema, and an operation the catalogue lacks left out. `/mcp/v2/`
offers each move as the `run_steps` operation that runs it
(`harness.mcp_v2.next_projection`).

An `Offer` whose projection waits on a read returns `Projecting`: Jev ranks the moves
it can offer at once while the read runs, and the line offers the moves the read
projects, once both end. Jev scores moves by verb, so the read changes how a move is
written and never which verbs the line names. `/mcp/v2/`'s `get_data` line reads the
frame's move facts this way (`harness.mcp_v2.next_projection.fetched_offer`).

`offered_line` renders one line from a result's `_meta`, as `NextLine` does, for a
caller that renders lines itself, such as `run_steps`, which renders one per returned
frame.

The line is advice on a call that already succeeded, so a fault while rendering it
gives no line and one `NEXT_LINE_FAILED` warning, and the call answers without it. A
call cancelled while the line waits for Jev ends the line (`PendingLine.abandon`), so
the exchange's in-flight slot frees.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, override

from common.call_limit import current_call_deadline
from common.logging import JSON_FIELDS
from common.next_moves import (
    MCP_SURFACE,
    MOVES_META_KEY,
    FrameMoves,
    Move,
    MovesTaker,
    Operation,
    PendingLine,
    asks_jev,
    frame_moves,
    identity_operations,
    project,
    start_next_line,
    taking_moves,
)
from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.server.providers.fastmcp_provider import FastMCPProviderTool
from fastmcp.tools.base import Tool, ToolResult
from mcp import types as mt

logger = logging.getLogger(__name__)

# The warning logged when a fault leaves a result without its `Next:` line.
NEXT_LINE_FAILED = "next_line_failed"

type Catalogue = Callable[[], Awaitable[Mapping[str, Operation]]]


@dataclass(frozen=True, kw_only=True)
class Projecting:
    """The moves an `Offer` projects from a read that runs beside the Jev exchange.

    Attributes:
        asked: The moves Jev ranks, asked at once.
        projected: The moves the line offers, awaited when the line renders. Jev scores
            moves by verb, so each of them is of a verb among `asked`'s.
    """

    asked: Sequence[Move]
    projected: asyncio.Task[Sequence[Move]]


# The moves a parent offers for the moves a result carries, in the order its line
# offers them before Jev reorders them, or `Projecting` when a read decides them.
type Offer = Callable[[FrameMoves], Awaitable[Sequence[Move] | Projecting]]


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


def catalogue_offer(catalogue: Catalogue) -> Offer:
    """The `Offer` of a parent whose line writes each move under the name `catalogue`
    gives its operation (`common.next_moves.project`)."""

    async def offer(carried: FrameMoves) -> Sequence[Move]:
        return project(carried.offered(), await catalogue())

    return offer


class NextLine(Middleware):
    """Renders the `Next:` line of a result's moves for one public parent.

    A call that enters a mounted child runs with a `common.next_moves.MovesTaker`, so a
    child that hands over its moves before it returns, as `get_data` does before its
    label read, starts the line then. Jev reads the digest the child hands over
    (`common.next_moves.FrameMoves.digest`). A call to one of the parent's own tools,
    such as `run_steps`, runs without one, so the children it calls start no line of
    this call.

    Args:
        surface: The parent's name for the `next_line` log, such as `mcp`.
        offer: The moves the parent offers for the moves a result carries.
        take_early: Take a child's moves before it returns even when the line does not
            ask Jev (`common.next_moves.MovesTaker.take_early`), for an offer whose
            moves wait on a read (`Projecting`), so the read starts then.
    """

    def __init__(self, *, surface: str, offer: Offer, take_early: bool = False) -> None:
        self._surface = surface
        self._offer = offer
        self._take_early = take_early
        # Whether each tool the parent resolved is served by a mounted child.
        self._mounted: dict[str, bool] = {}

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        name = context.message.name
        goal = (context.message.arguments or {}).get("goal")
        early: _EarlyLine | None = None
        if await self._enters_child(context):
            early = _EarlyLine(offer=self._offer, goal=goal, tool=name, surface=self._surface)
        if early is None:
            result = await call_next(context)
        else:
            taker = MovesTaker(
                asks_jev=early.asks_jev(), take=early.take, take_early=self._take_early
            )
            with taking_moves(taker):
                try:
                    result = await call_next(context)
                except BaseException:
                    # A call that ended before its line rendered still ends the line.
                    await early.abandon()
                    raise
        meta = result.meta or {}
        content = list(result.content)
        first = content[0] if content else None
        if MOVES_META_KEY not in meta or result.is_error or not isinstance(first, mt.TextContent):
            if early is not None:
                await early.abandon()
            if MOVES_META_KEY not in meta:
                return result
            return _with(result, content=content, meta=_without_moves(meta))
        if early is not None and early.taken:
            line = await early.line()
        else:
            line = await offered_line(
                meta,
                offer=self._offer,
                goal=goal,
                body=first.text,
                tool=name,
                surface=self._surface,
            )
        if line is not None:
            content[0] = first.model_copy(update={"text": f"{first.text}\n\n{line}"})
        return _with(result, content=content, meta=_without_moves(meta))

    async def _enters_child(self, context: MiddlewareContext[mt.CallToolRequestParams]) -> bool:
        """Whether the call's tool is one a mounted child serves. A name the parent does
        not resolve is not kept, so unknown names do not grow the record."""
        name = context.message.name
        if name not in self._mounted:
            server = None if context.fastmcp_context is None else context.fastmcp_context.fastmcp
            if server is None:
                return False
            try:
                tool = await server.get_tool(name)
            except Exception:
                return False
            if tool is None:
                return False
            self._mounted[name] = isinstance(tool, FastMCPProviderTool)
        return self._mounted[name]


@dataclass(kw_only=True)
class _EarlyLine:
    """The line of one call that enters a mounted child, started from the moves the
    child hands over before it returns (`common.next_moves.MovesTaker`)."""

    offer: Offer
    goal: object
    tool: str
    surface: str
    # Whether the child handed over moves this line started from, or failed to start
    # from with one warning.
    taken: bool = False
    pending: _Started | None = None

    def asks_jev(self) -> bool:
        """Whether the line asks Jev; `False` when the Jev settings cannot be read,
        which the line's start then reports."""
        try:
            return asks_jev(self.goal if isinstance(self.goal, str) else None)
        except Exception:
            return False

    async def take(self, meta: Mapping[str, Any]) -> None:
        if self.taken:
            return
        try:
            carried = frame_moves(meta)
            if carried is None or carried.digest is None:
                return
            self.taken = True
            self.pending = await _started(
                carried,
                offer=self.offer,
                goal=self.goal,
                body=carried.digest,
                tool=self.tool,
                surface=self.surface,
            )
        except Exception as exc:
            self.taken = True
            _log_failed(self.tool, self.surface, exc)

    async def line(self) -> str | None:
        pending, self.pending = self.pending, None
        if pending is None:
            return None
        return await _finished(pending, tool=self.tool, surface=self.surface)

    async def abandon(self) -> None:
        pending, self.pending = self.pending, None
        if pending is not None:
            await pending.abandon()


async def offered_line(
    meta: Mapping[str, Any] | None,
    *,
    offer: Offer,
    goal: object,
    body: str,
    tool: str,
    surface: str,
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
            digest it reads (`common.next_moves.FrameMoves.digest`).
        tool: The tool the line belongs to, for the log.
        surface: The parent's name, for the log.
    """
    try:
        carried = frame_moves(meta)
        if carried is None:
            return None
        pending = await _started(
            carried,
            offer=offer,
            goal=goal,
            body=body if carried.digest is None else carried.digest,
            tool=tool,
            surface=surface,
        )
    except Exception as exc:
        _log_failed(tool, surface, exc)
        return None
    return await _finished(pending, tool=tool, surface=surface)


@dataclass(kw_only=True)
class _Started:
    """A line `_started` started: its pending Jev order, and the moves a `Projecting`
    offer is still projecting, if any."""

    pending: PendingLine
    projected: asyncio.Task[Sequence[Move]] | None = None

    async def line(self) -> str | None:
        """The line, offering the projected moves once their read ends. A projection
        that fails ends the Jev exchange with the line."""
        if self.projected is not None:
            try:
                self.pending.moves = tuple(await self.projected)
            except Exception:
                await self.pending.abandon()
                raise
        return await self.pending.line()

    async def abandon(self) -> None:
        """End the line: stop the read and the Jev exchange (`PendingLine.abandon`)."""
        if self.projected is not None:
            self.projected.cancel()
        await self.pending.abandon()


async def _started(
    carried: FrameMoves, *, offer: Offer, goal: object, body: str, tool: str, surface: str
) -> _Started:
    """The line of `carried`'s moves as `offer` offers them, started now, with Jev
    reading `body` (`common.next_moves.start_next_line`)."""
    offered = await offer(carried)
    projecting = offered if isinstance(offered, Projecting) else None
    asked = offered.asked if isinstance(offered, Projecting) else offered
    try:
        pending = await start_next_line(
            asked,
            goal=goal if isinstance(goal, str) else None,
            body=body,
            tool=tool,
            surface=surface,
            deadline=current_call_deadline(),
        )
    except BaseException:
        if projecting is not None:
            projecting.projected.cancel()
        raise
    return _Started(pending=pending, projected=None if projecting is None else projecting.projected)


async def _finished(started: _Started, *, tool: str, surface: str) -> str | None:
    """`started`'s line, or `None` with one `NEXT_LINE_FAILED` warning on a fault. A
    call cancelled while the line waits still ends the line."""
    try:
        return await started.line()
    except asyncio.CancelledError:
        await started.abandon()
        raise
    except Exception as exc:
        _log_failed(tool, surface, exc)
        return None


def _log_failed(tool: str, surface: str, exc: Exception) -> None:
    """Log one `NEXT_LINE_FAILED` warning, naming `surface` unless it is `/mcp/`."""
    named = {} if surface == MCP_SURFACE else {"surface": surface}
    logger.warning(
        NEXT_LINE_FAILED,
        extra={JSON_FIELDS: {"tool": tool, **named, "error": type(exc).__name__}},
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
