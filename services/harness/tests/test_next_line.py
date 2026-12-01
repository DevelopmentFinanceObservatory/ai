"""`harness.next_line`: each public parent renders the `Next:` line of the moves a child's
result carries in `_meta`, through its own catalogue, within the call's deadline."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from typing import Any, override

import httpx2
import pytest
from common import next_moves
from common.call_limit import CallDeadline, use_call_deadline
from common.logging import JSON_FIELDS
from common.next_moves import (
    MOVES_META_KEY,
    NEXT_LINE_LOG,
    FrameMoves,
    JevSettings,
    Move,
    Operation,
    identity_operations,
    moves_taker,
)
from fastmcp import Client, FastMCP
from fastmcp.client.client import CallToolResult
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult
from harness import next_line
from harness.next_line import (
    NEXT_LINE_FAILED,
    NextLine,
    Projecting,
    catalogue_offer,
    listed_catalogue,
)
from mcp import types as mt

FRAME = {
    "spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
    "content_version": "cv_f4a81c22d9075e3ba61c2ee98f83b405",
}
FRAME_JSON = json.dumps(FRAME, separators=(",", ":"))
RANK = {"frame_ref": FRAME, "rank_by": ["financingProvider"], "limit": 10}
# The `_meta` entry a child writes (`common.next_moves.moves_meta`): one complete rank and
# two moves by name.
MOVES = {
    "frame_ref": FRAME,
    "moves": [
        {"op": "rank", "arguments": RANK},
        {"op": "compare", "arguments": None},
        {"op": "filter", "arguments": None},
    ],
}
DIGEST = "Retrieved ODA from 30 donors to Kenya, 2015-2022."

# The `/mcp` catalogue for these moves: each operation under its own name.
LISTED = identity_operations(
    {
        "rank": {
            "type": "object",
            "properties": {"rank_by": {"type": "array"}},
            "required": ["frame_ref", "rank_by"],
        },
        "compare": {"type": "object"},
        "filter": {"type": "object"},
    }
)
# A catalogue offering `rank` as `top_n` and leaving `compare` out.
RENAMED = {
    "rank": Operation(name="top_n", schema={"type": "object"}),
    "filter": LISTED["filter"],
}


def _child(meta: Mapping[str, Any] | None = None, *, error: bool = False) -> FastMCP:
    """A child whose `frame` tool answers `DIGEST` carrying `meta`, `MOVES` by default,
    beside an entry of another key."""
    child = FastMCP("child")
    carried = {MOVES_META_KEY: MOVES if meta is None else meta, "org.one.dfo/other": 1}

    @child.tool
    async def frame(goal: str | None = None) -> ToolResult:
        return ToolResult(content=DIGEST, meta=carried, is_error=error)

    return child


def _parent(
    child: FastMCP,
    operations: Mapping[str, Operation],
    *,
    surface: str = "mcp",
    outer: Middleware | None = None,
) -> FastMCP:
    async def catalogue() -> Mapping[str, Operation]:
        return operations

    parent = FastMCP("parent")
    parent.mount(child)
    if outer is not None:
        parent.add_middleware(outer)
    parent.add_middleware(NextLine(surface=surface, offer=catalogue_offer(catalogue)))
    return parent


async def _call(parent: FastMCP, **arguments: Any) -> CallToolResult:
    async with Client(parent) as client:
        return await client.call_tool("frame", arguments, raise_on_error=False)


def _carried(result: CallToolResult) -> dict[str, Any]:
    """`result`'s `_meta` less the server information FastMCP adds to every result."""
    return {
        key: value
        for key, value in (result.meta or {}).items()
        if key != "io.modelcontextprotocol/serverInfo"
    }


def _text(result: Any) -> str:
    block = result.content[0]
    assert isinstance(block, mt.TextContent)
    return block.text


async def test_two_parents_in_one_process_each_render_from_their_own_catalogue() -> None:
    child = _child()
    listed = _parent(child, LISTED, surface="mcp")
    renamed = _parent(child, RENAMED, surface="v2")

    first, second = await asyncio.gather(_call(listed), _call(renamed))
    again = await _call(listed)

    assert _text(first) == (
        f"{DIGEST}\n\nNext: rank(frame_ref={FRAME_JSON}, "
        'rank_by=["financingProvider"], limit=10) · also: compare, filter'
    )
    assert _text(second) == (
        f"{DIGEST}\n\nNext: top_n(frame_ref={FRAME_JSON}, "
        'rank_by=["financingProvider"], limit=10) · also: filter'
    )
    assert _text(again) == _text(first)
    for result in (first, second):
        assert _carried(result) == {"org.one.dfo/other": 1}


async def test_a_call_failing_the_parents_schema_is_named() -> None:
    strict = {
        **LISTED,
        "rank": Operation(
            name="rank",
            schema={"type": "object", "properties": {"rank_by": {"type": "string"}}},
        ),
    }

    result = await _call(_parent(_child(), strict))

    assert _text(result) == f"{DIGEST}\n\nNext: compare, rank, filter"


async def test_the_line_logs_its_surface_and_the_order_it_offers(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def jev(request: httpx2.Request) -> httpx2.Response:
        questions = json.loads(request.content)["questions"]
        scores = {"filter": 0.9, "rank": 0.4, "compare": 0.1}
        return httpx2.Response(
            200, json={"answers": {verb: {"noul": scores[verb]} for verb in questions}}
        )

    _asking_jev(monkeypatch, httpx2.MockTransport(jev))
    with caplog.at_level(logging.INFO, logger=next_moves.logger.name):
        result = await _call(_parent(_child(), RENAMED, surface="v2"), goal="top donors")

    assert _text(result).endswith(
        f'Next: filter · top_n(frame_ref={FRAME_JSON}, rank_by=["financingProvider"], limit=10)'
    )
    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    fields = getattr(record, JSON_FIELDS)
    assert (fields["tool"], fields["surface"], fields["tier"]) == ("frame", "v2", 2)
    assert (fields["offered"], fields["scores"]) == (["filter", "top_n"], [0.9, 0.4])


def _asking_jev(monkeypatch: pytest.MonkeyPatch, transport: httpx2.MockTransport) -> None:
    client = httpx2.AsyncClient(transport=transport)

    async def shared() -> httpx2.AsyncClient:
        return client

    monkeypatch.setattr(next_moves, "_shared_client", shared)
    monkeypatch.setattr(next_moves, "jev_settings", lambda: JevSettings(dfo_jev_api_key="k"))


class _Deadline(Middleware):
    """Runs each call under `deadline`, as the combined server's outermost middleware
    does (`data_mcp.deadline.use_call_budget`)."""

    def __init__(self, deadline: CallDeadline) -> None:
        self.deadline = deadline

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        with use_call_deadline(self.deadline):
            return await call_next(context)


async def test_the_line_waits_within_the_calls_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    deadline = CallDeadline.after(42.0)
    seen: list[CallDeadline | None] = []
    started = next_line.start_next_line

    async def recording(*args: Any, deadline: CallDeadline | None, **kwargs: Any) -> Any:
        seen.append(deadline)
        return await started(*args, deadline=deadline, **kwargs)

    monkeypatch.setattr(next_line, "start_next_line", recording)
    await _call(_parent(_child(), LISTED, outer=_Deadline(deadline)), goal="top donors")

    assert seen == [deadline]


async def test_a_call_cancelled_while_the_line_waits_for_jev_ends_the_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    asked = asyncio.Event()

    async def never(request: httpx2.Request) -> httpx2.Response:
        asked.set()
        await asyncio.Event().wait()
        raise AssertionError("the exchange is cancelled before it answers")

    _asking_jev(monkeypatch, httpx2.MockTransport(never))
    parent = _parent(_child(), LISTED)
    with caplog.at_level(logging.INFO, logger=next_moves.logger.name):
        async with Client(parent) as client:
            call = asyncio.ensure_future(client.call_tool("frame", {"goal": "top donors"}))
            await asyncio.wait_for(asked.wait(), timeout=5)
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
            for _ in range(100):
                if [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]:
                    break
                await asyncio.sleep(0.01)

    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    assert getattr(record, JSON_FIELDS)["fallback"] == "abandoned"
    assert not next_moves._exchanges


@pytest.mark.parametrize(
    ("surface", "named"), [("mcp", {}), ("v2", {"surface": "v2"})], ids=["mcp", "v2"]
)
async def test_moves_that_do_not_parse_leave_the_digest_and_log_one_warning(
    surface: str, named: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    """The warning names the parent, except on `/mcp/`, as the parent's other lines do."""
    with caplog.at_level(logging.WARNING, logger=next_line.logger.name):
        result = await _call(_parent(_child({"moves": "rank"}), LISTED, surface=surface))

    assert _text(result) == DIGEST
    assert _carried(result) == {"org.one.dfo/other": 1}
    [warning] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_FAILED]
    assert getattr(warning, JSON_FIELDS) == {"tool": "frame", **named, "error": "ValidationError"}


async def test_a_refusal_carrying_moves_gets_no_line_and_loses_them() -> None:
    result = await _call(_parent(_child(error=True), LISTED))

    assert result.is_error
    assert _text(result) == DIGEST
    assert _carried(result) == {"org.one.dfo/other": 1}


async def test_only_a_call_entering_a_mounted_child_takes_its_moves_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child called through the parent's mount hands its moves over before it returns,
    and Jev reads the digest it hands over. A child a parent's own tool calls, as
    `run_steps` calls its steps, finds no taker, so it starts no line of that call."""
    sent: list[str] = []

    def jev(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append(body["state"]["frame_digest"])
        return httpx2.Response(
            200, json={"answers": {verb: {"noul": 0.5} for verb in body["questions"]}}
        )

    _asking_jev(monkeypatch, httpx2.MockTransport(jev))
    takers: list[bool] = []
    child = FastMCP("child")

    @child.tool
    async def frame(goal: str | None = None) -> ToolResult:
        carried = {MOVES_META_KEY: {**MOVES, "digest": "label-free"}}
        taker = moves_taker()
        takers.append(taker is not None and taker.asks_jev)
        if taker is not None:
            await taker.take(carried)
            # The exchange started before the child returns.
            assert next_moves._exchanges
        return ToolResult(content=DIGEST, meta=carried)

    parent = _parent(child, LISTED)

    @parent.tool
    async def own(goal: str | None = None) -> ToolResult:
        await child.call_tool("frame", {})
        return ToolResult(content="Ran one step.")

    async with Client(parent) as client:
        mounted = await client.call_tool("frame", {"goal": "top donors"})
        await client.call_tool("own", {"goal": "top donors"})

    assert takers == [True, False]
    assert sent == ["label-free"]
    assert _text(mounted).startswith(f"{DIGEST}\n\nNext: ")


class _Reading:
    """A `Projecting` offer whose read waits for `release`: Jev's moves are the moves by
    name, and the line's are the complete rank as `top_n` once the read ends."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.read: asyncio.Task[Any] | None = None

    async def offer(self, carried: FrameMoves) -> Projecting:
        named = [Move(move.verb) for move in carried.offered()]

        async def projected() -> list[Move]:
            await self.release.wait()
            return [Move("rank", {"by": "donor"}, name="top_n"), *named[1:]]

        self.read = asyncio.create_task(projected())
        return Projecting(asked=named, projected=self.read)


@pytest.mark.parametrize("error", [False, True], ids=["answers", "errs"])
async def test_a_reading_offer_starts_its_read_before_the_child_returns(error: bool) -> None:
    """With `take_early`, a child hands its moves over before it returns though no goal
    asks Jev, so the offer's read runs while the child finishes. The line offers what
    the read projects; a call that errs stops the read."""
    reading = _Reading()
    child = FastMCP("child")

    @child.tool
    async def frame() -> ToolResult:
        carried = {MOVES_META_KEY: {**MOVES, "digest": "label-free"}}
        taker = moves_taker()
        assert taker is not None and not taker.asks_jev and taker.take_early
        await taker.take(carried)
        assert reading.read is not None and not reading.read.done()
        if not error:
            reading.release.set()
        return ToolResult(content=DIGEST, meta=carried, is_error=error)

    parent = FastMCP("parent")
    parent.mount(child)
    parent.add_middleware(NextLine(surface="v2", offer=reading.offer, take_early=True))
    result = await _call(parent)

    assert reading.read is not None
    if error:
        assert result.is_error
        assert reading.read.cancelled()
    else:
        assert _text(result) == (f'{DIGEST}\n\nNext: top_n(by="donor") · also: compare, filter')


async def test_the_listed_catalogue_is_each_tool_as_the_parent_lists_it() -> None:
    parent = FastMCP("parent")
    parent.mount(_child())

    def public(tool: Any) -> Any:
        return tool.model_copy(update={"parameters": {"type": "object", "title": tool.name}})

    catalogue = listed_catalogue(parent, public=public)

    assert await catalogue() == {
        "frame": Operation(name="frame", schema={"type": "object", "title": "frame"})
    }
