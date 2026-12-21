"""`harness.public_mcp.server.next_line`: the public parent renders the `Next:` line of the moves a
child's
result carries in `_meta`, as its offer projects them, within the call's deadline."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any, override

import httpx2
import pytest
from common.mcp.meta_keys import MOVES_META_KEY
from common.moves import jev as jev_
from common.moves.jev import JevSettings
from common.moves.rules import NEXT_LINE_LOG, FrameMoves, Move, moves_taker
from common.service.call_limit import CallDeadline, use_call_deadline
from common.service.logging import JSON_FIELDS
from fastmcp import Client, FastMCP
from fastmcp.client.client import CallToolResult
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult
from harness.public_mcp.server import next_line
from harness.public_mcp.server.next_line import NEXT_LINE_FAILED, NextLine, Offer, Projecting
from mcp import types as mt
from testkit.stub_transport import StubTransport

FRAME = {
    "spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
    "content_version": "cv_f4a81c22d9075e3ba61c2ee98f83b405",
}
FRAME_JSON = json.dumps(FRAME, separators=(",", ":"))
RANK = {"frame_ref": FRAME, "rank_by": ["financingProvider"], "limit": 10}
# The `_meta` entry a child writes (`common.moves.rules.moves_meta`): one complete rank and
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


async def _as_carried(carried: FrameMoves) -> Sequence[Move]:
    """Each move offered as the child names it."""
    return carried.offered()


async def _renamed(carried: FrameMoves) -> Sequence[Move]:
    """`rank` offered as `top_n`, `filter` as itself, and `compare` left out."""
    names = {"rank": "top_n", "filter": "filter"}
    return [
        Move(move.verb, move.arguments, name=names[move.verb])
        for move in carried.offered()
        if move.verb in names
    ]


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
    child: FastMCP, offer: Offer = _as_carried, *, outer: Middleware | None = None
) -> FastMCP:
    parent = FastMCP("parent")
    parent.mount(child)
    if outer is not None:
        parent.add_middleware(outer)
    parent.add_middleware(NextLine(offer=offer))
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


async def test_the_line_offers_the_moves_its_offer_projects_and_drops_them_from_meta() -> None:
    result = await _call(_parent(_child(), _renamed))

    assert _text(result) == (
        f"{DIGEST}\n\nNext: top_n(frame_ref={FRAME_JSON}, "
        'rank_by=["financingProvider"], limit=10) · also: filter'
    )
    assert _carried(result) == {"org.one.dfo/other": 1}


async def test_the_line_follows_jevs_order_and_logs_the_mcp_fields(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def jev(request: httpx2.Request) -> httpx2.Response:
        questions = json.loads(request.content)["questions"]
        scores = {"filter": 0.9, "rank": 0.4, "compare": 0.1}
        return httpx2.Response(
            200, json={"answers": {verb: {"noul": scores[verb]} for verb in questions}}
        )

    _asking_jev(monkeypatch, StubTransport(jev, apis=None))
    with caplog.at_level(logging.INFO, logger=jev_.logger.name):
        result = await _call(_parent(_child(), _renamed), goal="top donors")

    assert _text(result).endswith(
        f'Next: filter · top_n(frame_ref={FRAME_JSON}, rank_by=["financingProvider"], limit=10)'
    )
    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    fields = getattr(record, JSON_FIELDS)
    assert (fields["tool"], fields["tier"], fields["top_score"]) == ("frame", 2, 0.9)
    assert not {"surface", "offered", "scores"} & fields.keys()


def _asking_jev(monkeypatch: pytest.MonkeyPatch, transport: httpx2.MockTransport) -> None:
    client = httpx2.AsyncClient(transport=transport)

    async def shared() -> httpx2.AsyncClient:
        return client

    monkeypatch.setattr(jev_, "_shared_client", shared)
    jev_.jev_settings.set(JevSettings(dfo_jev_api_key="k"))


class _Deadline(Middleware):
    """Runs each call under `deadline`, as the combined server's outermost middleware
    does (`data_mcp.upstream.deadline.use_call_budget`)."""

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
    await _call(_parent(_child(), outer=_Deadline(deadline)), goal="top donors")

    assert seen == [deadline]


async def test_a_call_cancelled_while_the_line_waits_for_jev_ends_the_line(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    asked = asyncio.Event()

    async def never(request: httpx2.Request) -> httpx2.Response:
        asked.set()
        await asyncio.Event().wait()
        raise AssertionError("the exchange is cancelled before it answers")

    _asking_jev(monkeypatch, StubTransport(never, apis=None))
    parent = _parent(_child())
    with caplog.at_level(logging.INFO, logger=jev_.logger.name):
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
    assert not jev_._exchanges


async def test_moves_that_do_not_parse_leave_the_digest_and_log_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=next_line.logger.name):
        result = await _call(_parent(_child({"moves": "rank"})))

    assert _text(result) == DIGEST
    assert _carried(result) == {"org.one.dfo/other": 1}
    [warning] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_FAILED]
    assert getattr(warning, JSON_FIELDS) == {"tool": "frame", "error": "ValidationError"}


async def test_a_refusal_carrying_moves_gets_no_line_and_loses_them() -> None:
    result = await _call(_parent(_child(error=True)))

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

    _asking_jev(monkeypatch, StubTransport(jev, apis=None))
    takers: list[bool] = []
    child = FastMCP("child")

    @child.tool
    async def frame(goal: str | None = None) -> ToolResult:
        carried = {MOVES_META_KEY: {**MOVES, "digest": "label-free"}}
        taker = moves_taker()
        takers.append(taker is not None)
        if taker is not None:
            await taker.take(carried)
            # The exchange started before the child returns.
            assert jev_._exchanges
        return ToolResult(content=DIGEST, meta=carried)

    parent = _parent(child)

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
    """A child hands its moves over before it returns though no goal asks Jev, so the
    offer's read runs while the child finishes. The line offers what
    the read projects; a call that errs stops the read."""
    reading = _Reading()
    child = FastMCP("child")

    @child.tool
    async def frame() -> ToolResult:
        carried = {MOVES_META_KEY: {**MOVES, "digest": "label-free"}}
        taker = moves_taker()
        assert taker is not None
        await taker.take(carried)
        assert reading.read is not None and not reading.read.done()
        if not error:
            reading.release.set()
        return ToolResult(content=DIGEST, meta=carried, is_error=error)

    parent = FastMCP("parent")
    parent.mount(child)
    parent.add_middleware(NextLine(offer=reading.offer))
    result = await _call(parent)

    assert reading.read is not None
    if error:
        assert result.is_error
        assert reading.read.cancelled()
    else:
        assert _text(result) == (f'{DIGEST}\n\nNext: top_n(by="donor") · also: compare, filter')
