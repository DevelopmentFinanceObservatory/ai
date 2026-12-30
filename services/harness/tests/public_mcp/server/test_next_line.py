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
from common.moves.rules import NEXT_LINE_LOG, FrameMoves, Move
from common.service.call_limit import CallDeadline, use_call_deadline
from common.service.logging import JSON_FIELDS
from fastmcp import Client, FastMCP
from fastmcp.client.client import CallToolResult
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools.base import ToolResult
from harness.public_mcp.server import next_line
from harness.public_mcp.server.next_line import NEXT_LINE_FAILED, NextLine, Offer
from mcp import types as mt
from testkit.stub_transport import StubTransport

FRAME = {
    "spec_id": "spec_9f2e41a7c03b58d2a4c1f6b2e8d35790",
    "content_version": "cv_f4a81c22d9075e3ba61c2ee98f83b405",
}
# The `_meta` entry a child writes (`common.moves.rules.moves_meta`).
MOVES = {
    "frame_ref": FRAME,
    "moves": [{"op": "filter"}, {"op": "write_component"}],
}
DIGEST = "Retrieved ODA from 30 donors to Kenya, 2015-2022."


async def _as_carried(carried: FrameMoves) -> Sequence[Move]:
    """Each move offered as the child names it."""
    return carried.offered()


async def _renamed(carried: FrameMoves) -> Sequence[Move]:
    """`filter` offered as itself and `write_component` as `chart`."""
    names = {"filter": "filter", "write_component": "chart"}
    return [Move(move.verb, name=names[move.verb]) for move in carried.offered()]


async def _filter_alone(carried: FrameMoves) -> Sequence[Move]:
    """`filter` offered, and every other move left out."""
    return [move for move in carried.offered() if move.verb == "filter"]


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


@pytest.mark.parametrize(
    ("offer", "line"),
    [(_renamed, "Next: filter, chart"), (_filter_alone, "Next: filter")],
    ids=["renamed", "one-left-out"],
)
async def test_the_line_offers_the_moves_its_offer_projects_and_drops_them_from_meta(
    offer: Offer, line: str
) -> None:
    result = await _call(_parent(_child(), offer))

    assert _text(result) == f"{DIGEST}\n\n{line}"
    assert _carried(result) == {"org.one.dfo/other": 1}


async def test_the_line_follows_jevs_order_and_logs_the_mcp_fields(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def jev(request: httpx2.Request) -> httpx2.Response:
        questions = json.loads(request.content)["questions"]
        scores = {"filter": 0.4, "write_component": 0.9}
        return httpx2.Response(
            200, json={"answers": {verb: {"noul": scores[verb]} for verb in questions}}
        )

    _asking_jev(monkeypatch, StubTransport(jev, apis=None))
    with caplog.at_level(logging.INFO, logger=jev_.logger.name):
        result = await _call(_parent(_child(), _renamed), goal="top donors")

    assert _text(result) == f"{DIGEST}\n\nNext: chart, filter"
    [record] = [r for r in caplog.records if r.getMessage() == NEXT_LINE_LOG]
    fields = getattr(record, JSON_FIELDS)
    assert (fields["tool"], fields["tier"], fields["top_score"]) == ("frame", 2, 0.9)
    assert not {"surface", "offered", "scores"} & fields.keys()


@pytest.mark.parametrize(
    ("digest", "read"),
    [({}, DIGEST), ({"digest": "label-free"}, "label-free")],
    ids=["the-results-text", "the-digest-carried"],
)
async def test_jev_reads_the_digest_carried_beside_the_moves_else_the_results_text(
    monkeypatch: pytest.MonkeyPatch, digest: dict[str, str], read: str
) -> None:
    sent: list[str] = []

    def jev(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        sent.append(body["state"]["frame_digest"])
        return httpx2.Response(
            200, json={"answers": {verb: {"noul": 0.5} for verb in body["questions"]}}
        )

    _asking_jev(monkeypatch, StubTransport(jev, apis=None))
    result = await _call(_parent(_child({**MOVES, **digest})), goal="top donors")

    assert sent == [read]
    assert _text(result) == f"{DIGEST}\n\nNext: filter, write_component"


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
