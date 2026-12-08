"""Studio's tool surface, `harness.pipeline.surface.parent.ParentSurface`, on the child
servers in process.

`harness.agents.host.surface.build_studio_surface` builds it over data-mcp and analysis-mcp. One
scripted turn's calls run on it against the composed app's real child servers and
the fixture frames, and the rest of the tests drive one probe child each: a call's
deadline, its faults, its cancel, the caller and turn it names, and its span.
"""

from __future__ import annotations

import asyncio
import contextlib
import ssl
from collections.abc import Callable, Sequence
from typing import Any, cast, override

import harness.pipeline.surface.parent as parent_surface_module
import harness.pipeline.surface.tool_surface as surface_module
import mcp.types as mt
import pytest
from analysis_mcp import server as analysis_server
from analysis_mcp.frames.seed import seed_fixture_store
from common.materialisation.stores.holder import get_store as get_frame_store
from common.mcp.meta_keys import DIGEST_LISTS_META_KEY, REFUSAL_META_KEY
from common.service.caller import (
    conversation_caller,
    current_caller,
    current_mcp_client,
    current_shared_surface,
    current_turn,
)
from common.service.supplied_call import HARNESS_MCP_CLIENT
from common.telemetry.mcp_middleware import (
    OBSERVATION_INPUT,
    OBSERVATION_OUTPUT,
    LangfuseToolIoMiddleware,
    call_meta,
)
from data_mcp import server as data_server
from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import Tool, ToolResult
from harness.agents.host.surface import build_studio_surface, digest_lists_meta
from harness.pipeline.surface.capabilities import call_timeouts
from harness.pipeline.surface.context import (
    current_caller_turn,
    current_conversation_id,
    current_turn_id,
    shared_work_context,
)
from harness.pipeline.surface.parent import CallDeadlines, CallerTurn, ParentSurface
from harness.pipeline.surface.tool_surface import (
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
    transient,
)
from harness.pipeline.surface.vouched import vouched_executor
from harness.server import create_app
from harness.settings import Settings
from mcp import MCPError
from mcp.types import INTERNAL_ERROR
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind
from testkit.clock import until

_TOKEN = "test-token"
_TURN = "tr_" + "3" * 16
_CONVERSATION = "user-1/conv-parity"
_ROLLING_ANCHOR = "rak_" + "a" * 32


class _Sent(Middleware):
    """Records each call a child is sent, outermost on the child: its tool, its
    arguments, the caller and turn it runs for, and the client it names, and apart the
    digest lists its request asks for."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], str | None, str | None, str | None]] = []
        self.lists: list[object] = []

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        message = context.message
        self.calls.append(
            (
                message.name,
                dict(message.arguments or {}),
                current_caller(),
                current_turn(),
                current_mcp_client(),
            )
        )
        self.lists.append((call_meta() or {}).get(DIGEST_LISTS_META_KEY))
        return await call_next(context)


def _script(frames: Any) -> list[tuple[str, dict[str, Any]]]:
    """One turn's calls: two verbs a plan runs, a rolling verb with the vouched
    arguments `/mcp` refuses, and arguments a schema refuses."""
    growth = {
        "frame_ref": frames.time_series_with_gap,
        "window_start": "2015",
        "window_end": "2020",
    }
    return [
        (
            "aggregate",
            {"frame_ref": frames.plain_single_unit, "aggregation": "sum", "group_by": ["reporter"]},
        ),
        ("growth", growth),
        (
            "growth",
            {
                **growth,
                "rolling": {
                    "window_end": {"anchor": "latest", "offset": 0, "rule": "half1"},
                    "population": [{"spec_id": frames.time_series_with_gap["spec_id"]}],
                },
                "anchor_key": _ROLLING_ANCHOR,
            },
        ),
        ("rank", {"frame_ref": frames.plain_single_unit}),
        ("get_data", {}),
    ]


async def test_one_turn_sends_each_child_its_call_for_its_caller_and_turn(
    running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=_TOKEN))
    sent = _Sent()

    async with running_lifespan(app):
        frames = await seed_fixture_store(get_frame_store())
        current_conversation_id.set(_CONVERSATION)
        current_turn_id.set(_TURN)
        surface = build_studio_surface(settings=Settings(mcp_api_token=_TOKEN))
        servers = (data_server.mcp, analysis_server.mcp)
        for server in servers:
            server.middleware.insert(0, sent)
        try:
            answered = [
                await surface.call_tool(op=op, arguments=arguments)
                for op, arguments in _script(frames)
            ]
            with pytest.raises(ToolSurfaceUnavailableError) as unknown:
                await surface.call_tool(op="forecast", arguments={})
        finally:
            for server in servers:
                server.middleware.remove(sent)

    caller = conversation_caller(_CONVERSATION)
    assert [call[0] for call in sent.calls] == ["aggregate", "growth", "growth", "rank", "get_data"]
    assert {call[2:] for call in sent.calls} == {(caller, _TURN, HARNESS_MCP_CLIENT)}
    # Each call asks for its digest's lists as counts, so the sum prints no group lines.
    assert sent.lists == [digest_lists_meta()[DIGEST_LISTS_META_KEY]] * len(sent.calls)
    # The script reaches a computed frame; the rolling call passes the child's schema
    # and refuses on its anchor, which no record holds; and the schema's own refusal
    # is fastmcp's error result, which carries no envelope. A verb no child lists is
    # refused for good before any child is called.
    aggregated, _, rolling, _, unsent = answered
    assert not aggregated.is_error
    assert not any(line.startswith("  ") for line in aggregated.text.splitlines())
    assert rolling.is_error
    assert (rolling.meta or {})[REFUSAL_META_KEY] == {
        **cast("dict[str, object]", (rolling.meta or {})[REFUSAL_META_KEY]),
        "code": "rolling_anchor_unresolved",
    }
    assert unsent.is_error and unsent.structured_content is None
    assert not unknown.value.retryable


async def test_a_get_data_past_its_deadline_is_cancelled() -> None:
    """The surface cancels the call at its deadline, and the tool does not run on."""
    started, released = asyncio.Event(), asyncio.Event()
    ended: list[str] = []
    data = FastMCP(name="data-mcp")

    @data.tool(name="get_data")
    async def get_data() -> ToolResult:
        started.set()
        try:
            await released.wait()
        except asyncio.CancelledError:
            ended.append("cancelled")
            raise
        ended.append("finished")
        return ToolResult(content="done")

    # Keyed by op. The default is far past the op's own deadline, which ends the call.
    surface = ParentSurface(
        servers=(data,),
        executor=vouched_executor,
        call_timeouts={"get_data": 0.2},
        default_call_timeout_s=10.0,
    )
    loop = asyncio.get_running_loop()
    began = loop.time()

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await surface.call_tool(op="get_data", arguments={})
    assert raised.value.retryable
    assert loop.time() - began < 5.0
    await until(lambda: bool(ended), timeout=1.0)
    released.set()
    await asyncio.sleep(0.05)

    assert started.is_set()
    assert ended == ["cancelled"]


@pytest.mark.parametrize("fault", [TimeoutError, asyncio.CancelledError])
@pytest.mark.parametrize("earlier_cancel", [False, True], ids=["fresh", "after-a-handled-cancel"])
async def test_a_fault_the_call_raises_is_a_failed_call(
    fault: type[BaseException], earlier_cancel: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `TimeoutError` raised inside the call before its deadline, or a cancel the
    child raises with its caller not cancelled, records the call as failed and
    raises a retryable `ToolSurfaceUnavailableError`. Only the surface's own
    deadline records a timeout. A cancel the
    caller's task handled before the call, still counted by `Task.cancelling`, does
    not make the child's cancel the caller's."""

    class _Raises(Middleware):
        @override
        async def on_call_tool(
            self,
            context: MiddlewareContext[mt.CallToolRequestParams],
            call_next: CallNext[mt.CallToolRequestParams, ToolResult],
        ) -> ToolResult:
            raise fault

    analysis = FastMCP(name="analysis-mcp")

    @analysis.tool(name="aggregate")
    async def aggregate() -> ToolResult:
        return ToolResult(content="done")

    analysis.add_middleware(_Raises())
    outcomes: list[object] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: outcomes.append(metadata["outcome"]),
    )

    async def step() -> ToolCallResult:
        if earlier_cancel:
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.sleep(0)
            assert task.cancelling() == 1
        return await ParentSurface(servers=(analysis,), executor=vouched_executor).call_tool(
            op="aggregate", arguments={}
        )

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await asyncio.create_task(step())

    # What the MCP client raises for the same fault, the server's answer, with no
    # cause (`test_a_child_fault_fails_the_call_from_the_servers_answer`).
    assert type(raised.value.__cause__) is MCPError
    assert raised.value.__cause__.error.code == INTERNAL_ERROR
    assert raised.value.retryable
    assert outcomes == ["transport_failed"]


@pytest.mark.parametrize(
    "fault",
    [
        RuntimeError("the child's middleware failed"),
        TimeoutError("an upstream read timed out"),
        ssl.SSLCertVerificationError("certificate verify failed"),
        MCPError(code=-32021, message="the child's code"),
        asyncio.CancelledError(),
    ],
    ids=["runtime-error", "timeout-error", "permanent-fault", "mcp-error", "cancels-itself"],
)
async def test_a_child_fault_fails_the_call_from_the_servers_answer(
    fault: BaseException, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fault raised in a child's middleware fails the call retryable and
    transient, raised from the error an MCP server answers with, and recorded as a
    failed call. A permanent fault in the child stays in the child: the call is
    raised from the server's answer, which carries none."""

    class _Raises(Middleware):
        @override
        async def on_call_tool(
            self,
            context: MiddlewareContext[mt.CallToolRequestParams],
            call_next: CallNext[mt.CallToolRequestParams, ToolResult],
        ) -> ToolResult:
            raise fault

    analysis = FastMCP(name="analysis-mcp")

    @analysis.tool(name="aggregate")
    async def aggregate() -> ToolResult:
        return ToolResult(content="done")

    analysis.add_middleware(_Raises())
    outcomes: list[object] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: outcomes.append(metadata["outcome"]),
    )
    surface = ParentSurface(servers=(analysis,), executor=vouched_executor)

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await surface.call_tool(op="aggregate", arguments={})

    cause = raised.value.__cause__
    assert raised.value.retryable
    assert transient(raised.value)
    assert type(cause) is MCPError
    assert cause.__cause__ is None
    assert outcomes == ["transport_failed"]


async def test_a_caller_that_cannot_be_named_fails_before_the_child_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure reading the caller is a failed call, raised before any child runs."""
    analysis = FastMCP(name="analysis-mcp")
    ran: list[str] = []

    @analysis.tool(name="aggregate")
    async def aggregate() -> ToolResult:
        ran.append("aggregate")
        return ToolResult(content="done")

    def unreadable() -> CallerTurn:
        raise RuntimeError("no conversation")

    outcomes: list[object] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: outcomes.append(metadata["outcome"]),
    )

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await ParentSurface(
            servers=(analysis,), executor=vouched_executor, caller=unreadable
        ).call_tool(op="aggregate", arguments={})

    assert isinstance(raised.value.__cause__, RuntimeError)
    assert outcomes == ["transport_failed"]
    assert ran == []


async def test_a_cancelled_caller_cancels_its_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancel of the task that awaits the call reaches it as a cancel, recorded as
    one, and cancels the child's tool."""
    started = asyncio.Event()
    ended: list[str] = []
    analysis = FastMCP(name="analysis-mcp")

    @analysis.tool(name="aggregate")
    async def aggregate() -> ToolResult:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            ended.append("cancelled")
            raise
        return ToolResult(content="done")

    outcomes: list[object] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: outcomes.append(metadata["outcome"]),
    )
    step = asyncio.create_task(
        ParentSurface(servers=(analysis,), executor=vouched_executor).call_tool(
            op="aggregate", arguments={}
        )
    )
    await started.wait()
    step.cancel()

    with pytest.raises(asyncio.CancelledError):
        await step
    assert ended == ["cancelled"]
    assert outcomes == ["cancelled"]


@pytest.mark.parametrize(
    ("caller", "named"),
    [
        (CallerTurn(None, _TURN, "website"), (None, _TURN, "website")),
        (
            CallerTurn(conversation_caller(_CONVERSATION), _TURN, "website"),
            (conversation_caller(_CONVERSATION), _TURN, None),
        ),
    ],
    ids=["shared-work", "caller"],
)
async def test_a_call_names_its_caller_turn_and_shared_surface(
    caller: CallerTurn, named: tuple[str | None, str | None, str | None]
) -> None:
    """The child sees the call's caller, turn and shared surface: shared work, which
    names no caller, serves its surface, and a surface beside a caller counts for
    nothing (`harness.pipeline.surface.parent._call_context`)."""
    analysis = FastMCP(name="analysis-mcp")

    @analysis.tool(name="aggregate")
    async def aggregate() -> dict[str, str | None]:
        return {
            "caller": current_caller(),
            "turn": current_turn(),
            "surface": current_shared_surface(),
        }

    result = await ParentSurface(
        servers=(analysis,), executor=vouched_executor, caller=lambda: caller
    ).call_tool(op="aggregate", arguments={})

    assert result.structured_content == dict(zip(("caller", "turn", "surface"), named, strict=True))


async def test_a_call_naming_another_surface_inside_shared_work_is_refused() -> None:
    """Shared work serves one surface, so a call inside it that names another reaches
    no child and raises as a fault of this process, which no retry mends: it would be
    logged under a surface it does not serve."""
    analysis = FastMCP(name="analysis-mcp")
    called: list[str] = []

    @analysis.tool(name="aggregate")
    async def aggregate() -> str:
        called.append("aggregate")
        return "ok"

    surface = ParentSurface(
        servers=(analysis,),
        executor=vouched_executor,
        caller=lambda: CallerTurn(None, None, "website"),
    )

    async def call() -> Any:
        return await surface.call_tool(op="aggregate", arguments={})

    with pytest.raises(ValueError, match="website"):
        await asyncio.create_task(call(), context=shared_work_context(surface="studio"))

    assert called == []


class _Listings(Middleware):
    """Counts the listings a child is asked for, and holds each one while `hold` is
    set."""

    def __init__(self) -> None:
        self.count = 0
        self.hold: asyncio.Event | None = None
        self.started = asyncio.Event()

    @override
    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        self.count += 1
        self.started.set()
        if self.hold is not None:
            await self.hold.wait()
        return await call_next(context)


def _probe(name: str, *tools: str, ran: list[str]) -> FastMCP:
    """A child named `name` serving `tools`, each answering as `_probe_tool`'s do."""
    server = FastMCP(name=name)
    for tool in tools:
        _probe_tool(server, tool, ran=ran)
    return server


def _probe_tool(server: FastMCP, tool: str, *, ran: list[str]) -> None:
    """Add `tool` to `server`, answering with its server and tool and noting the
    call in `ran`."""

    def answer() -> dict[str, str]:
        ran.append(f"{server.name}.{tool}")
        return {"server": server.name, "tool": tool}

    server.tool(answer, name=tool)


def _outcomes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, object]]:
    """The `(tool, outcome)` of each `dfo.tool_result` observation recorded from now."""
    outcomes: list[tuple[object, object]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: outcomes.append((metadata["tool"], metadata["outcome"])),
    )
    return outcomes


async def test_a_call_reaches_the_child_that_lists_its_op() -> None:
    """A call is routed by its op's name to the child whose listing serves it."""
    ran: list[str] = []
    surface = ParentSurface(
        servers=(
            _probe("data-mcp", "get_data", ran=ran),
            _probe("analysis-mcp", "aggregate", ran=ran),
        ),
        executor=vouched_executor,
    )

    fetched = await surface.call_tool(op="get_data", arguments={})
    summed = await surface.call_tool(op="aggregate", arguments={})

    assert fetched.structured_content == {"server": "data-mcp", "tool": "get_data"}
    assert summed.structured_content == {"server": "analysis-mcp", "tool": "aggregate"}
    assert ran == ["data-mcp.get_data", "analysis-mcp.aggregate"]


class _Answers(Middleware):
    """Answers every call a child is sent with the child's name and the tool, so
    the child's own tool never runs."""

    def __init__(self, server: str) -> None:
        self.server = server

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        return ToolResult(structured_content={"server": self.server, "tool": context.message.name})


@pytest.mark.parametrize(
    ("op", "server"),
    [("get_skill", "data-mcp"), ("sources", "data-mcp"), ("aggregate", "analysis-mcp")],
)
async def test_the_real_children_route_each_op_to_the_server_that_serves_it(
    op: str, server: str
) -> None:
    """Over the real data-mcp and analysis-mcp servers, an op the orchestrator and
    planner call by name alone reaches the child that serves it."""
    children = (data_server.mcp, analysis_server.mcp)
    answers = [_Answers(child.name) for child in children]
    for child, answer in zip(children, answers, strict=True):
        child.middleware.insert(0, answer)
    try:
        result = await ParentSurface(servers=children, executor=vouched_executor).call_tool(
            op=op, arguments={}
        )
    finally:
        for child, answer in zip(children, answers, strict=True):
            child.middleware.remove(answer)

    assert result.structured_content == {"server": server, "tool": op}


async def test_calls_route_by_the_latest_listing_and_list_only_when_none_is_held() -> None:
    """The first call lists the children and later calls reuse that listing, so a
    tool added since is not routed until `list_tools` lists again, which replaces
    the routes: a tool removed since routes nowhere."""
    ran: list[str] = []
    data = _probe("data-mcp", "get_data", ran=ran)
    listings = _Listings()
    data.add_middleware(listings)
    surface = ParentSurface(servers=(data,), executor=vouched_executor)

    await surface.call_tool(op="get_data", arguments={})
    await surface.call_tool(op="get_data", arguments={})
    assert listings.count == 1

    _probe_tool(data, "late", ran=ran)
    with pytest.raises(ToolSurfaceUnavailableError) as unrouted:
        await surface.call_tool(op="late", arguments={})
    assert not unrouted.value.retryable
    assert listings.count == 1

    await surface.list_tools()
    answered = await surface.call_tool(op="late", arguments={})

    assert answered.structured_content == {"server": "data-mcp", "tool": "late"}
    assert listings.count == 2

    data.disable(names={"get_data"}, components={"tool"})
    await surface.list_tools()
    with pytest.raises(ToolSurfaceUnavailableError) as removed:
        await surface.call_tool(op="get_data", arguments={})

    assert not removed.value.retryable
    assert ran == ["data-mcp.get_data", "data-mcp.get_data", "data-mcp.late"]


@pytest.mark.parametrize(
    "servers",
    [
        (("data-mcp", ("get_data",)), ("analysis-mcp", ("aggregate",))),
        (("data-mcp", ("get_data", "forecast")), ("analysis-mcp", ("forecast", "aggregate"))),
    ],
    ids=["no-child-lists-it", "two-children-list-it"],
)
async def test_an_op_with_no_single_server_is_refused_before_any_child_runs(
    monkeypatch: pytest.MonkeyPatch, servers: tuple[tuple[str, tuple[str, ...]], ...]
) -> None:
    """An op no child lists, or one two children list, raises a final
    `ToolSurfaceUnavailableError` recorded `unrouted_op`, and no child is called.
    Every op one child lists still routes."""
    ran: list[str] = []
    surface = ParentSurface(
        servers=tuple(_probe(name, *tools, ran=ran) for name, tools in servers),
        executor=vouched_executor,
    )
    outcomes = _outcomes(monkeypatch)

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await surface.call_tool(op="forecast", arguments={})

    assert not raised.value.retryable
    assert outcomes == [("forecast", "unrouted_op")]
    assert ran == []

    fetched = await surface.call_tool(op="get_data", arguments={})
    summed = await surface.call_tool(op="aggregate", arguments={})

    assert fetched.structured_content == {"server": "data-mcp", "tool": "get_data"}
    assert summed.structured_content == {"server": "analysis-mcp", "tool": "aggregate"}


class _ListingFails(Middleware):
    """Fails every listing of the child it is added to with `fault`."""

    def __init__(self, fault: BaseException) -> None:
        self.fault = fault

    @override
    async def on_list_tools(
        self,
        context: MiddlewareContext[mt.ListToolsRequest],
        call_next: CallNext[mt.ListToolsRequest, Sequence[Tool]],
    ) -> Sequence[Tool]:
        raise self.fault


@pytest.mark.parametrize(
    ("fault", "retryable"),
    [
        (ConnectionRefusedError("refused"), True),
        (ssl.SSLCertVerificationError("certificate verify failed"), False),
    ],
    ids=["retryable", "final"],
)
async def test_a_listing_that_fails_fails_the_call_as_the_listing_failed(
    monkeypatch: pytest.MonkeyPatch, fault: BaseException, retryable: bool
) -> None:
    """A call whose routing listing fails raises, retryable exactly when the
    listing's fault is, and is recorded `transport_failed` under its op."""
    ran: list[str] = []
    data = _probe("data-mcp", "get_data", ran=ran)
    data.add_middleware(_ListingFails(fault))
    outcomes = _outcomes(monkeypatch)

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await ParentSurface(servers=(data,), executor=vouched_executor).call_tool(
            op="get_data", arguments={}
        )

    assert raised.value.retryable is retryable
    assert outcomes == [("get_data", "transport_failed")]
    assert ran == []


async def test_a_listing_past_its_deadline_is_recorded_as_a_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[str] = []
    data = _probe("data-mcp", "get_data", ran=ran)
    listings = _Listings()
    listings.hold = asyncio.Event()
    data.add_middleware(listings)
    outcomes = _outcomes(monkeypatch)

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await ParentSurface(
            servers=(data,), executor=vouched_executor, list_timeout_s=0.05
        ).call_tool(op="get_data", arguments={})

    assert raised.value.retryable
    assert outcomes == [("get_data", "timeout")]
    assert ran == []


async def test_any_other_fault_of_the_routing_listing_is_recorded_and_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fault reading the listing outside a server's own read is recorded as one
    failed call and raised as a `ToolSurfaceUnavailableError` from that fault,
    retryable as `retryable_failure` reads it."""
    ran: list[str] = []

    def unreadable(server: str, tool: object) -> ToolSchema:
        raise ValueError("a schema the surface cannot read")

    monkeypatch.setattr(parent_surface_module, "tool_schema", unreadable)
    outcomes = _outcomes(monkeypatch)

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await ParentSurface(
            servers=(_probe("data-mcp", "get_data", ran=ran),), executor=vouched_executor
        ).call_tool(op="get_data", arguments={})

    assert type(raised.value.__cause__) is ValueError
    assert raised.value.retryable
    assert outcomes == [("get_data", "transport_failed")]
    assert ran == []


async def test_a_cancel_while_the_call_is_routed_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel that lands while the surface lists its children to route a call
    records the call as cancelled, and no child runs."""
    ran: list[str] = []
    data = _probe("data-mcp", "get_data", ran=ran)
    listings = _Listings()
    listings.hold = asyncio.Event()
    data.add_middleware(listings)
    outcomes = _outcomes(monkeypatch)
    step = asyncio.create_task(
        ParentSurface(servers=(data,), executor=vouched_executor).call_tool(
            op="get_data", arguments={}
        )
    )
    await listings.started.wait()
    step.cancel()

    with pytest.raises(asyncio.CancelledError):
        await step
    assert outcomes == [("get_data", "cancelled")]
    assert ran == []


def test_the_call_deadlines_are_keyed_by_op() -> None:
    assert set(CallDeadlines().call_timeouts) == {tool.name for tool in call_timeouts()}


@pytest.mark.parametrize("shared", [False, True], ids=["caller", "shared-work"])
async def test_an_in_process_call_records_its_io_on_its_own_span(
    exported_spans: InMemorySpanExporter, shared: bool
) -> None:
    """The child's Langfuse middleware writes the call's arguments and result on a
    SERVER span the call opens, as fastmcp's HTTP seam opens one for a request, and
    leaves the harness span the call runs under as the harness wrote it. Inside shared
    work the call nests under the span the work opened, as Studio's surface names the
    shared caller (`current_caller_turn`)."""
    analysis = FastMCP(name="analysis-mcp")
    analysis.add_middleware(LangfuseToolIoMiddleware())

    @analysis.tool(name="aggregate")
    async def aggregate(frame_ref: str) -> ToolResult:
        return ToolResult(content=f"summed {frame_ref}")

    surface = ParentSurface(
        servers=(analysis,), executor=vouched_executor, caller=current_caller_turn
    )

    async def run() -> trace.Span:
        with trace.get_tracer(__name__).start_as_current_span("step") as step:
            step.set_attribute(OBSERVATION_INPUT, "the step's input")
            await surface.call_tool(op="aggregate", arguments={"frame_ref": "fr_1"})
            step.set_attribute(OBSERVATION_OUTPUT, "the step's output")
        return step

    step = await (
        asyncio.create_task(run(), context=shared_work_context(surface="studio"))
        if shared
        else run()
    )

    spans = {span.name: span for span in exported_spans.get_finished_spans()}
    call = spans["tools/call aggregate"]
    assert call.kind is SpanKind.SERVER
    assert call.parent is not None and call.parent.span_id == step.get_span_context().span_id
    assert (call.attributes or {})[OBSERVATION_INPUT] == '{"frame_ref": "fr_1"}'
    assert (call.attributes or {})[OBSERVATION_OUTPUT] == "summed fr_1"
    assert {
        key: value
        for key, value in (spans["step"].attributes or {}).items()
        if key in (OBSERVATION_INPUT, OBSERVATION_OUTPUT)
    } == {OBSERVATION_INPUT: "the step's input", OBSERVATION_OUTPUT: "the step's output"}
