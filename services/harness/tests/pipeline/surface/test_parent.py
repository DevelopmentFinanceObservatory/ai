"""Studio's tool surface, `ParentSurface`, on the child servers in process."""

from __future__ import annotations

import asyncio
import contextlib
import ssl
from collections.abc import Callable, Sequence
from typing import Any, override

import harness.pipeline.surface.parent as parent_surface_module
import harness.pipeline.surface.tool_surface as surface_module
import mcp.types as mt
import pytest
from analysis_mcp import server as analysis_server
from common.mcp.meta_keys import DIGEST_LISTS_META_KEY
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
from harness.agents.host.surface import build_studio_surface, child_executor, digest_lists_meta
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
from harness.server import create_app
from harness.settings import Settings
from mcp import MCPError
from mcp.types import INTERNAL_ERROR
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind
from testkit.clock import until

from ...support.version_frames import AID_FRAME, recorded_version_frames

_TOKEN = "test-token"
_TURN = "tr_" + "3" * 16
_CONVERSATION = "user-1/conv-parity"
_ROLLING_ANCHOR = "rak_" + "a" * 32


class _Sent(Middleware):
    """Records each call a child is sent, outermost on the child."""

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


async def test_one_turn_sends_each_child_its_call_for_its_caller_and_turn(
    running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=_TOKEN))
    sent = _Sent()

    async with (
        running_lifespan(app),
        recorded_version_frames(live_refresh_principal="refresh"),
    ):
        calls = [
            (
                "aggregate",
                {
                    "frame_ref": AID_FRAME,
                    "aggregation": "sum",
                    "group_by": ["financingRecipient", "time_period"],
                },
            ),
            ("rank", {"frame_ref": AID_FRAME}),
            ("get_data", {}),
        ]
        current_conversation_id.set(_CONVERSATION)
        current_turn_id.set(_TURN)
        surface = build_studio_surface(settings=Settings(mcp_api_token=_TOKEN))
        servers = (data_server.mcp, analysis_server.mcp)
        for server in servers:
            server.middleware.insert(0, sent)
        try:
            answered = [
                await surface.call_tool(op=op, arguments=arguments) for op, arguments in calls
            ]
            with pytest.raises(ToolSurfaceUnavailableError) as unknown:
                await surface.call_tool(op="forecast", arguments={})
        finally:
            for server in servers:
                server.middleware.remove(sent)

    caller = conversation_caller(_CONVERSATION)
    assert [call[0] for call in sent.calls] == ["aggregate", "rank", "get_data"]
    assert {call[2:] for call in sent.calls} == {(caller, _TURN, HARNESS_MCP_CLIENT)}
    # Counts mode still prints the figures of a versioned calculation.
    assert sent.lists == [digest_lists_meta()[DIGEST_LISTS_META_KEY]] * len(sent.calls)
    aggregated, invalid_rank, unsent = answered
    assert not aggregated.is_error, aggregated
    figures = [line for line in aggregated.text.splitlines() if line.startswith("  - ")]
    assert [line.partition(":")[0] for line in figures] == ["  - Ghana", "  - Kenya"]
    assert all("latest US$" in line for line in figures)
    assert invalid_rank.is_error
    assert unsent.is_error and unsent.structured_content is not None
    assert unsent.structured_content["code"] == "request_invalid"
    assert not unknown.value.retryable


async def test_a_get_data_past_its_deadline_is_cancelled() -> None:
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

    # The default is far past the op's deadline, which ends the call.
    surface = ParentSurface(
        servers=(data,),
        executor=child_executor,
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
    """`Task.cancelling` still counts a cancel the caller's task handled earlier."""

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
        return await ParentSurface(servers=(analysis,), executor=child_executor).call_tool(
            op="aggregate", arguments={}
        )

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await asyncio.create_task(step())

    # The MCP client raises the same for this fault, with no cause.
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
    """A permanent fault in the child stays there: the call is raised from the server's answer."""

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
    surface = ParentSurface(servers=(analysis,), executor=child_executor)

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
            servers=(analysis,), executor=child_executor, caller=unreadable
        ).call_tool(op="aggregate", arguments={})

    assert isinstance(raised.value.__cause__, RuntimeError)
    assert outcomes == ["transport_failed"]
    assert ran == []


async def test_a_cancelled_caller_cancels_its_call(monkeypatch: pytest.MonkeyPatch) -> None:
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
        ParentSurface(servers=(analysis,), executor=child_executor).call_tool(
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
        (CallerTurn(None, _TURN, "mcp"), (None, _TURN, "mcp")),
        (
            CallerTurn(conversation_caller(_CONVERSATION), _TURN, "mcp"),
            (conversation_caller(_CONVERSATION), _TURN, None),
        ),
    ],
    ids=["shared-work", "caller"],
)
async def test_a_call_names_its_caller_turn_and_shared_surface(
    caller: CallerTurn, named: tuple[str | None, str | None, str | None]
) -> None:
    """Shared work names no caller. A surface beside a caller counts for nothing."""
    analysis = FastMCP(name="analysis-mcp")

    @analysis.tool(name="aggregate")
    async def aggregate() -> dict[str, str | None]:
        return {
            "caller": current_caller(),
            "turn": current_turn(),
            "surface": current_shared_surface(),
        }

    result = await ParentSurface(
        servers=(analysis,), executor=child_executor, caller=lambda: caller
    ).call_tool(op="aggregate", arguments={})

    assert result.structured_content == dict(zip(("caller", "turn", "surface"), named, strict=True))


async def test_a_call_naming_another_surface_inside_shared_work_is_refused() -> None:
    analysis = FastMCP(name="analysis-mcp")
    called: list[str] = []

    @analysis.tool(name="aggregate")
    async def aggregate() -> str:
        called.append("aggregate")
        return "ok"

    surface = ParentSurface(
        servers=(analysis,),
        executor=child_executor,
        caller=lambda: CallerTurn(None, None, "mcp"),
    )

    async def call() -> Any:
        return await surface.call_tool(op="aggregate", arguments={})

    with pytest.raises(ValueError, match="mcp"):
        await asyncio.create_task(call(), context=shared_work_context(surface="studio"))

    assert called == []


class _Listings(Middleware):
    """Counts the listings a child is asked for, and keeps each waiting while `hold` is set."""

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
    server = FastMCP(name=name)
    for tool in tools:
        _probe_tool(server, tool, ran=ran)
    return server


def _probe_tool(server: FastMCP, tool: str, *, ran: list[str]) -> None:
    def answer() -> dict[str, str]:
        ran.append(f"{server.name}.{tool}")
        return {"server": server.name, "tool": tool}

    server.tool(answer, name=tool)


def _outcomes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, object]]:
    outcomes: list[tuple[object, object]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: outcomes.append((metadata["tool"], metadata["outcome"])),
    )
    return outcomes


async def test_a_call_reaches_the_child_that_lists_its_op() -> None:
    ran: list[str] = []
    surface = ParentSurface(
        servers=(
            _probe("data-mcp", "get_data", ran=ran),
            _probe("analysis-mcp", "aggregate", ran=ran),
        ),
        executor=child_executor,
    )

    fetched = await surface.call_tool(op="get_data", arguments={})
    summed = await surface.call_tool(op="aggregate", arguments={})

    assert fetched.structured_content == {"server": "data-mcp", "tool": "get_data"}
    assert summed.structured_content == {"server": "analysis-mcp", "tool": "aggregate"}
    assert ran == ["data-mcp.get_data", "analysis-mcp.aggregate"]


class _Answers(Middleware):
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
    children = (data_server.mcp, analysis_server.mcp)
    answers = [_Answers(child.name) for child in children]
    for child, answer in zip(children, answers, strict=True):
        child.middleware.insert(0, answer)
    try:
        result = await ParentSurface(servers=children, executor=child_executor).call_tool(
            op=op, arguments={}
        )
    finally:
        for child, answer in zip(children, answers, strict=True):
            child.middleware.remove(answer)

    assert result.structured_content == {"server": server, "tool": op}


async def test_calls_route_by_the_latest_listing_and_list_only_when_none_is_held() -> None:
    """`list_tools` replaces the routes, so a tool removed since routes nowhere."""
    ran: list[str] = []
    data = _probe("data-mcp", "get_data", ran=ran)
    listings = _Listings()
    data.add_middleware(listings)
    surface = ParentSurface(servers=(data,), executor=child_executor)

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
    """No single server: none lists the op, or two do."""
    ran: list[str] = []
    surface = ParentSurface(
        servers=tuple(_probe(name, *tools, ran=ran) for name, tools in servers),
        executor=child_executor,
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
    ran: list[str] = []
    data = _probe("data-mcp", "get_data", ran=ran)
    data.add_middleware(_ListingFails(fault))
    outcomes = _outcomes(monkeypatch)

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await ParentSurface(servers=(data,), executor=child_executor).call_tool(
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
            servers=(data,), executor=child_executor, list_timeout_s=0.05
        ).call_tool(op="get_data", arguments={})

    assert raised.value.retryable
    assert outcomes == [("get_data", "timeout")]
    assert ran == []


async def test_any_other_fault_of_the_routing_listing_is_recorded_and_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`retryable_failure` decides whether the fault is retryable."""
    ran: list[str] = []

    def unreadable(server: str, tool: object) -> ToolSchema:
        raise ValueError("a schema the surface cannot read")

    monkeypatch.setattr(parent_surface_module, "tool_schema", unreadable)
    outcomes = _outcomes(monkeypatch)

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await ParentSurface(
            servers=(_probe("data-mcp", "get_data", ran=ran),), executor=child_executor
        ).call_tool(op="get_data", arguments={})

    assert type(raised.value.__cause__) is ValueError
    assert raised.value.retryable
    assert outcomes == [("get_data", "transport_failed")]
    assert ran == []


async def test_a_cancel_while_the_call_is_routed_is_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[str] = []
    data = _probe("data-mcp", "get_data", ran=ran)
    listings = _Listings()
    listings.hold = asyncio.Event()
    data.add_middleware(listings)
    outcomes = _outcomes(monkeypatch)
    step = asyncio.create_task(
        ParentSurface(servers=(data,), executor=child_executor).call_tool(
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
    """The child's middleware writes on a SERVER span, so the harness span stays as written."""
    analysis = FastMCP(name="analysis-mcp")
    analysis.add_middleware(LangfuseToolIoMiddleware())

    @analysis.tool(name="aggregate")
    async def aggregate(frame_ref: str) -> ToolResult:
        return ToolResult(content=f"summed {frame_ref}")

    surface = ParentSurface(
        servers=(analysis,), executor=child_executor, caller=current_caller_turn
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
