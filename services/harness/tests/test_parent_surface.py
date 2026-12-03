"""Studio's tool surface answers the same on both transports.

`harness.agents.build_studio_surface` builds `compiler.surface.McpSurface` over the
loopback mounts, or `compiler.parent_surface.ParentSurface` on the child servers in
process, by `Settings.studio_tool_transport`. One scripted turn's calls run on each,
against the composed app's real mounts and the fixture frames, and each child is
sent the same arguments for the same caller and turn and answers the same.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import ssl
from collections.abc import Callable
from contextlib import AsyncExitStack
from typing import Any, cast, override

import compiler.surface as surface_module
import httpx2
import mcp.types as mt
import pytest
from analysis_mcp import server as analysis_server
from analysis_mcp.fixtures import seed_fixture_store
from common.caller import (
    conversation_caller,
    current_caller,
    current_mcp_client,
    current_shared_surface,
    current_turn,
)
from common.materialisation import get_store as get_frame_store
from common.mcp_telemetry import OBSERVATION_INPUT, OBSERVATION_OUTPUT, LangfuseToolIoMiddleware
from common.refusal import REFUSAL_META_KEY
from common.supplied_call import HARNESS_MCP_CLIENT
from compiler.caller_clients import CallerTurn
from compiler.parent_surface import ParentSurface
from compiler.surface import McpSurface, ToolCallResult, ToolSurfaceUnavailableError, transient
from data_mcp import server as data_server
from fastmcp import FastMCP
from fastmcp.client.transports import http as fastmcp_http
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from harness.agents import build_studio_surface
from harness.conversation import current_conversation_id, current_turn_id
from harness.public_mcp.ops import ChildExecutor, vouched_executor
from harness.server import create_app
from harness.settings import ANALYSIS_MCP_MOUNT_PATH, DATA_MCP_MOUNT_PATH, Settings
from mcp import MCPError
from mcp.types import INTERNAL_ERROR
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind
from planner.workflow import ToolId
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.types import ASGIApp, Receive, Scope, Send

_TOKEN = "test-token"
_TURN = "tr_" + "3" * 16
_CONVERSATION = "user-1/conv-parity"
_ROLLING_ANCHOR = "rak_" + "a" * 32
_SERVER_INFO = "io.modelcontextprotocol/serverInfo"


class _Sent(Middleware):
    """Records each call a child is sent, outermost on the child: its tool, its
    arguments, the caller and turn it runs for, and the client it names."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], str | None, str | None, str | None]] = []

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
        return await call_next(context)


def _isolated(app: ASGIApp) -> ASGIApp:
    """`app`, each request run on a task with an empty context, as a server in its own
    process sees it, so a loopback call carries only what its request carries."""

    async def isolated(scope: Scope, receive: Receive, send: Send) -> None:
        async def serve() -> None:
            await app(scope, receive, send)

        await asyncio.create_task(serve(), context=contextvars.Context())

    return isolated


def _routed_into(
    app: ASGIApp, *, raise_app_exceptions: bool = True
) -> Callable[..., httpx2.AsyncClient]:
    """fastmcp's default httpx factory, routed into `app` in process. Without
    `raise_app_exceptions`, an exception that escapes `app` is answered as a server
    answers it, a 500, where `httpx2.ASGITransport` would raise it in the client."""

    def factory(
        headers: dict[str, str] | None = None,
        timeout: httpx2.Timeout | None = None,
        auth: httpx2.Auth | None = None,
    ) -> httpx2.AsyncClient:
        kwargs: dict[str, Any] = {"headers": headers, "auth": auth}
        if timeout is not None:
            kwargs["timeout"] = timeout
        transport = httpx2.ASGITransport(
            app=_isolated(app), raise_app_exceptions=raise_app_exceptions
        )
        return httpx2.AsyncClient(transport=transport, **kwargs)

    return factory


def _as_tool_answers(result: ToolCallResult) -> ToolCallResult:
    """`result` without the `serverInfo` entry the MCP transport adds to every
    result's `_meta`, which no reader in the harness reads: what the tool answered."""
    meta = {key: value for key, value in (result.meta or {}).items() if key != _SERVER_INFO}
    return result.model_copy(update={"meta": meta or None})


def _script(frames: Any) -> list[tuple[ToolId, dict[str, Any]]]:
    """One turn's calls: two verbs a plan runs, a rolling verb with the vouched
    arguments `/mcp` refuses, arguments a schema refuses, and a verb analysis-mcp
    does not register."""
    growth = {
        "frame_ref": frames.time_series_with_gap,
        "window_start": "2015",
        "window_end": "2020",
    }
    return [
        (
            ToolId(server="analysis-mcp", name="aggregate"),
            {"frame_ref": frames.plain_single_unit, "aggregation": "sum", "group_by": ["reporter"]},
        ),
        (ToolId(server="analysis-mcp", name="growth"), growth),
        (
            ToolId(server="analysis-mcp", name="growth"),
            {
                **growth,
                "rolling": {
                    "window_end": {"anchor": "latest", "offset": 0, "rule": "half1"},
                    "population": [{"spec_id": frames.time_series_with_gap["spec_id"]}],
                },
                "anchor_key": _ROLLING_ANCHOR,
            },
        ),
        (ToolId(server="analysis-mcp", name="rank"), {"frame_ref": frames.plain_single_unit}),
        (ToolId(server="data-mcp", name="get_data"), {}),
        (ToolId(server="analysis-mcp", name="forecast"), {}),
    ]


async def test_one_turn_sends_and_answers_the_same_on_both_transports(
    monkeypatch: pytest.MonkeyPatch, running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=_TOKEN))
    monkeypatch.setattr(fastmcp_http, "create_mcp_http_client", _routed_into(app))
    settings = Settings(
        mcp_api_token=_TOKEN,
        data_mcp_url=f"http://127.0.0.1{DATA_MCP_MOUNT_PATH}/mcp",
        analysis_mcp_url=f"http://127.0.0.1{ANALYSIS_MCP_MOUNT_PATH}/mcp",
    )
    sent = {"loopback": _Sent(), "in_process": _Sent()}
    answered: dict[str, list[ToolCallResult]] = {}

    async with running_lifespan(app):
        frames = await seed_fixture_store(get_frame_store())
        current_conversation_id.set(_CONVERSATION)
        current_turn_id.set(_TURN)
        for transport, recorder in sent.items():
            surface = build_studio_surface(
                settings=settings.model_copy(update={"studio_tool_transport": transport})
            )
            assert isinstance(surface, McpSurface if transport == "loopback" else ParentSurface)
            servers = (data_server.mcp, analysis_server.mcp)
            for server in servers:
                server.middleware.insert(0, recorder)
            try:
                answered[transport] = [
                    await surface.call_tool(tool=tool, arguments=arguments)
                    for tool, arguments in _script(frames)
                ]
            finally:
                for server in servers:
                    server.middleware.remove(recorder)
                await surface.aclose()

    caller = conversation_caller(_CONVERSATION)
    assert [call[0] for call in sent["loopback"].calls] == [
        "aggregate",
        "growth",
        "growth",
        "rank",
        "get_data",
        "forecast",
    ]
    assert {call[2:] for call in sent["loopback"].calls} == {(caller, _TURN, HARNESS_MCP_CLIENT)}
    assert sent["in_process"].calls == sent["loopback"].calls
    assert answered["in_process"] == [_as_tool_answers(result) for result in answered["loopback"]]
    # The script reaches a computed frame; the rolling call passes the child's schema
    # and refuses on its anchor, which no record holds; and the schema's own refusal
    # is fastmcp's error result, which carries no envelope. analysis-mcp answers the
    # verb it does not register with the verbs it does.
    aggregated, _, rolling, _, unsent, unknown = answered["loopback"]
    assert not aggregated.is_error
    assert rolling.is_error
    assert (rolling.meta or {})[REFUSAL_META_KEY] == {
        **cast("dict[str, object]", (rolling.meta or {})[REFUSAL_META_KEY]),
        "code": "rolling_anchor_unresolved",
    }
    assert unsent.is_error and unsent.structured_content is None
    assert unknown.is_error
    verbs = [tool.name for tool in await analysis_server.mcp.list_tools(run_middleware=False)]
    assert verbs
    assert all(verb in unknown.text for verb in verbs)


@pytest.mark.parametrize("transport", ["loopback", "in_process"])
async def test_a_get_data_past_its_deadline_is_cancelled_on_both_transports(
    transport: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Over loopback the client abandons the request at its deadline and the server
    cancels the tool; in process the surface cancels the call. Neither runs on."""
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

    tool = ToolId(server="data-mcp", name="get_data")
    deadlines = {tool: 0.2}
    async with AsyncExitStack() as stack:
        surface: McpSurface | ParentSurface
        if transport == "loopback":
            mounted = data.http_app(path="/mcp")
            monkeypatch.setattr(
                fastmcp_http,
                "create_mcp_http_client",
                _routed_into(Starlette(routes=[Mount("/data", app=mounted)])),
            )
            await stack.enter_async_context(mounted.lifespan(mounted))
            surface = McpSurface(
                sources={"data-mcp": "http://127.0.0.1/data/mcp"}, call_timeouts=deadlines
            )
            # `httpx2.ASGITransport` asserts, as the held client closes, on the
            # response the cancelled tool never finished; a socket has no such check.
            stack.push_async_callback(_closed_past_the_abandoned_response, surface)
        else:
            surface = ParentSurface(
                servers=(data,), executor=vouched_executor, call_timeouts=deadlines
            )

        with pytest.raises(ToolSurfaceUnavailableError) as raised:
            await surface.call_tool(tool=tool, arguments={})
        assert raised.value.retryable
        await _until(lambda: bool(ended))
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
    raises a retryable `ToolSurfaceUnavailableError`, as the same fault fails a
    loopback call. Only the surface's own deadline records a timeout. A cancel the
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
            tool=ToolId(server="analysis-mcp", name="aggregate"), arguments={}
        )

    with pytest.raises(ToolSurfaceUnavailableError) as raised:
        await asyncio.create_task(step())

    # What the MCP client raises over loopback for the same fault, the server's
    # answer, with no cause (`test_a_child_fault_fails_the_same_on_both_surfaces`).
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
async def test_a_child_fault_fails_the_same_on_both_surfaces(
    fault: BaseException, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fault raised in a child's middleware fails a call the same on `McpSurface`
    over loopback and on `ParentSurface` in process: the class raised and its text,
    which names the server by its mount's URL, whether it is retryable and
    transient, the error it was raised from, and the outcome recorded. A permanent fault in the child stays in the child: the call is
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
    tool = ToolId(server="analysis-mcp", name="aggregate")
    outcomes: list[object] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: outcomes.append(metadata["outcome"]),
    )
    mounted = analysis.http_app(path="/mcp")
    monkeypatch.setattr(
        fastmcp_http,
        "create_mcp_http_client",
        _routed_into(
            Starlette(routes=[Mount("/analysis", app=mounted)]), raise_app_exceptions=False
        ),
    )
    classified: dict[str, tuple[object, ...]] = {}
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(mounted.lifespan(mounted))
        sources = {"analysis-mcp": "http://127.0.0.1/analysis/mcp"}
        loopback = McpSurface(sources=sources)
        stack.push_async_callback(loopback.aclose)
        surfaces: dict[str, McpSurface | ParentSurface] = {
            "loopback": loopback,
            "in_process": ParentSurface(
                servers=(analysis,), executor=vouched_executor, labels=sources
            ),
        }
        for transport, surface in surfaces.items():
            outcomes.clear()
            with pytest.raises(ToolSurfaceUnavailableError) as raised:
                await surface.call_tool(tool=tool, arguments={})
            cause = raised.value.__cause__
            classified[transport] = (
                type(raised.value),
                str(raised.value),
                raised.value.retryable,
                transient(raised.value),
                type(cause),
                str(cause),
                getattr(getattr(cause, "error", None), "code", None),
                tuple(outcomes),
            )

    assert classified["in_process"] == classified["loopback"]
    kind, _text, retryable, is_transient, cause = classified["loopback"][:5]
    assert (kind, retryable, is_transient, cause) == (
        ToolSurfaceUnavailableError,
        True,
        True,
        MCPError,
    )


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
        ).call_tool(tool=ToolId(server="analysis-mcp", name="aggregate"), arguments={})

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
            tool=ToolId(server="analysis-mcp", name="aggregate"), arguments={}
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
    """The child sees the caller, turn and shared surface the loopback headers would
    name: shared work, which names no caller, serves its surface, and a surface
    beside a caller counts for nothing (`compiler.caller_clients.caller_transport`)."""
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
    ).call_tool(tool=ToolId(server="analysis-mcp", name="aggregate"), arguments={})

    assert result.structured_content == dict(zip(("caller", "turn", "surface"), named, strict=True))


async def test_a_public_executor_makes_no_harness_call() -> None:
    """`raw_call` marks its call as the harness's own (`common.supplied_call`), so an
    executor built for outside callers refuses it before any child runs."""
    with pytest.raises(ValueError):
        await ChildExecutor(servers=(data_server.mcp,)).raw_call("get_data", {})


async def _closed_past_the_abandoned_response(surface: McpSurface) -> None:
    with contextlib.suppress(AssertionError):
        await surface.aclose()


async def _until(condition: Callable[[], bool]) -> None:
    """Wait, a tick at a time for at most a second, until `condition` holds."""
    async with asyncio.timeout(1.0):
        while not condition():
            await asyncio.sleep(0.01)


async def test_an_in_process_call_records_its_io_on_its_own_span(
    exported_spans: InMemorySpanExporter,
) -> None:
    """The child's Langfuse middleware writes the call's arguments and result on a
    SERVER span the call opens, as fastmcp's HTTP seam opens one over loopback, and
    leaves the harness span the call runs under as the harness wrote it."""
    analysis = FastMCP(name="analysis-mcp")
    analysis.add_middleware(LangfuseToolIoMiddleware())

    @analysis.tool(name="aggregate")
    async def aggregate(frame_ref: str) -> ToolResult:
        return ToolResult(content=f"summed {frame_ref}")

    surface = ParentSurface(servers=(analysis,), executor=vouched_executor)
    with trace.get_tracer(__name__).start_as_current_span("step") as step:
        step.set_attribute(OBSERVATION_INPUT, "the step's input")
        await surface.call_tool(
            tool=ToolId(server="analysis-mcp", name="aggregate"), arguments={"frame_ref": "fr_1"}
        )
        step.set_attribute(OBSERVATION_OUTPUT, "the step's output")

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
