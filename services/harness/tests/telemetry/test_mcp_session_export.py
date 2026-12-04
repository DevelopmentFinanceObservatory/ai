"""The Langfuse session of a harness turn, and each call's input and output, on
the spans its MCP calls open.

The real Langfuse SDK, tracer provider, span filter, composed harness app and
the harness's own call paths (`McpExecutor` and the surface `build_studio_surface`
builds), which call the child servers in process, run; only the Langfuse server
is fake (`fake_langfuse`). An outside client reaches the combined `/mcp/` mount
over `httpx2.ASGITransport`.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
from collections.abc import AsyncIterator, Callable
from typing import Any, cast

import httpx2
import pytest
from common.mcp_telemetry import OBSERVATION_INPUT, OBSERVATION_OUTPUT
from common.telemetry import (
    SESSION_META_KEY,
    flush_telemetry,
    turn_segment,
)
from fastapi import FastAPI
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from harness.agents import build_studio_surface
from harness.mcp_client import McpExecutor
from harness.server import create_app
from harness.settings import COMBINED_MCP_MOUNT_PATH, Settings
from langfuse import Langfuse
from mcp.shared._httpx_utils import McpHttpClientFactory
from opentelemetry.proto.trace.v1.trace_pb2 import Span
from planner.workflow import ToolId
from starlette.types import ASGIApp, Receive, Scope, Send

from .conftest import FakeLangfuse

TOKEN = "test-token"
CONVERSATION = "conv-session-1"
TURN = "tr_mcp_session_01"
_SERVER_KIND = Span.SpanKind.SPAN_KIND_SERVER


def _attribute(span: Span, key: str) -> str | int | float | bool | None:
    for attribute in span.attributes:
        if attribute.key == key:
            return getattr(attribute.value, attribute.value.WhichOneof("value"))
    return None


def _in_a_fresh_context(app: ASGIApp) -> ASGIApp:
    """`app`, each request run on a task with an empty context.

    `httpx2.ASGITransport` runs the app in the client's own context, so the
    server would see the turn's OpenTelemetry context and Langfuse attributes
    that a server in its own process never does. An empty context leaves
    `_meta` and the trace headers as the only way the turn reaches the server."""

    async def isolated(scope: Scope, receive: Receive, send: Send) -> None:
        await asyncio.create_task(app(scope, receive, send), context=contextvars.Context())

    return isolated


def _asgi_transport(app: FastAPI, path: str) -> StreamableHttpTransport:
    """A streamable-HTTP transport to `path` on `app`, in process, carrying the
    bearer."""

    def factory(**kwargs: Any) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=_in_a_fresh_context(app)),
            base_url="http://testserver",
            **kwargs,
        )

    return StreamableHttpTransport(
        f"http://127.0.0.1{path}",
        auth=TOKEN,
        httpx_client_factory=cast(McpHttpClientFactory, factory),
    )


def _tool_call_spans(fake: FakeLangfuse, tool: str) -> list[Span]:
    """The SERVER spans exported for `tools/call` of `tool`."""
    return [
        span
        for span in fake.spans()
        if span.kind == _SERVER_KIND and _attribute(span, "gen_ai.tool.name") == tool
    ]


@pytest.fixture
async def composed_app(
    fake_langfuse: FakeLangfuse,
    running_lifespan: Callable[[FastAPI], Any],
    pg_database_url: str,
) -> AsyncIterator[FastAPI]:
    """The composed harness app with its lifespan running, which starts the child
    servers the harness's own calls reach."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    async with running_lifespan(app):
        yield app


# One call per harness client path: `McpExecutor` reaches presentation-mcp
# (`describe_frame`), the Studio surface reaches data-mcp (`sources`) and
# analysis-mcp (`filter`). Each is answered without a backend, by a refusal or
# a catalogue read.
CALLED_TOOLS = ("describe_frame", "sources", "filter")
ABSENT_FRAME = {"spec_id": "absent", "content_version": "absent"}


async def _call_through_the_harness_clients(app: FastAPI) -> None:
    settings = Settings(mcp_api_token=TOKEN)
    surface = build_studio_surface(settings=settings)
    executor = McpExecutor(settings=settings)
    frame_ref = ABSENT_FRAME
    await executor(tool="describe_frame", args={"frame_ref": frame_ref})
    await surface.call_tool(tool=ToolId(server="data-mcp", name="sources"), arguments={})
    await surface.call_tool(
        tool=ToolId(server="analysis-mcp", name="filter"), arguments={"frame_ref": frame_ref}
    )


async def test_a_turns_mcp_server_spans_carry_the_session_and_trace_name_its_segment_does(
    composed_app: FastAPI, fake_langfuse: FakeLangfuse
) -> None:
    with turn_segment(TURN, session_id=CONVERSATION):
        await _call_through_the_harness_clients(composed_app)
    await flush_telemetry()

    (turn,) = [span for span in fake_langfuse.spans() if span.name == "turn.segment"]
    turn_session = _attribute(turn, "session.id")
    assert turn_session is not None
    assert _attribute(turn, "langfuse.trace.name") == "turn"
    for tool in CALLED_TOOLS:
        # Control: the call's server span exists, once, in the turn's trace.
        (span,) = _tool_call_spans(fake_langfuse, tool)
        assert span.trace_id == turn.trace_id, tool
        span_session = _attribute(span, "session.id")
        assert span_session == turn_session, tool
        assert _attribute(span, "langfuse.trace.name") == _attribute(turn, "langfuse.trace.name")


async def test_every_span_a_turns_mcp_calls_export_reaches_the_segment(
    composed_app: FastAPI, fake_langfuse: FakeLangfuse
) -> None:
    """Each exported span's parent is on the wire, up to the `turn.segment`,
    the one root. The child's `tools/call` span takes as its parent the harness
    span the call runs under, which is exported too, since the child's span would
    otherwise hang off a parent Langfuse never receives. The test uses a trace of
    its own, so no span a sibling test left behind on `TURN`'s trace is read."""
    with turn_segment("tr_mcp_session_chain", session_id=CONVERSATION):
        await _call_through_the_harness_clients(composed_app)
    await flush_telemetry()

    trace_id = bytes.fromhex(Langfuse.create_trace_id(seed="tr_mcp_session_chain"))
    spans = [span for span in fake_langfuse.spans() if span.trace_id == trace_id]
    by_id = {span.span_id: span for span in spans}
    (segment,) = [span for span in spans if span.name == "turn.segment"]
    # Control: every tool's server span is among them.
    for tool in CALLED_TOOLS:
        assert len(_tool_call_spans(fake_langfuse, tool)) == 1, tool
    for span in spans:
        chain, node = [span.name], span
        while node.span_id != segment.span_id:
            assert node.parent_span_id in by_id, chain
            node = by_id[node.parent_span_id]
            chain.append(node.name)


async def test_an_mcp_call_outside_a_turn_has_no_session_on_its_server_span(
    composed_app: FastAPI, fake_langfuse: FakeLangfuse
) -> None:
    await _call_through_the_harness_clients(composed_app)
    await flush_telemetry()

    for tool in CALLED_TOOLS:
        (span,) = _tool_call_spans(fake_langfuse, tool)
        span_session = _attribute(span, "session.id")
        assert span_session is None, tool


async def test_a_harness_mcp_call_records_its_arguments_and_result_on_its_server_span(
    composed_app: FastAPI, fake_langfuse: FakeLangfuse
) -> None:
    await _call_through_the_harness_clients(composed_app)
    await flush_telemetry()

    outputs: dict[str, str] = {}
    for tool in CALLED_TOOLS:
        (span,) = _tool_call_spans(fake_langfuse, tool)
        output = _attribute(span, OBSERVATION_OUTPUT)
        assert isinstance(output, str), tool
        assert output, tool
        outputs[tool] = output
    (filter_span,) = _tool_call_spans(fake_langfuse, "filter")
    filter_input = _attribute(filter_span, OBSERVATION_INPUT)
    assert isinstance(filter_input, str)
    assert json.loads(filter_input) == {"frame_ref": ABSENT_FRAME}


async def test_a_call_through_the_public_combined_mount_has_no_session_input_or_output(
    composed_app: FastAPI, fake_langfuse: FakeLangfuse
) -> None:
    """An outside client cannot set a session in `_meta` on the combined `/mcp/`
    mount, and its arguments and result stay off the span."""
    async with Client(_asgi_transport(composed_app, f"{COMBINED_MCP_MOUNT_PATH}/")) as client:
        await client.call_tool(
            "describe",
            {"ref": "not a dcid"},
            meta={SESSION_META_KEY: "forged"},
            raise_on_error=False,
        )
    await flush_telemetry()

    spans = _tool_call_spans(fake_langfuse, "describe")
    assert spans
    for span in spans:
        span_session = _attribute(span, "session.id")
        assert span_session is None
        assert _attribute(span, OBSERVATION_INPUT) is None
        assert _attribute(span, OBSERVATION_OUTPUT) is None
