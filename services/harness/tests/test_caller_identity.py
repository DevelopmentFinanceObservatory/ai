"""The caller reaches the child servers on both of the harness's call paths.

`harness.studio.clients.executor.McpExecutor` (the direct `get_data`) and the surface
`harness.agents.host.surface.build_studio_surface` builds (the executor's verbs) each call the
child servers in process, naming the current conversation and turn in the call's
context (`harness.pipeline.surface.parent.call_child`). The first two tests serve both
paths from probe servers (`harness.studio.clients.resolver._child_server` and the surface's
own servers).

The native turn test runs the composed app's real child servers with dfo-apis stubbed
behind each. It checks the HTTP caller and turn on the fetch, calculation, and chart writes.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from contextlib import AsyncExitStack
from typing import Any

import harness.pipeline.surface.tool_surface as surface_module
import httpx2
import pytest
from analysis_mcp.derive.sources import DerivedApis, derived_apis_holder
from common.apis.client import LiveApisClient
from common.service.caller import (
    CALLER_HEADER,
    CALLER_PRINCIPAL_HEADER,
    SURFACE_HEADER,
    TURN_HEADER,
    conversation_caller,
    current_caller,
)
from common.service.settings import Readers
from common.service.settings import readers as service_readers
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from harness.agents.host.surface import build_studio_surface, child_executor, studio_deadlines
from harness.pipeline.surface.context import (
    current_caller_turn,
    current_conversation_id,
    current_turn_id,
    shared_work_context,
)
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import current_spec_uses
from harness.server import create_app
from harness.settings import Settings
from harness.studio.clients import resolver
from harness.studio.clients.executor import McpExecutor
from presentation_mcp import server
from presentation_mcp.assembler.client import PlatformAssembler
from testkit.apis_clients import only_v2_apis_requests
from testkit.derives import APIS, recording
from testkit.stub_transport import StubTransport
from testkit.v2_contract import check_body, check_header, component

from .support.pipeline.version_results import version_facts, version_result
from .support.public_mcp.public_mcp_server import RECORDED_RELEASE
from .support.resolved_revision import resolved_revision
from .support.version_frames import AID_FRAME, recorded_version_frames

_SPEC_ID = "spec_" + "1" * 32
_VERSION = "cv_" + "1" * 32
_AGGREGATE = "aggregate"

# (tool, caller), one row per call the probes served.
type Seen = list[tuple[str, str | None]]


def _probes(seen: Seen) -> tuple[FastMCP, FastMCP]:
    data = FastMCP(name="data-mcp")
    analysis = FastMCP(name="analysis-mcp")

    @data.tool(name="get_data")
    async def get_data(spec_id: str) -> ToolResult:
        seen.append(("get_data", current_caller()))
        return ToolResult(
            content="fetched",
            structured_content=version_result(version_facts(dataset=spec_id, version=_VERSION)),
        )

    @analysis.tool(name="aggregate")
    async def aggregate() -> ToolResult:
        seen.append(("aggregate", current_caller()))
        return ToolResult(content="aggregated", structured_content={"ok": True})

    return data, analysis


async def _no_token() -> dict[str, str]:
    return {}


def _served_by(
    monkeypatch: pytest.MonkeyPatch, data: FastMCP, analysis: FastMCP
) -> tuple[McpExecutor, ParentSurface]:
    """The executor and the Studio surface, each calling `data` and `analysis` in
    place of the real child servers."""
    monkeypatch.setattr(resolver, "_child_server", lambda name: data)
    deadlines = studio_deadlines(settings=Settings())
    surface = ParentSurface(
        servers=(data, analysis),
        executor=child_executor,
        call_timeouts=deadlines.call_timeouts,
        caller=current_caller_turn,
    )
    return McpExecutor(settings=Settings()), surface


async def test_each_conversation_names_itself_on_every_call_on_both_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: Seen = []
    data, analysis = _probes(seen)
    executor, surface = _served_by(monkeypatch, data, analysis)

    async def _step() -> None:
        fetched = await executor(tool="get_data", args={"spec_id": _SPEC_ID})
        assert fetched["outcome"] == "ok"
        computed = await surface.call_tool(op=_AGGREGATE, arguments={})
        assert computed.is_error is False

    await _step()  # outside any conversation
    current_conversation_id.set("user-1/conv-a")
    await _step()
    await _step()
    current_conversation_id.set("user-1/conv-b")
    await _step()

    a = conversation_caller("user-1/conv-a")
    b = conversation_caller("user-1/conv-b")
    assert seen == [
        ("get_data", None),
        ("aggregate", None),
        ("get_data", a),
        ("aggregate", a),
        ("get_data", a),
        ("aggregate", a),
        ("get_data", b),
        ("aggregate", b),
    ]


async def test_each_call_on_both_paths_leaves_one_tool_result_and_a_fetch_names_its_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The direct `get_data` and a verb on the surface each add one
    `dfo.tool_result` observation naming what the call produced, and only
    the `get_data` tells the turn it fetched a spec."""
    data = FastMCP(name="data-mcp")
    analysis = FastMCP(name="analysis-mcp")

    @data.tool(name="get_data")
    async def get_data(spec_id: str) -> ToolResult:
        return ToolResult(
            content="fetched",
            structured_content=version_result(
                version_facts(dataset=spec_id, version=_VERSION, rows=16), stat_var_count=2
            ),
        )

    @analysis.tool(name="aggregate")
    async def aggregate() -> ToolResult:
        return ToolResult(
            content="aggregated",
            structured_content={
                "spec_id": "ops_1",
                "content_version": "ocv_1",
                "frame_content_version": "cv_2",
                "rows": 9,
                "stat_var_count": 1,
            },
        )

    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        surface_module,
        "record_event",
        lambda name, *, level, metadata: events.append((name, dict(metadata))),
    )
    uses: list[tuple[str, str]] = []
    executor, surface = _served_by(monkeypatch, data, analysis)

    token = current_spec_uses.set(lambda use, spec_id: uses.append((use, spec_id)))
    try:
        assert (await executor(tool="get_data", args={"spec_id": _SPEC_ID}))["outcome"] == "ok"
        assert (await surface.call_tool(op=_AGGREGATE, arguments={})).is_error is False
    finally:
        current_spec_uses.reset(token)

    assert events == [
        (
            "dfo.tool_result",
            {
                "tool": "get_data",
                "outcome": "ok",
                "spec_id": _SPEC_ID,
                "content_version": _VERSION,
                "stat_var_count": 2,
                "rows": 16,
            },
        ),
        (
            "dfo.tool_result",
            {
                "tool": "aggregate",
                "outcome": "ok",
                "spec_id": "ops_1",
                "content_version": "ocv_1",
                "frame_content_version": "cv_2",
                "stat_var_count": 1,
                "rows": 9,
            },
        ),
    ]
    assert uses == [("fetched", _SPEC_ID)]


_TOKEN = "test-token"
# The headers that name a dfo-apis call's caller, in the order a shared call's
# row lists them.
_IDENTITY = (CALLER_PRINCIPAL_HEADER, SURFACE_HEADER, CALLER_HEADER, TURN_HEADER)
_CALLER_PRINCIPAL = "caller-principal-secret"

_REFRESH = "caller-test-refresh"
_DATASET, _CV = AID_FRAME["spec_id"], AID_FRAME["content_version"]
_FACTS = f"/v2/datasets/{_DATASET}/versions/{_CV}"
_COMPONENTS = "/v2/components"
_CATALOGUE = "/internal/presentation/catalogue"


class _NativeApis:
    """Recorded inputs for the data and analysis children, and a native chart writer."""

    def __init__(self) -> None:
        self.mints: list[httpx2.Request] = []
        self.writes: list[httpx2.Request] = []
        self.drawings: dict[str, dict[str, Any]] = {}
        self.release = json.loads(RECORDED_RELEASE.read_bytes())
        self.facts = next(
            exchange["reply"]["body"]
            for exchange in recording("sources").exchanges
            if (exchange["method"], exchange["path"]) == ("GET", _FACTS)
        )

    def data(self, request: httpx2.Request) -> httpx2.Response:
        if (request.method, request.url.path) == ("POST", f"/v2/datasets/{_DATASET}/versions"):
            self.mints.append(request)
            return httpx2.Response(200, json=self.facts)
        assert (request.method, request.url.path) == (
            "GET",
            f"/internal/presentation/datasets/{_DATASET}/versions/{_CV}/reference",
        )
        assert request.headers["x-dfo-principal"] == _REFRESH
        assert dict(request.url.params) == {"expand": "timing"}
        return httpx2.Response(
            200,
            json={"dataset": _DATASET, "version": _CV, "timing": {"periods": [], "window": None}},
        )

    def presentation(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == "GET" and path in self.drawings:
            assert request.headers["x-dfo-principal"] == _REFRESH
            assert dict(request.url.params) == {"revision": "1"}
            return httpx2.Response(200, json=self.drawings[path])
        if (request.method, path) == ("GET", _CATALOGUE):
            assert request.headers["x-dfo-principal"] == _REFRESH
            return httpx2.Response(200, json=self.release)
        assert (request.method, path) == ("POST", _COMPONENTS)
        check_header("IdempotencyKey", request)
        posted = json.loads(request.content)
        check_body("ComponentCreateRequest", posted)
        assert posted["kind"] == "line"
        assert posted["source"] == {"dataset": _DATASET, "version": _CV}
        self.writes.append(request)
        component_id = f"comp_{len(self.writes):026d}"
        drawn = resolved_revision("line_chart", component_id=component_id, frame_ref=AID_FRAME)
        drawn["catalog_version"] = self.release["catalog_version"]
        chart = {
            "catalog_version": drawn["catalog_version"],
            "stored_intent": posted["select"]["intent"],
            "resolved_payload": drawn,
            "fact_summary": {},
            "period_mode": None,
            "period_start": None,
            "period_end": None,
            "period_grain": None,
            "latest_periods": None,
        }
        self.drawings[f"/internal/presentation/components/{component_id}/drawing"] = component(
            component_id,
            kind="line",
            schema="ComponentDrawing",
            select=posted["select"],
            payload={"chart": chart, "rows": []},
        )
        return httpx2.Response(
            201,
            json=component(component_id, kind="line", select=posted["select"]),
            headers={"Location": f"/v2/components/{component_id}", "ETag": '"0000000000000001"'},
        )


async def test_each_native_child_sends_the_turn_that_requested_its_work(
    monkeypatch: pytest.MonkeyPatch, running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    """The real children fetch, calculate and draw, and the HTTP requests carry the
    conversation and turn. Shared fetches and calculations name only the Studio surface."""
    service_readers.set(Readers(native=True))
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", _REFRESH)
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", _CALLER_PRINCIPAL)
    apis = _NativeApis()
    monkeypatch.setattr(
        server,
        "PlatformAssembler",
        lambda *, settings, auth=None: PlatformAssembler(
            settings=settings,
            auth=auth,
            transport=StubTransport(apis.presentation, apis=settings.dfo_apis_url),
        ),
    )
    settings = Settings(database_url=pg_database_url, mcp_api_token=_TOKEN)
    app = create_app(settings=settings)

    async with AsyncExitStack() as stack:
        paths = stack.enter_context(only_v2_apis_requests())
        await stack.enter_async_context(running_lifespan(app))
        recorded = await stack.enter_async_context(
            recorded_version_frames(v2_graph_enabled=True, live_refresh_principal=_REFRESH)
        )
        client = await stack.enter_async_context(
            LiveApisClient(
                base_url=APIS,
                transport=recorded.transport,
                caller_principal=_CALLER_PRINCIPAL,
                live_refresh_principal=_REFRESH,
                max_attempts=1,
            )
        )
        derived_apis_holder.set(
            DerivedApis(client=client, max_rows=10_000, timeout_s=30.0, storage=recorded.storage)
        )
        data_settings = DataMcpSettings()
        data = await stack.enter_async_context(
            UpstreamClient(
                settings=data_settings,
                transport=StubTransport(apis.data, apis=data_settings.dfo_apis_url),
            )
        )
        client_holder.set_client(data)
        stack.callback(client_holder.set_client, None)
        executor = McpExecutor(settings=settings)
        surface = build_studio_surface(settings=settings)

        async def fetch_and_compute() -> list[httpx2.Request]:
            start = len(recorded.calls)
            fetched = await executor(tool="get_data", args={"spec_id": _DATASET})
            assert fetched["outcome"] == "ok", fetched
            calculated = await surface.call_tool(
                op="aggregate",
                arguments={
                    "frame_ref": AID_FRAME,
                    "aggregation": "sum",
                    "group_by": ["financingRecipient", "time_period"],
                },
            )
            assert calculated.is_error is False, calculated
            return [
                req
                for req in recorded.calls[start:]
                if (req.method, req.url.path) == ("POST", "/v2/datasets")
            ]

        conversation = "user-1/conv-a"
        current_conversation_id.set(conversation)
        caller = conversation_caller(conversation)
        for turn in ("tr_" + "1" * 16, "tr_" + "2" * 16):
            current_turn_id.set(turn)
            [calculation] = await fetch_and_compute()
            drawn = await executor(
                tool="write_component",
                args={"intent": {"type": "line_chart", "frame_ref": AID_FRAME}},
            )
            assert drawn["outcome"] == "ok", drawn
            assert drawn["component"]["component_id"] == f"comp_{len(apis.writes):026d}"
            for request in (apis.mints[-1], calculation, apis.writes[-1]):
                assert tuple(request.headers.get(name) for name in _IDENTITY) == (
                    _CALLER_PRINCIPAL,
                    None,
                    caller,
                    turn,
                )

        [shared] = await asyncio.create_task(fetch_and_compute(), context=shared_work_context())
        for request in (apis.mints[-1], shared):
            assert tuple(request.headers.get(name) for name in _IDENTITY) == (
                _CALLER_PRINCIPAL,
                "studio",
                None,
                None,
            )

    assert len(apis.mints) == 3
    assert len(apis.writes) == 2
    assert len({request.headers["Idempotency-Key"] for request in apis.writes}) == 2
    assert paths.count(_COMPONENTS) == 2
