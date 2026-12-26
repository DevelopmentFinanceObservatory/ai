"""The caller reaches the child servers on both of the harness's call paths.

`harness.studio.clients.executor.McpExecutor` (the direct `get_data`) and the surface
`harness.agents.host.surface.build_studio_surface` builds (the executor's verbs) each call the
child servers in process, naming the current conversation and turn in the call's
context (`harness.pipeline.surface.parent.call_child`). The first two tests serve both
paths from probe servers (`harness.studio.clients.resolver._child_server` and the surface's
own servers).

The turn test runs the composed app's real child servers with dfo-apis stubbed
behind each, so the caller and turn travel both hops: harness to child, and
child to dfo-apis.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from collections.abc import Callable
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
    current_visitor_token,
)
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
from testkit.derives import APIS, recording
from testkit.stub_transport import StubTransport
from testkit.v2_contract import component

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
_COMPONENT_ID = "comp_" + "1" * 26
_COMPONENTS = "/v2/components"
_COMPONENT = f"{_COMPONENTS}/{_COMPONENT_ID}"
_DRAWING = f"/internal/presentation/components/{_COMPONENT_ID}/drawing"
_DATASET = AID_FRAME["spec_id"]
_VERSION_PATH = f"/v2/datasets/{_DATASET}/versions"


class _Apis:
    """The native retrieval and presentation doors under each turn."""

    def __init__(self) -> None:
        self.turn = ""
        self.seen: list[tuple[str, str, str, str, httpx2.Headers]] = []
        self.revision = 1

    def transport(self, upstream: str, *, apis: str) -> httpx2.MockTransport:
        def handle(request: httpx2.Request) -> httpx2.Response:
            path = request.url.path
            if path == "/internal/presentation/catalogue":
                return httpx2.Response(200, json=json.loads(RECORDED_RELEASE.read_text()))
            self.seen.append((self.turn, upstream, request.method, path, request.headers))
            if path == _VERSION_PATH:
                [held] = [
                    exchange["reply"]["body"]
                    for exchange in recording("sources").exchanges
                    if exchange["path"] == f"{_VERSION_PATH}/{AID_FRAME['content_version']}"
                ]
                return httpx2.Response(200, json=held)
            if path == _COMPONENTS:
                assert request.method == "POST"
                return self._written(201, location=_COMPONENT)
            if path == _COMPONENT:
                assert request.headers["Authorization"].startswith("Bearer ")
                if request.method == "PATCH":
                    assert request.headers["If-Match"] == '"0000000000000001"'
                    self.revision += 1
                return self._written(200)
            assert (request.method, path) == ("GET", _DRAWING)
            return self._drawing()

        return StubTransport(handle, apis=apis)

    def _written(self, status: int, *, location: str | None = None) -> httpx2.Response:
        headers = {"ETag": f'"{self.revision:016x}"'}
        if location is not None:
            headers["Location"] = location
        return httpx2.Response(
            status,
            headers=headers,
            json=component(_COMPONENT_ID, kind="line", revision=self.revision),
        )

    def _drawing(self) -> httpx2.Response:
        drawn = resolved_revision(
            "line_chart",
            component_id=_COMPONENT_ID,
            revision=self.revision,
            frame_ref=AID_FRAME,
        )
        intent = {"select": {}}
        return httpx2.Response(
            200,
            json=component(
                _COMPONENT_ID,
                kind="line",
                revision=self.revision,
                schema="ComponentDrawing",
                select={"intent": intent},
                payload={
                    "chart": {
                        "catalog_version": drawn["catalog_version"],
                        "stored_intent": intent,
                        "resolved_payload": drawn,
                        "fact_summary": {},
                        "period_mode": None,
                        "period_start": None,
                        "period_end": None,
                        "period_grain": None,
                        "latest_periods": None,
                    },
                    "rows": [],
                },
            ),
        )


@pytest.mark.parametrize("with_lineage", [True, False], ids=["with-lineage", "without-lineage"])
async def test_each_turn_reaches_dfo_apis_under_its_own_id_through_every_child(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    pg_database_url: str,
    with_lineage: bool,
) -> None:
    """Two Studio turns call each child over native routes and share one canvas. A
    shared read keeps the surface and principal without borrowing the turn's identity."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", _CALLER_PRINCIPAL)
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "live-refresh")
    apis = _Apis()
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=_TOKEN))
    monkeypatch.setattr(
        server,
        "PlatformAssembler",
        lambda *, settings, auth=None: PlatformAssembler(
            settings=settings,
            auth=auth,
            transport=apis.transport("presentation", apis=settings.dfo_apis_url),
        ),
    )
    owner_claims = (
        base64.urlsafe_b64encode(
            json.dumps({"tier": "user", "exp": int(time.time()) + 600}).encode()
        )
        .decode()
        .rstrip("=")
    )
    visitor = current_visitor_token.set(f"header.{owner_claims}.signature")
    settings = Settings(mcp_api_token=_TOKEN)
    turns = ("tr_" + "1" * 16, "tr_" + "2" * 16)
    written: list[dict[str, Any]] = []
    try:
        async with running_lifespan(app), recorded_version_frames(v2_graph_enabled=True) as derived:
            client_holder.set_client(
                UpstreamClient(
                    settings=DataMcpSettings(dfo_caller_principal=_CALLER_PRINCIPAL),
                    transport=apis.transport("data", apis=DataMcpSettings().dfo_apis_url),
                )
            )
            derived_apis_holder.set(
                DerivedApis(
                    client=LiveApisClient(
                        base_url=APIS,
                        caller_principal=_CALLER_PRINCIPAL,
                        transport=derived.transport,
                        max_attempts=1,
                    ),
                    max_rows=10_000,
                    timeout_s=30.0,
                    storage=derived.storage,
                )
            )
            executor = McpExecutor(settings=settings)
            writer = executor if with_lineage else McpExecutor(settings=settings)
            surface = build_studio_surface(settings=settings)

            async def reads() -> None:
                fetched = await executor(tool="get_data", args={"spec_id": _DATASET})
                assert fetched["outcome"] == "ok", fetched
                summed = await surface.call_tool(
                    op=_AGGREGATE,
                    arguments={
                        "frame_ref": AID_FRAME,
                        "aggregation": "sum",
                        "group_by": ["financingRecipient", "time_period"],
                    },
                )
                assert not summed.is_error, summed.text

            current_conversation_id.set("user-1/conv-a")
            for turn, write in zip(
                turns,
                (
                    {"intent": {"type": "line_chart", "frame_ref": AID_FRAME}},
                    {"component_id": _COMPONENT_ID, "intent": {"title": "Changed"}},
                ),
                strict=True,
            ):
                apis.turn = turn
                current_turn_id.set(turn)
                before = len(derived.calls)
                await reads()
                apis.seen.extend(
                    (turn, "analysis", call.method, call.url.path, call.headers)
                    for call in derived.calls[before:]
                )
                written.append(await writer(tool="write_component", args=write))

            apis.turn = "shared"
            before = len(derived.calls)
            await asyncio.create_task(reads(), context=shared_work_context())
            apis.seen.extend(
                (apis.turn, "analysis", call.method, call.url.path, call.headers)
                for call in derived.calls[before:]
            )
    finally:
        client_holder.set_client(None)
        current_visitor_token.reset(visitor)

    caller = conversation_caller("user-1/conv-a")
    for turn in turns:
        named = [
            (upstream, headers)
            for label, upstream, method, _, headers in apis.seen
            if label == turn and (upstream != "analysis" or method == "POST")
        ]
        assert {upstream for upstream, _ in named} == {"data", "analysis", "presentation"}
        assert {(headers.get(CALLER_HEADER), headers.get(TURN_HEADER)) for _, headers in named} == {
            (caller, turn)
        }

    # The native definition is public. The exact version read names its caller.
    source_reads = [
        (path, tuple(headers.get(name) for name in _IDENTITY))
        for _, upstream, method, path, headers in apis.seen
        if upstream == "analysis" and method == "GET" and not path.endswith("/data")
    ]
    assert source_reads == [
        (f"/v2/datasets/{_DATASET}", (None, None, None, None)),
        (
            f"{_VERSION_PATH}/{AID_FRAME['content_version']}",
            (_CALLER_PRINCIPAL, None, caller, turns[0]),
        ),
    ]
    shared = {
        (upstream, method, *(headers.get(name) for name in _IDENTITY))
        for turn, upstream, method, _, headers in apis.seen
        if turn == "shared"
    }
    assert shared == {
        ("data", "POST", _CALLER_PRINCIPAL, "studio", None, None),
        ("analysis", "POST", _CALLER_PRINCIPAL, "studio", None, None),
    }
    writes = [
        (turn, method, path)
        for turn, upstream, method, path, _ in apis.seen
        if upstream == "presentation" and method in {"POST", "PATCH"}
    ]
    assert writes == [(turns[0], "POST", _COMPONENTS), (turns[1], "PATCH", _COMPONENT)]
    if with_lineage:
        assert [outcome["outcome"] for outcome in written] == ["ok", "ok"]
        assert [
            (outcome["component"]["component_id"], outcome["component"]["revision"])
            for outcome in written
        ] == [
            (_COMPONENT_ID, 1),
            (_COMPONENT_ID, 2),
        ]
    else:
        assert [outcome["refusal"]["code"] for outcome in written] == ["provenance_unavailable"] * 2
