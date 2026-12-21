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
from collections.abc import Callable
from contextlib import AsyncExitStack
from typing import Any

import harness.pipeline.surface.tool_surface as surface_module
import httpx2
import pytest
from analysis_mcp.runner.derived import RunnerClient, runner_holder
from common.service.caller import (
    CALLER_HEADER,
    CALLER_PRINCIPAL_HEADER,
    SURFACE_HEADER,
    TURN_HEADER,
    conversation_caller,
    current_caller,
)
from data_mcp.definitions.holder import get_store, set_store
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import StoredDefinition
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
from presentation_mcp.assembler.refusals import WRITE_TOKEN_HEADER
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

from .support.pipeline.version_results import version_facts, version_result
from .support.resolved_revision import resolved_revision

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
_SEARCHED_IDENTITY: dict[str, Any] = {"dataset": "DAC1", "fixed": {"measure": "ODA"}}
_SEARCHED_SPEC = spec_id_for(canonicalize(_SEARCHED_IDENTITY))
_FRAME = {"spec_id": _SEARCHED_SPEC}
_WRITE_TOKEN = "cmw_stub1"
# The least release document presentation-mcp's lifespan admits.
_RELEASE: dict[str, Any] = {
    "schema_version": 1,
    "catalog_version": "test",
    "intent_schemas_tolerant": {
        "line_chart": {
            "$defs": {
                "frame_ref": {
                    "type": "object",
                    "properties": {
                        "spec_id": {"type": "string"},
                        "content_version": {"type": "string"},
                    },
                }
            },
            "type": "object",
            "properties": {
                "type": {"const": "line_chart"},
                "frame_ref": {"$ref": "#/$defs/frame_ref"},
            },
        }
    },
    "limits": {
        "MAX_LINE_CHART_SERIES": 8,
        "MAX_SERIES_PER_COMPONENT": 24,
        "MAX_TABLE_ROWS": 2000,
        "MAX_POINTS_PER_SERIES": 500,
    },
}


class _Apis:
    """dfo-apis behind all three child servers, recording each request under the turn
    the test is in. It stores one component, `cmp_1`, and revises it only with
    its write token."""

    def __init__(self) -> None:
        self.turn = ""
        # Each request as its turn, upstream, method, path and headers.
        self.seen: list[tuple[str, str, str, str, httpx2.Headers]] = []

    def transport(self, upstream: str, *, apis: str) -> httpx2.MockTransport:
        def handle(request: httpx2.Request) -> httpx2.Response:
            path = request.url.path
            if path == "/api/presentation/release":
                return httpx2.Response(200, json=_RELEASE)
            self.seen.append((self.turn, upstream, request.method, path, request.headers))
            if path == "/api/presentation/components":
                return self._written(201, revision=1)
            if path == "/api/presentation/components/cmp_1" and request.method == "PATCH":
                if request.headers.get(WRITE_TOKEN_HEADER) != _WRITE_TOKEN:
                    return httpx2.Response(403, json={"code": "forbidden", "retryable": False})
                return self._written(200, revision=2)
            if path.startswith("/v2/datasets/") and upstream == "analysis":
                # No `/v2` dataset under the bare id, so the verb sends it as a Spec
                # (`analysis_mcp.runner.tree.bare_spec_refusal`).
                return problem_response("not_found")
            unheld = path.startswith("/v2/datasets/")
            return problem_response("dataset_unknown") if unheld else httpx2.Response(200, json={})

        return StubTransport(handle, apis=apis)

    @staticmethod
    def _written(status: int, *, revision: int) -> httpx2.Response:
        envelope = resolved_revision("line_chart", component_id="cmp_1", revision=revision)
        body = {
            "component_id": "cmp_1",
            "revision": revision,
            "fact_summary": {},
            "resolved_payload": envelope,
            **({"write_token": _WRITE_TOKEN} if revision == 1 else {}),
        }
        return httpx2.Response(status, json=body)


async def test_each_turn_reaches_dfo_apis_under_its_own_id_through_every_child(
    monkeypatch: pytest.MonkeyPatch, running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    """Two turns of one conversation, each calling data-mcp, analysis-mcp and
    presentation-mcp in process through the harness's executor and surface. Each
    dfo-apis call data-mcp and analysis-mcp make names the turn that caused it.
    presentation-mcp names no caller for Studio's first-party writes, so it names
    no turn, and the card turn 1 creates is revised on turn 2. The same
    calls made for shared work inside turn 2 name no caller and no turn, and
    their dfo-apis calls reach it as the Studio surface's."""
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
    store = InMemoryDefinitionStore()
    await store.put_many(
        [
            StoredDefinition(
                spec_id=_SEARCHED_SPEC,
                schema_version=1,
                canonical_bytes=canonicalize(_SEARCHED_IDENTITY),
            )
        ]
    )
    previous_store = get_store()
    set_store(store)
    client_holder.set_client(
        UpstreamClient(
            settings=DataMcpSettings(dfo_caller_principal=_CALLER_PRINCIPAL),
            transport=apis.transport("data", apis=DataMcpSettings().dfo_apis_url),
        )
    )
    settings = Settings(mcp_api_token=_TOKEN)
    turns = ("tr_" + "1" * 16, "tr_" + "2" * 16)
    written: list[dict[str, Any]] = []
    try:
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(running_lifespan(app))
            runner_holder.set(
                RunnerClient(
                    base_url="http://runner.test",
                    timeout_s=5.0,
                    read_timeout_s=5.0,
                    caller_principal=_CALLER_PRINCIPAL,
                    auth=_no_token,
                    transport=apis.transport("analysis", apis="http://runner.test"),
                )
            )
            executor = McpExecutor(settings=settings)
            surface = build_studio_surface(settings=settings)

            current_conversation_id.set("user-1/conv-a")
            for turn, write in zip(
                turns,
                (
                    {"intent": {"type": "line_chart", "frame_ref": _FRAME}},
                    {
                        "component_id": "cmp_1",
                        "write_token": _WRITE_TOKEN,
                        "intent": {"frame_ref": _FRAME},
                    },
                ),
                strict=True,
            ):
                apis.turn = turn
                current_turn_id.set(turn)
                await executor(tool="get_data", args={"spec_id": _SEARCHED_SPEC})
                await surface.call_tool(
                    op=_AGGREGATE, arguments={"frame_ref": _FRAME, "aggregation": "sum"}
                )
                written.append(await executor(tool="write_component", args=write))

            async def shared_calls() -> None:
                await executor(tool="get_data", args={"spec_id": _SEARCHED_SPEC})
                await surface.call_tool(
                    op=_AGGREGATE, arguments={"frame_ref": _FRAME, "aggregation": "sum"}
                )

            apis.turn = "shared"
            await asyncio.create_task(shared_calls(), context=shared_work_context())
    finally:
        client_holder.set_client(None)
        set_store(previous_store)

    caller = conversation_caller("user-1/conv-a")
    by_turn = {
        turn: {
            upstream: [
                (headers.get(CALLER_HEADER), headers.get(TURN_HEADER)) for *_, headers in rows
            ]
            for upstream in ("data", "analysis", "presentation")
            if (rows := [row for row in apis.seen if row[0] == turn and row[1] == upstream])
        }
        for turn in turns
    }
    for turn in turns:
        assert set(by_turn[turn]) == {"data", "analysis", "presentation"}, turn
        assert set(by_turn[turn]["data"]) == {(caller, turn)}
        assert set(by_turn[turn]["analysis"]) == {(caller, turn)}
        assert set(by_turn[turn]["presentation"]) == {(None, None)}
    shared = {
        (upstream, method, *(headers.get(name) for name in _IDENTITY))
        for turn, upstream, method, _, headers in apis.seen
        if turn == "shared"
    }
    # Every call names the principal and Studio: the mint and analysis doors
    # only log the caller, so they take a vouched request that names none.
    assert shared == {
        ("data", "POST", _CALLER_PRINCIPAL, "studio", None, None),
        ("analysis", "GET", _CALLER_PRINCIPAL, "studio", None, None),
        ("analysis", "POST", _CALLER_PRINCIPAL, "studio", None, None),
    }
    # One canvas: turn 1 creates the card and turn 2 revises it with turn 1's
    # write token, which dfo-apis accepts.
    writes = [
        (turn, method, path)
        for turn, upstream, method, path, _ in apis.seen
        if upstream == "presentation" and path.startswith("/api/presentation/components")
    ]
    assert writes == [
        (turns[0], "POST", "/api/presentation/components"),
        (turns[1], "PATCH", "/api/presentation/components/cmp_1"),
    ]
    # presentation-mcp answered both writes; the harness withholds each card for
    # the source lineage this test links none of. A refused revise would come
    # back as presentation-mcp's own refusal.
    assert [outcome["refusal"]["code"] for outcome in written] == ["provenance_unavailable"] * 2
