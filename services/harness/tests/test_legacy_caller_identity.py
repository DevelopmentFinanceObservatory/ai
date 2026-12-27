"""Caller identity with the rollback Presentation writer."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import AsyncExitStack
from typing import Any

import httpx2
import pytest
from analysis_mcp.runner.derived import RunnerClient, runner_holder
from common.service.caller import CALLER_HEADER, TURN_HEADER, conversation_caller
from common.service.settings import Readers
from common.service.settings import readers as service_readers
from data_mcp.definitions.holder import get_store, set_store
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import StoredDefinition
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from harness.agents.host.surface import build_studio_surface
from harness.pipeline.surface.context import (
    current_conversation_id,
    current_turn_id,
    shared_work_context,
)
from harness.server import create_app
from harness.settings import Settings
from harness.studio.clients.executor import McpExecutor
from presentation_mcp import server
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.assembler.refusals import WRITE_TOKEN_HEADER
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

from .support.resolved_revision import resolved_revision
from .test_caller_identity import _AGGREGATE, _CALLER_PRINCIPAL, _IDENTITY, _TOKEN, _no_token


@pytest.fixture(autouse=True)
def _rollback() -> None:
    service_readers.set(Readers(native=False))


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
                # dfo-apis has no `/v2` dataset under the id the verb names.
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
