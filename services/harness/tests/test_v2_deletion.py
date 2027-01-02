"""Boot the composed MCP stack, calculate a version, and write a native chart."""

from __future__ import annotations

import json
import os
from contextlib import aclosing
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import httpx2
import pytest
from analysis_mcp import server as analysis_server
from analysis_mcp.runner.derived import RunnerClient
from common.apis.client import LiveApisClient
from common.apis.errors import LiveApisError
from common.apis.frame_reference import saved_references_for_call
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_lookup import record_lookup_swapped
from common.materialisation.stores.holder import get_store
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import REFUSAL_META_KEY, STEPS_META_KEY
from common.service.settings import Readers
from data_mcp.settings import Settings as DataSettings
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.holder import set_client as set_data_client
from dfo_frame_grammar import Frame
from fastmcp import Client
from harness.cards.charts.rows import FrameUnread, read_frame
from harness.pipeline.execution.completion import FramePublished, PublishFault
from harness.public_mcp.combined import build_combined_mcp
from harness.settings import Settings
from harness.studio.clients.executor import McpExecutor
from harness.studio.clients.summaries import calculated_frame
from harness.wiring import build_stated_scope_reader
from mcp.types import TextContent
from presentation_mcp import server
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.settings import Settings as PresentationSettings
from pydantic import SecretStr
from testkit.apis_clients import only_v2_apis_requests
from testkit.derives import recording
from testkit.stub_transport import StubTransport
from testkit.v2_contract import (
    check_body,
    check_header,
    component,
    dataset,
    operation,
    problem_response,
    service_document,
    version_facts,
)

from .support.public_mcp.public_mcp_server import RECORDED_RELEASE
from .support.resolved_revision import resolved_revision
from .support.version_frames import AID_FRAME, recorded_version_frames

_CATALOGUE = "/internal/presentation/catalogue"
_CHART_DATASET = "spec_" + "7" * 32
_CHART_VERSION = "cv_" + "8" * 32
_CHART_FRAME = {"spec_id": _CHART_DATASET, "content_version": _CHART_VERSION}
_CHART_TITLE = "Aid from Germany"
_COMPONENT = "comp_" + "9" * 26
_REPLAY_KEY = "rpk_" + "9" * 32
_CANONICAL_DATASET = f"/v2/datasets/{_CHART_DATASET}"
_OLD_BARE_DATASET = "/v2/datasets/ops_" + "a" * 32
_MISSING_BARE_DATASET = "/v2/datasets/ops_" + "f" * 32
_SOURCE_DRAWING = (
    f"/internal/presentation/datasets/{_CHART_DATASET}/versions/{_CHART_VERSION}/drawing"
)
_SOURCE_TIMING = (
    f"/internal/presentation/datasets/{_CHART_DATASET}/versions/{_CHART_VERSION}/reference"
)
_CANONICAL_FACTS = f"/v2/datasets/{_CHART_DATASET}/versions/{_CHART_VERSION}"
_COMPONENT_DRAWING = f"/internal/presentation/components/{_COMPONENT}/drawing"
_OLD_CARD = "cmp_" + "8" * 26
_OLD_CARD_PATH = f"/internal/presentation/components/{_OLD_CARD}/drawing"
_OLD_CALCULATION = {"spec_id": "ops_" + "c" * 32, "content_version": "ocv_" + "d" * 32}
_OLD_FRAME = {"spec_id": "ops_" + "a" * 32, "content_version": "ocv_" + "b" * 32}
_OLD_RENDERING = {"spec_id": "spec_" + "4" * 32, "content_version": "cv_" + "5" * 32}
_MISSING_ARCHIVE = {"spec_id": "ops_" + "f" * 32, "content_version": "ocv_" + "f" * 32}
_MISSING_FRAME = {"spec_id": "spec_" + "e" * 32, "content_version": "cv_" + "f" * 32}
_SEARCH = "/v2/search/resolve"
_SCOPE = "/internal/search/stated-scope"
_SEARCH_CATALOGUE = "/internal/search/catalogue"
_GRAPH_NODES = "/v2/graph/node"
_REFRESH = "deletion-check-refresh"
_PUBLISH = "deletion-check-publish"
_API_ORIGIN = "http://apis.test"


def _reference(frame: dict[str, str]) -> str:
    return (
        f"/internal/presentation/datasets/{frame['spec_id']}"
        f"/versions/{frame['content_version']}/reference"
    )


def _guard_wire(monkeypatch: pytest.MonkeyPatch) -> list[httpx2.Request]:
    """Guard actual HTTP sends, including redirect hops and raw clients."""
    seen: list[httpx2.Request] = []
    send = httpx2.AsyncClient._send_single_request

    async def checked(client: httpx2.AsyncClient, request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if request.url.path == "/api" or request.url.path.startswith("/api/"):
            pytest.fail(f"v1 request reached the wire: {request.method} {request.url.path}")
        return await send(client, request)

    monkeypatch.setattr(httpx2.AsyncClient, "_send_single_request", checked)
    return seen


async def test_wire_guard_rejects_a_v1_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _guard_wire(monkeypatch)
    sent: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.url.path)
        return httpx2.Response(308, headers={"Location": "/api/skills"})

    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(reply), follow_redirects=True
    ) as client:
        with pytest.raises(pytest.fail.Exception, match="v1 request reached the wire"):
            await client.get(f"{_API_ORIGIN}/v2/probe")
    assert sent == ["/v2/probe"]
    assert [request.url.path for request in seen] == ["/v2/probe", "/api/skills"]


@pytest.mark.parametrize("surface", ["analysis", "presentation"])
async def test_native_transports_reject_v1_before_network(surface: str) -> None:
    seen: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url.path)
        return httpx2.Response(200, json=service_document())

    async def no_token() -> dict[str, str]:
        return {}

    native = Readers(native=True)
    transport = httpx2.MockTransport(reply)
    if surface == "analysis":
        async with aclosing(
            RunnerClient(
                base_url=_API_ORIGIN,
                timeout_s=1,
                read_timeout_s=1,
                caller_principal=None,
                auth=no_token,
                api_readers=native,
                transport=transport,
            )
        ) as runner:
            await runner.get("/v2")
            with pytest.raises(LiveApisError) as caught:
                await runner.get("/api/graph/nodes")
    else:
        settings = PresentationSettings(
            dfo_apis_url=_API_ORIGIN,
            api_readers=native,
            live_refresh_principal=SecretStr("refresh"),
        )
        async with PlatformAssembler(settings=settings, transport=transport) as assembler:
            await assembler.request("GET", "/v2", route="/v2")
            with pytest.raises(LiveApisError) as caught:
                await assembler.request("GET", "/api/presentation", route="/api/presentation")
    assert caught.value.code == "legacy_route_disabled"
    assert seen == ["/v2"]


async def _store_chart_frame() -> None:
    rows = Frame.build(
        role_keys=["financingProvider"],
        rows=[
            {
                "stat_var": "dcid:Oda",
                "financingProvider": "country/DEU",
                "time_period": period,
                "value": value,
            }
            for period, value in [("2021", 1.0), ("2022", 2.0)]
        ],
    )
    trace = MaterialisationTrace(
        **_CHART_FRAME,
        upstream_trace={},
        v2_version=True,
        dataset_content_version=_CHART_VERSION,
    )
    await get_store().put(FrameRef(**_CHART_FRAME), frame=rows, trace=trace, writer="")


def _drawn_component(select: dict[str, Any]) -> dict[str, Any]:
    drawn = resolved_revision(
        "line_chart",
        component_id=_COMPONENT,
        revision=1,
        frame_ref=_CHART_FRAME,
        title=_CHART_TITLE,
    )
    drawn["catalog_version"] = json.loads(RECORDED_RELEASE.read_bytes())["catalog_version"]
    chart = {
        "catalog_version": drawn["catalog_version"],
        "stored_intent": select["intent"],
        "resolved_payload": drawn,
        "fact_summary": {},
        "period_mode": None,
        "period_start": None,
        "period_end": None,
        "period_grain": None,
        "latest_periods": None,
    }
    return component(
        _COMPONENT,
        kind="line",
        schema="ComponentDrawing",
        select=select,
        payload={"chart": chart, "rows": []},
    )


async def test_native_mcp_boots_and_calculates(monkeypatch: pytest.MonkeyPatch) -> None:
    # The check removes version 1 from a copy and says so; the branch that commits the
    # removal runs in ordinary CI, where only the tree says it.
    deleted = (
        os.environ.get("DFO_V1_DELETION_CHECK") == "1"
        or find_spec("analysis_mcp.runner.legacy") is None
    )
    if deleted:
        checkout = Path(__file__).resolve().parents[3]
        entries = (checkout / "v1-folders.txt").read_text().splitlines()
        assert entries
        for path in entries:
            assert not (checkout / path).exists(), path
            module = path.split("/src/", 1)[1].replace("/", ".")
            assert find_spec(module) is None, module

    monkeypatch.setenv("V2_GRAPH_ENABLED", "true")
    monkeypatch.setenv("LOCAL_SKILLS_ENABLED", "false")
    monkeypatch.setenv("V2_PRESENTATION_ENABLED", "true")
    monkeypatch.setenv("V2_COMPONENTS_ENABLED", "true")
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", _REFRESH)
    monkeypatch.setenv("DATASETS_FIRST_PARTY_PRINCIPAL", _PUBLISH)
    monkeypatch.setenv("DFO_APIS_URL", _API_ORIGIN)
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.delenv("CLOUD_RUN_JOB", raising=False)
    wire = _guard_wire(monkeypatch)
    monkeypatch.setenv("PRESENTATION_RELEASE_REQUIRED", "true")
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", "deletion-check-caller")

    search_answer = json.loads(
        (
            Path(__file__).parent
            / "fixtures/answers_v2"
            / "answer-definite-fetch.exchanges_0_response_json.json"
        ).read_text()
    )
    search_answer["guides"] = ["oda-concepts"]
    question = search_answer["question"]
    old_reference = _reference(_OLD_FRAME)
    old_recipe = old_reference.removesuffix("reference") + "recipe"
    missing_reference = _reference(_MISSING_FRAME)
    archive_missing = _reference(_MISSING_ARCHIVE)
    rendered_reference = _reference(_OLD_RENDERING)
    rendered_version = (
        f"/v2/datasets/{_OLD_RENDERING['spec_id']}/versions/{_OLD_RENDERING['content_version']}"
    )
    missing_version = (
        f"/v2/datasets/{_MISSING_FRAME['spec_id']}/versions/{_MISSING_FRAME['content_version']}"
    )
    authored: list[dict[str, Any]] = []
    withdrawn = False

    def search_reply(request: httpx2.Request) -> httpx2.Response:
        match (request.method, request.url.path):
            case ("POST", path) if path == _SEARCH:
                body = json.loads(request.content)
                check_body("AnswerRequest", body)
                assert body["parts"][0]["text"] == question
                return httpx2.Response(200, json=search_answer)
            case ("POST", path) if path == _SCOPE:
                assert request.headers["x-dfo-principal"] == _PUBLISH
                assert json.loads(request.content) == {"texts": [question]}
                return httpx2.Response(
                    200,
                    json={
                        "readings": [
                            {
                                "entries": [],
                                "total": False,
                                "sums_providers": False,
                                "mentions": [],
                                "named_years": [],
                                "projection": False,
                            }
                        ]
                    },
                )
            case ("GET", path) if path == _GRAPH_NODES:
                assert dict(request.url.params) == {"kind": "source", "page_size": "500"}
                return httpx2.Response(200, json={"mode": "browse", "kind": "source", "items": []})
            case ("GET", path) if path == _SEARCH_CATALOGUE:
                assert request.headers["x-dfo-principal"] == _REFRESH
                totals = {"indicators": 108905, "datasets": 92, "publishers": 42}
                empty = dict.fromkeys(totals, 0)
                return httpx2.Response(
                    200,
                    json={
                        "catalogue_version": "2026-10-11T04:00:00Z",
                        "counts": {
                            **totals,
                            "countries": 230,
                            "aid": {
                                "donors": 172,
                                "recipients": 235,
                                "years": {"first": 1960, "last": 2024},
                            },
                            "by_origin": {"dfo": totals, "data_commons": empty, "un": empty},
                        },
                        "examples": [],
                    },
                )
            case _:
                pytest.fail(f"Unexpected search request {request.method} {request.url.path}")

    def presentation_reply(request: httpx2.Request) -> httpx2.Response:  # noqa: PLR0911 -- a recorded reply per route
        match (request.method, request.url.path):
            case ("GET", path) if path == _OLD_CARD_PATH:
                assert request.headers["x-dfo-principal"] == _REFRESH
                assert dict(request.url.params) == {"revision": "2"}
                return httpx2.Response(
                    308, headers={"Location": f"{_COMPONENT_DRAWING}?revision=1"}
                )
            case ("GET", path) if path == old_recipe:
                assert request.headers["x-dfo-principal"] == _REFRESH
                assert not request.url.query
                if withdrawn:
                    return problem_response("version_withdrawn")
                return httpx2.Response(
                    200,
                    json={
                        "dataset": _OLD_FRAME["spec_id"],
                        "version": _OLD_FRAME["content_version"],
                        "recipe": {
                            "schema_version": 2,
                            "execution_identity": "analysis-1",
                            "normal_form_hash": "rnf_" + "8" * 32,
                            "replay_key": _REPLAY_KEY,
                            "roots": [
                                {
                                    "frame": AID_FRAME,
                                    "dataset": AID_FRAME,
                                    "options": {},
                                    "scope": {},
                                }
                            ],
                            "tree": {
                                "frame": _OLD_FRAME,
                                "op_spec": {
                                    "identity_version": "ops1",
                                    "verb": "aggregate",
                                    "frame_ref": AID_FRAME,
                                    "parameters": {
                                        "aggregation": "sum",
                                        "group_by": ["time_period"],
                                    },
                                },
                                "inputs": {"frame_ref": {"frame": AID_FRAME, "root": 0}},
                            },
                            "anchor": None,
                            "left_out": None,
                        },
                    },
                )
            case ("GET", path) if path == _OLD_BARE_DATASET:
                return httpx2.Response(308, headers={"Location": _CANONICAL_DATASET})
            case ("GET", path) if path == _CANONICAL_DATASET:
                latest = {
                    "id": _CHART_VERSION,
                    "built_at": "2026-12-15T00:00:00Z",
                    "retention": "kept",
                    "href": _CANONICAL_FACTS,
                }
                return httpx2.Response(200, json=dataset(_CHART_DATASET, latest_version=latest))
            case ("GET", path) if path == _MISSING_BARE_DATASET:
                return problem_response("dataset_unknown")
            case ("GET", path) if path in {old_reference, rendered_reference}:
                assert request.headers["x-dfo-principal"] == _REFRESH
                assert not request.url.query
                if withdrawn:
                    return problem_response("version_withdrawn")
                return httpx2.Response(
                    200, json={"dataset": _CHART_DATASET, "version": _CHART_VERSION}
                )
            case ("GET", path) if path in {
                archive_missing,
                missing_reference,
                missing_version,
                rendered_version,
            }:
                if path in {archive_missing, missing_reference}:
                    assert request.headers["x-dfo-principal"] == _REFRESH
                return problem_response("version_unknown")
            case ("GET", path) if path == _CATALOGUE:
                assert request.headers["x-dfo-principal"] == "deletion-check-refresh"
                return httpx2.Response(200, json=json.loads(RECORDED_RELEASE.read_bytes()))
            case ("GET", path) if path == _SOURCE_TIMING:
                assert request.headers["x-dfo-principal"] == "deletion-check-refresh"
                assert dict(request.url.params) == {"expand": "timing"}
                if withdrawn:
                    return problem_response("version_withdrawn")
                return httpx2.Response(
                    200,
                    json={
                        "dataset": _CHART_DATASET,
                        "version": _CHART_VERSION,
                        "timing": {"periods": [], "window": None},
                    },
                )
            case ("GET", path) if path == _CANONICAL_FACTS:
                return httpx2.Response(
                    200,
                    json=version_facts(
                        _CHART_DATASET,
                        _CHART_VERSION,
                        inputs={"root": AID_FRAME["content_version"]},
                        data_built_at="2026-12-15T00:00:00Z",
                        warnings=[
                            {
                                "code": "unit_per_series",
                                "severity": "warn",
                                "detail": "Units differ.",
                                "params": {"members": [{"id": "dcid:Oda", "label": "ODA"}]},
                            }
                        ],
                    ),
                )
            case ("GET", path) if path == _SOURCE_DRAWING:
                assert request.headers["x-dfo-principal"] == "deletion-check-refresh"
                view = {
                    "dimensions": [
                        {"name": "stat_var", "values": ["dcid:Oda"], "total_count": 1},
                        {"name": "financingProvider", "values": ["country/DEU"], "total_count": 1},
                    ],
                    "coverage": ["2021", "2022"],
                    "series_count": 1,
                }
                return httpx2.Response(
                    200,
                    json={
                        **version_facts(
                            _CHART_DATASET,
                            _CHART_VERSION,
                            coverage={
                                "places": 1,
                                "from": 2021,
                                "to": 2022,
                                "series": 1,
                                "rows": 2,
                            },
                        ),
                        "presentation": view,
                    },
                )
            case ("POST", "/v2/components"):
                body = json.loads(request.content)
                check_body("ComponentCreateRequest", body)
                check_header("IdempotencyKey", request)
                assert body["source"] == {"dataset": _CHART_DATASET, "version": _CHART_VERSION}
                assert body["kind"] == "line"
                authored.append(body["select"])
                return httpx2.Response(
                    201,
                    json=component(_COMPONENT, kind="line", select=body["select"]),
                    headers={
                        "Location": f"/v2/components/{_COMPONENT}",
                        "ETag": '"0000000000000001"',
                    },
                )
            case ("GET", path) if path == _COMPONENT_DRAWING:
                assert request.headers["x-dfo-principal"] == "deletion-check-refresh"
                assert dict(request.url.params) == {"revision": "1"}
                [select] = authored
                return httpx2.Response(200, json=_drawn_component(select))
            case _:
                pytest.fail(f"Unexpected Presentation request {request.method} {request.url.path}")

    def reply(request: httpx2.Request) -> httpx2.Response:
        if request.url.path in {_SEARCH, _SCOPE, _SEARCH_CATALOGUE, _GRAPH_NODES}:
            return search_reply(request)
        return presentation_reply(request)

    def platform(*, settings: PresentationSettings, auth: Any = None) -> PlatformAssembler:
        return PlatformAssembler(
            settings=settings, transport=StubTransport(reply, apis=settings.dfo_apis_url)
        )

    transport = StubTransport(reply, apis=_API_ORIGIN)

    async def api_transport(
        _: httpx2.AsyncHTTPTransport, request: httpx2.Request
    ) -> httpx2.Response:
        assert request.url.host == "apis.test", str(request.url)
        return await transport.handle_async_request(request)

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", api_transport)
    monkeypatch.setattr(server, "PlatformAssembler", platform)
    plan = {
        "steps": [
            {
                "id": "total",
                "op": "aggregate",
                "args": {
                    "frame_ref": AID_FRAME,
                    "aggregation": "sum",
                    "group_by": ["financingRecipient", "time_period"],
                },
            }
        ]
    }
    data_settings = DataSettings()
    data = UpstreamClient(
        settings=data_settings,
        transport=StubTransport(reply, apis=data_settings.dfo_apis_url),
    )
    settings = Settings(mcp_api_token="test-token")
    planner_scope = build_stated_scope_reader(settings)
    lookup = LiveApisClient(base_url=_API_ORIGIN, transport=StubTransport(reply, apis=_API_ORIGIN))
    set_data_client(data)
    with only_v2_apis_requests() as paths:
        async with (
            data,
            lookup,
            aclosing(planner_scope),
            Client(build_combined_mcp(settings=settings)) as client,
            recorded_version_frames(
                v2_graph_enabled=True, live_refresh_principal=_REFRESH
            ) as derived,
            record_lookup_swapped(lookup),
        ):
            tools = {tool.name for tool in await client.list_tools()}
            presentation = {tool.name for tool in await server.mcp.list_tools(run_middleware=False)}
            analysis = {
                tool.name for tool in await analysis_server.mcp.list_tools(run_middleware=False)
            }
            if not deleted:
                anchor = await analysis_server.mcp.call_tool(
                    "resolve_anchor",
                    {
                        "populations": [{"spec_id": AID_FRAME["spec_id"], "bindings": {}}],
                        "roots": [AID_FRAME],
                    },
                )
                assert anchor.is_error
                assert (anchor.meta or {})[REFUSAL_META_KEY]["code"] == "op_spec_invalid"
            search = await client.call_tool(
                "search", {"parts": [{"variable": question}]}, raise_on_error=False
            )
            methodology = await client.call_tool(
                "get_methodology", {"skill_id": "oda-concepts"}, raise_on_error=False
            )
            sources = await client.call_tool("describe", {"ref": "sources"}, raise_on_error=False)
            scope = await planner_scope([question])
            result = await client.call_tool("run_steps", plan, raise_on_error=False)
            step = plan["steps"][0]
            derived.answer_next(
                "GET",
                operation("GET", _reference(_OLD_CALCULATION))[0],
                httpx2.Response(
                    200,
                    json={"dataset": AID_FRAME["spec_id"], "version": AID_FRAME["content_version"]},
                ),
            )
            posted = next(
                exchange["reply"]
                for exchange in recording("call_aggregate").exchanges
                if (exchange["method"], exchange["path"]) == ("POST", "/v2/datasets")
            )
            bound = {"dataset": AID_FRAME["spec_id"], "version": AID_FRAME["content_version"]}
            receipt = posted["body"]
            derived.answer_next(
                "POST",
                "/v2/datasets",
                httpx2.Response(
                    posted["status"],
                    headers=posted["headers"],
                    json={
                        **receipt,
                        "definition": {**receipt["definition"], "inputs": {"in0": bound}},
                    },
                ),
            )
            saved_plan = {
                "steps": [{**step, "args": {**step["args"], "frame_ref": _OLD_CALCULATION}}]
            }
            saved_calculation = await client.call_tool(
                "run_steps", saved_plan, raise_on_error=False
            )
            await _store_chart_frame()
            before_local_read = len(wire)
            assert await read_frame(_CHART_FRAME, lambda rows: rows.frame.num_rows) == 2
            assert len(wire) == before_local_read
            args = {"frame_ref": _CHART_FRAME, "recipe": "trend", "title": _CHART_TITLE}
            chart = await client.call_tool("chart", args, raise_on_error=False)
            saved = await server.mcp.call_tool(
                "describe_component", {"component_id": _OLD_CARD, "revision": 2}
            )
            with saved_references_for_call():
                read_saved = await read_frame(_OLD_FRAME, lambda rows: rows.frame.num_rows)
                read_again = await read_frame(_OLD_FRAME, lambda rows: rows.frame.num_rows)
                missing_archive = await read_frame(
                    _MISSING_ARCHIVE, lambda rows: rows.frame.num_rows
                )
            with saved_references_for_call():
                rendered_cold = await read_frame(_OLD_RENDERING, lambda rows: rows.frame.num_rows)
            with saved_references_for_call():
                rendered = await server.mcp.call_tool(
                    "describe_frame", {"frame_ref": _OLD_RENDERING}
                )
                rendered_rows = await read_frame(_OLD_RENDERING, lambda rows: rows.frame.num_rows)
            with saved_references_for_call():
                old = await server.mcp.call_tool("describe_frame", {"frame_ref": _OLD_FRAME})
                summary = await calculated_frame(_OLD_FRAME)
            bare = await server.mcp.call_tool(
                "describe_frame", {"frame_ref": {"spec_id": _OLD_FRAME["spec_id"]}}
            )
            unavailable_bare = await server.mcp.call_tool(
                "describe_frame", {"frame_ref": {"spec_id": _MISSING_ARCHIVE["spec_id"]}}
            )
            executor = McpExecutor(settings=settings)
            publication = await executor.publish_result(FrameRef(**_OLD_FRAME))
            missing = await server.mcp.call_tool("describe_frame", {"frame_ref": _MISSING_FRAME})
            before_withdrawal = len(paths)
            withdrawn = True
            refused = await client.call_tool("chart", args, raise_on_error=False)
            refused_publication = await executor.publish_result(FrameRef(**_OLD_FRAME))
            withdrawn_rows = await read_frame(_OLD_FRAME, lambda rows: rows.frame.num_rows)

    assert {"get_data", "describe", "chart", "run_steps"} <= tools
    assert {"describe_frame", "write_component"} <= presentation
    assert {"aggregate", "calculate"} <= analysis
    assert ("resolve_anchor" in analysis) is not deleted
    assert not result.is_error, result.content
    expected = recording("call_aggregate")
    [step] = (result.meta or {})[STEPS_META_KEY]
    assert (step["id"], step["state"], step["expansion"], step["handle"]) == (
        "total",
        "ok",
        ["aggregate"],
        {"spec_id": expected.dataset_id, "content_version": expected.version_id},
    )
    assert not saved_calculation.is_error, saved_calculation.content
    [recalculated] = (saved_calculation.meta or {})[STEPS_META_KEY]
    assert (recalculated["state"], recalculated["handle"]) == ("ok", step["handle"])
    [saved_reference] = [
        request for request in derived.calls if request.url.path == _reference(_OLD_CALCULATION)
    ]
    assert saved_reference.headers["x-dfo-principal"] == _REFRESH
    _, saved_post = [
        request
        for request in derived.calls
        if request.method == "POST" and request.url.path == "/v2/datasets"
    ]
    assert json.loads(saved_post.content)["derive"]["inputs"] == {"in0": bound}
    assert not chart.is_error, chart.content
    assert any(
        isinstance(block, TextContent) and _COMPONENT in block.text for block in chart.content
    )
    set_data_client(None)
    assert not search.is_error and search_answer["parts"][0]["dataset"]["id"] in str(search.content)
    assert not methodology.is_error and "oda-concepts" in str(methodology.content)
    assert not sources.is_error, sources.content
    assert any(
        "230 countries" in block.text for block in sources.content if isinstance(block, TextContent)
    )
    assert len(scope) == 1
    assert not saved.is_error and not old.is_error and not rendered.is_error
    assert (read_saved, read_again, rendered_cold, rendered_rows) == (2, 2, 2, 2)
    assert missing_archive == FrameUnread(reason="not_held", upstream_code="version_unknown")
    assert withdrawn_rows == FrameUnread(reason="failed", upstream_code="version_withdrawn")
    assert not bare.is_error
    assert unavailable_bare.is_error
    assert (unavailable_bare.meta or {})[REFUSAL_META_KEY]["code"] == "dataset_unknown"
    assert [warning["message"] for warning in summary.warnings] == ["Units differ."]
    assert publication == FramePublished(replay_key=_REPLAY_KEY)
    assert isinstance(refused_publication, PublishFault)
    assert refused_publication.code == "version_withdrawn"
    assert missing.is_error and (missing.meta or {})[REFUSAL_META_KEY]["code"] == "version_unknown"
    native_paths = [request.url.path for request in wire]
    for route in (
        _SEARCH,
        _SCOPE,
        _SEARCH_CATALOGUE,
        _GRAPH_NODES,
        _OLD_CARD_PATH,
        archive_missing,
        _OLD_BARE_DATASET,
        _MISSING_BARE_DATASET,
        _CANONICAL_DATASET,
        _CANONICAL_FACTS,
        missing_version,
        missing_reference,
    ):
        assert native_paths.count(route) == 1, (route, native_paths)
    assert native_paths.count(old_reference) == 3
    assert native_paths.count(rendered_reference) == native_paths.count(rendered_version) == 2
    assert native_paths.count("/v2/components") == 1
    assert native_paths.count(_COMPONENT_DRAWING) == 2
    assert refused.is_error, refused.content
    assert (refused.meta or {})[REFUSAL_META_KEY]["code"] == "version_withdrawn"
    assert paths[before_withdrawal:] == [_SOURCE_DRAWING, _SOURCE_TIMING, old_recipe, old_reference]
    assert [
        (request.method, request.url.path) for request in derived.calls if request.method == "POST"
    ] == [
        ("POST", "/v2/datasets"),
        ("POST", f"/v2/datasets/{expected.dataset_id}/versions"),
    ] * 2
