"""Boot the composed MCP stack, calculate a version, and write a native chart."""

from __future__ import annotations

import json
import os
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import httpx2
import pytest
from analysis_mcp import server as analysis_server
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import get_store
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import REFUSAL_META_KEY, STEPS_META_KEY
from data_mcp.settings import Settings as DataSettings
from data_mcp.upstream.client import UpstreamClient
from dfo_frame_grammar import Frame
from fastmcp import Client
from harness.public_mcp.combined import build_combined_mcp
from harness.settings import Settings
from mcp.types import TextContent
from presentation_mcp import server
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.settings import Settings as PresentationSettings
from testkit.apis_clients import only_v2_apis_requests
from testkit.derives import recording
from testkit.stub_transport import StubTransport
from testkit.v2_contract import check_body, check_header, component, problem_response, version_facts

from .support.public_mcp.public_mcp_server import RECORDED_RELEASE
from .support.resolved_revision import resolved_revision
from .support.version_frames import AID_FRAME, recorded_version_frames

_CATALOGUE = "/internal/presentation/catalogue"
_CHART_DATASET = "spec_" + "7" * 32
_CHART_VERSION = "cv_" + "8" * 32
_CHART_FRAME = {"spec_id": _CHART_DATASET, "content_version": _CHART_VERSION}
_CHART_TITLE = "Aid from Germany"
_COMPONENT = "comp_" + "9" * 26
_SOURCE_DRAWING = (
    f"/internal/presentation/datasets/{_CHART_DATASET}/versions/{_CHART_VERSION}/drawing"
)
_SOURCE_TIMING = (
    f"/internal/presentation/datasets/{_CHART_DATASET}/versions/{_CHART_VERSION}/reference"
)
_COMPONENT_DRAWING = f"/internal/presentation/components/{_COMPONENT}/drawing"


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
    deleted = os.environ.get("DFO_V1_DELETION_CHECK") == "1"
    if deleted:
        checkout = Path(__file__).resolve().parents[3]
        entries = (checkout / "v1-folders.txt").read_text().splitlines()
        assert entries
        for path in entries:
            assert not (checkout / path).exists(), path
            module = path.split("/src/", 1)[1].replace("/", ".")
            assert find_spec(module) is None, module

    monkeypatch.setenv("V2_GRAPH_ENABLED", "true")
    monkeypatch.setenv("V2_PRESENTATION_ENABLED", "true")
    monkeypatch.setenv("V2_COMPONENTS_ENABLED", "true")
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "deletion-check-refresh")
    monkeypatch.setenv("PRESENTATION_RELEASE_REQUIRED", "true")
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", "deletion-check-caller")

    authored: list[dict[str, Any]] = []
    withdrawn = False

    def reply(request: httpx2.Request) -> httpx2.Response:
        match (request.method, request.url.path):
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

    def platform(*, settings: PresentationSettings, auth: Any = None) -> PlatformAssembler:
        return PlatformAssembler(
            settings=settings, transport=StubTransport(reply, apis=settings.dfo_apis_url)
        )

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
        settings=data_settings, transport=StubTransport(reply, apis=data_settings.dfo_apis_url)
    )
    monkeypatch.setattr("harness.cards.rolling.cards.data_client", lambda: data)
    with only_v2_apis_requests() as paths:
        async with (
            data,
            Client(build_combined_mcp(settings=Settings(mcp_api_token="test-token"))) as client,
            recorded_version_frames(v2_graph_enabled=True) as derived,
        ):
            tools = {tool.name for tool in await client.list_tools()}
            presentation = {tool.name for tool in await server.mcp.list_tools(run_middleware=False)}
            analysis = {
                tool.name for tool in await analysis_server.mcp.list_tools(run_middleware=False)
            }
            result = await client.call_tool("run_steps", plan, raise_on_error=False)
            await _store_chart_frame()
            args = {"frame_ref": _CHART_FRAME, "recipe": "trend", "title": _CHART_TITLE}
            chart = await client.call_tool("chart", args, raise_on_error=False)
            before_withdrawal = len(paths)
            withdrawn = True
            refused = await client.call_tool("chart", args, raise_on_error=False)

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
    assert not chart.is_error, chart.content
    assert any(
        isinstance(block, TextContent) and _COMPONENT in block.text for block in chart.content
    )
    assert [
        path
        for path in paths[:before_withdrawal]
        if path
        in {_CATALOGUE, _SOURCE_DRAWING, _SOURCE_TIMING, _COMPONENT_DRAWING, "/v2/components"}
    ] == [
        _CATALOGUE,
        _SOURCE_DRAWING,
        _SOURCE_TIMING,  # Check whether the proposed chart rolls.
        _SOURCE_TIMING,  # Recheck once at write admission.
        "/v2/components",
        _COMPONENT_DRAWING,
    ]
    assert refused.is_error, refused.content
    assert (refused.meta or {})[REFUSAL_META_KEY]["code"] == "version_withdrawn"
    assert paths[before_withdrawal:] == [_SOURCE_DRAWING, _SOURCE_TIMING]
    assert [
        (request.method, request.url.path) for request in derived.calls if request.method == "POST"
    ] == [
        ("POST", "/v2/datasets"),
        ("POST", f"/v2/datasets/{expected.dataset_id}/versions"),
    ]
