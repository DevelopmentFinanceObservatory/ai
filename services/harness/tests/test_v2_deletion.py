"""Boot the composed MCP stack and run a native calculation over recorded API responses."""

from __future__ import annotations

import json
import os
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import httpx2
import pytest
from analysis_mcp import server as analysis_server
from common.mcp.meta_keys import STEPS_META_KEY
from fastmcp import Client
from harness.public_mcp.combined import build_combined_mcp
from harness.settings import Settings
from presentation_mcp import server
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.settings import Settings as PresentationSettings
from testkit.apis_clients import only_v2_apis_requests
from testkit.derives import recording
from testkit.stub_transport import StubTransport

from .support.public_mcp.public_mcp_server import RECORDED_RELEASE
from .support.version_frames import AID_FRAME, recorded_version_frames

_CATALOGUE = "/internal/presentation/catalogue"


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

    def reply(request: httpx2.Request) -> httpx2.Response:
        assert (request.method, request.url.path) == ("GET", _CATALOGUE)
        assert request.headers["x-dfo-principal"] == "deletion-check-refresh"
        return httpx2.Response(200, json=json.loads(RECORDED_RELEASE.read_bytes()))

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
    with only_v2_apis_requests() as paths:
        async with (
            Client(build_combined_mcp(settings=Settings(mcp_api_token="test-token"))) as client,
            recorded_version_frames(v2_graph_enabled=True) as derived,
        ):
            tools = {tool.name for tool in await client.list_tools()}
            presentation = {tool.name for tool in await server.mcp.list_tools(run_middleware=False)}
            analysis = {
                tool.name for tool in await analysis_server.mcp.list_tools(run_middleware=False)
            }
            result = await client.call_tool("run_steps", plan, raise_on_error=False)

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
    assert paths.count(_CATALOGUE) == 1
    assert [
        (request.method, request.url.path) for request in derived.calls if request.method == "POST"
    ] == [
        ("POST", "/v2/datasets"),
        ("POST", f"/v2/datasets/{expected.dataset_id}/versions"),
    ]
