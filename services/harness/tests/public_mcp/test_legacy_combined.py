"""Combined MCP checks that require the rollback upstream routes."""

from __future__ import annotations

import json
import re
from collections.abc import (
    Callable,
)
from typing import Any

import httpx2
import pytest
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.stores.holder import get_store as get_frame_store
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import DefinitionStoreUnavailable
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from harness.public_mcp.combined import (
    CHILDREN,
    build_combined_mcp,
)
from harness.public_mcp.ops.executor import ChildExecutor
from harness.public_mcp.server.middleware import public_tool
from harness.settings import Settings
from mcp import MCPError
from mcp import types as mt
from presentation_mcp import server
from presentation_mcp.assembler.client import PlatformAssembler
from testkit.harness.data_mcp_definitions import (
    SearchStub,
)
from testkit.stub_transport import StubTransport
from testkit.v2_contract import (
    problem_response,
)

from ..support.public_mcp.public_mcp_server import (
    STUB_RELEASE,
    TOKEN,
    envelope_of,
)
from ..support.resolved_revision import resolved_revision
from .test_combined import (  # noqa: F401 -- pytest fixtures
    _BARE_UNSTORED,
    _CLIENT_TIMEOUT_S,
    _DRAWN_CHART,
    _DRAWN_FRAME,
    _SKILL_URI,
    LINE_CHART_INTENT,
    STALL_LIMIT_S,
    _bare_call_client,
    _call_public,
    _card_unit_platform,
    _CardUnits,
    _limited_app,
    _names,
    _one_step,
    _StalledUpstream,
    _stub_platform,
    stalled_upstream,
)

_LOST_SPEC = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "d" * 32}


_LOST_OPS = {"spec_id": "ops_" + "1" * 32, "content_version": "ocv_" + "d" * 32}


def _rebuilt_pair(lost: dict[str, str]) -> dict[str, str]:
    """The pair `_losing_platform` builds `lost` again as."""
    return {**lost, "content_version": lost["content_version"][:-32] + "9" * 32}


def _losing_platform(
    requests: list[httpx2.Request], lost: dict[str, str], *, status: int, retryable: bool
) -> Callable[..., PlatformAssembler]:
    """A factory for `presentation_mcp.assembler.client.PlatformAssembler` over a platform that
    serves `STUB_RELEASE`, refuses `lost` as `frame_unavailable` with `status` and
    `retryable`, and holds `_rebuilt_pair` of it. That is the Spec's newest version,
    read or drawn when the spec_id comes alone, or the pair the analysis runner's
    replay computes. `requests` records every call but the release."""
    refused = httpx2.Response(
        status,
        json={
            "code": "frame_unavailable",
            "retryable": retryable,
            "detail": "gone",
            "cause": {"code": "expired" if retryable else "unknown"},
        },
    )
    rebuilt = _rebuilt_pair(lost)
    envelope = resolved_revision("line_chart", component_id="cmp_1", revision=1)
    envelope = {**envelope, "provenance": {**envelope["provenance"], "inputs": [rebuilt]}}

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/presentation/release":
            return httpx2.Response(200, json=STUB_RELEASE)
        requests.append(request)
        if request.method == "GET":
            if request.url.path.endswith(lost["content_version"]):
                return refused
            return httpx2.Response(200, json={**rebuilt, "dimensions": {}})
        if request.url.path == "/api/datasets/analysis":
            member = {
                "spec": {"spec_id": rebuilt["spec_id"]},
                "content_version": rebuilt["content_version"],
            }
            return httpx2.Response(200, json={"ref": {"members": [member]}})
        if json.loads(request.content)["intent"]["frame_ref"] == lost:
            return refused
        body = {
            "component_id": "cmp_1",
            "revision": 1,
            "fact_summary": {},
            "resolved_payload": envelope,
            "write_token": "cmw_stub1",
        }
        return httpx2.Response(201, json=body)

    def factory(*, settings: Any, auth: Any = None) -> PlatformAssembler:
        return PlatformAssembler(
            settings=settings,
            auth=auth,
            transport=StubTransport(handler, apis=settings.dfo_apis_url),
        )

    return factory


class _RollbackCardUnits(_CardUnits):
    def answer(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/presentation/release":
            return httpx2.Response(200, json=STUB_RELEASE)
        body = json.loads(request.content)
        token = body["write_token"]
        self.tokens.append(token)
        if token in self.minted:
            sent, reply = self.minted[token]
            if sent != body["intent"]:
                return httpx2.Response(400, json={"code": "request_invalid", "detail": "reused"})
            return httpx2.Response(200, json=reply)
        component_id = f"cmp_{len(self.minted) + 1}"
        reply = {
            "component_id": component_id,
            "revision": 1,
            "fact_summary": {},
            "resolved_payload": resolved_revision(
                "line_chart", component_id=component_id, revision=1
            ),
            "write_token": token,
        }
        self.minted[token] = (body["intent"], reply)
        return httpx2.Response(201, json=reply)


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("chart", _DRAWN_CHART), ("run_steps", _one_step("chart", _DRAWN_CHART))],
    ids=["chart", "run_steps chart step"],
)
async def test_two_identical_public_charts_are_one_component_and_one_card_unit(
    tool: str, arguments: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A public create keys its write token on the body it posts
    (`presentation_mcp.server.PUBLIC_SHAPES` forces `content_keyed`), so the same call
    sent twice posts one token, dfo-apis replays the first create, and both answers name
    one `cmp_` id at revision 1 for one card unit. Neither names the token."""
    units = _RollbackCardUnits()
    monkeypatch.setattr(server, "PlatformAssembler", _card_unit_platform(units))

    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        frame = FrameRef(**_DRAWN_FRAME)
        await get_frame_store().put_mint_record(MintRecord(frame=frame, dataset=frame, options={}))
        results = [await client.call_tool(tool, arguments, raise_on_error=False) for _ in range(2)]

    texts = [
        "\n".join(b.text for b in result.content if isinstance(b, mt.TextContent))
        for result in results
    ]
    assert [result.is_error for result in results] == [False, False], texts
    assert len(units.tokens) == 2
    assert len(set(units.tokens)) == 1
    assert units.spent == 1
    assert [re.findall(r"\bcmp_\w+", text)[:1] for text in texts] == [["cmp_1"], ["cmp_1"]]
    assert all("revision 1" in text or tool == "run_steps" for text in texts), texts
    for result, text in zip(results, texts, strict=True):
        assert units.tokens[0] not in text
        assert "cmw_" not in text
        assert "cmw_" not in json.dumps([result.meta, result.structured_content])


async def test_only_a_public_write_is_keyed_on_its_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same create sent twice through the public path (`ChildExecutor`, which applies
    `PublicShape.forced`) spends one card unit; sent twice to presentation-mcp directly,
    as Studio sends it, it draws a random token each time and spends two."""
    units = _RollbackCardUnits()
    monkeypatch.setattr(server, "PlatformAssembler", _card_unit_platform(units))
    intent = {**LINE_CHART_INTENT, "frame_ref": _DRAWN_FRAME}

    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))):
        frame = FrameRef(**_DRAWN_FRAME)
        await get_frame_store().put_mint_record(MintRecord(frame=frame, dataset=frame, options={}))
        for _ in range(2):
            written = await ChildExecutor(servers=CHILDREN).call(
                "write_component", {"intent": intent}
            )
            assert written.ok, written.text
        public = units.spent
        for _ in range(2):
            await server.mcp.call_tool("write_component", {"intent": intent})

    assert public == 1
    assert units.spent == 3


def _lost_frame_arguments(name: str, lost: dict[str, str]) -> dict[str, Any]:
    if name == "describe_frame":
        return {"frame_ref": lost}
    return {"intent": {**LINE_CHART_INTENT, "frame_ref": lost}}


@pytest.mark.parametrize("store_reads", [True, False], ids=["v2-or-unheld", "store-down"])
async def test_a_spec_this_service_cannot_read_is_left_for_dfo_apis_to_answer(
    store_reads: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An id the definition store does not hold, a `/v2` dataset's among them, runs as
    sent."""
    requests: list[httpx2.Request] = []
    search = SearchStub()

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.url.path.startswith("/v2/datasets/"):
            return problem_response("dataset_unknown")
        return httpx2.Response(
            404, json={"code": "spec_not_found", "detail": "unknown", "retryable": False}
        )

    async def store_down(*_: object, **__: object) -> None:
        raise DefinitionStoreUnavailable("down")

    if not store_reads:
        monkeypatch.setattr(InMemoryDefinitionStore, "get", store_down)
    async with _bare_call_client(handler, monkeypatch, search) as client:
        result = await _call_public(
            client, "aggregate", {"frame_ref": {"spec_id": _BARE_UNSTORED}, "aggregation": "sum"}
        )

    # dfo-apis serves no `/v2` dataset under the id, so it goes to the runner as a Spec.
    assert [request.url.path for request in requests] == [
        f"/v2/datasets/{_BARE_UNSTORED}",
        "/api/datasets/analysis",
    ]
    assert _BARE_UNSTORED in _names(requests[-1])
    assert search.imported == []
    assert envelope_of(result)["code"] == "frame_not_held"


@pytest.mark.parametrize("name", ["describe_frame", "write_component"])
@pytest.mark.parametrize("retryable", [False, True], ids=["lost", "expired"])
@pytest.mark.parametrize(
    ("lost", "calls"),
    [
        # The refused call, then the newest version's read or create. A public create is
        # content-keyed, so it reads the newest version's pair before it creates.
        pytest.param(_LOST_SPEC, 2, id="spec_"),
        # The refused call, the replay, then the replayed pair's read or create.
        pytest.param(_LOST_OPS, 3, id="ops_"),
    ],
)
async def test_a_public_presentation_call_builds_a_lost_frame_again(
    name: str,
    retryable: bool,
    lost: dict[str, str],
    calls: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A public call forces `rebuild_lost_frames`, which the tool's public shape leaves
    out, so a frame the platform no longer holds is built again, a `spec_` frame at its
    newest version and an `ops_` frame by replaying its recipe, and the reply names
    both versions. Studio's call keeps `frame_unavailable`
    (presentation-mcp's `test_the_mount_refuses_a_lost_pair_frame_unavailable`)."""
    requests: list[httpx2.Request] = []
    monkeypatch.setattr(
        server,
        "PlatformAssembler",
        _losing_platform(requests, lost, status=404, retryable=retryable),
    )

    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        if lost is _LOST_SPEC:
            frame = FrameRef(**lost)
            await get_frame_store().put_mint_record(
                MintRecord(frame=frame, dataset=frame, options={})
            )
        result = await _call_public(client, name, _lost_frame_arguments(name, lost))
        served = await server.mcp.get_tool(name)

    assert served is not None
    assert "rebuild_lost_frames" not in public_tool(served).parameters["properties"]
    assert result.ok
    text = "\n".join(block.text for block in result.content if isinstance(block, mt.TextContent))
    assert lost["content_version"] in text
    assert _rebuilt_pair(lost)["content_version"] in text
    keyed_read = name == "write_component" and lost is _LOST_SPEC
    assert len(requests) == calls + keyed_read


@pytest.mark.parametrize("name", ["describe_frame", "write_component"])
@pytest.mark.parametrize("lost", [_LOST_SPEC, _LOST_OPS], ids=["spec_", "ops_"])
async def test_a_public_presentation_call_passes_back_a_503_frame_unavailable(
    name: str, lost: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 503 `frame_unavailable` is a failed read, so the public call refuses it as
    retryable and builds nothing."""
    requests: list[httpx2.Request] = []
    monkeypatch.setattr(
        server,
        "PlatformAssembler",
        _losing_platform(requests, lost, status=503, retryable=True),
    )

    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        result = await _call_public(client, name, _lost_frame_arguments(name, lost))

    envelope = envelope_of(result)
    assert (envelope["code"], envelope["retry_mode"]) == ("frame_unavailable", "retry_after_delay")
    first = requests[0]
    assert all(
        (request.method, request.url.path) == (first.method, first.url.path) for request in requests
    )


async def test_a_stalled_resource_read_is_stopped_at_the_limit(
    stalled_upstream: _StalledUpstream,  # noqa: F811 -- imported fixture
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    app = _limited_app(call_limit_s=STALL_LIMIT_S)

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN), timeout=_CLIENT_TIMEOUT_S) as client,
    ):
        with pytest.raises(MCPError) as raised:
            await client.read_resource(_SKILL_URI)

    assert str(raised.value) == (
        f"service_unavailable: reading this resource did not finish within the {STALL_LIMIT_S:g} seconds "
        "this server allows a request, so it was stopped. Read it again after 5 seconds."
    )
    assert stalled_upstream.received == ["/api/skills/oda-dac1/resources/SKILL.md"]
    assert stalled_upstream.cancelled == ["/api/skills/oda-dac1/resources/SKILL.md"]
