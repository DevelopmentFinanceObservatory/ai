"""The rollback component reads and writes keep their routes and proof."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.apis.legacy.datasets import legacy_datasets
from common.materialisation.records.record_verdict import RecordVerdict, Verdict
from common.service.caller import (
    current_visitor_token,
    set_supplied_caller,
)
from common.service.settings import Readers
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.assembler.contract import (
    Caller,
    WriteReply,
)
from presentation_mcp.assembler.legacy.client import _COMPONENTS_ROUTE
from presentation_mcp.settings import Settings
from pydantic import SecretStr
from testkit.stub_transport import StubTransport

from .test_component_credentials import (
    _DATASET,
    _FRAME,
    _INTENT,
    _VERSION,
    _client,
    _jwt,
    _public_creates,
    _verdict,  # noqa: F401 -- autouse fixture
)


@pytest.mark.parametrize("create", [False, True], ids=["read", "create"])
async def test_a_bare_spec_stays_on_the_rollback_surface(
    create: bool,
) -> None:
    legacy = _COMPONENTS_ROUTE if create else f"/api/presentation/frames/{_DATASET}"
    paths: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        assert request.url.path == legacy
        if create:
            return httpx2.Response(201, json={"component_id": "cmp_old", "revision": 1})
        return httpx2.Response(200, json={"dimensions": []})

    async with _client(reply, enabled=False) as client:
        bare = {"spec_id": _DATASET}
        written = (
            await client.create_component(
                intent={**_INTENT, "frame_ref": bare}, caller=Caller.FIRST_PARTY
            )
            if create
            else await client.get_frame_view(frame_ref=bare)
        )
    if create:
        assert isinstance(written, WriteReply)
        assert written.component_id == "cmp_old"
    else:
        assert written == {"dimensions": []}
    assert paths == [legacy]


async def test_unmapped_analysis_source_remains_writable_on_rollback() -> None:
    derived = {"spec_id": "ops_" + "8" * 32, "content_version": "ocv_" + "9" * 32}

    def reply(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/presentation/components"
        assert json.loads(request.content)["intent"]["frame_ref"] == derived
        return httpx2.Response(
            201, json={"component_id": "cmp_old", "revision": 1, "fact_summary": {}}
        )

    async with _client(reply, enabled=False) as client:
        read = await client.create_component(
            intent={**_INTENT, "frame_ref": derived}, caller=Caller.FIRST_PARTY
        )
    assert isinstance(read, WriteReply)
    assert read.component_id == "cmp_old"


async def test_legacy_workload_proof_and_visitor_ownership_coexist() -> None:
    """The rollback services receive workload proof and the operation's grant."""
    invoker = "gcp.header.signature"
    visitor = _jwt("user", 120)
    observed = []

    async def auth() -> dict[str, str]:
        return {"X-Serverless-Authorization": f"Bearer {invoker}"}

    def reply(request: httpx2.Request) -> httpx2.Response:
        observed.append(request.url.path)
        assert request.headers["x-serverless-authorization"] == f"Bearer {invoker}"
        assert request.headers["x-dfo-service-token"] == invoker
        assert "authorization" not in request.headers
        if request.url.path == _COMPONENTS_ROUTE:
            assert request.headers["x-dfo-principal"] == "legacy-publisher"
            return httpx2.Response(
                201, json={"component_id": "cmp_old", "revision": 1, "fact_summary": {}}
            )
        assert request.headers["x-dfo-principal"] == "legacy-refresh"
        return httpx2.Response(200, json={"status": "current", "frame": _FRAME})

    transport = StubTransport(reply, apis=Settings().dfo_apis_url)
    config = Settings(
        api_readers=Readers(native=False),
        dfo_caller_principal=SecretStr("relay"),
        datasets_first_party_principal="legacy-publisher",
        live_refresh_principal=SecretStr("legacy-refresh"),
    )
    async with (
        PlatformAssembler(settings=config, auth=auth, transport=transport) as rollback,
        LiveApisClient(
            base_url="http://apis",
            auth=auth,
            transport=transport,
            live_refresh_principal="legacy-refresh",
            caller_principal="relay",
        ) as live,
    ):
        set_supplied_caller("conversation:" + "4" * 32)
        marker = current_visitor_token.set(visitor)
        try:
            await rollback.create_component(
                intent={
                    **_INTENT,
                    "frame_ref": {
                        "spec_id": "ops_" + "8" * 32,
                        "content_version": "ocv_" + "9" * 32,
                    },
                },
                caller=Caller.FIRST_PARTY,
            )
            await legacy_datasets(live).refresh_frame(spec_id=_DATASET, content_version=_VERSION)
        finally:
            current_visitor_token.reset(marker)
            set_supplied_caller(None)

    assert observed == [
        _COMPONENTS_ROUTE,
        "/api/datasets/frames/refresh",
    ]


async def test_a_public_create_with_v2_off_keeps_its_content_key() -> None:
    derived = {"spec_id": "ops_" + "8" * 32, "content_version": "ocv_" + "9" * 32}
    requests, _ = await _public_creates({**_INTENT, "frame_ref": derived}, times=2, enabled=False)

    assert [request.url.path for request in requests] == [_COMPONENTS_ROUTE] * 2
    first, second = (json.loads(request.content)["write_token"] for request in requests)
    assert first == second


async def test_a_known_old_frame_uses_the_legacy_route_with_the_switch_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    earlier = {"dimensions": []}

    async def recorded(*_args: Any, **_kwargs: Any) -> RecordVerdict:
        return RecordVerdict(verdict=Verdict.SEND_AS_GIVEN, legacy=True)

    def reply(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == f"/api/presentation/frames/{_DATASET}/{_VERSION}"
        return httpx2.Response(200, json=earlier)

    monkeypatch.setattr("presentation_mcp.assembler.client.frame_verdict", recorded)
    async with _client(reply, enabled=False) as client:
        assert await client.get_frame_view(frame_ref=_FRAME) == earlier
