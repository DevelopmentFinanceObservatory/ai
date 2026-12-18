"""The native component calls use the Studio visitor and the exact edit validator."""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.records.record_verdict import RecordVerdict, Verdict
from common.service.caller import (
    current_visitor_token,
    set_supplied_caller,
    set_supplied_end_caller,
)
from presentation_mcp.assembler.client import _COMPONENTS_ROUTE, PlatformAssembler
from presentation_mcp.assembler.contract import (
    AdmittedRelease,
    Caller,
    ChartLimits,
    Refusal,
    WriteReply,
)
from presentation_mcp.assembler.holder import set_assembler
from presentation_mcp.settings import Settings
from presentation_mcp.tools import ViewSupport, _component_reply
from pydantic import SecretStr

_COMPONENT = "comp_" + "7" * 26
_DATASET = "spec_" + "1" * 32
_VERSION = "cv_" + "2" * 32
_COMPONENT_PATH = f"/v2/components/{_COMPONENT}"
_FRAME = {"spec_id": _DATASET, "content_version": _VERSION}
_INTENT = {
    "type": "line_chart",
    "title": "ODA disbursements",
    "frame_ref": _FRAME,
    "select": {"provider": ["GBR", "USA"], "stat_var": "ODA"},
    "window": {"kind": "latest", "periods": 5},
}


def _jwt(tier: str, offset: int) -> str:
    payload = (
        base64.urlsafe_b64encode(
            json.dumps({"tier": tier, "exp": int(time.time()) + offset}).encode()
        )
        .decode()
        .rstrip("=")
    )
    return f"header.{payload}.signature"


def _client(handler: Any, *, enabled: bool = True) -> PlatformAssembler:
    async def workload() -> dict[str, str]:
        return {"X-Serverless-Authorization": "Bearer cloud-run"}

    return PlatformAssembler(
        settings=Settings(
            v2_components_enabled=enabled,
            dfo_caller_principal=SecretStr("relay"),
            datasets_first_party_principal="legacy-publisher",
        ),
        auth=workload,
        transport=httpx2.MockTransport(handler),
    )


def _chart(*, revision: int = 1, title: str = "ODA disbursements") -> dict[str, Any]:
    return {
        "id": _COMPONENT,
        "kind": "line",
        "revision": revision,
        "payload": {
            "rows": [{"year": 2024, "value": 10.0}],
            "chart": {
                "catalog_version": "test-catalogue",
                "stored_intent": {**_INTENT, "title": title},
                "resolved_payload": {"component_id": _COMPONENT, "revision": revision},
                "fact_summary": {"latest": 10.0},
                "period_mode": "rolling",
                "latest_periods": 5,
            },
        },
    }


@pytest.fixture(autouse=True)
def _verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    async def same_pair(*_args: Any, **_kwargs: Any) -> RecordVerdict:
        return RecordVerdict(verdict=Verdict.SEND_AS_GIVEN)

    monkeypatch.setattr("presentation_mcp.assembler.client.frame_verdict", same_pair)


@pytest.mark.parametrize(
    ("tier", "ttl"), [("user", 120), ("guest", 120), ("guest", 5), ("user", -2)]
)
async def test_chart_writes_keep_intent_and_use_only_a_fresh_visitor(tier: str, ttl: int) -> None:
    requests = []
    credential = _jwt(tier, ttl)

    def reply(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(201, json=_chart())

    async with _client(reply) as client:
        set_supplied_caller("conversation:" + "4" * 32)
        set_supplied_end_caller("ip:" + "5" * 32)
        marker = current_visitor_token.set(credential)
        try:
            drawn = await client.create_component(intent=_INTENT, caller=Caller.FIRST_PARTY)
        finally:
            current_visitor_token.reset(marker)
            set_supplied_caller(None)
            set_supplied_end_caller(None)

    assert isinstance(drawn, WriteReply)
    assert drawn.component_id == _COMPONENT
    assert drawn.fact_summary == {"latest": 10.0}
    assert drawn.period_mode == "rolling"
    assert drawn.tokenless is (ttl < 30)
    (request,) = requests
    assert request.method == "POST"
    assert request.url.path == "/v2/components"
    assert request.headers.get("authorization") == (f"Bearer {credential}" if ttl > 30 else None)
    assert request.headers["x-serverless-authorization"] == "Bearer cloud-run"
    assert request.headers["x-dfo-caller-principal"] == "relay"
    assert request.headers["x-dfo-end-caller"] == "ip:" + "5" * 32
    assert "x-dfo-principal" not in request.headers
    assert json.loads(request.content) == {
        "kind": "line",
        "title": "ODA disbursements",
        "source": {"dataset": _DATASET, "version": _VERSION},
        "select": {"intent": {"select": _INTENT["select"], "window": _INTENT["window"]}},
    }


@pytest.mark.parametrize("etag", ['"current"', 'W/"weak"', "", '"one", "two"'])
async def test_edit_uses_one_strong_plain_get_validator_and_never_retries_conflicts(
    etag: str,
) -> None:
    requests = []
    credential = _jwt("user", 120)

    def reply(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        assert request.url.path == _COMPONENT_PATH
        assert request.headers["authorization"] == f"Bearer {credential}"
        assert request.headers["accept-encoding"] == "identity"
        assert not request.url.query
        if request.method == "GET":
            return httpx2.Response(200, json=_chart(), headers={"ETag": etag})
        assert request.headers["if-match"] == etag
        assert request.headers["content-type"] == "application/merge-patch+json"
        assert json.loads(request.content) == {
            "title": None,
            "select": {"intent": {"select": _INTENT["select"], "window": _INTENT["window"]}},
        }
        return httpx2.Response(
            412, json={"code": "edit_conflict", "detail": "The card changed.", "retryable": False}
        )

    async with _client(reply) as client:
        set_supplied_caller("conversation:" + "4" * 32)
        marker = current_visitor_token.set(credential)
        try:
            edited = await client.revise_component(
                component_id=_COMPONENT,
                patch={"title": None},
                write_token="",
                caller=Caller.FIRST_PARTY,
            )
        finally:
            current_visitor_token.reset(marker)
            set_supplied_caller(None)

    assert isinstance(edited, Refusal)
    if etag == '"current"':
        assert edited.error == "edit_conflict"
        assert [r.method for r in requests] == ["GET", "PATCH"]
    else:
        assert edited.error == "response_invalid"
        assert [r.method for r in requests] == ["GET"]


async def test_tokenless_public_chart_uses_the_end_caller_address() -> None:
    def reply(request: httpx2.Request) -> httpx2.Response:
        assert request.headers["x-dfo-caller"] == "ip:" + "a" * 32
        assert "authorization" not in request.headers
        assert "x-dfo-principal" not in request.headers
        return httpx2.Response(201, json=_chart())

    async with _client(reply) as client:
        set_supplied_caller("ip:" + "a" * 32)
        try:
            component = await client.create_component(intent=_INTENT, caller=Caller.EXTERNAL)
        finally:
            set_supplied_caller(None)
    assert isinstance(component, WriteReply)
    assert component.tokenless is True
    assert component.write_token is None


async def test_native_reads_use_the_saved_revision_and_the_exact_frame_projection() -> None:
    def reply(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == _COMPONENT_PATH:
            assert dict(request.url.params) == {"view": "presentation", "revision": "2"}
            return httpx2.Response(200, json=_chart(revision=2))
        if request.url.path == f"/v2/datasets/{_DATASET}":
            return httpx2.Response(200, json={"latest_version": {"version": _VERSION}})
        assert request.url.path == f"/v2/datasets/{_DATASET}/versions/{_VERSION}"
        assert dict(request.url.params) == {
            "view": "presentation",
            "dimension": "provider",
            "q": "Ken",
        }
        return httpx2.Response(
            200, json={"id": _VERSION, "dataset": _DATASET, "presentation": _FRAME}
        )

    async with _client(reply) as client:
        read = await client.get_component(component_id=_COMPONENT, revision=2)
        frame = await client.get_frame_view(
            frame_ref={"spec_id": _DATASET}, dimension="provider", query="Ken"
        )
    assert not isinstance(read, Refusal)
    assert read["stored_intent"] == _INTENT
    assert read["revision"] == 2
    assert frame == _FRAME


async def test_unmapped_analysis_source_keeps_the_legacy_route() -> None:
    derived = {"spec_id": "ops_" + "8" * 32, "content_version": "ocv_" + "9" * 32}

    def reply(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/presentation/components"
        assert json.loads(request.content)["intent"]["frame_ref"] == derived
        return httpx2.Response(
            201, json={"component_id": "cmp_old", "revision": 1, "fact_summary": {}}
        )

    async with _client(reply) as client:
        read = await client.create_component(
            intent={**_INTENT, "frame_ref": derived}, caller=Caller.FIRST_PARTY
        )
    assert isinstance(read, WriteReply)
    assert read.component_id == "cmp_old"


async def test_component_text_is_fenced_and_has_structured_caller_origin() -> None:
    text = "Keep »\u203a》≫\n\u2028 the note «\u276e\uff1c."
    value = {
        "component_id": _COMPONENT,
        "revision": 1,
        "native_component": {"id": _COMPONENT, "revision": 1, "kind": "note", "text": text},
        "caller_text": {"text": {"origin": "caller", "text": text}},
    }
    result = await _component_reply(
        value, tool="describe_component", views=ViewSupport.UNDECLARED, include_projection="auto"
    )
    assert result.structured_content == {
        "component_id": _COMPONENT,
        "revision": 1,
        "text": {"origin": "caller", "text": text},
    }
    assert result.content[0].text.endswith("«Keep  the note .»")


async def test_legacy_workload_proof_and_visitor_ownership_coexist() -> None:
    invoker = "gcp.header.signature"
    visitor = _jwt("user", 120)
    observed = []

    async def auth() -> dict[str, str]:
        return {"X-Serverless-Authorization": f"Bearer {invoker}"}

    def reply(request: httpx2.Request) -> httpx2.Response:
        observed.append(request.url.path)
        assert request.headers["x-serverless-authorization"] == f"Bearer {invoker}"
        if request.url.path.startswith("/v2/"):
            assert request.headers["authorization"] == f"Bearer {visitor}"
            assert "x-dfo-service-token" not in request.headers
            assert "x-dfo-principal" not in request.headers
            return httpx2.Response(200, json=_chart())
        assert request.headers["x-dfo-service-token"] == invoker
        assert "authorization" not in request.headers
        if request.url.path == _COMPONENTS_ROUTE:
            assert request.headers["x-dfo-principal"] == "legacy-publisher"
            return httpx2.Response(
                201, json={"component_id": "cmp_old", "revision": 1, "fact_summary": {}}
            )
        assert request.headers["x-dfo-principal"] == "legacy-refresh"
        return httpx2.Response(200, json={"status": "current", "frame": _FRAME})

    transport = httpx2.MockTransport(reply)
    config = Settings(
        v2_components_enabled=True,
        dfo_caller_principal=SecretStr("relay"),
        datasets_first_party_principal="legacy-publisher",
    )
    async with (
        PlatformAssembler(settings=config, auth=auth, transport=transport) as assembler,
        LiveApisClient(
            base_url="http://apis",
            auth=auth,
            transport=transport,
            live_refresh_principal="legacy-refresh",
            native_components=True,
            caller_principal="relay",
        ) as live,
    ):
        set_supplied_caller("conversation:" + "4" * 32)
        marker = current_visitor_token.set(visitor)
        try:
            await assembler.create_component(intent=_INTENT, caller=Caller.FIRST_PARTY)
            await live.read_component(component_id=_COMPONENT)
            await assembler.create_component(
                intent={
                    **_INTENT,
                    "frame_ref": {
                        "spec_id": "ops_" + "8" * 32,
                        "content_version": "ocv_" + "9" * 32,
                    },
                },
                caller=Caller.FIRST_PARTY,
            )
            await live.refresh_frame(spec_id=_DATASET, content_version=_VERSION)
        finally:
            current_visitor_token.reset(marker)
            set_supplied_caller(None)

    assert observed == [
        "/v2/components",
        _COMPONENT_PATH,
        _COMPONENTS_ROUTE,
        "/api/datasets/frames/refresh",
    ]


async def _public_creates(
    intent: dict[str, Any], *, times: int = 1
) -> tuple[list[httpx2.Request], list[WriteReply | Refusal]]:
    """The requests and replies of `times` content-keyed creates of `intent`, the form
    `/mcp`'s `chart` sends, from one outside client."""
    requests: list[httpx2.Request] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if request.url.path == "/v2/components":
            return httpx2.Response(201 if len(requests) == 1 else 200, json=_chart())
        return httpx2.Response(
            201, json={"component_id": "cmp_old", "revision": 1, "fact_summary": {}}
        )

    limits = ChartLimits(
        line_chart_series=8, series_per_component=24, table_rows=2000, points_per_series=500
    )
    async with _client(reply) as client:
        set_assembler(client, AdmittedRelease(catalog_version="2026.8.0", limits=limits))
        set_supplied_caller("ip:" + "a" * 32)
        try:
            replies = [
                await client.create_component(
                    intent=json.loads(json.dumps(intent)),
                    caller=Caller.EXTERNAL,
                    rebuild_lost_frames=True,
                    content_keyed=True,
                )
                for _ in range(times)
            ]
        finally:
            set_supplied_caller(None)
            set_assembler(None)
    return requests, replies


async def test_identical_public_creates_post_one_native_request_under_one_caller() -> None:
    """dfo-apis replays a native create on its caller and body, so the two creates must
    differ in neither. No write token goes out or comes back."""
    (first, second), replies = await _public_creates(_INTENT, times=2)

    assert first.url.path == second.url.path == "/v2/components"
    assert first.content == second.content
    assert first.headers["x-dfo-caller"] == second.headers["x-dfo-caller"]
    assert json.loads(first.content)["source"] == {"dataset": _DATASET, "version": _VERSION}
    assert b"cmw_" not in first.content
    for reply in replies:
        assert isinstance(reply, WriteReply)
        assert (reply.component_id, reply.revision) == (_COMPONENT, 1)
        assert reply.write_token is None


async def test_a_public_create_the_native_route_cannot_hold_keeps_its_content_key() -> None:
    derived = {"spec_id": "ops_" + "8" * 32, "content_version": "ocv_" + "9" * 32}
    requests, _ = await _public_creates({**_INTENT, "frame_ref": derived}, times=2)

    assert [request.url.path for request in requests] == [_COMPONENTS_ROUTE] * 2
    first, second = (json.loads(request.content)["write_token"] for request in requests)
    assert first == second


@pytest.mark.parametrize(
    "intent",
    [
        pytest.param({**_INTENT, "frame_ref": {"spec_id": _DATASET}}, id="bare"),
        pytest.param({"kind": "line", "source": {"dataset": _DATASET}}, id="native-body"),
    ],
)
async def test_a_public_create_with_no_fixed_version_refuses_before_any_call(
    intent: dict[str, Any],
) -> None:
    requests, (reply,) = await _public_creates(intent)

    assert isinstance(reply, Refusal)
    assert reply.error == "frame_ref_incomplete"
    assert requests == []
