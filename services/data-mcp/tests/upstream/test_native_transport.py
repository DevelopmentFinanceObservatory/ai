"""Native clients cannot send credentials to a legacy API, including on redirects."""

import httpx2
import pytest
from common.service.settings import Readers
from data_mcp.upstream.errors import UpstreamError
from testkit.stub_transport import off_contract
from testkit.v2_contract import dataset

from ..support.upstream_client import _client, _settings

_SPEC = "spec_" + "1" * 32
_V2 = f"/v2/datasets/{_SPEC}"


@pytest.mark.parametrize("redirect", [False, True])
async def test_native_wire_rejects_legacy_destination_before_sending(redirect: bool) -> None:
    calls: list[str] = []
    destination = f"/v2/%2e%2e/%2561pi/datasets/{_SPEC}"

    def reply(request: httpx2.Request) -> httpx2.Response:
        calls.append(request.url.path)
        if request.url.path == _V2:
            return off_contract(
                httpx2.Response(308, headers={"Location": destination}),
                reason="a native reader must refuse a redirect to a legacy API",
            )
        return off_contract(
            httpx2.Response(200, json={"ok": True}),
            reason="the native client must refuse this target before sending any request",
        )

    async with _client(
        reply, settings=_settings(api_readers=Readers(native=True), live_refresh_principal="read")
    ) as client:
        # The production client hands redirects back to callers. The guard must also
        # run at each send if the underlying transport is told to follow them.
        client._client.follow_redirects = redirect
        with pytest.raises(UpstreamError) as refused:
            await client.request("GET", _V2 if redirect else destination, route=_V2)

    assert (refused.value.code, refused.value.retryable) == ("legacy_route_disabled", False)
    assert refused.value.attempts == 1
    assert calls == ([_V2] if redirect else [])


async def test_wire_allows_native_routes() -> None:
    calls: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        calls.append(request.url.path)
        return httpx2.Response(200, json=dataset(_SPEC))

    async with _client(
        reply, settings=_settings(api_readers=Readers(native=True), live_refresh_principal="read")
    ) as client:
        response = await client.request("GET", _V2, route=_V2, params={"q": "/api"})
        assert response.json()["id"] == _SPEC

    assert calls == [_V2]
