"""Rollback preserves reads on both dataset surfaces."""

import httpx2
from common.service.settings import Readers
from testkit.v2_contract import dataset

from ..support.upstream_client import _client, _settings

_SPEC = "spec_" + "1" * 32
_V2 = f"/v2/datasets/{_SPEC}"
_LEGACY = f"/api/datasets/{_SPEC}"


async def test_wire_allows_native_and_legacy_routes_in_rollback() -> None:
    calls: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        calls.append(request.url.path)
        return httpx2.Response(200, json=dataset(_SPEC))

    async with _client(
        reply, settings=_settings(api_readers=Readers(native=False), live_refresh_principal="read")
    ) as client:
        response = await client.request("GET", _V2, route=_V2, params={"q": "/api"})
        assert response.json()["id"] == _SPEC
        response = await client.request("GET", _LEGACY, route=_LEGACY)
        assert response.json()["id"] == _SPEC

    assert calls == [_V2, _LEGACY]
