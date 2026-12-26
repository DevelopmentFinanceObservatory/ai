from __future__ import annotations

import httpx2
import pytest
from common.apis.auth import SERVICE_TOKEN_HEADER, TOKEN_HEADER
from common.apis.client import PRINCIPAL_HEADER, LiveApisClient
from common.apis.errors import LiveApisError, LiveApisNotConfigured
from common.materialisation.frame_ref import FrameRef
from testkit.stub_transport import off_contract
from testkit.v2_contract import problem_response

_OLD = FrameRef(spec_id="ops_" + "1" * 32, content_version="ocv_" + "2" * 32)
_CANONICAL = FrameRef(spec_id="spec_" + "3" * 32, content_version="cv_" + "4" * 32)


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (200, None),
        (404, "version_unknown"),
        (409, "identity_quarantined"),
        (410, "version_expired"),
        (410, "version_withdrawn"),
        (403, "forbidden"),
        (503, "service_unavailable"),
        (308, "response_invalid"),
        (200, "response_invalid"),
    ],
)
async def test_exact_saved_reference(status: int, code: str | None) -> None:
    requests: list[httpx2.Request] = []

    async def auth() -> dict[str, str]:
        return {"Authorization": "Bearer workload.id.token"}

    def reply(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        assert request.url.path == (
            f"/internal/presentation/datasets/{_OLD.spec_id}/versions/"
            f"{_OLD.content_version}/reference"
        )
        assert request.headers[PRINCIPAL_HEADER] == "refresh-grant"
        assert request.headers[TOKEN_HEADER] == "Bearer workload.id.token"
        assert request.headers[SERVICE_TOKEN_HEADER] == "workload.id.token"
        assert "Authorization" not in request.headers
        if status == 308:
            return off_contract(
                httpx2.Response(308, headers={"Location": "https://other.invalid/reference"}),
                reason="the reference route does not redirect",
            )
        if status == 200:
            dataset = _CANONICAL.spec_id if code is None else _OLD.spec_id
            response = httpx2.Response(
                200, json={"dataset": dataset, "version": _CANONICAL.content_version}
            )
            if code is not None:
                return off_contract(response, reason="the returned dataset is not a canonical Spec")
            return response
        assert code is not None
        return problem_response(code)

    async with LiveApisClient(
        base_url="https://apis.test",
        auth=auth,
        live_refresh_principal="refresh-grant",
        transport=httpx2.MockTransport(reply),
    ) as client:
        if code is None:
            assert await client.read_saved_frame(_OLD) == _CANONICAL
        else:
            with pytest.raises(LiveApisError) as refused:
                await client.read_saved_frame(_OLD)
            assert refused.value.code == code
    assert len(requests) == 1


async def test_exact_saved_reference_requires_the_refresh_grant_before_sending() -> None:
    def reply(request: httpx2.Request) -> httpx2.Response:
        pytest.fail(f"unexpected request {request.url}")

    async with LiveApisClient(
        base_url="https://apis.test", transport=httpx2.MockTransport(reply)
    ) as client:
        with pytest.raises(LiveApisNotConfigured):
            await client.read_saved_frame(_OLD)
