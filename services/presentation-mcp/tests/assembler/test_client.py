"""The native catalogue read and the assembler's local frame validation."""

import json
from collections.abc import Callable
from pathlib import Path

import httpx2
import pytest
from common.service.settings import Readers
from presentation_mcp.assembler import refusals
from presentation_mcp.assembler.client import PlatformAssembler
from presentation_mcp.assembler.errors import PlatformError
from presentation_mcp.assembler.refusals import PRINCIPAL_HEADER
from presentation_mcp.settings import Settings
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import check_body

_LIVE_PRINCIPAL = "live-refresh"
_CATALOGUE = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "release.json").read_text(encoding="utf-8")
)


def _assembler(handler: Callable[[httpx2.Request], httpx2.Response]) -> PlatformAssembler:
    settings = Settings(api_readers=Readers(native=True), live_refresh_principal=_LIVE_PRINCIPAL)
    return PlatformAssembler(
        settings=settings, transport=StubTransport(handler, apis=settings.dfo_apis_url)
    )


def _counting_handler(
    response: httpx2.Response,
) -> tuple[list[httpx2.Request], Callable[[httpx2.Request], httpx2.Response]]:
    requests: list[httpx2.Request] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return response

    return requests, reply


async def test_v2_release_reads_the_first_party_catalogue() -> None:
    check_body("PresentationCatalogue", _CATALOGUE)
    requests, handler = _counting_handler(httpx2.Response(200, json=_CATALOGUE))
    async with _assembler(handler) as assembler:
        document = await assembler.release()

    assert document == _CATALOGUE
    (request,) = requests
    assert request.method == "GET"
    assert request.url.path == "/internal/presentation/catalogue"
    assert not request.url.query
    assert request.headers[PRINCIPAL_HEADER] == _LIVE_PRINCIPAL


async def test_v2_release_fails_closed_when_the_catalogue_is_not_an_object() -> None:
    requests, handler = _counting_handler(
        off_contract(
            httpx2.Response(200, json=[_CATALOGUE]),
            reason="a catalogue that is no object, which the client must refuse",
        )
    )
    async with _assembler(handler) as assembler:
        with pytest.raises(PlatformError, match="code=response_invalid"):
            await assembler.release()

    assert [request.url.path for request in requests] == ["/internal/presentation/catalogue"]


def test_a_bare_ops_id_is_echoed_capped() -> None:
    detail = refusals.frame_ref_incomplete("ops_" + "x" * 5000).detail

    assert "...(truncated)" in detail
    assert len(detail) < 500
