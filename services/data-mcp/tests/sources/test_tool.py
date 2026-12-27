"""Tests for the `sources` tool: the catalogue digest, one dataset's documentation, and refusals."""

from __future__ import annotations

from typing import Any

import httpx2
import pytest
from common.service.settings import Readers
from data_mcp.server import mcp
from data_mcp.settings import Settings
from data_mcp.sources import named
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.catalogue_counts import read_catalogue_counts
from data_mcp.upstream.client import UpstreamClient
from fastmcp import Client
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import problem_response, service_document

from ..support.upstream_client import _client


def _search_catalogue() -> dict[str, Any]:
    """The search catalogue counts as the Search catalogue reports them."""
    return {
        "catalogue_version": "2026-10-11T04:00:00Z",
        "counts": {
            "indicators": 108905,
            "datasets": 92,
            "publishers": 42,
            "countries": 230,
            "aid": {"donors": 172, "recipients": 235, "years": {"first": 1960, "last": 2024}},
        },
        "examples": [],
    }


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (problem_response("not_found"), "node_not_held"),
        # The routing 404 of a dfo-apis that mounts no `/v2/graph` route.
        (
            off_contract(
                httpx2.Response(404, json={"detail": "Not Found"}),
                reason="an unmounted route group answers 404",
            ),
            "upstream_error",
        ),
        (problem_response("rate_limited", retry_after=7), "upstream_error"),
    ],
    ids=["unknown-node", "route-absent", "rate-limited"],
)
async def test_only_a_v2_not_found_says_the_deployment_holds_no_such_source(
    answer: httpx2.Response, code: str
) -> None:
    def reply(request: httpx2.Request) -> httpx2.Response:
        # `/v2` is what tells a mounted group's `not_found` from an absent one's.
        if request.url.path == "/v2":
            return httpx2.Response(200, json=service_document())
        return answer

    settings = Settings(
        api_readers=Readers(native=True),
        live_refresh_principal="live-refresh",
        upstream_max_attempts=1,
    )
    transport = StubTransport(reply, apis=settings.dfo_apis_url)
    async with UpstreamClient(settings=settings, transport=transport) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "sources", {"ref": "provenance/Nope"}, raise_on_error=False
            )

    assert result.structured_content is not None
    assert result.structured_content["code"] == code


def test_a_result_with_no_line_break_under_the_cap_is_cut_at_the_cap() -> None:
    content = "x" * 5_000

    bounded = named.bounded(content, what="datasets", cap=1_000)

    assert bounded.startswith("x" * 800 + "\n[Cut to fit one result: 1 more lines of datasets")


async def test_v2_counts_only_read_the_published_search_catalogue() -> None:
    paths: list[str] = []

    def serve(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        assert request.headers["x-dfo-principal"] == "live-refresh"
        body = _search_catalogue()
        counts = body["counts"]
        empty = {"indicators": 0, "datasets": 0, "publishers": 0}
        counts["by_origin"] = {
            "dfo": {key: counts[key] for key in empty},
            "data_commons": empty,
            "un": empty,
        }
        return httpx2.Response(200, json=body)

    async with _client(
        serve,
        settings=Settings(api_readers=Readers(native=True), live_refresh_principal="live-refresh"),
    ) as upstream:
        client_holder.set_client(upstream)
        try:
            version, counts = await read_catalogue_counts()
        finally:
            client_holder.set_client(None)
    assert paths == ["/internal/search/catalogue"]
    assert version == _search_catalogue()["catalogue_version"]
    assert counts.countries == 230
