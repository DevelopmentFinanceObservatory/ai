"""Check the live API client against recorded v2 datasets and dataset versions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.client import PRINCIPAL_HEADER, LiveApisClient
from presentation_mcp.assembler.contract import period_members
from testkit.derives import recording
from testkit.stub_transport import StubTransport

PAIRS: dict[str, dict[str, Any]] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "dfo_apis_live_refresh_wire_pairs.json").read_text()
)["pairs"]

_RECORDED_READS = tuple(
    exchange
    for exchange in recording("sources").exchanges
    if exchange["method"] == "GET" and exchange["reply"]["status"] == 200
)


@pytest.mark.parametrize("exchange", _RECORDED_READS, ids=lambda item: item["path"])
async def test_the_client_sends_the_recorded_request_and_reads_the_recorded_answer(
    exchange: dict[str, Any],
) -> None:
    requests: list[httpx2.Request] = []
    expected = exchange["reply"]

    def answer(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            expected["status"], headers=expected["headers"], json=expected["body"]
        )

    dataset_id, *rest = exchange["path"].removeprefix("/v2/datasets/").split("/")
    async with LiveApisClient(
        base_url="http://apis.test", transport=StubTransport(answer, apis="http://apis.test")
    ) as client:
        if rest:
            segment, cv = rest
            assert segment == "versions"
            result = await client.read_dataset_version(dataset_id=dataset_id, content_version=cv)
        else:
            result = await client.read_dataset(dataset_id=dataset_id)

    (request,) = requests
    assert (request.method, request.url.path) == (exchange["method"], exchange["path"])
    assert request.content == (exchange["body"] or b"")
    assert not request.url.query
    assert PRINCIPAL_HEADER not in request.headers
    assert result == expected["body"]


@pytest.mark.parametrize(
    ("name", "period"),
    [
        (
            "component_read.at_revision",
            {
                "period_mode": "rolling",
                "period_start": "2022",
                "period_end": "2024",
                "period_grain": "year",
            },
        ),
        (
            "render.derived_card_with_anchor_warning",
            {
                "period_mode": "rolling",
                "period_start": "2024",
                "period_end": "2025",
                "latest_periods": 2,
                "period_grain": "year",
            },
        ),
    ],
)
def test_the_recorded_card_reads_state_the_period_members_presentation_mcp_keeps(
    name: str, period: dict[str, object]
) -> None:
    """presentation-mcp keeps each period member a recorded card read states
    (`period_members`), and a member apis states as null is left out."""
    assert period_members(PAIRS[name]["response"]["body"]) == period
