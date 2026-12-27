"""No signed URL survives a full search -> get_data sequence.

One `Client(mcp)` session, one `httpx2.MockTransport` handler routing by path, walking
every step a real caller takes: `search` answers a dataset id from route 4, and
`get_data` reads that dataset's stored version through the `/v2` version routes, whose
file route redirects to a signed storage URL. The signed URL is the one place a caller
could be handed storage access, so no tool result may carry it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.materialisation.frame_codec import (
    frame_from_verified_parquet_bytes,
    frame_to_parquet_bytes,
)
from common.materialisation.stores.holder import set_store as set_frame_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.service.settings import Readers
from data_mcp.get_data import version_path
from data_mcp.server import mcp
from data_mcp.upstream import holder as client_holder
from dfo_frame_grammar import Frame, frame_sha256
from fastmcp import Client
from testkit.net import no_network  # noqa: F401 (imported for its autouse fixture)
from testkit.stub_transport import StubTransport
from testkit.v2_contract import check_body

from ..support.get_data_tool import NODES_PATH, not_held_nodes
from ..support.upstream_client import SyncHandler, _client, _settings

_ANSWER_NAME = (
    "aggregate--aggregate-health-population-oda-germany-by-sector--answers--"
    "aaa42c719ab84e39.answer_meta_org_one_dfo_1search_envelope.json"
)
_ANSWER = json.loads((Path(__file__).parents[1] / "fixtures-v2" / _ANSWER_NAME).read_text())
_DATASET = _ANSWER["parts"][0]["dataset"]["id"]
_CV = "cv_" + "c" * 32
_VERSIONS = f"/v2/datasets/{_DATASET}/versions"
_ROWS = f"{_VERSIONS}/{_CV}/data"
_SIGNED_URL = "https://storage.test/working/never-in-a-tool-result.parquet?ttl=300"

_PARQUET = frame_to_parquet_bytes(
    Frame.build(
        role_keys=["observationAbout"],
        rows=[
            {
                "stat_var": "dcid:Test",
                "observationAbout": "country/KEN",
                "time_period": "2023",
                "value": 1.5,
            }
        ],
    )
)


def _facts() -> dict[str, Any]:
    """The facts route 8 serves for the stored version of `_DATASET`, held to the
    contract's `VersionFacts`."""
    facts = {
        "id": _CV,
        "dataset": {"id": _DATASET, "href": f"/v2/datasets/{_DATASET}"},
        "retention": "temporary",
        "expires_at": "2027-01-15T11:00:41Z",
        "built_at": "2026-12-14T10:00:00Z",
        "cite_as": f"https://data.example/v/{_CV}",
        "sentence": "Aid to Kenya in 2023.",
        "rows_sha256": frame_sha256(frame_from_verified_parquet_bytes(_PARQUET)),
        "coverage": {"places": 1, "from": 2023, "to": 2023, "series": 1, "rows": 1},
        "series": [],
        "series_total": 1,
        "citation": [{"source": "OECD DAC2a"}],
        "files": {
            "parquet": {
                "href": f"{_ROWS}?format=parquet",
                "bytes": len(_PARQUET),
                "sha256": hashlib.sha256(_PARQUET).hexdigest(),
                "state": "stored",
            }
        },
    }
    check_body("VersionFacts", facts)
    return facts


@pytest.fixture(autouse=True)
def _stored_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Storage serves the version's file at the signed URL, and a frame store holds the
    frame `get_data` reads."""
    monkeypatch.setattr(
        version_path,
        "storage_transport",
        StubTransport(
            lambda request: (
                httpx2.Response(200, content=_PARQUET)
                if str(request.url) == _SIGNED_URL
                else httpx2.Response(404)
            ),
            apis=None,
        ),
    )
    set_frame_store(InMemoryMaterialisationStore())


def _routing_handler() -> SyncHandler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        route = (request.method, request.url.path)
        if route == ("POST", "/v2/search/resolve"):
            return httpx2.Response(200, json=_ANSWER)
        if route == ("POST", _VERSIONS):
            return httpx2.Response(200, json=_facts())
        if route == ("GET", _ROWS):
            return httpx2.Response(302, headers={"Location": _SIGNED_URL})
        if route == ("POST", NODES_PATH):
            return not_held_nodes(request)
        raise AssertionError(f"unexpected call to {request.method} {request.url.path}")

    return handler


async def test_no_signed_url_survives_the_full_search_to_pull_sequence() -> None:
    async with _client(
        _routing_handler(),
        settings=_settings(
            api_readers=Readers(native=True), live_refresh_principal="offline-refresh"
        ),
    ) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            search_result = await client.call_tool(
                "search", {"parts": [{"variable": "health aid"}]}
            )
            get_data_result = await client.call_tool("get_data", {"spec_id": _DATASET})

    assert search_result.is_error is False
    assert get_data_result.is_error is False, get_data_result.structured_content
    assert get_data_result.structured_content is not None
    assert get_data_result.structured_content["frame_ref"] == {
        "spec_id": _DATASET,
        "content_version": _CV,
    }
    every_tool_result_seen = [
        json.dumps([block.model_dump(mode="json") for block in result.content])
        for result in (search_result, get_data_result)
    ] + [
        json.dumps(part)
        for result in (search_result, get_data_result)
        for part in (result.structured_content, result.meta)
    ]
    for dumped in every_tool_result_seen:
        assert _SIGNED_URL not in dumped
        assert "storage.test" not in dumped
