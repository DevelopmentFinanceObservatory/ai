from __future__ import annotations

import json
from pathlib import Path

import httpx2
import pytest
from data_mcp.settings import Settings
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.graph_v2 import NameLookup, NodeBatch, Page
from data_mcp.upstream.nodes import describe_nodes
from data_mcp.upstream.resolution import (
    NearMatch,
    NotFound,
    ResolvedEntity,
    ResolvedRegion,
    resolve_entities,
)

from ..support.resolve_results import resolved_result

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "upstream"


def test_graph_openapi_examples_match_the_consumer_models() -> None:
    document = json.loads((_FIXTURES / "graph_v2_openapi.json").read_text())
    examples = document["paths"]["/v2/graph/node"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["examples"]
    assert NodeBatch.model_validate(examples["batch"]["value"]).items[0].id == "country/KEN"
    assert NameLookup.model_validate(examples["name"]["value"]).items[0].name == "Kenya"
    assert Page.model_validate(examples["browse"]["value"]).items[0]["id"] == "geoId/002"


async def test_typed_v2_nodes_keep_the_original_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = json.loads((_FIXTURES / "node_stat_var.json").read_text())
    node_id = fixture["ref"]

    def reply(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "GET"
        assert request.url.path == "/v2/graph/node"
        assert request.url.params.multi_items() == [("id", node_id), ("view", "typed")]
        return httpx2.Response(
            200,
            json={
                "items": [
                    {
                        "id": node_id,
                        "kind": "indicator",
                        "label": fixture["label"],
                        "detail": fixture,
                    }
                ]
            },
        )

    async with UpstreamClient(
        settings=Settings(v2_graph_enabled=True), transport=httpx2.MockTransport(reply)
    ) as client:
        monkeypatch.setattr("data_mcp.upstream.nodes.get_client", lambda: client)
        found = await describe_nodes([node_id])
    assert found[node_id].model_dump(mode="json", by_alias=True) == fixture


async def test_v2_names_walk_groups_and_keep_near_matches_as_hints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reply(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v2/graph/node":
            assert request.url.params.get_list("name") == ["Region", "Typo"]
            return httpx2.Response(
                200,
                json={
                    "items": [
                        {
                            "name": "Region",
                            "status": "found",
                            "node": {
                                "id": "geoId/002",
                                "label": "Africa",
                                "kind": "place",
                                "entity_kind": "continent",
                            },
                        },
                        {
                            "name": "Typo",
                            "status": "not_held",
                            "near_matches": [{"id": "country/KEN", "label": "Kenya"}],
                        },
                    ]
                },
            )
        assert request.url.path == "/v2/graph/node/members"
        assert request.url.params.get("relation") == "includes"
        assert request.url.params.get("projection") == "countries"
        if request.url.params.get("page_token"):
            return httpx2.Response(200, json={"items": [{"id": "country/TGO", "label": "Togo"}]})
        return httpx2.Response(
            200,
            json={"items": [{"id": "country/KEN", "label": "Kenya"}], "next_page_token": "more"},
        )

    async with UpstreamClient(
        settings=Settings(v2_graph_enabled=True), transport=httpx2.MockTransport(reply)
    ) as client:
        monkeypatch.setattr("data_mcp.upstream.resolution.get_client", lambda: client)
        found = await resolve_entities({"party": ["Region", "Typo"]})

    region = found["party"]["Region"]
    assert isinstance(region, ResolvedRegion)
    assert [member.dcid for member in region.members] == ["country/KEN", "country/TGO"]
    assert found["party"]["Typo"] == NotFound(near_matches=[NearMatch(name="Kenya")])


async def test_typed_v2_preserves_the_membership_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    def reply(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v2/graph/node"
        assert request.url.params["expand_members"] == "true"
        return httpx2.Response(
            200,
            json={
                "items": [
                    {
                        "name": "Polynesia",
                        "status": "found",
                        "node": {"id": "polynesia", "label": "Polynesia", "kind": "place"},
                        "resolution": resolved_result("Polynesia", "polynesia", "subregion"),
                    }
                ]
            },
        )

    async with UpstreamClient(
        settings=Settings(v2_graph_enabled=True), transport=httpx2.MockTransport(reply)
    ) as client:
        monkeypatch.setattr("data_mcp.upstream.resolution.get_client", lambda: client)
        found = await resolve_entities({"party": ["Polynesia"]})

    assert found["party"]["Polynesia"] == ResolvedEntity(
        dcid="polynesia", name="Polynesia", entity_type="subregion"
    )
