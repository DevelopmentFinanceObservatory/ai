from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from data_mcp.settings import Settings
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.errors import UpstreamAuthUnavailable
from data_mcp.upstream.graph_v2 import Page
from data_mcp.upstream.nodes import describe_nodes
from data_mcp.upstream.resolution import (
    NearMatch,
    NotFound,
    NotHeld,
    ResolvedEntity,
    ResolvedRegion,
    resolve_entities,
)
from testkit.stub_transport import StubTransport
from testkit.v2_contract import check_body, contract

from ..support.resolve_results import resolved_result

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "upstream"
_PRINCIPAL = "live-refresh-principal"
# The typed reads' settings: the v2 graph on, with the live-refresh principal they present.
_TYPED = Settings(v2_graph_enabled=True, live_refresh_principal=_PRINCIPAL)


def _resolution(result: dict[str, Any], status: str) -> dict[str, Any]:
    """`result`, a `POST /api/graph/resolve` result, as a typed lookup item's
    `resolution` states it: the same members under the `NameResolution` status."""
    return {**result, "status": status}


def _lookup(*items: dict[str, Any]) -> httpx2.Response:
    """A `GET /internal/graph/names` answer of `items`, held to `TypedNameLookup`."""
    body = {"mode": "lookup", "items": list(items)}
    check_body("TypedNameLookup", body)
    return httpx2.Response(200, json=body)


def test_the_route_13_browse_example_is_a_page() -> None:
    examples = contract()["paths"]["/v2/graph/node"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["examples"]
    assert Page.model_validate(examples["browse"]["value"]).items[0]["id"]


async def test_typed_v2_nodes_keep_the_original_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typed node batch is read from `GET /internal/graph/nodes?id=` under the
    live-refresh principal, and each item's `detail` is the node's envelope."""
    fixture = json.loads((_FIXTURES / "node_stat_var.json").read_text())
    node_id = fixture["ref"]
    body = {
        "mode": "batch",
        "items": [
            {
                "id": node_id,
                "kind": "indicator",
                "label": fixture["label"],
                "origin": "base",
                "detail": fixture,
            }
        ],
    }
    check_body("TypedNodeBatch", body)

    def reply(request: httpx2.Request) -> httpx2.Response:
        assert (request.method, request.url.path) == ("GET", "/internal/graph/nodes")
        assert request.url.params.multi_items() == [("id", node_id)]
        assert request.headers["x-dfo-principal"] == _PRINCIPAL
        return httpx2.Response(200, json=body)

    async with UpstreamClient(
        settings=_TYPED, transport=StubTransport(reply, apis=_TYPED.dfo_apis_url)
    ) as client:
        monkeypatch.setattr("data_mcp.upstream.nodes.get_client", lambda: client)
        found = await describe_nodes([node_id])
    assert found[node_id].model_dump(mode="json", by_alias=True) == fixture


async def test_a_typed_read_with_no_principal_is_refused_before_it_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[httpx2.Request] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        return httpx2.Response(500)

    settings = Settings(v2_graph_enabled=True)
    async with UpstreamClient(
        settings=settings, transport=StubTransport(reply, apis=settings.dfo_apis_url)
    ) as client:
        monkeypatch.setattr("data_mcp.upstream.nodes.get_client", lambda: client)
        with pytest.raises(UpstreamAuthUnavailable) as raised:
            await describe_nodes(["GDP_Nominal"])
    assert sent == []
    assert "LIVE_REFRESH_PRINCIPAL" in (raised.value.detail or "")


async def test_v2_names_walk_groups_and_keep_near_matches_as_hints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A found region whose members are a link reads them from route 14 page by page; a
    `not_held` name with near matches, or with a status the client does not list, is not
    found; one naming a node the graph does not hold is not held."""
    africa = {"id": "geoId/002", "label": "Africa", "kind": "place", "origin": "base"}
    unheld = {"id": "country/XXK", "label": "Kosovo", "kind": "place", "origin": "base"}

    def reply(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/internal/graph/names":
            assert request.headers["x-dfo-principal"] == _PRINCIPAL
            assert request.url.params.get_list("name") == ["Region", "Typo", "Later", "Kosovo"]
            return _lookup(
                {
                    "name": "Region",
                    "status": "found",
                    "node": {**africa, "entity_kind": "continent"},
                },
                {
                    "name": "Typo",
                    "status": "not_held",
                    "near_matches": [{"id": "country/KEN", "label": "Kenya"}],
                },
                {"name": "Later", "status": "withdrawn", "near_matches": []},
                {"name": "Kosovo", "status": "not_held", "node": unheld},
            )
        assert request.url.path == "/v2/graph/node/members"
        assert "x-dfo-principal" not in request.headers
        assert request.url.params.get("relation") == "includes"
        assert request.url.params.get("projection") == "countries"
        if request.url.params.get("page_token"):
            return httpx2.Response(200, json={"items": [{"id": "country/TGO", "label": "Togo"}]})
        return httpx2.Response(
            200,
            json={"items": [{"id": "country/KEN", "label": "Kenya"}], "next_page_token": "more"},
        )

    async with UpstreamClient(
        settings=_TYPED, transport=StubTransport(reply, apis=_TYPED.dfo_apis_url)
    ) as client:
        monkeypatch.setattr("data_mcp.upstream.resolution.get_client", lambda: client)
        found = await resolve_entities({"party": ["Region", "Typo", "Later", "Kosovo"]})

    region = found["party"]["Region"]
    assert isinstance(region, ResolvedRegion)
    assert [member.dcid for member in region.members] == ["country/KEN", "country/TGO"]
    assert found["party"]["Typo"] == NotFound(near_matches=[NearMatch(name="Kenya")])
    assert found["party"]["Later"] == NotFound(near_matches=[])
    assert found["party"]["Kosovo"] == NotHeld(name="Kosovo")


async def test_typed_v2_preserves_the_membership_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A found region the membership policy does not hold resolves from its `resolution`,
    which states no members, as an entity."""

    def reply(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/internal/graph/names"
        assert request.url.params["expand_members"] == "true"
        resolution = resolved_result("Polynesia", "polynesia", "subregion")
        return _lookup(
            {
                "name": "Polynesia",
                "status": "found",
                "node": {
                    "id": "polynesia",
                    "label": "Polynesia",
                    "kind": "place",
                    "origin": "base",
                },
                "resolution": _resolution(resolution, "found"),
            }
        )

    async with UpstreamClient(
        settings=_TYPED, transport=StubTransport(reply, apis=_TYPED.dfo_apis_url)
    ) as client:
        monkeypatch.setattr("data_mcp.upstream.resolution.get_client", lambda: client)
        found = await resolve_entities({"party": ["Polynesia"]})

    assert found["party"]["Polynesia"] == ResolvedEntity(
        dcid="polynesia", name="Polynesia", entity_type="subregion"
    )
