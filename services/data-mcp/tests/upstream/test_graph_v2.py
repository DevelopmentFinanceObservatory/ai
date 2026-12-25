from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.auth import SERVICE_TOKEN_HEADER, TOKEN_HEADER
from common.mcp.refusal import RetryMode
from data_mcp.refusals.refusal import from_upstream_error
from data_mcp.settings import Settings
from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.errors import (
    UpstreamError,
    UpstreamNotConfigured,
    UpstreamSurfaceUnavailable,
)
from data_mcp.upstream.graph_v2 import NODE, TYPED_NAMES, Page
from data_mcp.upstream.nodes import describe_nodes
from data_mcp.upstream.resolution import (
    NearMatch,
    NotFound,
    NotHeld,
    ResolvedEntity,
    ResolvedRegion,
    list_countries,
    list_territories,
    resolve_entities,
)
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import check_body, contract, problem, problem_response, service_document

from ..support.resolve_results import resolve_result, resolved_result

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

    async with UpstreamClient(
        settings=_TYPED, transport=StubTransport(reply, apis=_TYPED.dfo_apis_url)
    ) as client:
        # Settings refuse this configuration at startup.
        client._live_refresh_principal = None
        monkeypatch.setattr("data_mcp.upstream.nodes.get_client", lambda: client)
        with pytest.raises(UpstreamNotConfigured) as raised:
            await describe_nodes(["GDP_Nominal"])
    assert sent == []
    refusal = from_upstream_error(raised.value, tool="search")
    assert (refusal.code, refusal.retry_mode) == ("capability_unavailable", RetryMode.DO_NOT_RETRY)
    assert "PRINCIPAL" not in refusal.message


async def test_a_typed_read_carries_the_workloads_token_as_proof() -> None:
    sent: list[httpx2.Request] = []

    async def auth() -> dict[str, str]:
        return {TOKEN_HEADER: "Bearer a.b.c"}

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        if request.url.path == "/v2":
            return httpx2.Response(200, json=service_document())
        return problem_response("not_found") if request.url.path == NODE else _lookup()

    async with UpstreamClient(
        settings=_TYPED, auth=auth, transport=StubTransport(reply, apis=_TYPED.dfo_apis_url)
    ) as client:
        await client.request("GET", TYPED_NAMES, route=TYPED_NAMES, params={"name": "Kenya"})
        with pytest.raises(UpstreamError):
            await client.request("GET", NODE, route=NODE, params={"id": "country/KEN"})
    typed, public = sent[:2]
    assert (typed.headers[SERVICE_TOKEN_HEADER], typed.headers["x-dfo-principal"]) == (
        "a.b.c",
        _PRINCIPAL,
    )
    assert SERVICE_TOKEN_HEADER not in public.headers


@pytest.mark.parametrize("mounted", [True, False])
async def test_a_typed_read_of_an_unmounted_graph_says_the_surface_is_absent(
    mounted: bool,
) -> None:
    """The public node route answers a call naming no node 400 while the graph group is
    mounted, and 404 while it is not."""

    def reply(request: httpx2.Request) -> httpx2.Response:
        if mounted and request.url.path == NODE:
            return problem_response("request_invalid", parameter="kind")
        return off_contract(
            httpx2.Response(404, json=problem("not_found")), reason="no route serves the path"
        )

    async with UpstreamClient(
        settings=_TYPED, transport=StubTransport(reply, apis=_TYPED.dfo_apis_url)
    ) as client:
        with pytest.raises(UpstreamError) as raised:
            await client.request("GET", TYPED_NAMES, route=TYPED_NAMES, params={"name": "Kenya"})
    assert isinstance(raised.value, UpstreamSurfaceUnavailable) is not mounted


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
            linked = resolved_result(
                "Region",
                "geoId/002",
                "continent",
                projection="countries",
                member_count=2,
                members="/v2/graph/node/members?id=geoId/002&relation=includes",
            )
            region, typo, kosovo = _lookup(
                {
                    "name": "Region",
                    "status": "found",
                    "node": {**africa, "entity_kind": "continent"},
                    "resolution": _resolution(linked, "found"),
                },
                {
                    "name": "Typo",
                    "status": "not_held",
                    "near_matches": [{"id": "country/KEN", "label": "Kenya"}],
                    "resolution": resolve_result("Typo", "not_found"),
                },
                {
                    "name": "Kosovo",
                    "status": "not_held",
                    "node": unheld,
                    "resolution": resolve_result("Kosovo", "not_found"),
                },
            ).json()["items"]
            later = {"name": "Later", "status": "withdrawn", "near_matches": []}
            return off_contract(
                httpx2.Response(
                    200, json={"mode": "lookup", "items": [region, typo, later, kosovo]}
                ),
                reason="a status the contract does not list, which reads as not_held",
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


async def test_the_countries_of_each_set_are_read_to_the_last_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listings = {"africa": ["country/KEN", "country/NGA"], "groups/UN": ["country/IND"]}

    def reply(request: httpx2.Request) -> httpx2.Response:
        params = request.url.params
        assert request.url.path == "/v2/graph/node/members"
        assert (params["relation"], params["projection"]) == ("includes", "countries")
        members, at = listings[params["id"]], int(params.get("page_token", 0))
        more = {"next_page_token": str(at + 1)} if at + 1 < len(members) else {}
        items = [{"id": members[at], "label": members[at]}]
        return httpx2.Response(200, json={"items": items, **more})

    async with UpstreamClient(
        settings=_TYPED, transport=StubTransport(reply, apis=_TYPED.dfo_apis_url)
    ) as client:
        monkeypatch.setattr("data_mcp.upstream.resolution.get_client", lambda: client)
        listed = await list_countries(["africa", "groups/UN"])

    assert listed == {node: frozenset(members) for node, members in listings.items()}


async def test_a_list_of_territories_is_complete_unless_a_page_states_a_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gaps = {"africa": ["membership_incomplete"], "groups/OECD.DAC.Region.Asia": []}

    def reply(request: httpx2.Request) -> httpx2.Response:
        params = request.url.params
        assert params["projection"] == "territories"
        stated = {"gaps": gaps[params["id"]]} if gaps[params["id"]] else {}
        return httpx2.Response(200, json={"items": [{"id": "country/X", "label": "X"}], **stated})

    async with UpstreamClient(
        settings=_TYPED, transport=StubTransport(reply, apis=_TYPED.dfo_apis_url)
    ) as client:
        monkeypatch.setattr("data_mcp.upstream.resolution.get_client", lambda: client)
        listed = await list_territories(list(gaps))

    assert {node: one.complete for node, one in listed.items()} == {
        "africa": False,
        "groups/OECD.DAC.Region.Asia": True,
    }


@pytest.mark.parametrize(
    ("code", "mounted", "raises"),
    [
        ("request_invalid", True, False),
        ("not_found", True, False),
        ("not_found", False, True),
        ("internal_error", True, True),
    ],
    ids=["no-membership", "no-node", "no-graph", "failed"],
)
async def test_a_set_with_no_list_leaves_the_others_theirs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    code: str,
    mounted: bool,
    raises: bool,
) -> None:
    """A total no membership is held for has an empty list. A door that failed has none. A
    400 is logged, since a malformed request is refused with it too."""
    caplog.set_level("INFO", logger="data_mcp.upstream.resolution")

    def reply(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v2":
            if not mounted:
                return problem_response("not_found")
            return httpx2.Response(200, json=service_document())
        if request.url.params["id"] == "DACDevelopingCountries":
            return problem_response(code)
        return httpx2.Response(200, json={"items": [{"id": "country/KEN", "label": "Kenya"}]})

    async with UpstreamClient(
        settings=_TYPED, transport=StubTransport(reply, apis=_TYPED.dfo_apis_url)
    ) as client:
        monkeypatch.setattr("data_mcp.upstream.resolution.get_client", lambda: client)
        asked = list_countries(["africa", "DACDevelopingCountries"])
        if raises:
            with pytest.raises(UpstreamError):
                await asked
            return
        listed = await asked

    assert listed == {"africa": {"country/KEN"}, "DACDevelopingCountries": frozenset()}
    logged = [r for r in caplog.records if r.name == "data_mcp.upstream.resolution"]
    assert ["DACDevelopingCountries" in r.getMessage() for r in logged] == (
        [True] if code == "request_invalid" else []
    )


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
