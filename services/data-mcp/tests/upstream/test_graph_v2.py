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
    Ambiguous,
    AmbiguousCandidate,
    NearMatch,
    NotFound,
    NotHeld,
    ResolvedEntity,
    ResolvedRegion,
    resolve_codes,
    resolve_entities,
)
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import check_body, contract, problem, problem_response, service_document

from ..support.resolve_results import resolve_result, resolved_result

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "upstream"
_PRINCIPAL = "live-refresh-principal"
# The typed reads' settings: the live-refresh principal they present.
_TYPED = Settings(live_refresh_principal=_PRINCIPAL)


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


@pytest.mark.parametrize("case", ["resolved", "wrong-kind", "wrong-input", "missing-route"])
async def test_native_sector_resolution_is_scoped_and_never_uses_legacy(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    route = "/internal/graph/codes"
    system = "CRSPurposeCodeEnum"
    serious = "CRSPurposeCode122"
    general = "CRSPurposeCode121"
    matches = [
        {
            "id": serious,
            "label": "Basic health",
            "kind": "code",
            "entity_kind": "code",
            "origin": "base",
        },
        {
            "id": general,
            "label": "Health, general",
            "kind": "code",
            "entity_kind": "code",
            "origin": "base",
        },
    ]
    name = "health"
    alias = "basic health"
    asked = [name, alias]
    sent: list[str] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(request.url.path)
        assert (request.method, request.url.path) == ("GET", route)
        assert request.url.params.get_list("name") == asked
        assert request.url.params["code_system"] == system
        assert set(request.url.params) == {"code_system", "name"}
        assert request.headers["x-dfo-principal"] == _PRINCIPAL
        if case == "missing-route":
            return off_contract(
                httpx2.Response(404, text="Not Found"),
                reason="an earlier API deployment has no protected code resolution route",
            )
        match = {**matches[0], "entity_kind": "country"} if case == "wrong-kind" else matches[0]
        return _lookup(
            {
                "name": name if case != "wrong-input" else "other",
                "status": "ambiguous",
                "choices": matches,
                "resolution": _resolution(
                    resolve_result(
                        name,
                        "ambiguous",
                        candidates=[
                            {"ref": node["id"], "label": node["label"], "kind": "code"}
                            for node in matches
                        ],
                    ),
                    "ambiguous",
                ),
            },
            {
                "name": alias,
                "status": "found",
                "node": match,
                "resolution": _resolution(
                    resolve_result(
                        alias,
                        "resolved",
                        entity={"ref": serious, "label": "Basic health", "kind": "code"},
                        matched={"text": alias, "as": "alias"},
                        reading="entity",
                    ),
                    "found",
                ),
            },
        )

    async with UpstreamClient(
        settings=_TYPED, transport=StubTransport(reply, apis=_TYPED.dfo_apis_url)
    ) as client:
        monkeypatch.setattr("data_mcp.upstream.resolution.get_client", lambda: client)
        if case == "resolved":
            assert await resolve_codes(asked, code_system=system) == {
                name: Ambiguous(
                    candidates=[
                        AmbiguousCandidate(dcid=node["id"], name=node["label"], entity_type="code")
                        for node in matches
                    ]
                ),
                alias: ResolvedEntity(dcid=serious, name="Basic health", entity_type="code"),
            }
        elif case == "missing-route":
            with pytest.raises(UpstreamError) as refused:
                await resolve_codes(asked, code_system=system)
            assert refused.value.status == 404
        else:
            with pytest.raises(
                ValueError, match=r"Graph (code lookup|lookup answered different inputs)"
            ):
                await resolve_codes(asked, code_system=system)

    assert sent == [route]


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


@pytest.mark.parametrize("principal", [_PRINCIPAL, None])
async def test_a_typed_read_carries_the_workloads_token_as_proof(principal: str | None) -> None:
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
        client._live_refresh_principal = principal
        await client.request("GET", TYPED_NAMES, route=TYPED_NAMES, params={"name": "Kenya"})
        with pytest.raises(UpstreamError):
            await client.request("GET", NODE, route=NODE, params={"id": "country/KEN"})
    typed, public = sent[:2]
    assert typed.headers[SERVICE_TOKEN_HEADER] == "a.b.c"
    assert typed.headers.get("x-dfo-principal") == principal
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
