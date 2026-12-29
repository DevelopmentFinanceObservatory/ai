"""Tests for `resolve_entities` over the typed name lookup: outcomes, dedup, chunking,
and local validation."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx2
import pytest
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.graph_v2 import MEMBERS, TYPED_NAMES
from data_mcp.upstream.resolution import (
    Ambiguous,
    AmbiguousCandidate,
    InvalidName,
    RegionMember,
    ResolvedEntity,
    ResolvedRegion,
    resolve_entities,
)
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.resolve_results import members_result, resolve_result, resolved_result
from ..support.upstream_client import Handler, SyncHandler, _client

pytestmark = pytest.mark.usefixtures("native_readers")

_G7_MEMBERS = [
    ("country/CAN", "Canada"),
    ("country/DEU", "Germany"),
    ("country/FRA", "France"),
    ("country/GBR", "United Kingdom"),
    ("country/ITA", "Italy"),
    ("country/JPN", "Japan"),
    ("country/USA", "United States"),
]


def _node(ref: str, label: str, kind: str) -> dict[str, Any]:
    public = kind if kind in {"group", "organisation"} else "place"
    return {"id": ref, "label": label, "kind": public, "entity_kind": kind, "origin": "base"}


def _found(result: dict[str, Any], *, node: dict[str, Any] | None = None) -> dict[str, Any]:
    """A `resolved_result` as the typed lookup lists it."""
    entity = result["entity"]
    return {
        "name": result["input"],
        "status": "found",
        "node": node or _node(entity["ref"], entity["label"], entity["kind"]),
        "resolution": {**result, "status": "found"},
    }


def _names(request: httpx2.Request) -> list[str]:
    assert (request.method, request.url.path) == ("GET", TYPED_NAMES)
    return request.url.params.get_list("name")


def _answering(*items: dict[str, Any]) -> SyncHandler:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"mode": "lookup", "items": list(items)})

    return handler


def _echo_handler(requests: list[list[str]] | None = None) -> SyncHandler:
    """Resolve every name to a country named by the name itself."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        names = _names(request)
        if requests is not None:
            requests.append(names)
        items = [_found(resolved_result(name, f"country/{name}")) for name in names]
        return httpx2.Response(200, json={"mode": "lookup", "items": items})

    return handler


async def _resolve(handler: Handler, scope: dict[str, list[str]]) -> dict[str, dict[str, Any]]:
    async with _client(handler) as upstream:
        client_holder.set_client(upstream)
        return await resolve_entities(scope)


# The outcomes


@pytest.mark.parametrize(
    ("name", "dcid", "kind"),
    [("France", "country/FRA", "country"), ("World Bank", "WorldBank", "organisation")],
)
async def test_a_found_name_resolves_to_its_entity_and_kind(
    name: str, dcid: str, kind: str
) -> None:
    outcomes = await _resolve(
        _answering(_found(resolved_result(name, dcid, kind))), {"donor": [name]}
    )

    assert outcomes == {"donor": {name: ResolvedEntity(dcid=dcid, name=name, entity_type=kind)}}


async def test_a_found_group_maps_to_its_inline_members() -> None:
    result = resolve_result(
        "G7",
        "resolved",
        entity={"ref": "GroupOfSeven", "label": "Group of Seven", "kind": "group"},
        matched={"text": "G7", "as": "alias"},
        reading="entity",
        projection="countries",
        member_count=7,
        members=[{"ref": ref, "label": label} for ref, label in _G7_MEMBERS],
    )

    outcomes = await _resolve(_answering(_found(result)), {"observationAbout": ["G7"]})

    assert outcomes["observationAbout"]["G7"] == ResolvedRegion(
        dcid="GroupOfSeven",
        name="Group of Seven",
        entity_type="group",
        members=[RegionMember(dcid=ref, name=label) for ref, label in _G7_MEMBERS],
    )


async def test_a_found_region_names_an_unlabelled_member_by_its_ref() -> None:
    members = [("country/CAN", "Canada"), ("country/XKX", None)]
    result = members_result("North America", "northamerica", "continent", members)

    outcomes = await _resolve(_answering(_found(result)), {"observationAbout": ["North America"]})

    assert outcomes["observationAbout"]["North America"] == ResolvedRegion(
        dcid="northamerica",
        name="North America",
        entity_type="continent",
        members=[
            RegionMember(dcid="country/CAN", name="Canada"),
            RegionMember(dcid="country/XKX", name="country/XKX"),
        ],
    )


@pytest.mark.parametrize("linked", [False, True], ids=["inline", "a link"])
async def test_a_group_with_fewer_members_than_it_counts_raises(linked: bool) -> None:
    inline = [{"ref": ref, "label": label} for ref, label in _G7_MEMBERS[:6]]
    link = f"{MEMBERS}?id=GroupOfSeven&relation=includes&projection=countries"
    lookup = _answering(
        _found(
            resolved_result(
                "G7", "GroupOfSeven", "group", member_count=7, members=link if linked else inline
            )
        )
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == MEMBERS:
            items = [{"id": ref, "label": label} for ref, label in _G7_MEMBERS[:6]]
            return httpx2.Response(200, json={"items": items})
        return lookup(request)

    with pytest.raises(ValueError, match="did not carry all its members"):
        await _resolve(handler, {"observationAbout": ["G7"]})


async def test_an_ambiguous_name_keeps_its_candidates() -> None:
    candidates = [("country/COD", "Congo [DRC]"), ("country/COG", "Congo [Republic]")]
    result = resolve_result(
        "Congo",
        "ambiguous",
        candidates=[{"ref": ref, "label": label, "kind": "country"} for ref, label in candidates],
    )
    item = {
        "name": "Congo",
        "status": "ambiguous",
        "choices": [_node(ref, label, "country") for ref, label in candidates],
        "resolution": result,
    }

    outcomes = await _resolve(_answering(item), {"recipient": ["Congo"]})

    assert outcomes["recipient"]["Congo"] == Ambiguous(
        candidates=[
            AmbiguousCandidate(dcid=ref, name=label, entity_type="country")
            for ref, label in candidates
        ]
    )


async def test_a_found_name_whose_resolution_names_no_entity_raises() -> None:
    item = _found(
        resolve_result("France", "resolved"), node=_node("country/FRA", "France", "country")
    )

    with pytest.raises(ValueError, match="carries no entity"):
        await _resolve(_answering(item), {"donor": ["France"]})


# Dedup, chunking and index alignment


async def test_same_name_under_two_roles_is_resolved_once() -> None:
    requests: list[list[str]] = []

    outcomes = await _resolve(
        _echo_handler(requests), {"donor": ["France"], "recipient": ["France"]}
    )

    assert requests == [["France"]]
    assert outcomes["donor"]["France"] == outcomes["recipient"]["France"]


async def test_chunking_preserves_index_alignment_across_the_25_boundary() -> None:
    requests: list[list[str]] = []
    names = [f"Country{i}" for i in range(30)]

    outcomes = await _resolve(_echo_handler(requests), {"role": names})

    assert [len(chunk) for chunk in requests] == [25, 5]
    # Each name keeps its own dcid, not a neighbour's.
    assert outcomes["role"] == {
        name: ResolvedEntity(dcid=f"country/{name}", name=name, entity_type="country")
        for name in names
    }


# Local validation


@pytest.mark.parametrize("name", ["", "   ", "x" * 201], ids=["empty", "blank", "overlength"])
async def test_an_invalid_name_is_not_sent_and_the_rest_still_resolve(name: str) -> None:
    requests: list[list[str]] = []

    outcomes = await _resolve(_echo_handler(requests), {"donor": ["France", name]})
    alone = await _resolve(_echo_handler(requests), {"donor": [name]})

    assert requests == [["France"]]
    assert isinstance(outcomes["donor"]["France"], ResolvedEntity)
    for outcome in (outcomes["donor"][name], alone["donor"][name]):
        assert isinstance(outcome, InvalidName)
        assert outcome.name == name


# Failures and concurrency


async def test_upstream_error_propagates_rather_than_being_swallowed() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("boom", request=request)

    with pytest.raises(UpstreamError):
        await _resolve(handler, {"donor": ["France"]})


async def test_chunks_are_dispatched_concurrently_not_serially() -> None:
    """The first chunk's reply waits for the second chunk's request, which a serial loop
    never sends. `asyncio.wait_for` makes that a failure instead of a hang."""
    second_sent = asyncio.Event()
    echo = _echo_handler()

    async def handler(request: httpx2.Request) -> httpx2.Response:
        if len(_names(request)) == 25:
            await second_sent.wait()
        else:
            second_sent.set()
        return echo(request)

    names = [f"Country{i}" for i in range(30)]

    outcomes = await asyncio.wait_for(_resolve(handler, {"role": names}), timeout=5.0)

    assert list(outcomes["role"]) == names


async def test_one_failing_chunk_fails_the_call() -> None:
    echo = _echo_handler()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if len(_names(request)) == 25:
            raise httpx2.ConnectError("boom", request=request)
        return echo(request)

    with pytest.raises(UpstreamError):
        await _resolve(handler, {"role": [f"Country{i}" for i in range(30)]})
