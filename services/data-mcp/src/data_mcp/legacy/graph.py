"""The legacy Graph transport and its name-resolution wire translation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from data_mcp.legacy.transport import GRAPH_PREFIX
from data_mcp.upstream.graph_wire import NodesResponse, ResolveResponse, ResolveResult
from data_mcp.upstream.resolution import (
    Ambiguous,
    AmbiguousCandidate,
    NearMatch,
    NotFound,
    NotHeld,
    ResolutionOutcome,
    _entity,
    _present,
    _resolved,
)

if TYPE_CHECKING:
    from data_mcp.upstream.client import UpstreamClient
    from data_mcp.upstream.nodes import NodeOutcome

_NODES_ROUTE = f"{GRAPH_PREFIX}/nodes"
_RESOLVE_ROUTE = f"{GRAPH_PREFIX}/resolve"


async def read_nodes(client: UpstreamClient, dcids: list[str]) -> list[NodeOutcome]:
    """Read the batch under the caller's existing rollback mode."""
    response = await client.request("POST", _NODES_ROUTE, route=_NODES_ROUTE, json={"dcids": dcids})
    return NodesResponse.model_validate(response.json()).nodes


async def read_resolution(
    client: UpstreamClient, chunk: tuple[str, ...], *, options: Mapping[str, object]
) -> dict[str, ResolutionOutcome]:
    """The outcome of each text of `chunk` from `POST /api/graph/resolve`, with the request's
    `options` beside its `texts`."""
    response = await client.request(
        "POST",
        _RESOLVE_ROUTE,
        route=_RESOLVE_ROUTE,
        json={"texts": list(chunk), **options},
    )
    results = ResolveResponse.model_validate(response.json()).results
    return {name: _outcome_from_result(result) for name, result in zip(chunk, results, strict=True)}


def _outcome_from_result(result: ResolveResult) -> ResolutionOutcome:
    """Translate one wire result into a `ResolutionOutcome`.

    A group or a region resolves with its members inline, since the request expands them,
    and maps to `ResolvedRegion`. A region the membership policy does not hold carries no
    members and maps to `ResolvedEntity`, like any other entity.

    Raises:
        ValueError: the result lacks a field its status sets, or its inline members do not
            add up to its `member_count`.
    """
    match result.status:
        case "resolved":
            return _resolved(_entity(result.entity), result.members, result.member_count)
        case "ambiguous":
            return Ambiguous(
                candidates=[
                    AmbiguousCandidate(dcid=c.ref, name=c.label, entity_type=c.kind or "entity")
                    for c in _present(result.candidates, "candidates")
                ]
            )
        case "not_found":
            near_matches = _present(result.near_matches, "near_matches")
            return NotFound(near_matches=[NearMatch(name=m.label) for m in near_matches])
        case "not_held":
            return NotHeld(name=_entity(result.entity).label)
