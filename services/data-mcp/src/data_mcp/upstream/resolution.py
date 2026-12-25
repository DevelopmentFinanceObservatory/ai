"""Entity resolution client: human-typed names to graph dcids, via apis' Graph door.

`get_data`'s scope block carries entities as spoken text ("France", "Sub-Saharan Africa")
keyed by role. With the v2 graph on, `resolve_entities` reads them from the typed name
lookup, `GET /internal/graph/names?name=&expand_members=true`, and reads each item by its
status (`found`, `ambiguous`, `not_held`, any other as `not_held`). With it off, it posts
them to `POST /api/graph/resolve` with the group and region members inline
(`expand: ["members"]`), validates the answer through the generated
`data_mcp.upstream.graph_wire` models, and reads each of the four wire statuses
(`resolved`, `ambiguous`, `not_found`, `not_held`). Either way a local validation failure
is an outcome too. Organisations, aggregates, places below a country and membership groups resolve
alongside countries, continents and subregions.

The calling tool owns the translation into refusals (`data_mcp.refusals.refusal`), which keeps
that module the sole owner of the refusal grammar; this module returns plain data, never
imports it, and never catches `UpstreamError`.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from data_mcp.upstream.client import GRAPH_PREFIX, UpstreamClient
from data_mcp.upstream.errors import UpstreamError, UpstreamSurfaceUnavailable
from data_mcp.upstream.graph_v2 import (
    MEMBERS,
    TYPED_NAMES,
    AmbiguousName,
    FoundName,
    LabelledNode,
    TypedNameLookup,
    UnheldName,
    walk,
)
from data_mcp.upstream.graph_wire import EntityRef, NodeRef, ResolveResponse, ResolveResult
from data_mcp.upstream.holder import get_client

logger = logging.getLogger(__name__)

_RESOLVE_ROUTE = f"{GRAPH_PREFIX}/resolve"

# The door's own published limits on `POST /api/graph/resolve`'s `texts` list.
_MAX_TEXTS_PER_REQUEST = 25
_MAX_NAME_CHARS = 200


@dataclass(frozen=True, kw_only=True)
class ResolvedEntity:
    """Resolution status `resolved`: the name maps unambiguously to one graph entity."""

    dcid: str
    name: str
    entity_type: str


@dataclass(frozen=True, kw_only=True)
class RegionMember:
    """One member of a resolved group or region, under the default `countries` projection."""

    dcid: str
    name: str


@dataclass(frozen=True, kw_only=True)
class ResolvedRegion:
    """Resolution status `resolved` for a group or a region the membership policy holds.

    `members` is what a caller can use as scope entities: the policy's countries that belong
    to the United Nations today.
    """

    name: str
    entity_type: str
    members: list[RegionMember]


@dataclass(frozen=True, kw_only=True)
class AmbiguousCandidate:
    """One candidate graph entity offered for a name that matched more than one."""

    dcid: str
    name: str
    entity_type: str


@dataclass(frozen=True, kw_only=True)
class Ambiguous:
    """Resolution status `ambiguous`: more than one graph entity matches the name."""

    candidates: list[AmbiguousCandidate]


@dataclass(frozen=True, kw_only=True)
class NearMatch:
    """One near-miss the door offers alongside a `not_found` name.

    Carries only `name`: the refusal grammar surfaces it alone as a "did you mean" hint, and
    the door marks near matches as hints for a person that a program should pick none of.
    """

    name: str


@dataclass(frozen=True, kw_only=True)
class NotFound:
    """Resolution status `not_found`: no candidate of the requested kinds matches the name.

    `near_matches` carries a distinction the wire status alone collapses: non-empty means
    the name is probably a misspelling of one of these; empty means the door found nothing
    close at all.
    """

    near_matches: list[NearMatch]


@dataclass(frozen=True, kw_only=True)
class NotHeld:
    """Resolution status `not_held`: the resolver named a real entity, but this deployment's
    graph does not hold it -- a fact distinct from "matched nothing". The door names no kind
    for it.
    """

    name: str


@dataclass(frozen=True, kw_only=True)
class InvalidName:
    """A name rejected by local validation before any request reached the door.

    Never sent upstream: sending it would burn a request only to eat a 400 that fails the
    whole batch (`texts` entries must be 1..200 characters after whitespace stripping).
    """

    name: str
    reason: str


ResolutionOutcome = ResolvedEntity | ResolvedRegion | Ambiguous | NotFound | NotHeld | InvalidName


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


def _resolved(
    entity: EntityRef, members: str | list[NodeRef] | None, member_count: int | None
) -> ResolvedEntity | ResolvedRegion:
    """The resolved `entity`, a `ResolvedRegion` when its `members` are inline.

    Raises:
        ValueError: `entity` names no kind, or its members are a link or do not add up to
            `member_count`.
    """
    if entity.kind is None:
        raise ValueError(f"resolved entity {entity.ref!r} carries no kind")
    if members is None:
        return ResolvedEntity(dcid=entity.ref, name=entity.label, entity_type=entity.kind)
    if isinstance(members, str) or len(members) != member_count:
        raise ValueError(f"{entity.ref!r} did not carry all its members inline")
    return ResolvedRegion(
        name=entity.label,
        entity_type=entity.kind,
        members=[RegionMember(dcid=m.ref, name=m.label or m.ref) for m in members],
    )


def _entity(entity: EntityRef | None) -> EntityRef:
    return _present(entity, "entity")


def _present[T](value: T | None, field: str) -> T:
    if value is None:
        raise ValueError(f"a {field!r} result carries no {field}")
    return value


def _invalid_reason(stripped: str) -> str | None:
    """Return why `stripped` fails local validation, or `None` if it's fine to send."""
    if not stripped:
        return "empty after stripping whitespace"
    if len(stripped) > _MAX_NAME_CHARS:
        return f"longer than {_MAX_NAME_CHARS} characters after stripping whitespace"
    return None


@dataclass(frozen=True, kw_only=True)
class MemberList:
    """The members the graph lists for a group or region under one projection."""

    members: frozenset[str]
    complete: bool
    """False where the listing states a gap, or the graph holds no list for the node."""


async def _members(
    client: UpstreamClient, node: str, projection: str
) -> tuple[list[RegionMember], bool]:
    """The members route 14 lists for the group or region `node`, read page by page, and
    whether its listing states no gap."""
    members: list[RegionMember] = []
    complete = True
    async for page in walk(
        client,
        MEMBERS,
        params={
            "id": node,
            "relation": "includes",
            "projection": projection,
            "page_size": 500,
        },
    ):
        members.extend(
            RegionMember(dcid=member.id, name=member.label)
            for member in map(LabelledNode.model_validate, page.items)
        )
        complete = complete and not page.gaps
    return members, complete


# How route 14 refuses a node with no list of members: 400 for one the membership policy
# does not hold, 404 for one the graph does not hold.
_NO_LIST = frozenset({400, 404})


async def _member_lists(nodes: Sequence[str], projection: str) -> dict[str, MemberList]:
    """The members each of `nodes` lists under `projection`. A node the door refuses, since
    it holds no list for it or no such node, has an empty, incomplete list beside the
    others' own. Empty with the v2 graph off.

    Raises:
        UpstreamError: apis' graph door failed, timed out, or is unmounted.
        ValueError: the listing repeated its cursor or ran past its page budget.
    """
    client = get_client()
    if not client.v2_graph_enabled:
        return {}
    listed = await asyncio.gather(
        *(_members(client, node, projection) for node in nodes), return_exceptions=True
    )
    held: dict[str, MemberList] = {}
    for node, answer in zip(nodes, listed, strict=True):
        if isinstance(answer, UpstreamSurfaceUnavailable):
            raise answer
        if isinstance(answer, UpstreamError) and answer.status in _NO_LIST:
            if answer.status == 400:
                # A malformed request is refused with the same status as a node with no list.
                logger.info("the members of %s were refused: %s (%s)", node, answer, answer.detail)
            held[node] = MemberList(members=frozenset(), complete=False)
            continue
        if isinstance(answer, BaseException):
            raise answer
        members, complete = answer
        held[node] = MemberList(
            members=frozenset(member.dcid for member in members), complete=complete
        )
    return held


async def list_countries(nodes: Sequence[str]) -> dict[str, frozenset[str]]:
    """The countries each group or region of `nodes` holds, by its graph node or its
    membership registry id: those that belong to the United Nations today, so a territory
    or a state outside it is listed nowhere (`_member_lists`, with what it raises)."""
    listed = await _member_lists(nodes, "countries")
    return {node: answer.members for node, answer in listed.items()}


async def list_territories(nodes: Sequence[str]) -> dict[str, MemberList]:
    """The territories each group or region of `nodes` holds, and whether its list is
    complete (`_member_lists`, with what it raises)."""
    return await _member_lists(nodes, "territories")


async def _v2_outcome(
    client: UpstreamClient, result: FoundName | AmbiguousName | UnheldName
) -> ResolutionOutcome:
    """The outcome of one typed lookup item, read by the item's own status: a found name
    whose `resolution` holds its members inline (or a region the membership policy does not
    hold, with none) resolves from it; a found group or region whose members are a link
    reads them from route 14 page by page."""
    resolution = result.resolution
    if (
        isinstance(result, FoundName)
        and resolution is not None
        and resolution.status == "found"
        and not isinstance(resolution.members, str)
    ):
        return _resolved(_entity(resolution.entity), resolution.members, resolution.member_count)
    match result:
        case AmbiguousName(choices=choices):
            return Ambiguous(
                candidates=[
                    AmbiguousCandidate(
                        dcid=node.id, name=node.label, entity_type=node.entity_kind or node.kind
                    )
                    for node in choices
                ]
            )
        case UnheldName(node=node, near_matches=nearby):
            if node is not None:
                return NotHeld(name=node.label)
            return NotFound(near_matches=[NearMatch(name=node.label) for node in nearby or []])
        case FoundName(node=node):
            kind = node.entity_kind or node.kind
            if kind not in {"group", "continent", "subregion", "continental_union"}:
                if resolution is not None:
                    raise ValueError(f"{node.id!r} has unexpected linked members")
                return ResolvedEntity(dcid=node.id, name=node.label, entity_type=kind)
            members, _ = await _members(client, node.id, "countries")
            if resolution is not None and len(members) != resolution.member_count:
                raise ValueError(f"{node.id!r} did not carry all its members")
            return ResolvedRegion(name=node.label, entity_type=kind, members=members)


async def _resolve_v2(
    client: UpstreamClient, chunk: tuple[str, ...]
) -> dict[str, ResolutionOutcome]:
    response = await client.request(
        "GET",
        TYPED_NAMES,
        route=TYPED_NAMES,
        params={"name": list(chunk), "expand_members": True},
    )
    results = TypedNameLookup.model_validate(response.json()).items
    if tuple(result.name for result in results) != chunk:
        raise ValueError("the Graph lookup answered different inputs")
    outcomes = await asyncio.gather(
        *(_v2_outcome(client, result) for result in results), return_exceptions=True
    )
    pairs: dict[str, ResolutionOutcome] = {}
    for name, outcome in zip(chunk, outcomes, strict=True):
        if isinstance(outcome, BaseException):
            raise outcome
        pairs[name] = outcome
    return pairs


async def _resolve_batch(
    client: UpstreamClient, chunk: tuple[str, ...]
) -> dict[str, ResolutionOutcome]:
    if client.v2_graph_enabled:
        return await _resolve_v2(client, chunk)
    response = await client.request(
        "POST",
        _RESOLVE_ROUTE,
        route=_RESOLVE_ROUTE,
        json={"texts": list(chunk), "expand": ["members"]},
    )
    results = ResolveResponse.model_validate(response.json()).results
    return {name: _outcome_from_result(result) for name, result in zip(chunk, results, strict=True)}


async def resolve_entities(
    scope: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, ResolutionOutcome]]:
    """Resolve every entity name in `scope` into a graph outcome, keyed the way it arrived.

    Args:
        scope: role -> the names supplied under that role, exactly as `get_data`'s scope
            block carries them, e.g.
            `{"donor": ["France"], "recipient": ["Togo", "Sub-Saharan Africa"]}`.

    Returns:
        The same role -> names shape back, each name mapped to its `ResolutionOutcome`.
        Role travels as the return value's outer key rather than as a field on the outcome
        itself: `get_data`'s refusal contract requires naming the role a failed name was
        supplied under, and that's already this shape, so the caller needs no bookkeeping
        of its own to reassociate an outcome with its role. A name repeated under two roles
        is resolved once against the door (see below) and appears twice in the return
        value, once per role, both entries equal.

    Raises:
        UpstreamError: apis' graph door failed, timed out, or is unmounted. Left to
            propagate uncaught -- the caller already owns a refusal grammar for
            `UpstreamError` (`data_mcp.refusals.refusal.from_upstream_error`) and re-wrapping it
            here would just shadow that.
    """
    unique_stripped: dict[str, None] = {}
    for names in scope.values():
        for name in names:
            stripped = name.strip()
            if _invalid_reason(stripped) is None:
                unique_stripped.setdefault(stripped, None)

    ordered_names = list(unique_stripped)
    outcomes_by_stripped: dict[str, ResolutionOutcome] = {}
    if ordered_names:
        client = get_client()
        chunks = list(itertools.batched(ordered_names, _MAX_TEXTS_PER_REQUEST, strict=False))
        # Concurrent dispatch bounds the total wait by one client retry budget rather than
        # their sum: two 25-name chunks awaited one after another can each burn the full
        # budget, and their sum plus the mint that follows can outrun the harness's MCP
        # read window. `return_exceptions` keeps every chunk's task awaited to completion
        # here, so a failure in one chunk can't orphan a task or produce a "never
        # retrieved" warning while its siblings finish.
        responses = await asyncio.gather(
            *(_resolve_batch(client, chunk) for chunk in chunks), return_exceptions=True
        )
        for response in responses:
            if isinstance(response, BaseException):
                raise response
            outcomes_by_stripped.update(response)

    resolved: dict[str, dict[str, ResolutionOutcome]] = {}
    for role, names in scope.items():
        per_role: dict[str, ResolutionOutcome] = {}
        for name in names:
            stripped = name.strip()
            reason = _invalid_reason(stripped)
            per_role[name] = (
                InvalidName(name=name, reason=reason)
                if reason is not None
                else outcomes_by_stripped[stripped]
            )
        resolved[role] = per_role
    return resolved
