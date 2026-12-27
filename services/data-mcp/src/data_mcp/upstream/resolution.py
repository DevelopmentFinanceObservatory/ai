"""Entity resolution client: human-typed names to graph dcids, via apis' Graph door.

Entity names use the typed Graph name lookup. Sector names use the protected
code lookup scoped to their code system. Both read each item by its status
(`found`, `ambiguous`, or `not_held`). Rollback uses the v1 resolver, including
inline group and region members where requested. Invalid local names have their
own outcome and are not sent.

The calling tool owns the translation into refusals (`data_mcp.refusals.refusal`), which keeps
that module the sole owner of the refusal grammar; this module returns plain data, never
imports it, and never catches `UpstreamError`.
"""

from __future__ import annotations

import asyncio
import functools
import itertools
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass

from data_mcp.upstream.client import UpstreamClient
from data_mcp.upstream.graph_v2 import (
    MEMBERS,
    TYPED_CODES,
    TYPED_NAMES,
    AmbiguousName,
    FoundName,
    LabelledNode,
    LookupItem,
    TypedNameLookup,
    UnheldName,
    pages,
)
from data_mcp.upstream.graph_wire import EntityRef, NodeRef
from data_mcp.upstream.holder import get_client

logger = logging.getLogger(__name__)

# The shared limits of the native and rollback resolution routes.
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
    to the United Nations today. `dcid` is the group's or region's own node.
    """

    dcid: str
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
        dcid=entity.ref,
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


async def _countries(client: UpstreamClient, node: str) -> list[RegionMember]:
    """The countries route 14 lists for the group or region `node`, read page by page."""
    members: list[RegionMember] = []
    async for page in pages(
        client,
        MEMBERS,
        params={
            "id": node,
            "relation": "includes",
            "projection": "countries",
            "page_size": 500,
        },
    ):
        members.extend(
            RegionMember(dcid=member.id, name=member.label)
            for member in map(LabelledNode.model_validate, page)
        )
    return members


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
            members = await _countries(client, node.id)
            if resolution is not None and len(members) != resolution.member_count:
                raise ValueError(f"{node.id!r} did not carry all its members")
            return ResolvedRegion(dcid=node.id, name=node.label, entity_type=kind, members=members)


def _check_code_match(result: LookupItem) -> None:
    if isinstance(result, FoundName):
        node = result.node
        resolution = result.resolution
        if node.entity_kind != "code" or (
            resolution is not None
            and (
                resolution.input != result.name
                or resolution.status != "found"
                or resolution.entity is None
                or resolution.entity.ref != node.id
                or resolution.entity.kind != "code"
                or resolution.members is not None
            )
        ):
            raise ValueError("the Graph code lookup did not identify one code")
    if isinstance(result, AmbiguousName) and any(
        node.entity_kind != "code" for node in result.choices
    ):
        raise ValueError("the Graph code lookup offered a non-code choice")


async def _resolve_v2(
    client: UpstreamClient, chunk: tuple[str, ...], *, code_system: str | None = None
) -> dict[str, ResolutionOutcome]:
    route = TYPED_NAMES if code_system is None else TYPED_CODES
    scope = {"expand_members": True} if code_system is None else {"code_system": code_system}
    response = await client.request(
        "GET", route, route=route, params={"name": list(chunk), **scope}
    )
    results = TypedNameLookup.model_validate(response.json()).items
    if tuple(result.name for result in results) != chunk:
        raise ValueError("the Graph lookup answered different inputs")
    if code_system is not None:
        for result in results:
            _check_code_match(result)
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
    if client.api_readers.native:
        return await _resolve_v2(client, chunk)
    from data_mcp.legacy.graph import read_resolution  # noqa: PLC0415 -- load the rollback reader on its own path

    return await read_resolution(client, chunk, options={"expand": ["members"]})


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
    return await _resolve(scope, _resolve_batch)


async def _resolve_code_batch(
    client: UpstreamClient, chunk: tuple[str, ...], *, code_system: str
) -> dict[str, ResolutionOutcome]:
    if client.api_readers.native:
        return await _resolve_v2(client, chunk, code_system=code_system)
    from data_mcp.legacy.graph import read_resolution  # noqa: PLC0415 -- load the rollback reader on its own path

    return await read_resolution(
        client, chunk, options={"kinds": ["code"], "code_system": code_system}
    )


async def resolve_codes(names: Sequence[str], *, code_system: str) -> dict[str, ResolutionOutcome]:
    """Resolve each name within its own code system, such as `CRSPurposeCodeEnum`."""
    outcomes = await _resolve(
        {"codes": names}, functools.partial(_resolve_code_batch, code_system=code_system)
    )
    return outcomes["codes"]


async def _resolve(
    scope: Mapping[str, Sequence[str]],
    resolve_batch: Callable[
        [UpstreamClient, tuple[str, ...]], Awaitable[dict[str, ResolutionOutcome]]
    ],
) -> dict[str, dict[str, ResolutionOutcome]]:
    """The outcome of every name in `scope`, keyed the way it arrived, each batch of distinct
    names read by `resolve_batch`."""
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
            *(resolve_batch(client, chunk) for chunk in chunks), return_exceptions=True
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
