"""Fetching and applying the entity refs and code paths a requirement is read against."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence

from data_mcp.upstream import nodes as node_lookup
from data_mcp.upstream import resolution
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.graph_wire import CodeNode
from pydantic import ValidationError

from harness.pipeline.evidence.entities import named_members
from harness.pipeline.translation.discovery.log import (
    DiscoveryLog,
    DiscoveryRecord,
    discovery_lock,
    load_log,
    save_log,
)
from harness.plan.model.requirements import (
    DatasetRequirement,
    EvidenceRequirement,
    SumOfRequirement,
    upstream,
)
from harness.plan.search.breakdowns import BREAKDOWN_CODE_SYSTEMS
from harness.plan.search.families import UnreadSlotBindingError, bound_codes, bound_total
from harness.plan.search.groups import is_country
from harness.plan.state.plan_slots import discovery_time_left
from harness.plan.state.slot import SessionState
from harness.plan.terms.workflow import ResolvedGroup, SelectedSource

logger = logging.getLogger(__name__)


def _tried_source_ids(
    log: DiscoveryLog, requirement_key: str, requirement_id: str
) -> frozenset[str]:
    """The `spec_id`s `requirement_id` already resolved entity names for at
    `requirement_key`. A `transport_failed` attempt is left out, so the next call tries
    again."""
    return frozenset(
        spec_id
        for record in log.records
        if record.tool == "resolve"
        and record.requirement_id == requirement_id
        and record.requirement_key == requirement_key
        and not record.transport_failed
        for spec_id in record.spec_ids
    )


DescribedPair = tuple[DiscoveryRecord, tuple[SelectedSource, ...]]


async def apply_definitions(state: SessionState, pairs: Sequence[DescribedPair]) -> DiscoveryLog:
    """Reload the log fresh, apply every pair `resolve_entity_refs`, `read_outsiders` or
    `fetch_code_paths` returned, and save it.

    `propose_operations` runs it under `discovery_lock`: reloading here rather
    than reusing whatever the caller read before those reads' own network calls,
    since a sibling may have written its own record in between, and only a fresh
    read plus an in-lock write keeps both.
    """
    async with discovery_lock(state):
        log = load_log(state)
        for record, sources in pairs:
            log = log.with_record(record, sources)
        save_log(state, log)
        return log


def _unmatched_names(requirement: DatasetRequirement, source: SelectedSource) -> tuple[str, ...]:
    """The names `requirement` gives entities that name nothing `source` holds (`named_members`).

    An entity with a `dcid` already names its node, and resolving its name
    again would key `entity_refs` once for two entities written alike.
    """
    return tuple(
        entity.name
        for entity in requirement.entities
        if entity.dcid is None and not named_members(entity, source)
    )


# The graph's resolve door as `resolve_entity_refs` calls it.
type ResolveEntities = Callable[
    [Mapping[str, Sequence[str]]], Awaitable[dict[str, dict[str, resolution.ResolutionOutcome]]]
]


async def graph_resolve(
    scope: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, resolution.ResolutionOutcome]]:
    """`data_mcp.upstream.resolution.resolve_entities`, the door the served translation resolves through.

    Looked up when called, so a patch of `data_mcp.upstream.resolution` reaches it.
    """
    return await resolution.resolve_entities(scope)


async def resolve_entity_refs(
    log: DiscoveryLog,
    *,
    revision: str,
    requirements: Sequence[DatasetRequirement],
    requirement_keys: Mapping[str, str],
    sources: Mapping[str, SelectedSource],
    resolve_entities: ResolveEntities = graph_resolve,
) -> tuple[DescribedPair, ...]:
    """Resolve the entity names each source matches by no label to graph refs, one pair per source.

    `sources` names, per requirement id, the source the requirement settled
    on. A name that names nothing the source holds (`named_members`), such
    as "United States" beside an entity labelled "United States of
    America", is resolved through the graph's resolve door in process
    (`resolve_entities`, `graph_resolve` when served), every requirement's
    names in one call. Only a `resolved` outcome counts: a region, a group, an
    ambiguous name or one the graph lacks maps to nothing, and the
    evidence check reports it as missing. The refs found are
    recorded on the source (`SelectedSource.entity_refs`), so compile and
    the run-time evidence check both compare refs.

    Each source is resolved once per `requirement_key` (`_tried_source_ids`).
    A resolve that fails, in transport or with a response of an unknown
    shape, is logged with the names and requirements, records the attempt as
    `transport_failed` with the error as its `detail`, and adds no ref; the
    next translate asks again. This reads `log` only and returns pairs for
    `apply_definitions` to apply under `discovery_lock`.
    """
    pending = [
        (requirement, requirement_keys[requirement.id], source, names)
        for requirement in requirements
        if requirement.id in requirement_keys
        and (source := sources.get(requirement.id)) is not None
        and (names := _unmatched_names(requirement, source))
        and source.spec_id
        not in _tried_source_ids(log, requirement_keys[requirement.id], requirement.id)
    ]
    if not pending:
        return ()
    asked = list(dict.fromkeys(name for *_, names in pending for name in names))
    requirement_ids = [requirement.id for requirement, *_ in pending]
    failure: str | None = None
    outcomes: dict[str, resolution.ResolutionOutcome] = {}
    try:
        outcomes = (await resolve_entities({"names": asked})).get("names", {})
    except UpstreamError as exc:
        failure = str(exc)
        logger.warning(
            "entity names %s of requirements %s unresolved: %s", asked, requirement_ids, exc
        )
    except (KeyError, TypeError, ValueError) as exc:
        # A resolve answer of a shape `resolve_entities` does not read: a missing
        # `results`, a body that is not JSON, a status it does not know, or one result
        # too few.
        failure = f"{type(exc).__name__}: {exc}"
        logger.error(
            "entity names %s of requirements %s unresolved: the resolve answer was unreadable (%s)",
            asked,
            requirement_ids,
            failure,
        )
    refs = {
        name: outcome.dcid
        for name, outcome in outcomes.items()
        if isinstance(outcome, resolution.ResolvedEntity)
    }
    pairs: list[DescribedPair] = []
    for requirement, key, source, names in pending:
        record = DiscoveryRecord(
            revision=revision,
            tool="resolve",
            requirement_id=requirement.id,
            requirement_key=key,
            spec_ids=(source.spec_id,),
            detail=failure,
            transport_failed=failure is not None,
        )
        found = {name.casefold(): refs[name] for name in names if name in refs}
        if not found:
            pairs.append((record, ()))
            continue
        updated = source.model_copy(update={"entity_refs": {**source.entity_refs, **found}})
        pairs.append((record, (updated,)))
    return tuple(pairs)


# The graph's membership door as `read_outsiders` calls it: set ids to the countries of each.
type ListCountries = Callable[[Sequence[str]], Awaitable[Mapping[str, frozenset[str]]]]

# The set whose countries every region's list is drawn from. A country it holds that a
# region does not list is outside the region; a territory or a state it does not hold is
# on no list, which shows nothing.
_ALL_LISTED = "groups/UN"


async def graph_countries(nodes: Sequence[str]) -> Mapping[str, frozenset[str]]:
    """`data_mcp.upstream.resolution.list_countries`, the door the served translation reads
    memberships through.

    Looked up when called, so a patch of `data_mcp.upstream.resolution` reaches it.
    """
    return await resolution.list_countries(nodes)


# The same door read for the territories of each set.
type ListTerritories = Callable[[Sequence[str]], Awaitable[Mapping[str, resolution.MemberList]]]


async def graph_territories(nodes: Sequence[str]) -> Mapping[str, resolution.MemberList]:
    """`data_mcp.upstream.resolution.list_territories`, looked up when called, as
    `graph_countries` looks up its own."""
    return await resolution.list_territories(nodes)


def _sets_apart(
    node: str,
    other: str,
    countries: Mapping[str, frozenset[str]],
    territories: Mapping[str, resolution.MemberList],
) -> bool:
    """Whether the graph's lists show two sets hold no place in common: each lists countries,
    they share no country and no territory, and one of the two territory lists is complete."""
    ours, theirs = territories.get(node), territories.get(other)
    return (
        _countries_differ(node, other, countries)
        and ours is not None
        and theirs is not None
        and (ours.complete or theirs.complete)
        and ours.members.isdisjoint(theirs.members)
    )


def _countries_differ(node: str, other: str, countries: Mapping[str, frozenset[str]]) -> bool:
    ours, theirs = (countries.get(one, frozenset()) for one in (node, other))
    return bool(ours) and bool(theirs) and ours.isdisjoint(theirs)


async def read_outsiders(
    *,
    revision: str,
    requirements: Sequence[EvidenceRequirement],
    requirement_keys: Mapping[str, str],
    sources: Mapping[str, SelectedSource],
    list_countries: ListCountries = graph_countries,
    list_territories: ListTerritories = graph_territories,
) -> tuple[DescribedPair, ...]:
    """Read which countries and sets the sources a plan sums name are outside the totals its
    other summed sources bind, one pair per source binding such a total.

    Only the sources behind a sum are read for, since only a sum has to show that its
    sides hold no flow in common (`harness.plan.search.families.entity_scopes_disjoint`).
    Search names the set a total stands for and lists no members, so German aid to Africa
    and German aid to India look alike to compile until the graph lists Africa's countries
    (`list_countries`, `graph_countries` when served). The countries found outside
    or inside are recorded on the total's set (`ResolvedGroup.outside`, `inside`), which a
    later call does not ask for again.

    A set whose total another summed source binds is outside where the two sets' lists show
    no place in common (`_sets_apart`): aid to Africa and aid to Asia. Their territories are
    read (`list_territories`) only once their countries differ. One incomplete list of
    territories is accepted beside a complete one, and two incomplete ones show nothing.

    A read that fails, or finds no time left in the planner entry
    (`harness.plan.state.plan_slots.discovery_time_left`), is logged, records the attempt as
    `transport_failed`, and records no country, so compile refuses the sum as before. So is
    one that lists no country of the United Nations, without which no list shows a country
    is outside. A total the graph lists no countries for is recorded with none.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    behind_a_sum = {
        id_
        for requirement in requirements
        if isinstance(requirement, SumOfRequirement)
        for id_ in upstream(requirement.id, by_id)
    }
    summed = {id_: source for id_, source in sources.items() if id_ in behind_a_sum}
    pending: list[tuple[str, ResolvedGroup, str, frozenset[str], dict[str, str]]] = []
    for id_, source in summed.items():
        for role in dict.fromkeys(entity.role for entity in source.entities):
            group = bound_total(source, role)
            node = (group.ref or group.group_id) if group is not None else None
            if group is None or node is None or id_ not in requirement_keys:
                continue
            named = {
                entity.ref
                for other in summed.values()
                for entity in other.entities
                if entity.role == role and is_country(entity.ref)
            }
            unread = frozenset(named - {*group.outside, *group.inside})
            # The other sets' own nodes, by each ref their sources bind them as.
            sets = {
                entity.ref: other_node
                for other in summed.values()
                if (beside := bound_total(other, role)) is not None
                and (other_node := beside.ref or beside.group_id) is not None
                and other_node != node
                for entity in other.entities
                if entity.role == role and entity.ref not in group.outside
            }
            if unread or sets:
                pending.append((id_, group, node, unread, sets))
    if not pending:
        return ()
    asked = list(
        dict.fromkeys(
            [
                _ALL_LISTED,
                *(one for _, _, node, _, sets in pending for one in (node, *sets.values())),
            ]
        )
    )
    failure: str | None = None
    listed: Mapping[str, frozenset[str]] = {}
    territories: Mapping[str, resolution.MemberList] = {}
    time_left = discovery_time_left()
    try:
        if time_left is not None and time_left <= 0:
            failure = "the membership door was not read: the planner entry has no time left for it"
        else:
            async with asyncio.timeout(time_left):
                listed = await list_countries(asked)
                if listed and not listed.get(_ALL_LISTED):
                    failure = f"the membership door listed no country of {_ALL_LISTED}"
                differing = dict.fromkeys(
                    one
                    for _, _, node, _, sets in pending
                    for other in sets.values()
                    if _countries_differ(node, other, listed)
                    for one in (node, other)
                )
                if differing:
                    territories = await list_territories(list(differing))
    except TimeoutError:
        failure = "the membership door did not answer in the time the planner entry had left"
    except (UpstreamError, ValueError) as exc:
        failure = f"{type(exc).__name__}: {exc}"
    if failure is not None:
        logger.warning("the countries of %s were unread: %s", asked, failure)
    known = listed.get(_ALL_LISTED, frozenset())
    updated = dict(sources)
    for id_, group, node, unread, sets in pending:
        # An empty list shows nothing.
        if not (held := listed.get(node)):
            continue
        found = unread & (known | held)
        apart = {
            ref for ref, other in sets.items() if _sets_apart(node, other, listed, territories)
        }
        if not found and not apart:
            continue
        shown = group.model_copy(
            update={
                "outside": tuple(sorted({*group.outside, *(found - held), *apart})),
                "inside": tuple(sorted({*group.inside, *(found & held)})),
            }
        )
        updated[id_] = updated[id_].model_copy(
            update={"groups": tuple(shown if g == group else g for g in updated[id_].groups)}
        )
    return tuple(
        (
            DiscoveryRecord(
                revision=revision,
                tool="outsiders",
                requirement_id=id_,
                requirement_key=requirement_keys[id_],
                spec_ids=(sources[id_].spec_id,),
                detail=failure,
                transport_failed=failure is not None,
            ),
            () if updated[id_] is sources[id_] else (updated[id_],),
        )
        for id_ in dict.fromkeys(id_ for id_, *_ in pending)
    )


# The graph's node door as `fetch_code_paths` calls it: dcids to node envelopes.
type DescribeNodes = Callable[[Sequence[str]], Awaitable[Mapping[str, node_lookup.NodeOutcome]]]


async def graph_describe(dcids: Sequence[str]) -> Mapping[str, node_lookup.NodeOutcome]:
    """`data_mcp.upstream.nodes.describe_nodes`, the door the served translation reads codes through.

    Looked up when called, so a patch of `data_mcp.upstream.nodes` reaches it.
    """
    return await node_lookup.describe_nodes(dcids)


async def _paths_to_root(
    codes: Collection[str], describe_nodes: DescribeNodes
) -> tuple[dict[str, tuple[str, ...]], frozenset[str]]:
    """Each of `codes`' path from its hierarchy's root down to itself, by `specializationOf`
    parent, and those of `codes` with no children.

    Reads one batch of nodes per level climbed, each node once. A code
    whose climb meets a node that is no code, or that the graph does not
    hold, has no path. A code is a leaf when its node states no `children`
    link.
    """
    parents: dict[str, str | None] = {}
    leaves: set[str] = set()
    asked: set[str] = set()
    frontier = set(codes)
    while frontier:
        nodes = await describe_nodes(sorted(frontier))
        asked |= frontier
        for dcid in frontier:
            if isinstance(node := nodes.get(dcid), CodeNode):
                parent = node.code.parent
                parents[dcid] = None if parent is None else parent.ref
                if "children" not in node.links:
                    leaves.add(dcid)
        frontier = {parent for parent in parents.values() if parent is not None} - asked
    paths: dict[str, tuple[str, ...]] = {}
    for code in codes:
        path: list[str] = []
        at: str | None = code
        while at is not None and at in parents and at not in path:
            path.append(at)
            at = parents[at]
        if at is None:
            paths[code] = tuple(reversed(path))
    return paths, frozenset(leaves & set(codes))


async def fetch_code_paths(
    *,
    revision: str,
    requirements: Sequence[DatasetRequirement],
    requirement_keys: Mapping[str, str],
    sources: Mapping[str, SelectedSource],
    describe_nodes: DescribeNodes = graph_describe,
) -> tuple[DescribedPair, ...]:
    """Read the hierarchy above the codes each breakdown's source names, one pair per source.

    A requirement stating a breakdown reads the level its source's named
    codes set (`harness.plan.search.breakdowns.breakdown_level`), which needs each named
    code's path to its root. The codes are those the source's identity
    binds on the breakdown's code system (`harness.plan.search.families.bound_codes`);
    every source's codes are read together, through the graph's node door
    (`describe_nodes`, `graph_describe` when served), and the paths, with
    the codes found to have no children, are recorded on the source
    (`SelectedSource.code_paths`, `leaf_codes`). A source that names no code
    there, or holds every path already, is left out, so a source a fresh
    search recorded again is read again. So is a source whose definition binds a slot
    in a form no reader reads (`UnreadSlotBindingError`), which compile refuses
    (`harness.pipeline.compilation.checks.coverage`).

    Inside a planner entry the whole climb may take
    `harness.plan.state.plan_slots.discovery_time_left` seconds, as every discovery read may:
    with no time left no node is asked for, and a climb that time cuts short
    is a failed read. A read that fails is logged, records the attempt as
    `transport_failed` with the error as its `detail`, and adds no path; `propose_operations`
    answers it `surface_unavailable` before compiling, and the next
    translate reads again. A code the graph holds no path for adds none and
    fails nothing, and compile refuses the breakdown. Like
    `resolve_entity_refs`, this returns pairs for `apply_definitions` to
    apply under `discovery_lock`.
    """
    pending = [
        (requirement, requirement_keys[requirement.id], source, codes)
        for requirement in requirements
        if requirement.breakdown is not None
        and requirement.id in requirement_keys
        and (source := sources.get(requirement.id)) is not None
        and (codes := _unclimbed(source, BREAKDOWN_CODE_SYSTEMS[requirement.breakdown.dimension]))
    ]
    if not pending:
        return ()
    asked = list(dict.fromkeys(code for *_, codes in pending for code in codes))
    failure: str | None = None
    paths: dict[str, tuple[str, ...]] = {}
    leaves: frozenset[str] = frozenset()
    time_left = discovery_time_left()
    try:
        if time_left is not None and time_left <= 0:
            failure = "the node door was not read: the planner entry has no time left for it"
        else:
            async with asyncio.timeout(time_left):
                paths, leaves = await _paths_to_root(asked, describe_nodes)
    except TimeoutError:
        failure = (
            f"the node door did not answer in the {time_left:.0f} s the planner entry had left"
        )
    except (UpstreamError, ValidationError, ValueError) as exc:
        failure = f"{type(exc).__name__}: {exc}"
    if failure is not None:
        logger.warning("the hierarchy above codes %s was unread: %s", asked, failure)
    pairs: list[DescribedPair] = []
    for requirement, key, source, codes in pending:
        record = DiscoveryRecord(
            revision=revision,
            tool="code_paths",
            requirement_id=requirement.id,
            requirement_key=key,
            spec_ids=(source.spec_id,),
            detail=failure,
            transport_failed=failure is not None,
        )
        found = {code: paths[code] for code in codes if code in paths}
        if not found:
            pairs.append((record, ()))
            continue
        updated = source.model_copy(
            update={
                "code_paths": {**source.code_paths, **found},
                "leaf_codes": tuple(sorted({*source.leaf_codes, *(leaves & found.keys())})),
            }
        )
        pairs.append((record, (updated,)))
    return tuple(pairs)


def _unclimbed(source: SelectedSource, code_system: str) -> tuple[str, ...]:
    """The codes `source` binds on `code_system` with no path recorded; none for a
    definition binding a slot in a form no reader reads."""
    try:
        codes = bound_codes(source, code_system)
    except UnreadSlotBindingError:
        return ()
    return tuple(code for code in codes if code not in source.code_paths)
