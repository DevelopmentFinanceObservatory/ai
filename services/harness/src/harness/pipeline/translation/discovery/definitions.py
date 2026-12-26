"""Fetching and applying the entity refs and code paths a requirement is read against."""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence

from data_mcp.upstream import nodes as node_lookup
from data_mcp.upstream import resolution
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.graph_wire import CodeNode, PlaceBlock
from pydantic import ValidationError

from harness.pipeline.evidence.entities import (
    left_out_codes,
    left_out_node,
    named_members,
    resolve_group,
)
from harness.pipeline.translation.discovery.log import (
    DiscoveryLog,
    DiscoveryRecord,
    discovery_lock,
    load_log,
    save_log,
)
from harness.plan.model.requirements import DatasetRequirement, Entity
from harness.plan.search.breakdowns import BREAKDOWN_CODE_SYSTEMS
from harness.plan.search.families import UnreadSlotBindingError, bound_codes
from harness.plan.state.plan_slots import discovery_time_left
from harness.plan.state.slot import SessionState
from harness.plan.terms.parties import PARTY_ROLES
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    BreakdownDimension,
    EntityCandidate,
    EntityKey,
    LeftOut,
)
from harness.plan.terms.workflow import LeftOutNode, SelectedSource, nodes_held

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
    """Reload the log fresh, apply every pair `resolve_entity_refs` or `fetch_code_paths`
    returned, and save it.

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


# The graph id of the code system each breakdown dimension's names resolve in.
_CODE_ENUMS: Mapping[str, str] = {BreakdownDimension.SECTOR.value: "CRSPurposeCodeEnum"}

# The graph's resolve door as `resolve_entity_refs` calls it.
type ResolveEntities = Callable[
    [Mapping[str, Sequence[str]]], Awaitable[dict[str, dict[str, resolution.ResolutionOutcome]]]
]


async def graph_resolve(
    scope: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, resolution.ResolutionOutcome]]:
    """`data_mcp.upstream.resolution.resolve_entities`, the door the served translation resolves through.

    Names under a breakdown's dimension, such as `sector`, resolve to codes of its code
    system. Looked up when called, so a patch of `data_mcp.upstream.resolution` reaches it.
    """
    parties = {key: names for key, names in scope.items() if key not in _CODE_ENUMS}
    found = await resolution.resolve_entities(parties) if parties else {}
    for key in scope.keys() & _CODE_ENUMS.keys():
        found[key] = await resolution.resolve_codes(scope[key], code_system=_CODE_ENUMS[key])
    return found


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


async def resolve_left_out(
    *,
    revision: str,
    left_out: Mapping[str, Sequence[LeftOut]],
    requirement_keys: Mapping[str, str],
    sources: Mapping[str, SelectedSource],
    resolve_entities: ResolveEntities = graph_resolve,
    describe_nodes: DescribeNodes | None = None,
) -> tuple[DescribedPair, ...]:
    """Resolve the names the plan's sums leave out, and those its filters keep of an open
    side, to graph nodes, one pair per source.

    `left_out` holds them by the dataset requirement such a step reads
    (`harness.plan.model.requirements.members_beneath`). A name whose node the source
    holds (`left_out_node`) is not asked for. A party, a group or a region resolves to its
    own node, which the sum's `leave_out` takes, and a sector to its code. A group the graph
    does not resolve is the one the source reads by that name. A place below a country is no
    party of a flow (`_outcome`). The nodes go on the source's
    `left_out_nodes`; one with no ref holds the names the graph has that are close, and
    compile reports it. A name that fits several nodes, with no `dcid` for the user's pick,
    is in the record's `ambiguous_entities` (`_readings`), as is one the source holds
    several nodes for from an earlier pick. A read that fails
    records the attempt as `transport_failed`, which `propose_operations`
    answers `surface_unavailable`. Like `resolve_entity_refs`, this returns
    pairs for `apply_definitions` to apply.
    """
    pending = [
        (requirement_id, requirement_keys[requirement_id], source, names)
        for requirement_id, stated in left_out.items()
        if requirement_id in requirement_keys
        and (source := sources.get(requirement_id)) is not None
        and (
            names := [
                one
                for one in stated
                if (node := left_out_node(one, source)) is None
                or node.ref is None
                or (node.label is None and _picked_together(one, stated))
            ]
        )
    ]
    if not pending:
        return ()
    asked = list(dict.fromkeys(one for *_, names in pending for one in names))
    scope: dict[str, dict[str, None]] = {}
    for one in asked:
        scope.setdefault(_resolve_key(one), {})[one.name] = None
    failure: str | None = None
    outcomes: Mapping[str, Mapping[str, resolution.ResolutionOutcome]] = {}
    readings: Mapping[LeftOut, AmbiguousEntityReading] = {}
    labels: Mapping[LeftOut, str] = {}
    try:
        outcomes = await resolve_entities({key: list(names) for key, names in scope.items()})
        readings = await _readings(asked, outcomes, describe_nodes or graph_describe)
        named = {one for stated in left_out.values() for one in stated}
        labels = await _picked_labels(named, outcomes, describe_nodes or graph_describe)
    except (UpstreamError, KeyError, TypeError, ValueError) as exc:
        failure = f"{type(exc).__name__}: {exc}"
        logger.warning("the names steps leave out or keep, %s, are unresolved: %s", scope, failure)
    pairs: list[DescribedPair] = []
    for requirement_id, key, source, names in pending:
        nodes = source.left_out_nodes
        if failure is None:
            settled = [one for one in names if one not in readings]
            found = (
                _left_out_node(one, _outcome(one, outcomes), source, label=labels.get(one))
                for one in settled
            )
            # A name stated with no `dcid` means the node found now, whatever it meant before.
            anew = {(one.name, one.role) for one in settled if one.dcid is None}
            nodes = nodes_held((n for n in nodes if (n.name, n.role) not in anew), found)
        record = DiscoveryRecord(
            revision=revision,
            tool="left_out",
            requirement_id=requirement_id,
            requirement_key=key,
            spec_ids=(source.spec_id,),
            detail=failure,
            ambiguous_entities=tuple(
                reading for one in names if (reading := readings.get(one)) is not None
            ),
            transport_failed=failure is not None,
        )
        updated = source.model_copy(update={"left_out_nodes": nodes})
        pairs.append((record, (updated,) if updated != source else ()))
    return tuple(pairs)


# The kinds of graph node that stand for their members.
_GROUP_KINDS = frozenset({"group", "continent", "subregion", "continental_union"})

# The kind of graph node a place that is neither a country nor a region is, such as a town.
_PLACE_BELOW_COUNTRY = "place_other"

# The words for a kind of graph node whose own name reads as no noun.
_KIND_WORDS: Mapping[str, str] = {
    "continental_union": "union of countries",
    "subregion": "region",
    _PLACE_BELOW_COUNTRY: "place",
}


def _left_out_node(
    left_out: LeftOut,
    outcome: resolution.ResolutionOutcome | None,
    source: SelectedSource,
    *,
    label: str | None = None,
) -> LeftOutNode:
    """The node `outcome`, the graph's answer for the name of `left_out`, gives it: the one
    the user picked, the one it resolved to, or the group `source` reads by that name.
    `label` is the graph's name for it (`_picked_labels`)."""

    def node(ref: str, kind: str | None = None, members: Iterable[str] = ()) -> LeftOutNode:
        return LeftOutNode(
            name=left_out.name,
            role=left_out.role,
            ref=ref,
            group=kind in _GROUP_KINDS,
            members=tuple(members),
            label=label,
        )

    match outcome:
        case resolution.ResolvedRegion() if left_out.dcid in (None, outcome.dcid):
            return node(outcome.dcid, "group", (member.dcid for member in outcome.members))
        case resolution.ResolvedEntity() if left_out.dcid in (None, outcome.dcid):
            return node(outcome.dcid, outcome.entity_type)
        case resolution.Ambiguous(candidates=candidates) if left_out.dcid is not None:
            kinds = {candidate.dcid: candidate.entity_type for candidate in candidates}
            return node(left_out.dcid, kinds.get(left_out.dcid))
        case _ if left_out.dcid is not None:
            return node(left_out.dcid)
    role = next((role for role in PARTY_ROLES if role == left_out.role), None)
    group = resolve_group(Entity(name=left_out.name, role=role), source)
    if group is not None and (ref := group.ref or group.group_id) is not None:
        return node(ref, "group", group.members)
    near = outcome.near_matches if isinstance(outcome, resolution.NotFound) else ()
    return LeftOutNode(
        name=left_out.name, role=left_out.role, near=tuple(match.name for match in near)
    )


async def _readings(
    asked: Iterable[LeftOut],
    outcomes: Mapping[str, Mapping[str, resolution.ResolutionOutcome]],
    describe_nodes: DescribeNodes,
) -> dict[LeftOut, AmbiguousEntityReading]:
    """The candidates of each name of `asked` the graph found ambiguous and the user has
    picked no node for, each under a label of its own (`_labels`)."""
    ambiguous = {
        one: outcome.candidates
        for one in asked
        if one.dcid is None
        and isinstance(outcome := _outcome(one, outcomes), resolution.Ambiguous)
        and outcome.candidates
    }
    found: dict[LeftOut, AmbiguousEntityReading] = {}
    for one, candidates in ambiguous.items():
        labels = await _labels(candidates, describe_nodes)
        found[one] = AmbiguousEntityReading(
            text=one.name,
            entity=EntityKey(name=one.name, role=one.role),
            member=True,
            candidates=tuple(
                EntityCandidate(ref=candidate.dcid, label=label)
                for candidate, label in zip(candidates, labels, strict=True)
            ),
        )
    return found


def _picked_together(one: LeftOut, stated: Iterable[LeftOut]) -> bool:
    """Whether `one` is among several nodes of `stated` the user picked for its name."""
    nodes = {e.dcid for e in stated if (e.name, e.role) == (one.name, one.role) and e.dcid}
    return one.dcid in nodes and len(nodes) > 1


async def _picked_labels(
    named: Collection[LeftOut],
    outcomes: Mapping[str, Mapping[str, resolution.ResolutionOutcome]],
    describe_nodes: DescribeNodes,
) -> dict[LeftOut, str]:
    """The label of each node of `named` the user picked together with others its name fits,
    as the ask offered it (`_labels`)."""
    picked = Counter((one.name, one.role) for one in named if one.dcid is not None)
    found: dict[LeftOut, str] = {}
    for name, role in (key for key, number in picked.items() if number > 1):
        outcome = _outcome(LeftOut(name=name, role=role), outcomes)
        if not isinstance(outcome, resolution.Ambiguous):
            continue
        labels = await _labels(outcome.candidates, describe_nodes)
        found |= {
            LeftOut(name=name, role=role, dcid=candidate.dcid): label
            for candidate, label in zip(outcome.candidates, labels, strict=True)
        }
    return found


async def _labels(
    candidates: Sequence[resolution.AmbiguousCandidate], describe_nodes: DescribeNodes
) -> list[str]:
    """A label for each of `candidates` that no other has: its name, with its kind where
    two share the name, with the place or code it is in where they share both, and with its
    graph id where the graph holds nothing else to tell them apart by."""
    names = [candidate.name for candidate in candidates]
    if _differ(names):
        return names
    kinds = [_KIND_WORDS.get(c.entity_type, c.entity_type.replace("_", " ")) for c in candidates]
    shared = Counter(name.casefold() for name in names)
    alone = [shared[name.casefold()] == 1 for name in names]
    by_kind = [
        name if one else f"{name} ({kind})"
        for name, kind, one in zip(names, kinds, alone, strict=True)
    ]
    if _differ(by_kind):
        return by_kind
    nodes = await describe_nodes([candidate.dcid for candidate in candidates])
    by_place = [
        f"{name} ({kind} in {place})"
        if not one and (place := _holder(nodes.get(candidate.dcid)))
        else label
        for name, kind, one, label, candidate in zip(
            names, kinds, alone, by_kind, candidates, strict=True
        )
    ]
    alike = Counter(label.casefold() for label in by_place)
    return [
        label if alike[label.casefold()] == 1 else f"{label}, {candidate.dcid}"
        for label, candidate in zip(by_place, candidates, strict=True)
    ]


def _differ(labels: Sequence[str]) -> bool:
    return len({label.casefold() for label in labels}) == len(labels)


def _holder(node: node_lookup.NodeOutcome | None) -> str | None:
    """The label of the place or code `node` is in, `None` where the graph names none."""
    if isinstance(node, CodeNode):
        return node.code.parent.label if node.code.parent is not None else None
    block = getattr(node, str(getattr(node, "kind", "")), None)
    if not isinstance(block, PlaceBlock):
        return None
    return next((place.label for place in block.contained_in if place.label), None)


def _outcome(
    left_out: LeftOut, outcomes: Mapping[str, Mapping[str, resolution.ResolutionOutcome]]
) -> resolution.ResolutionOutcome | None:
    """What the graph answered for the name of `left_out`, on its side: a party of a flow is
    no place below a country, so the town of Energy in Illinois is no donor and leaves the
    name with no node."""
    outcome = outcomes.get(_resolve_key(left_out), {}).get(left_out.name)
    if left_out.role not in PARTY_ROLES:
        return outcome
    match outcome:
        case resolution.ResolvedEntity(entity_type=kind) if kind == _PLACE_BELOW_COUNTRY:
            return resolution.NotFound(near_matches=[])
        case resolution.Ambiguous(candidates=candidates):
            parties = [one for one in candidates if one.entity_type != _PLACE_BELOW_COUNTRY]
            if len(parties) == 1 < len(candidates):
                (one,) = parties
                return resolution.ResolvedEntity(
                    dcid=one.dcid, name=one.name, entity_type=one.entity_type
                )
            if not parties:
                return resolution.NotFound(near_matches=[])
            return resolution.Ambiguous(candidates=parties)
        case _:
            return outcome


def _resolve_key(left_out: LeftOut) -> str:
    """The key `graph_resolve` takes `left_out`'s name under: its dimension for a code."""
    return left_out.role if left_out.role in _CODE_ENUMS else "names"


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
    left_out: Mapping[str, Sequence[LeftOut]] | None = None,
    describe_nodes: DescribeNodes = graph_describe,
) -> tuple[DescribedPair, ...]:
    """Read the hierarchy above the codes each breakdown's source names, and those a sum
    over it leaves out (`left_out`, by requirement id), one pair per source. Where any sum
    leaves out a code of a breakdown's system, the codes every other source names in that
    system are read too: a share tells by them whether its part holds the code its whole
    leaves out (`harness.pipeline.compilation.checks.shares`).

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
    stated = left_out or {}
    roles = {one.role for names in stated.values() for one in names}
    systems = {
        requirement.id: [
            system
            for dimension, system in BREAKDOWN_CODE_SYSTEMS.items()
            if dimension.value in roles
            or (requirement.breakdown is not None and requirement.breakdown.dimension is dimension)
        ]
        for requirement in requirements
    }
    pending = [
        (requirement, requirement_keys[requirement.id], source, codes)
        for requirement in requirements
        if systems[requirement.id]
        and requirement.id in requirement_keys
        and (source := sources.get(requirement.id)) is not None
        and (codes := _unclimbed(source, systems[requirement.id], stated.get(requirement.id, ())))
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


def _unclimbed(
    source: SelectedSource, code_systems: Sequence[str], left_out: Sequence[LeftOut]
) -> tuple[str, ...]:
    """The codes `source` binds on `code_systems` and those `left_out` names, with no path
    recorded; none for a definition binding a slot in a form no reader reads."""
    try:
        bound = [code for system in code_systems for code in bound_codes(source, system)]
    except UnreadSlotBindingError:
        return ()
    codes = dict.fromkeys((*bound, *left_out_codes(source, left_out)))
    return tuple(code for code in codes if code not in source.code_paths)
