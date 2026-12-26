"""Fetching and applying the definitions, entity names and code paths a requirement is read against."""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from typing import Literal, cast

from common.apis.dcid import bare_dcid
from data_mcp.upstream import nodes as node_lookup
from data_mcp.upstream import resolution
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.graph_wire import CodeNode, PlaceBlock
from data_mcp.upstream.nodes import described_variable_text
from pydantic import ValidationError

from harness.pipeline.compilation.shapes import BREAKDOWN_CODE_SYSTEMS, left_out_codes
from harness.pipeline.evidence.entities import left_out_node, named_members, resolve_group
from harness.pipeline.surface.tool_surface import (
    ToolCallResult,
    ToolSurface,
    ToolSurfaceUnavailableError,
)
from harness.pipeline.translation.discovery.log import (
    DiscoveryLog,
    DiscoveryRecord,
    discovery_lock,
    load_log,
    save_log,
)
from harness.plan.model.requirements import DatasetRequirement, Entity
from harness.plan.search.families import bound_codes, pinned_stat_var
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

DESCRIBE = "describe"

# `describe`'s own batch cap: "one to eight identifiers" (data-mcp's node door).
DESCRIBE_ID_BATCH_MAX = 8


def _tried_source_ids(
    log: DiscoveryLog,
    requirement_key: str,
    requirement_id: str,
    *,
    tool: Literal["describe", "resolve"],
    counting_failed: bool,
) -> frozenset[str]:
    """The `spec_id`s `requirement_id` already tried a `tool` call for, at `requirement_key`.

    With `counting_failed`, a failed or timed-out attempt counts the same as a
    successful one: `fetch_definitions` tries each source once per
    `requirement_key`, whatever the outcome, so a failing `describe` is not
    re-hit on every `COMPILE_FAILED` retry `propose_operations` makes within
    the same revision. Without it, a `transport_failed` attempt is left out, so
    the next call tries again.
    """
    return frozenset(
        spec_id
        for record in log.records
        if record.tool == tool
        and record.requirement_id == requirement_id
        and record.requirement_key == requirement_key
        and (counting_failed or not record.transport_failed)
        for spec_id in record.spec_ids
    )


def _nodes_of(answer: ToolCallResult) -> Sequence[Mapping[str, object]]:
    """`answer`'s own `nodes`, filtered to mappings; empty on a refusal or a malformed answer."""
    if answer.is_error:
        return ()
    raw = (answer.structured_content or {}).get("nodes")
    if not isinstance(raw, Sequence):
        return ()
    return cast("list[Mapping[str, object]]", [node for node in raw if isinstance(node, Mapping)])


async def _describe_ids(
    surface: ToolSurface, ids: Sequence[str]
) -> tuple[Sequence[Mapping[str, object]], bool]:
    """Call `describe` on `ids`, dropping an unheld dcid it names and retrying without it.

    A chunk mixes dcids across several sources' and requirements' own
    stat vars (`fetch_definitions`'s own docstring), so one unheld dcid must
    not zero every other id's definition: `describe`'s own `node_not_held`
    refusal carries `is_error=True` for the *whole* call
    (`data_mcp.describe.tool.describe`) but names every offending dcid in
    `structured_content["fix"]["dcids"]`
    (`data_mcp.refusals.refusal.ToolRefusal.node_not_held`) -- read here and
    retried without them, rather than left unread.

    Bounded by `len(ids)` attempts: each retry drops at least one id, so the
    remaining ids shrink to nothing within that many rounds even in the
    worst case. A retry that names no offender not already dropped -- no
    progress -- or that refuses any other way, stops immediately rather than
    looping.

    Returns the nodes a resolving call answered (empty if none ever did) and
    whether the ids that never got an answer were refused rather than merely
    named unheld; a caller reads that only to choose `DiscoveryRecord.detail`.
    """
    remaining = list(ids)
    for _ in range(len(ids)):
        if not remaining:
            return (), True
        answer = await surface.call_tool(op=DESCRIBE, arguments={"ids": remaining})
        if not answer.is_error:
            return _nodes_of(answer), False
        structured = answer.structured_content or {}
        if structured.get("code") != "node_not_held":
            return (), True
        fix = structured.get("fix")
        raw_dcids = fix.get("dcids") if isinstance(fix, Mapping) else None
        named = raw_dcids if isinstance(raw_dcids, Sequence) else ()
        offenders = {bare_dcid(str(dcid)) for dcid in named}
        retry = [dcid for dcid in remaining if bare_dcid(dcid) not in offenders]
        if len(retry) == len(remaining):
            return (), True
        remaining = retry
    return (), True


def _definition_of(nodes: Sequence[Mapping[str, object]], dcid: str) -> str | None:
    """`dcid`'s own planner line, read out of a `describe` answer's `nodes`; `None` if `dcid` is absent.

    The line is the variable's description, else one composed from its definition
    (`data_mcp.upstream.nodes.variable_text`). Reads by `ref`, `dcid:`-stripped, rather than by
    position: `describe` may answer fewer ids than asked, or in a different order.
    """
    target = bare_dcid(dcid)
    for node in nodes:
        if bare_dcid(str(node.get("ref", ""))) == target:
            return described_variable_text(node)
    return None


DescribedPair = tuple[DiscoveryRecord, tuple[SelectedSource, ...]]


async def fetch_definitions(
    surface: ToolSurface,
    log: DiscoveryLog,
    *,
    revision: str,
    requirement_keys: Mapping[str, str],
    sources: Mapping[str, SelectedSource],
) -> tuple[DescribedPair, ...]:
    """Fetch each of `sources`' own `describe` definition, one pair per source described.

    `sources` names, per requirement id, the one source to describe. The
    caller chooses which sources those are -- `propose_operations` passes
    `DiscoveryLog.definite_source_ids`'s narrowing of `selectable`'s own
    output, so only a genuinely-`definite` answer is enriched -- and this
    function enriches whichever ones it is handed, so that a caller wanting
    definitions for a `candidates` answer's own entries can pass those
    instead.

    `log` is read only, for `_tried_source_ids`'s skip check: a source
    already tried this revision's `requirement_key` is left out, success or
    failure alike. This function neither reads nor writes session state and
    takes no lock -- it returns the `(DiscoveryRecord, sources)` pair each
    described source produced, in the order fetched, and it is the caller's
    job to apply them with `apply_definitions`, under `discovery_lock`, the
    same discipline `discover_source`'s own closing phase follows. Held apart
    this way, the `describe` round trip below runs with the lock released.

    Only a source whose identity pins one StatVar
    (`harness.plan.search.families.pinned_stat_var`) is described: a family's definition
    would be one member's and a model would read it as the family's, and a
    described identity names no dcid to describe. Every
    source still needing a fetch is batched into as few `describe` calls as
    `DESCRIBE_ID_BATCH_MAX` allows, one call per chunk of the sources' own
    stat var each, so a plan's single-digit definite-source count costs one
    round trip rather than one per source.

    A `describe` that times out, is refused, or never names a source's own
    stat var leaves that source's `definition` unset (`None` on first
    discovery): a missing or unusable description must not fail the compile
    it enriches, so it is returned as tried and left at that.
    """
    pending = [
        (requirement_id, requirement_keys[requirement_id], source, dcid)
        for requirement_id, source in sources.items()
        if requirement_id in requirement_keys
        and (dcid := pinned_stat_var(source.identity)) is not None
        and source.spec_id
        not in _tried_source_ids(
            log,
            requirement_keys[requirement_id],
            requirement_id,
            tool="describe",
            counting_failed=True,
        )
    ]
    pairs: list[DescribedPair] = []
    for start in range(0, len(pending), DESCRIBE_ID_BATCH_MAX):
        chunk = pending[start : start + DESCRIBE_ID_BATCH_MAX]
        ids = [dcid for _, _, _, dcid in chunk]
        try:
            nodes, refused = await _describe_ids(surface, ids)
        except ToolSurfaceUnavailableError:
            for requirement_id, key, source, _ in chunk:
                pairs.append(
                    (
                        DiscoveryRecord(
                            revision=revision,
                            tool="describe",
                            requirement_id=requirement_id,
                            requirement_key=key,
                            spec_ids=(source.spec_id,),
                            transport_failed=True,
                        ),
                        (),
                    )
                )
            continue
        for requirement_id, key, source, dcid in chunk:
            record = DiscoveryRecord(
                revision=revision,
                tool="describe",
                requirement_id=requirement_id,
                requirement_key=key,
                spec_ids=(source.spec_id,),
                detail="describe refused" if refused else None,
            )
            definition = _definition_of(nodes, dcid)
            if definition is None:
                pairs.append((record, ()))
            else:
                pairs.append((record, (source.model_copy(update={"definition": definition}),)))
    return tuple(pairs)


async def apply_definitions(state: SessionState, pairs: Sequence[DescribedPair]) -> DiscoveryLog:
    """Reload the log fresh, apply every `fetch_definitions` pair, and save it.

    The shared closing phase both `fetch_definitions` callers
    (`propose_operations` and `_enrich_candidates`) run under
    `discovery_lock`: reloading here rather than reusing whatever the caller
    read before `fetch_definitions`'s own network calls, since a sibling may
    have written its own record in between, and only a fresh read plus an
    in-lock write keeps both.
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
    next translate asks again. Like `fetch_definitions`, this reads `log`
    only and returns pairs for `apply_definitions` to apply under
    `discovery_lock`.
    """
    pending = [
        (requirement, requirement_keys[requirement.id], source, names)
        for requirement in requirements
        if requirement.id in requirement_keys
        and (source := sources.get(requirement.id)) is not None
        and (names := _unmatched_names(requirement, source))
        and source.spec_id
        not in _tried_source_ids(
            log,
            requirement_keys[requirement.id],
            requirement.id,
            tool="resolve",
            counting_failed=False,
        )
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
    codes set (`harness.pipeline.compilation.shapes.breakdown_level`), which needs each named
    code's path to its root. The codes are those the source's identity
    binds on the breakdown's code system (`harness.plan.search.families.bound_codes`);
    every source's codes are read together, through the graph's node door
    (`describe_nodes`, `graph_describe` when served), and the paths, with
    the codes found to have no children, are recorded on the source
    (`SelectedSource.code_paths`, `leaf_codes`). A source that names no code
    there, or holds every path already, is left out, so a source a fresh
    search recorded again is read again.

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
        and (
            codes := tuple(
                code
                for code in (
                    *(c for system in systems[requirement.id] for c in bound_codes(source, system)),
                    *left_out_codes(source, stated.get(requirement.id, ())),
                )
                if code not in source.code_paths
            )
        )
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
