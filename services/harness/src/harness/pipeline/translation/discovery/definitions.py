"""Fetching and applying the definitions, entity names and code paths a requirement is read against."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from typing import Literal, cast

from common.apis.dcid import bare_dcid
from data_mcp.upstream import nodes as node_lookup
from data_mcp.upstream import resolution
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.graph_wire import CodeNode
from data_mcp.upstream.nodes import described_variable_text
from pydantic import ValidationError

from harness.pipeline.compilation.shapes import BREAKDOWN_CODE_SYSTEMS
from harness.pipeline.evidence.entities import named_members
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
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.families import bound_codes, pinned_stat_var
from harness.plan.state.plan_slots import discovery_time_left
from harness.plan.state.slot import SessionState
from harness.plan.terms.workflow import SelectedSource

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
    pending = [
        (requirement, requirement_keys[requirement.id], source, codes)
        for requirement in requirements
        if requirement.breakdown is not None
        and requirement.id in requirement_keys
        and (source := sources.get(requirement.id)) is not None
        and (
            codes := tuple(
                code
                for code in bound_codes(
                    source, BREAKDOWN_CODE_SYSTEMS[requirement.breakdown.dimension]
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
