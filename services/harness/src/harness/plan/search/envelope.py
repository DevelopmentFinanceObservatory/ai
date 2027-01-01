"""Read a held spec block, which is untrusted input from another service, into a plan's source."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

from common.mcp.search_gap import Gap
from pydantic import TypeAdapter

from harness.plan.search.groups import (
    ANSWER_ENTRY_KEY,
    sequence,
)
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    AmbiguousSourceReading,
    ResolvedSourceMention,
    StrictModel,
)
from harness.plan.terms.workflow import (
    BoundEntity,
    ResolvedGroup,
    SelectedSource,
)

logger = logging.getLogger(__name__)

EXACT_COVERAGE = "exact"

# The source is a table of the flows a provider reports, as the OECD aid tables are.
PROVIDER_ACCOUNT = "provider"


class DiscoveryStatus(StrEnum):
    """What a `search` call found, in the envelope's own terms."""

    DEFINITE = "definite"
    CANDIDATES = "candidates"
    NO_DATA = "no_data"
    UNSUPPORTED = "unsupported"


UNSPECIFIED_WARNING_CODE = "unspecified"


def warning_code(warning: Mapping[Any, object]) -> str:
    """Read a warning's code only here, so the wire, a stored reading and a pin agree on it."""
    return str(warning.get("code") or UNSPECIFIED_WARNING_CODE)


class PartWarning(StrictModel):
    """One warning `search` attached to its answer.

    `code` and `severity` are plain strings, not closed sets: they come from
    another service, and an unknown value must not fail the whole envelope.
    `spec_id` is set when the warning speaks about one spec block.
    """

    code: str
    severity: str
    message: str
    spec_id: str | None = None


# The `no_data` reasons that refuse a `source_code` itself, whatever dataset is pinned.
SOURCE_CODE_REFUSALS = frozenset(
    {"source_code_shares_variable", "source_code_not_held", "source_code_ambiguous"}
)


class DiscoveryOutcome(StrictModel):
    """One `search` call's answer: its status, the sources it names, and why.

    `sources` holds one entry per spec block the part carries: the single
    reading of a `definite` answer, every candidate of a `candidates` one,
    and the nearest real series a `no_data` answer offers instead. `detail`
    is the envelope's own explanation for `no_data` and `unsupported`. `reason`
    is `no_data`'s own closed reason code (`NoDataReason` in apis'
    `search.models.vocab`, e.g. `"no_observations"`), kept as a plain string
    rather than a closed set of our own: the vocabulary belongs to another
    service, and a value it does not yet recognise is still data to carry,
    not a reason to fail the whole envelope. `None` for every status but
    `no_data`. `gap` is why a `no_data` answer has no series. `warnings` are the envelope's request-level
    `diagnostics.warnings` followed by the part's own -- the one upstream
    signal that a role or time phrase was dropped from the search. Discovery
    sends one part per call, so a request-level warning bears on it.
    `ambiguous_sources` and `ambiguous_entities` are a `no_data` answer's
    choices between source references and between graph nodes. `blocks`
    holds the spec block each of `sources` is read from, in the same order,
    with the part's bound refs and source mentions under `_bound_refs` and
    `_resolved_sources`.
    """

    status: DiscoveryStatus
    sources: tuple[SelectedSource, ...] = ()
    blocks: tuple[dict[str, Any], ...] = ()
    detail: str | None = None
    reason: str | None = None
    gap: Gap | None = None
    warnings: tuple[PartWarning, ...] = ()
    ambiguous_sources: tuple[AmbiguousSourceReading, ...] = ()
    ambiguous_entities: tuple[AmbiguousEntityReading, ...] = ()


def source_constraint_matches(
    mentions: Sequence[ResolvedSourceMention], *, text: str, ref: str | None, exclude: bool
) -> bool:
    return any(
        " ".join((mention.text or "").casefold().split()) == " ".join(text.casefold().split())
        and (mention.polarity == "exclude") == exclude
        and (ref is None or mention.ref == ref)
        for mention in mentions
    )


def source_from_spec_block(
    block: Mapping[str, object], *, definition: Mapping[str, Any] | None = None
) -> SelectedSource:
    """The source `block`, a held spec block, states.

    The block's `_resolved_sources` replace the sources the part's names state.

    Raises:
        ValueError: The block has no readable `/v2` entry, dataset or `_bound_refs`.
    """
    from harness.plan.search.answer import (  # noqa: PLC0415 - answer imports this module
        source_of_answer,
        source_of_offered_entry,
    )

    entry = block.get(ANSWER_ENTRY_KEY)
    if not isinstance(entry, Mapping):
        raise ValueError("the spec block keeps no /v2 part")
    if entry.get("status") is not None:
        source = source_of_answer(entry, definition=definition)
    else:
        source = source_of_offered_entry(entry, definition=definition)
    update: dict[str, Any] = {}
    try:
        update["bound_refs"] = _BOUND_ENTITIES.validate_python(block.get("_bound_refs", ()))
        if NAMED_SETS_BLOCK_KEY in block:
            kept = _NAMED_SETS.validate_python(block[NAMED_SETS_BLOCK_KEY])
            update["groups"] = (
                *source.groups,
                *(
                    group
                    for group in kept
                    if not any(_same_set(group, stated) for stated in source.groups)
                ),
            )
        if "_resolved_sources" in block:
            update["resolved_sources"] = tuple(
                ResolvedSourceMention.model_validate(mention)
                for mention in sequence(block.get("_resolved_sources"))
            )
    except ValueError as exc:
        raise ValueError(f"the spec block is not usable as a source: {exc}") from exc
    return source.model_copy(update=update)


NAMED_SETS_BLOCK_KEY = "_named_sets"


def readable_source(
    block: Mapping[str, object], *, definition: Mapping[str, Any] | None = None
) -> SelectedSource | None:
    """The source `block` states, `None` with a warning logged where it does not read as one."""
    try:
        return source_from_spec_block(block, definition=definition)
    except ValueError as exc:
        logger.warning("spec block %s is not readable as a source: %s", block.get("spec_id"), exc)
        return None


def with_origin_showing_keys(
    block: Mapping[str, Any], *, origin: Mapping[str, Any]
) -> dict[str, Any]:
    """`block`, answered for an identity with no words, with what the search behind `origin`
    recorded.

    A row of `_bound_refs` is copied only when it names the same parties on both, and
    `_resolved_sources` only when both have the same provenance. A key `block` states is kept.
    """
    carried = dict(block)
    if carried.get("_bound_refs") and carried.get("_resolved_sources"):
        return carried
    named, compiled = readable_source(origin), readable_source(block)
    if named is None or compiled is None:
        return carried
    if not carried.get("_bound_refs"):
        rows = [row for row in named.bound_refs if _still_names(row, named, compiled)]
        if rows:
            carried["_bound_refs"] = [row.model_dump(mode="json") for row in rows]
    if (
        not carried.get("_resolved_sources")
        and named.resolved_sources
        and named.provenance_ref is not None
        and named.provenance_ref == compiled.provenance_ref
    ):
        carried["_resolved_sources"] = [
            mention.model_dump(mode="json") for mention in named.resolved_sources
        ]
    return carried


def with_switched_names(block: Mapping[str, Any], *, origin: Mapping[str, Any]) -> dict[str, Any]:
    """`block`, the dataset a scope switch stored, with the names its parties had on `origin`.

    dfo-apis describes a stored dataset with no words, and the switch changed only how a named set
    is counted. So a set `block` does not state is kept under `NAMED_SETS_BLOCK_KEY`, with the
    parties `block` binds there. A column `block` leaves open keeps no set.
    """
    carried = dict(block)
    named, switched = readable_source(origin), readable_source(block)
    if named is None or switched is None:
        return carried
    sets = [
        (group, _switched_set(group, named, switched))
        for group, twin in paired_sets(named.groups, switched.groups)
        if twin is None and _own_parties(group, switched, beside=named)
    ]
    rows = list(switched.bound_refs)
    held = {row.identity.casefold() for row in rows}
    relabelled = [
        BoundEntity(identity=old.label, text=old.label, refs=(old.ref or old.label,))
        for old, new in sets
        if new.label != old.label
    ]
    for row in (*named.bound_refs, *relabelled):
        if row.identity.casefold() in held:
            continue
        held.add(row.identity.casefold())
        moved = next(
            (new for old, new in sets if row.identity == old.label or _names_set(row, old, named)),
            None,
        )
        if moved is not None:
            parties = _own_parties(moved, switched, beside=named)
            refs = tuple(dict.fromkeys((moved.ref or row.refs[0], *parties)))
            rows.append(row.model_copy(update={"refs": refs}))
        elif _still_names(row, named, switched):
            rows.append(row)
    if sets:
        carried[NAMED_SETS_BLOCK_KEY] = [new.model_dump(mode="json") for _, new in sets]
    if rows:
        carried["_bound_refs"] = [row.model_dump(mode="json") for row in rows]
    return carried


def paired_sets(
    before: Sequence[ResolvedGroup], after: Sequence[ResolvedGroup]
) -> list[tuple[ResolvedGroup, ResolvedGroup | None]]:
    """Each set of `before` with the one of `after` that is the same, or `None`.

    Sets share a ref, total or registry id, or each is the only one left over on its column.
    """
    pairs = {
        at: next((new for new in after if _same_set(old, new)), None)
        for at, old in enumerate(before)
    }
    for at, old in enumerate(before):
        if pairs[at] is not None:
            continue
        olds = [i for i, one in enumerate(before) if one.role == old.role and pairs[i] is None]
        news = [
            new
            for new in after
            if new.role == old.role and not any(_same_set(one, new) for one in before)
        ]
        if len(olds) == len(news) == 1:
            pairs[at] = news[0]
    return [(old, pairs[at]) for at, old in enumerate(before)]


def _set_ids(group: ResolvedGroup) -> set[str]:
    return {one for one in (group.ref, group.total, group.group_id) if one is not None}


def _same_set(one: ResolvedGroup, other: ResolvedGroup) -> bool:
    return one.role == other.role and bool(_set_ids(one) & _set_ids(other))


def _own_parties(
    group: ResolvedGroup, source: SelectedSource, *, beside: SelectedSource
) -> tuple[str, ...]:
    others = {
        one.total
        for one in (*source.groups, *beside.groups)
        if one.role == group.role and not _same_set(one, group)
    }
    return tuple(ref for ref in _parties_on(source, group.role) if ref not in others)


def _parties_on(source: SelectedSource, role: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(one.ref for one in source.entities if one.role == role))


def _names_set(row: BoundEntity, group: ResolvedGroup, source: SelectedSource) -> bool:
    """Whether `row` names `group`: by its ref, total or registry id, or as exactly its parties."""
    if _set_ids(group).intersection(row.refs):
        return True
    if group.total is not None:
        return False
    parties = set(_own_parties(group, source, beside=source))
    return bool(parties) and parties in (set(row.refs), set(row.refs[1:]))


def _switched_set(
    group: ResolvedGroup, origin: SelectedSource, switched: SelectedSource
) -> ResolvedGroup:
    """`group`, a set `origin` states, as `switched` binds it.

    Over other parties, its members or total are the parties `switched` binds. Its label may count
    the old ones ("the 54 countries in Africa"), so the words of the row naming it replace it.
    """
    before = _own_parties(group, origin, beside=origin)
    now = _own_parties(group, switched, beside=origin)
    if set(before) == set(now):
        return group
    members = () if group.total is not None else before
    total = now[0] if len(now) == 1 and now[0] not in members else None
    label = next(
        (row.text for row in origin.bound_refs if _names_set(row, group, origin)), group.label
    )
    return ResolvedGroup(
        role=group.role,
        label=label,
        ref=group.ref,
        group_id=group.group_id,
        total=total,
        members=now if total is None else (),
    )


def _still_names(row: BoundEntity, origin: SelectedSource, block: SelectedSource) -> bool:
    """Whether `row` names on `block` what it names on `origin`."""
    named = _named_on_roles(origin, row)
    if named:
        return named == _named_on_roles(block, row)
    groups = [
        group
        for group in origin.groups
        if {group.ref, group.total, group.group_id}.intersection(row.refs)
    ]
    return bool(groups) and all(_same_members(group, origin, block) for group in groups)


def _named_on_roles(source: SelectedSource, row: BoundEntity) -> set[tuple[str, str]]:
    return {(entity.role, entity.ref) for entity in source.entities if entity.ref in row.refs}


def _same_members(group: ResolvedGroup, origin: SelectedSource, block: SelectedSource) -> bool:
    same = [other for other in block.groups if _same_set(group, other)]
    if not same:
        return False
    if group.total is not None and any(other.total == group.total for other in same):
        return True
    members = {entity.ref for entity in origin.entities if entity.role == group.role}
    return bool(members) and members == {
        entity.ref for entity in block.entities if entity.role == group.role
    }


_BOUND_ENTITIES: TypeAdapter[tuple[BoundEntity, ...]] = TypeAdapter(tuple[BoundEntity, ...])
_NAMED_SETS: TypeAdapter[tuple[ResolvedGroup, ...]] = TypeAdapter(tuple[ResolvedGroup, ...])
