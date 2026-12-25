"""Reads a held spec block into the source a plan can select.

Discovery reads a `search` answer into a `DiscoveryOutcome`
(`harness.plan.search.answer.outcome_from_answer`): its status, one reading
(`definite`), several (`candidates`), none (`no_data`), or an ask it cannot serve
(`unsupported`), and each spec block it carries read into a `SelectedSource`, the
record a `RetrieveOperation` is compiled against and a workflow keeps.

A spec block the harness holds keeps a `/v2` part, or an entry it offers, under
`ANSWER_ENTRY_KEY`, and `source_from_spec_block` reads its source from that entry.

A block is untrusted input from another service. A block that does not
carry what a source needs raises `ValueError`, for the caller to report.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

from common.mcp.search_gap import Gap
from pydantic import TypeAdapter

from harness.plan.search.groups import (
    ANSWER_ENTRY_KEY,
    mapping,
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

# The `coverage.kind` under which `search` reports a real series window.
EXACT_COVERAGE = "exact"

# The `resolved.facets.provenance.account` of a table of the flows a provider
# reports, as the OECD and ONE aid tables are.
PROVIDER_ACCOUNT = "provider"


class DiscoveryStatus(StrEnum):
    """What a `search` call found, in the envelope's own terms."""

    DEFINITE = "definite"
    CANDIDATES = "candidates"
    NO_DATA = "no_data"
    UNSUPPORTED = "unsupported"


# The code a warning that states none carries, on the wire and in every record
# of what search said.
UNSPECIFIED_WARNING_CODE = "unspecified"


def warning_code(warning: Mapping[Any, object]) -> str:
    """The `code` of a search `warning`, `UNSPECIFIED_WARNING_CODE` when it states none.

    The one place a warning's code is read, so a warning the digest puts on
    the wire, a stored reading keeps, and a pin is judged on carries the same
    code.
    """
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


# The `no_data` reasons (`NoDataReason` in apis' `search.models.vocab`)
# that refuse a `source_code` itself, whatever dataset is pinned to the
# requirement stating it.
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


def resolved_source_mentions(part: Mapping[str, object]) -> tuple[ResolvedSourceMention, ...]:
    """The source constraints a part applied, excluding explicitly dropped wording."""
    dropped = [
        str(warning.get("message") or "").casefold()
        for warning in sequence(part.get("warnings"))
        if warning.get("code") == "query_qualifier_dropped"
    ]
    mentions = (
        ResolvedSourceMention.model_validate(mention)
        for mention in sequence(mapping(part.get("restatement")).get("sources"))
    )
    return tuple(
        mention
        for mention in mentions
        if not any((mention.text or mention.ref or "").casefold() in message for message in dropped)
    )


def source_constraint_matches(
    mentions: Sequence[ResolvedSourceMention], *, text: str, ref: str | None, exclude: bool
) -> bool:
    """Whether Search confirmed this wording, polarity and optional chosen reference."""
    return any(
        " ".join((mention.text or "").casefold().split()) == " ".join(text.casefold().split())
        and (mention.polarity == "exclude") == exclude
        and (ref is None or mention.ref == ref)
        for mention in mentions
    )


def source_from_spec_block(
    block: Mapping[str, object], *, definition: Mapping[str, Any] | None = None
) -> SelectedSource:
    """The source `block`, a held spec block, states: the `/v2` entry it keeps under
    `ANSWER_ENTRY_KEY` (`harness.plan.search.answer.spec_block_view`), read as
    `harness.plan.search.answer.source_of_answer` reads a part, with what it states of
    its own dataset, and `harness.plan.search.answer.source_of_offered_entry` a
    candidate or alternative, with its dataset and sentence.

    `definition`, the route 6 definition dfo-apis stores for the dataset, is the
    source's `identity` when given; a block keeps none. The block's `_bound_refs`,
    the rows of the search that carried it (`bound_refs`, written by
    `harness.pipeline.answer_digest.answer_digest`), are the source's `bound_refs`,
    and its `_resolved_sources`, where it states them, the sources the search
    confirmed, in place of the ones the part's names state.

    Raises:
        ValueError: If the block keeps no `/v2` entry, the entry names no dataset, or
            its `_bound_refs` are not a list of `BoundEntity` rows.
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
"""The block key `with_switched_names` keeps the named sets of a switched dataset under."""


def readable_source(
    block: Mapping[str, object], *, definition: Mapping[str, Any] | None = None
) -> SelectedSource | None:
    """The source `block` states, read with `definition`, the definition dfo-apis
    stores for its dataset, where given (`source_from_spec_block`); `None` with a
    warning logged where it is not usable as one, for a caller that names or labels by
    the source and falls back to other words without it."""
    try:
        return source_from_spec_block(block, definition=definition)
    except ValueError as exc:
        logger.warning("spec block %s is not readable as a source: %s", block.get("spec_id"), exc)
        return None


def with_origin_showing_keys(
    block: Mapping[str, Any], *, origin: Mapping[str, Any]
) -> dict[str, Any]:
    """`block`, a spec block Search answered for an identity with no words, with
    the record of the search that served `origin`, the block it was compiled from.

    A compile, scope switch or unit read posts `origin`'s identity and named sets
    with no words, so its block states no `_bound_refs` and no `_resolved_sources`,
    the two keys that say which refs a search's words named and which source
    constraints it confirmed (`harness.plan.state.standing.standing_block`). Without them a pin of
    the compiled block names a set by its label alone, which need not be the
    user's words. This copies them from `origin`:

    - a row of `origin`'s `_bound_refs` is carried when the entities it names
      that `origin` binds are the entities it names that `block` binds, and
      there is at least one (`_still_names`). A set's ref, published total and
      registry id count for nothing here: a switch posts `origin`'s sets back
      to Search (`wire_groups`), so `block` states them whatever members it
      binds. A row naming a set by those alone is carried when `block` binds,
      on the set's role column, exactly the members `origin` binds there. A
      switch that keeps the parties keeps every row; one that rebinds a side
      drops that side's rows, and a set's name falls to its label.
    - `origin`'s `_resolved_sources` are carried when `origin` states a
      provenance and `block` states the same one, so a source confirmed for
      one dataset is not read as confirmed for another, or for a block whose
      dataset nobody confirmed.

    A key `block` already states, or a block either side of which is not readable
    as a source (`readable_source`), is left as it is.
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
    """`block`, the spec block of the dataset a scope switch stored, with the names its
    parties had on `origin`, the block of the dataset it was switched from.

    dfo-apis describes a stored dataset by the parties its definition binds, with no
    words, so a set the question named ("Africa") is no name on it, whatever parties the
    option moved the set to. The switch changed how the set is counted, not which set was
    asked for, so for each set `origin` states that `block` does not (`paired_sets`),
    where `block` binds a party no other set on the role column publishes as its total:

    - the set is kept under `NAMED_SETS_BLOCK_KEY` (`_switched_set`), and names the
      parties `block`'s own definition binds there, less those totals;
    - a row of `origin`'s `_bound_refs` naming the set binds those parties, and so does a
      row for the label `origin` gave it, where the switch changed the label.

    A row naming other parties is kept where `block` binds them too (`_still_names`). A
    column `block` leaves open keeps no set. A block either side of which is not readable
    as a source (`readable_source`) is left as it is."""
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
    """Each set of `before`, a source's, with the set of `after`, a switched source's, that
    is the same one, or `None` where `after` states none.

    Two sets on one role column are the same where they share a ref, total or registry id.
    Of the sets so left over, one of `before` and one of `after` alone on their column are
    the set the switch moved. Several are not told apart, so none of them is paired."""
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
    """What names `group` itself: its ref, total and registry id."""
    return {one for one in (group.ref, group.total, group.group_id) if one is not None}


def _same_set(one: ResolvedGroup, other: ResolvedGroup) -> bool:
    return one.role == other.role and bool(_set_ids(one) & _set_ids(other))


def _own_parties(
    group: ResolvedGroup, source: SelectedSource, *, beside: SelectedSource
) -> tuple[str, ...]:
    """The refs `source` binds on `group`'s role column, less the totals of the other sets
    `source` and `beside` state there."""
    others = {
        one.total
        for one in (*source.groups, *beside.groups)
        if one.role == group.role and not _same_set(one, group)
    }
    return tuple(ref for ref in _parties_on(source, group.role) if ref not in others)


def _parties_on(source: SelectedSource, role: str) -> tuple[str, ...]:
    """The refs of the entities `source` binds on the role column `role`, in order."""
    return tuple(dict.fromkeys(one.ref for one in source.entities if one.role == role))


def _names_set(row: BoundEntity, group: ResolvedGroup, source: SelectedSource) -> bool:
    """Whether `row` names `group`, a set of `source`: by its ref, total or registry id,
    or as exactly the parties `source` binds there, after the set's own ref if it leads.
    A set read as its published total is named by no other party."""
    if _set_ids(group).intersection(row.refs):
        return True
    if group.total is not None:
        return False
    parties = set(_own_parties(group, source, beside=source))
    return bool(parties) and parties in (set(row.refs), set(row.refs[1:]))


def _switched_set(
    group: ResolvedGroup, origin: SelectedSource, switched: SelectedSource
) -> ResolvedGroup:
    """`group`, a set `origin` states, as `switched` binds it. Over the same parties it is
    the same set. Over others it keeps its identity, since what Search said of its
    members and total was said of `origin`'s parties, and its members are the parties
    `switched` binds. Its label may count those parties
    ("the 54 countries in Africa"), so it is then labelled by the words of the row that
    names it ("Africa"), where there is one. The one party `switched` binds is the set's
    published total, unless it is a member `origin` read the set as."""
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
    """Whether `row`, a row of the search that served `origin`, names on `block`
    what it names on `origin` (`with_origin_showing_keys`).

    The entities it names are compared, `origin`'s and `block`'s own, each with
    its role column: equal and not empty. A row naming none, only a set's ref, published total or registry
    id, names each such set `origin` states: `block` has to state the set on the
    same role column, and read it as the same published total or bind there exactly
    the members `origin` binds, at least one.
    """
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
    """The (role column, ref) pairs of `source`'s entities that `row` names."""
    return {(entity.role, entity.ref) for entity in source.entities if entity.ref in row.refs}


def _same_members(group: ResolvedGroup, origin: SelectedSource, block: SelectedSource) -> bool:
    """Whether `block` states `group`, a set of `origin`, on its role column, by
    the same ref, total or registry id, and reads it as the same published total or
    binds there exactly the entities `origin` binds, at least one."""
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
