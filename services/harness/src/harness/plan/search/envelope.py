"""Reads a `search` result into the sources a plan can select.

data-mcp's `search` answers with an envelope carrying one entry in `parts` per
part asked, and each part's own `status` says what it found: one reading
(`definite`), several (`candidates`), none (`no_data`), or an ask it cannot
serve (`unsupported`). Discovery asks one part per call, so
`outcome_from_envelope` reads that one part of a version 1 envelope into a
`DiscoveryOutcome`, and each spec block it carries into a `SelectedSource`, the
record a `RetrieveOperation` is compiled against and a workflow keeps.

A spec block the harness holds keeps a `/v2` part, or an entry it offers, under
`ANSWER_ENTRY_KEY`, and `source_from_spec_block` reads its source from that entry.

The envelope is untrusted input from another service. A block that does not
carry what a source needs raises `ValueError`, for the caller to report. What
it merely leaves out -- `has_data`, a `definition.identity`, a series window
-- is read as unknown (`None`), never as fine: data-mcp's own digest reads
those fields with no default, and an optimistic default here would disagree
with the producer.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

from pydantic import TypeAdapter

from harness.plan.search.families import count, elected_measure, open_entity_axes_of, slot_codes
from harness.plan.search.groups import (
    ANSWER_ENTRY_KEY,
    block_concept_label,
    flag,
    groups,
    identity,
    mapping,
    sequence,
    sequence_of_any,
    strings,
    text,
)
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    AmbiguousSourceReading,
    EntityCandidate,
    EntityKey,
    Period,
    ResolvedSourceMention,
    StrictModel,
)
from harness.plan.terms.workflow import (
    BoundEntity,
    OpenAxis,
    ResolvedEntity,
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
    `no_data`. `warnings` are the envelope's request-level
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


def bound_refs(part: Mapping[str, object]) -> tuple[BoundEntity, ...]:
    """The refs Search bound for each entity row of `part`, one `BoundEntity` per row, in row order.

    Search states one `entity_refs` entry per `restatement.entities` row,
    at the row's position: the row's text and the refs it finally bound.
    "G7" binds `GroupOfSeven`, whatever label Search gives the set. Each
    entry is kept with its row's identity (`dcid`, else `name`, else
    `text`) and `role_text`, so two rows written "Congo" pinned to
    `country/COD` and to `country/COG` stay two entities. A row bound to
    nothing, being ambiguous, not held or not found, states no refs and is
    left out, and so is every row of a part whose `entity_refs` does not
    hold one entry per row, as a Search that predates the field or states
    one entry per text answers. Such a name is matched by label or through
    the graph's resolve door.
    """
    rows = sequence(mapping(part.get("restatement")).get("entities"))
    entries = sequence(part.get("entity_refs"))
    if len(entries) != len(rows):
        return ()
    bound: list[BoundEntity] = []
    for row, entry in zip(rows, entries, strict=True):
        entity_text, refs = text(row.get("text")), strings(entry.get("refs"))
        if entity_text is None or not refs:
            continue
        identity = text(row.get("dcid")) or text(row.get("name")) or entity_text
        bound.append(
            BoundEntity(
                identity=identity,
                text=entity_text,
                role=text(row.get("role_text")),
                refs=tuple(dict.fromkeys(refs)),
            )
        )
    return tuple(bound)


def outcome_from_envelope(
    envelope: Mapping[str, object], *, entities: Sequence[EntityKey] = ()
) -> DiscoveryOutcome:
    """Read a single-part `search` envelope into a `DiscoveryOutcome`.

    `entities` keys the entity rows the part was sent with, in row order. A
    `no_data` answer's `ambiguous_entities` names each reading's entity by
    them.

    Raises:
        ValueError: If the envelope does not carry exactly one part, the part's
            status is not one `search` documents, a `definite` part names no
            spec, a spec block it carries is not usable as a source, or an
            ambiguous group of a `no_data` part is malformed or pins no row of
            `entities`.
    """
    parts = sequence(envelope.get("parts"))
    if len(parts) != 1:
        raise ValueError(f"search answered {len(parts)} parts; discovery asks one part per call")
    part = parts[0]
    raw_status = part.get("status")
    try:
        status = DiscoveryStatus(str(raw_status))
    except ValueError as exc:
        raise ValueError(f"search answered with an unrecognised status {raw_status!r}") from exc
    warnings = _warnings(envelope, part)
    constraints = {
        "_bound_refs": [row.model_dump(mode="json") for row in bound_refs(part)],
        "_resolved_sources": [
            mention.model_dump(mode="json") for mention in resolved_source_mentions(part)
        ],
    }

    def constrained(specs: Sequence[Mapping[str, object]]) -> tuple[dict[str, Any], ...]:
        """`specs`, each with the part's bound refs and source mentions. A spec
        that states either key where the part states none keeps its own: the
        record a wordless resolve copied from the block it was compiled from
        (`harness.pipeline.translation.discovery.resolution.resolve_definition_at`)."""
        return tuple(
            {
                **spec,
                **{key: rows for key, rows in constraints.items() if rows or not spec.get(key)},
            }
            for spec in specs
        )

    if status is DiscoveryStatus.DEFINITE:
        spec = mapping(part.get("spec"))
        if not spec:
            raise ValueError("a definite search part names no spec")
        blocks = constrained([spec])
        return DiscoveryOutcome(
            status=status, sources=_sources(blocks), blocks=blocks, warnings=warnings
        )
    if status is DiscoveryStatus.CANDIDATES:
        blocks = constrained(sequence(mapping(part.get("candidates")).get("specs")))
        return DiscoveryOutcome(
            status=status, sources=_sources(blocks), blocks=blocks, warnings=warnings
        )
    if status is DiscoveryStatus.NO_DATA:
        no_data = mapping(part.get("no_data"))
        nearest = tuple(
            dict(block) for block in sequence(no_data.get("nearest_real")) if "spec_id" in block
        )
        reason = text(no_data.get("reason"))
        return DiscoveryOutcome(
            status=status,
            sources=_sources(nearest),
            blocks=nearest,
            detail=reason,
            reason=reason,
            warnings=warnings,
            ambiguous_sources=tuple(
                AmbiguousSourceReading.model_validate(group)
                for group in sequence(no_data.get("ambiguous_sources"))
            ),
            ambiguous_entities=ambiguous_entities(no_data, entities=entities),
        )
    unsupported = mapping(part.get("unsupported"))
    detail = " ".join(
        part for part in (text(unsupported.get("detail")), text(unsupported.get("pointer"))) if part
    )
    return DiscoveryOutcome(status=status, detail=detail or None, warnings=warnings)


def ambiguous_entities(
    no_data: Mapping[str, object], *, entities: Sequence[EntityKey]
) -> tuple[AmbiguousEntityReading, ...]:
    """Read a `no_data` block's `ambiguous_entities` groups, one reading per entity a group pins.

    `entities` keys the rows the part was sent with, in row order. Each
    option settling group `g` (`entity_choice == g`) is the sent part with
    the group's rows pinned to one candidate, and every option pins the same
    rows that resolved to one node. The group's rows are therefore the
    positions where its options' rows differ, read with no matching of text
    or role. A group pinning two rows gives two readings with its
    candidates, one per entity, since each entity is its own choice.

    A group's candidates are those whose option the planner can restate. An
    option posting the candidate's ref as the `dcid` of every row the group
    covers is stated by that ref as each covered entity's `dcid`. A row asked
    for its members takes a group's own node by the group's registered name,
    posted as the row's `text` with `members` and no dcid, since a pin cannot
    ask for a group's members; that candidate is kept with the name as its
    `restate_as`. Such an option carries no ref, so it is the candidate's by
    the `label` Search gives the option, the candidate's name. A candidate
    Search gives no option, a group node with no registered name, is no
    choice Search can replay and is left out.

    Raises:
        ValueError: If a group or candidate is malformed, or a group has fewer
            than two options holding one row per sent entity, its options
            differ in no row, an option pins no one candidate by dcid or by a
            group's name, or fewer than two of its candidates have an option.
    """
    options = sequence(no_data.get("options"))
    readings: list[AmbiguousEntityReading] = []
    for index, group in enumerate(sequence(no_data.get("ambiguous_entities"))):
        settling = [option for option in options if option.get("entity_choice") == index]
        rows = [_option_rows(option) for option in settling]
        if len(rows) < 2 or any(len(option_rows) != len(entities) for option_rows in rows):
            raise ValueError(
                f"search's ambiguous entity group {index} has {len(rows)} option(s), not two or "
                f"more each holding the {len(entities)} entity row(s) discovery sent"
            )
        positions = [
            position
            for position in range(len(entities))
            if any(option_rows[position] != rows[0][position] for option_rows in rows)
        ]
        if not positions:
            raise ValueError(f"search's ambiguous entity group {index} pins no entity row")
        stated = [
            EntityCandidate.model_validate(
                {"ref": candidate.get("ref"), "label": candidate.get("label")}
            )
            for candidate in sequence(group.get("candidates"))
        ]
        posted: set[str] = set()
        named: list[tuple[object, str | None]] = []
        for option, option_rows in zip(settling, rows, strict=True):
            covered = [option_rows[position] for position in positions]
            dcids = {row.get("dcid") for row in covered}
            if len(dcids) == 1 and isinstance(dcid := dcids.pop(), str):
                posted.add(dcid)
            else:
                named.append((option.get("label"), _members_name(covered)))
        restated: dict[str, str] = {}
        for label, name in named:
            owners = [candidate for candidate in stated if candidate.label == label]
            if name is None or len(owners) != 1 or owners[0].ref in posted or label in restated:
                raise ValueError(
                    f"search's ambiguous entity group {index} has an option, {label!r}, that "
                    "pins no one candidate by dcid or by a group's name"
                )
            restated[owners[0].label] = name
        candidates = [
            candidate.model_copy(update={"restate_as": restated[candidate.label]})
            if candidate.ref not in posted
            else candidate
            for candidate in stated
            if candidate.ref in posted or candidate.label in restated
        ]
        if len(candidates) < 2:
            raise ValueError(
                f"search's ambiguous entity group {index} offers {len(candidates)} candidate(s) "
                "whose option pins every row it covers by dcid or by a group's name, not two "
                "or more"
            )
        readings.extend(
            AmbiguousEntityReading.model_validate(
                {"text": group.get("text"), "candidates": candidates, "entity": entities[position]}
            )
            for position in positions
        )
    return tuple(readings)


def _members_name(rows: Sequence[Mapping[str, object]]) -> str | None:
    """The group name `rows` all post asking for its members with no dcid, else `None`."""
    if any(row.get("dcid") is not None or row.get("members") is not True for row in rows):
        return None
    names = {text(row.get("text")) for row in rows}
    return names.pop() if len(names) == 1 else None


def _option_rows(option: Mapping[str, object]) -> list[Mapping[str, object]]:
    """The entity rows of an option's one-part `data_query`."""
    parts = sequence(mapping(option.get("data_query")).get("parts"))
    return sequence(parts[0].get("entities")) if len(parts) == 1 else []


def source_from_spec_block(
    block: Mapping[str, object], *, definition: Mapping[str, Any] | None = None
) -> SelectedSource:
    """The source `block`, a held spec block, states: the `/v2` entry it keeps under
    `ANSWER_ENTRY_KEY` (`harness.plan.search.answer.spec_block_view`), read as
    `harness.plan.search.answer.source_of_answer` reads it, a part with what it states
    of its own dataset and a candidate or alternative with its dataset and sentence.
    A block keeping no entry is a version 1 envelope's, which the envelope's reader
    reads (`_envelope_source`): the blocks `outcome_from_envelope` returns, and a
    stored version 1 reading the conversion of stored records reads
    (`harness.db.price_key_rewrite`).

    `definition`, the route 6 definition dfo-apis stores for the dataset, is the
    source's `identity` when given; a block keeps none. The block's `_bound_refs`,
    the rows of the search that carried it (`bound_refs`, written by
    `harness.pipeline.contracts.resolver_digest`), are the source's `bound_refs`,
    and its `_resolved_sources`, where it states them, the sources the search
    confirmed, in place of the ones the part's names state.

    Raises:
        ValueError: If the entry names no dataset, its `_bound_refs` are not a list of
            `BoundEntity` rows, or a version 1 block is not usable as a source.
    """
    from harness.plan.search.answer import (  # noqa: PLC0415 - answer imports this module
        source_of_answer,
    )

    entry = block.get(ANSWER_ENTRY_KEY)
    if not isinstance(entry, Mapping):
        return _envelope_source(block)
    part = entry if entry.get("status") is not None else {}
    source = source_of_answer(entry, part=part, definition=definition)
    update: dict[str, Any] = {}
    try:
        update["bound_refs"] = _BOUND_ENTITIES.validate_python(block.get("_bound_refs", ()))
        if "_resolved_sources" in block:
            update["resolved_sources"] = tuple(
                ResolvedSourceMention.model_validate(mention)
                for mention in sequence(block.get("_resolved_sources"))
            )
    except ValueError as exc:
        raise ValueError(f"the spec block is not usable as a source: {exc}") from exc
    return source.model_copy(update=update)


def readable_source(block: Mapping[str, object]) -> SelectedSource | None:
    """The source `block` states (`source_from_spec_block`), `None` with a warning
    logged where it is not usable as one, for a caller that names or labels by the
    source and falls back to other words without it."""
    try:
        return source_from_spec_block(block)
    except ValueError as exc:
        logger.warning("spec block %s is not readable as a source: %s", block.get("spec_id"), exc)
        return None


def _exact_codes(stat_vars: Mapping[str, object]) -> tuple[str, ...]:
    """The publisher codes `resolved.stat_vars.source_codes` states with `exact` true, stripped and upper-cased, in wire order.

    Only a JSON `true` counts: an entry without `exact`, or with any other
    value, proves nothing about the dataset.
    """
    codes = (
        text(entry.get("code"))
        for entry in sequence(stat_vars.get("source_codes"))
        if entry.get("exact") is True
    )
    return tuple(dict.fromkeys(code.strip().upper() for code in codes if code and code.strip()))


def _open_axes(resolved: Mapping[str, object]) -> tuple[OpenAxis, ...]:
    """The slots `resolved.slots` leaves open, each with whether the family sums over it.

    A slot with no constraint property (the place, time window or source)
    names no StatVar member, and one listed in `inapplicable_slots` is
    declared by none of the resolved StatVars, so neither is an axis. A slot
    is closed only when bound to one value whose code system admitted no
    descendants (`expansion` absent); an unbound or set binding, an expanded
    value, and a binding kind this reader does not know are open. An open
    slot is summable when it says so (`summable`, read as false when
    absent) and is not listed in `unresolved_slots`, where some member
    carries a value apis could not decode and so could not sum.
    """
    inapplicable = set(strings(resolved.get("inapplicable_slots")))
    unresolved = set(strings(resolved.get("unresolved_slots")))
    axes: list[OpenAxis] = []
    for slot in sequence(resolved.get("slots")):
        prop = text(mapping(mapping(slot.get("key")).get("property")).get("ref"))
        if prop is None or prop in inapplicable:
            continue
        binding_kind = mapping(slot.get("binding")).get("kind")
        expanded = bool(sequence_of_any(mapping(slot.get("expansion")).get("added")))
        if binding_kind == "value" and not expanded:
            continue
        axes.append(
            OpenAxis(
                property=prop, summable=slot.get("summable") is True and prop not in unresolved
            )
        )
    return tuple(axes)


def _entity(entity: Mapping[str, object]) -> ResolvedEntity:
    role, ref = text(entity.get("role")), text(entity.get("ref"))
    if role is None or ref is None:
        raise ValueError(f"a resolved entity lacks its role or ref: {dict(entity)!r}")
    return ResolvedEntity(role=role, ref=ref, label=text(entity.get("label")) or ref)


def _provider_counted(resolved: Mapping[str, object]) -> str | None:
    """The label of the provider option `resolved`, a spec block's `resolved`, counts:
    the active option of its provider scope choice (`scope_choices.choices`), `None`
    where it states none."""
    for choice in sequence(mapping(resolved.get("scope_choices")).get("choices")):
        if not isinstance(choice, Mapping) or choice.get("axis") != "provider":
            continue
        active = text(choice.get("active"))
        for option in sequence(choice.get("options")):
            if isinstance(option, Mapping) and text(option.get("option_id")) == active:
                return text(option.get("label"))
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


def _still_names(row: BoundEntity, origin: SelectedSource, block: SelectedSource) -> bool:
    """Whether `row`, a row of the search that served `origin`, names on `block`
    what it names on `origin` (`with_origin_showing_keys`).

    The entities it names are compared, `origin`'s and `block`'s own, each with
    its role column: equal and not empty. A row naming none, only a set's ref, published total or registry
    id, names each such set `origin` states: `block` has to state the set on the
    same role column and bind there exactly the members `origin` binds, and
    `origin` has to bind at least one.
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
    the same ref, total or registry id, and binds there exactly the entities
    `origin` binds, at least one."""
    keys = {group.ref, group.total, group.group_id} - {None}
    if not any(
        other.role == group.role and keys.intersection((other.ref, other.total, other.group_id))
        for other in block.groups
    ):
        return False
    members = {entity.ref for entity in origin.entities if entity.role == group.role}
    return bool(members) and members == {
        entity.ref for entity in block.entities if entity.role == group.role
    }


def _envelope_source(block: Mapping[str, object]) -> SelectedSource:
    """Read one spec block of a version 1 `search` envelope into a `SelectedSource`.

    Takes the block's `spec_id`, what it `resolved` -- sentence, confidence,
    coverage, the counts of its members and how many it serves, whether the
    mint adds them by a declared composite (`sums_components`) or splices them
    by years (`splices_components`), the label,
    size and digest of the binding its `shape` states, the concept it counts
    and the tables it is published in, entities and the named
    sets it binds, the measure it elected and the others it offers, the entity
    axes it leaves open, unit (or that it varies per series), provenance and
    its account, the publisher codes it is exactly (`exact_codes`), the
    axes its family varies along -- and the identity document of its
    `definition` sidecar when the envelope carries one. A `shape` without
    `member_count` or `member_digest` leaves them `None`, and a
    `served_count` Search states as null (membership not settled) leaves it
    `None`.
    `coverage.window` is a series window only when `coverage.kind` is
    `exact`; a `breadth` or `bare` coverage carries none.
    The block's `_bound_refs`, the rows of the part that carried it
    (`bound_refs`), are the source's `bound_refs`; a block without them binds none.

    Raises:
        ValueError: If the block lacks a usable `spec_id`, an entity it
            resolves lacks its role, value or label, or its `_bound_refs`
            are not a list of `BoundEntity` rows.
    """
    resolved = mapping(block.get("resolved"))
    coverage = mapping(resolved.get("coverage"))
    coverage_kind = text(coverage.get("kind"))
    facets = mapping(resolved.get("facets"))
    unit = mapping(facets.get("unit"))
    provenance = mapping(facets.get("provenance"))
    shape = mapping(resolved.get("shape"))
    stat_vars = mapping(resolved.get("stat_vars"))
    try:
        return SelectedSource(
            spec_id=str(block.get("spec_id")),
            sentence=text(resolved.get("rendered_sentence")) or "",
            confidence=text(resolved.get("confidence")),
            has_data=flag(coverage.get("has_data")),
            measure_label=text(shape.get("label")),
            concept_label=block_concept_label(block),
            published_tables=text(resolved.get("published_tables")),
            elected_measure=elected_measure(resolved),
            stat_var_member_count=count(stat_vars.get("member_count")),
            stat_var_member_count_exact=flag(stat_vars.get("member_count_exact")),
            served_count=count(stat_vars.get("served_count")),
            sums_components=True if stat_vars.get("sums_components") is True else None,
            splices_components=True if stat_vars.get("splices_components") is True else None,
            shape_member_count=count(shape.get("member_count")),
            shape_member_digest=text(shape.get("member_digest")),
            entities=tuple(_entity(entity) for entity in sequence(resolved.get("entities"))),
            groups=groups(mapping(resolved.get("entity_groups"))),
            bound_refs=_BOUND_ENTITIES.validate_python(block.get("_bound_refs", ())),
            open_entity_axes=open_entity_axes_of(resolved),
            provider_counted=_provider_counted(resolved),
            unit_ref=text(unit.get("ref")),
            unit_label=text(unit.get("label")),
            unit_per_series=True if unit.get("selection") == "per_series" else None,
            resolved_sources=tuple(
                ResolvedSourceMention.model_validate(mention)
                for mention in sequence(block.get("_resolved_sources"))
            ),
            provenance_ref=text(provenance.get("ref")),
            provenance_label=text(provenance.get("label")),
            provenance_account=text(provenance.get("account")),
            exact_codes=_exact_codes(stat_vars),
            coverage_kind=coverage_kind,
            coverage_window=(
                _window(mapping(coverage.get("window")))
                if coverage_kind == EXACT_COVERAGE
                else None
            ),
            identity=identity(mapping(block.get("definition")).get("identity")),
            open_axes=_open_axes(resolved),
            slot_codes=slot_codes(resolved),
        )
    except ValueError as exc:
        # pydantic's ValidationError is a ValueError too, so one clause covers
        # a malformed field and a missing one alike.
        raise ValueError(f"the spec block is not usable as a source: {exc}") from exc


def _sources(blocks: Sequence[Mapping[str, object]]) -> tuple[SelectedSource, ...]:
    return tuple(_envelope_source(block) for block in blocks)


def _warnings(
    envelope: Mapping[str, object], part: Mapping[str, object]
) -> tuple[PartWarning, ...]:
    """The request-level warnings, then the part's own, in the order stated."""
    request_level = sequence(mapping(envelope.get("diagnostics")).get("warnings"))
    return tuple(_warning(warning) for warning in (*request_level, *sequence(part.get("warnings"))))


def _warning(warning: Mapping[str, object]) -> PartWarning:
    # A field the producer left out reads as empty rather than failing the
    # envelope: the warning's presence is the signal, its wording is detail.
    return PartWarning(
        code=warning_code(warning),
        severity=text(warning.get("severity")) or "",
        message=text(warning.get("message")) or "",
        spec_id=text(warning.get("spec_id")),
    )


def _window(window: Mapping[str, object]) -> Period | None:
    start, end = window.get("start_year"), window.get("end_year")
    if isinstance(start, int) and isinstance(end, int):
        return Period(start=start, end=end)
    return None


_BOUND_ENTITIES: TypeAdapter[tuple[BoundEntity, ...]] = TypeAdapter(tuple[BoundEntity, ...])
