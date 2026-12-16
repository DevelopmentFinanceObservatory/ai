"""Reads the spec blocks and identities a conversation stored before Studio read `/v2`.

A version 1 resolve envelope's spec block states what Search resolved under `resolved`
and the identity its spec is hashed from under `definition.identity`. Studio reads `/v2`
parts only. These readers serve the conversion of stored records
(`harness.turn.conversation.store.convert`) and the frozen part key the stored price
decisions were written under (`harness.db.price_key_rewrite.old_part_key`), the two
modules an import-linter contract lets import this one.

A block is untrusted input from another service. A block that does not carry what a
source needs raises `ValueError`. What it merely leaves out (`has_data`, a
`definition.identity`, a series window) is read as unknown (`None`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, TypeIs

from dfo_analysis_engine.vocabulary.place_type import FLOW_ROLE_COLUMNS, PartyClass
from pydantic import TypeAdapter

from harness.plan.search.families import count
from harness.plan.search.groups import (
    flag,
    identity,
    mapping,
    sequence,
    sequence_of_any,
    strings,
    text,
)
from harness.plan.terms.records import Period, ResolvedSourceMention
from harness.plan.terms.workflow import (
    BoundEntity,
    ElectedMeasure,
    MeasureAlternative,
    OpenAxis,
    OpenEntityAxis,
    ResolvedEntity,
    ResolvedGroup,
    SelectedSource,
)

logger = logging.getLogger(__name__)

# The `coverage.kind` under which a version 1 block reports a real series window.
_EXACT_COVERAGE = "exact"


def is_identity(value: object) -> TypeIs[Mapping[str, Any]]:
    """Whether `value` is a version 1 identity: it states a `shape` and no
    `"identity_version": 2`."""
    return (
        isinstance(value, Mapping)
        and isinstance(value.get("shape"), Mapping)
        and value.get("identity_version") != 2
    )


def block_identity(block: Mapping[str, Any]) -> object:
    """The identity `block`, a version 1 spec block, states under `definition.identity`;
    `None` where it states none."""
    return mapping(block.get("definition")).get("identity")


def is_block(value: Mapping[str, Any]) -> bool:
    """Whether `value` is a version 1 spec block: it states its definition's identity
    beside its resolved reading."""
    return is_identity(block_identity(value)) and isinstance(value.get("resolved"), Mapping)


def readable_source(block: Mapping[str, object]) -> SelectedSource | None:
    """The source `block`, a version 1 spec block, states (`source`), `None` with a
    warning logged where it is not usable as one."""
    try:
        return source(block)
    except ValueError as exc:
        logger.warning("spec block %s is not readable as a source: %s", block.get("spec_id"), exc)
        return None


def source(block: Mapping[str, object]) -> SelectedSource:
    """Read one version 1 spec block into a `SelectedSource`.

    Takes the block's `spec_id`, what it `resolved` (sentence, confidence, coverage, the
    counts of its members and how many it serves, whether the mint adds them by a
    declared composite or splices them by years, the label, size and digest of the
    binding its `shape` states, the concept it counts and the tables it is published
    in, entities and the named sets it binds, the measure it elected and the others it
    offers, the entity axes it leaves open, unit, provenance and its account, the
    publisher codes it is exactly, the axes its family varies along), and the identity
    of its `definition`. `coverage.window` is a series window only when
    `coverage.kind` is `exact`. The block's `_bound_refs` are the source's
    `bound_refs`.

    Raises:
        ValueError: If an entity it resolves lacks its role or ref, a named set names a
            class of party outside `PartyClass`, or its `_bound_refs` are not a list of
            `BoundEntity` rows.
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
            concept_label=text(resolved.get("concept_label")),
            published_tables=text(resolved.get("published_tables")),
            elected_measure=_elected_measure(resolved),
            stat_var_member_count=count(stat_vars.get("member_count")),
            stat_var_member_count_exact=flag(stat_vars.get("member_count_exact")),
            served_count=count(stat_vars.get("served_count")),
            sums_components=True if stat_vars.get("sums_components") is True else None,
            splices_components=True if stat_vars.get("splices_components") is True else None,
            shape_member_count=count(shape.get("member_count")),
            shape_member_digest=text(shape.get("member_digest")),
            entities=tuple(_entity(entity) for entity in sequence(resolved.get("entities"))),
            groups=_groups(mapping(resolved.get("entity_groups"))),
            bound_refs=_BOUND_ENTITIES.validate_python(block.get("_bound_refs", ())),
            open_entity_axes=_open_entity_axes(resolved),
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
                if coverage_kind == _EXACT_COVERAGE
                else None
            ),
            identity=identity(block_identity(block)),
            open_axes=_open_axes(resolved),
            slot_codes=_slot_codes(resolved),
        )
    except ValueError as exc:
        # pydantic's ValidationError is a ValueError too, so one clause covers
        # a malformed field and a missing one alike.
        raise ValueError(f"the spec block is not usable as a source: {exc}") from exc


_BOUND_ENTITIES: TypeAdapter[tuple[BoundEntity, ...]] = TypeAdapter(tuple[BoundEntity, ...])
_PARTY_CLASSES: TypeAdapter[tuple[PartyClass, ...]] = TypeAdapter(tuple[PartyClass, ...])


def _window(window: Mapping[str, object]) -> Period | None:
    start, end = window.get("start_year"), window.get("end_year")
    if isinstance(start, int) and isinstance(end, int):
        return Period(start=start, end=end)
    return None


def _entity(entity: Mapping[str, object]) -> ResolvedEntity:
    role, ref = text(entity.get("role")), text(entity.get("ref"))
    if role is None or ref is None:
        raise ValueError(f"a resolved entity lacks its role or ref: {dict(entity)!r}")
    return ResolvedEntity(role=role, ref=ref, label=text(entity.get("label")) or ref)


def _groups(groups: Mapping[str, object]) -> tuple[ResolvedGroup, ...]:
    """The named sets `resolved.entity_groups` states, each keyed by the role column it
    fills; a set stating no label is left out.

    Raises:
        pydantic.ValidationError: When a set names a class of party outside `PartyClass`.
    """
    found = []
    for role, raw in groups.items():
        group = mapping(raw)
        if (label := text(group.get("label"))) is not None:
            found.append(
                ResolvedGroup(
                    role=role,
                    label=label,
                    ref=text(group.get("ref")),
                    group_id=text(group.get("group_id")),
                    total=text(group.get("total")),
                    whole_of=_PARTY_CLASSES.validate_python(strings(group.get("whole_of"))),
                    side_classes=_PARTY_CLASSES.validate_python(strings(group.get("side_classes"))),
                    members=tuple(strings(group.get("members"))),
                    left_out=tuple(strings(group.get("left_out"))),
                    sum_differs=flag(group.get("sum_differs")) is True,
                    holds_multilaterals=flag(group.get("holds_multilaterals")),
                )
            )
    return tuple(found)


def _elected_measure(resolved: Mapping[str, object]) -> ElectedMeasure | None:
    """The measure `resolved.measure_label` names, with each of
    `resolved.alternative_measures` stating a spec id, label and axis."""
    label = text(resolved.get("measure_label"))
    if label is None:
        return None
    alternatives = []
    for raw in sequence(resolved.get("alternative_measures")):
        spec_id = text(mapping(raw.get("definition")).get("spec_id"))
        alternative_label = text(raw.get("label"))
        axis = text(raw.get("axis"))
        if spec_id is not None and alternative_label is not None and axis is not None:
            alternatives.append(
                MeasureAlternative(
                    spec_id=spec_id,
                    label=alternative_label,
                    axis=axis,
                    identity=identity(mapping(raw.get("definition")).get("identity")),
                )
            )
    return ElectedMeasure(label=label, alternatives=tuple(alternatives))


def _open_entity_axes(resolved: Mapping[str, object]) -> tuple[OpenEntityAxis, ...]:
    """The entity axes `resolved` leaves open, one per column, sorted by column: each
    `role_axis_facts` entry's member count, and the members `scope` lists on its axis,
    the fact's count winning on a flow side; a column an entity binds is not open."""
    bound = {text(entity.get("role")) for entity in sequence(resolved.get("entities"))}
    counts: dict[str, int | None] = {}
    for fact in sequence(resolved.get("role_axis_facts")):
        if (role := text(fact.get("role"))) is not None:
            counts[role] = count(fact.get("member_count"))
    scope = mapping(resolved.get("scope"))
    if (axis := text(scope.get("axis"))) is not None and (
        axis not in FLOW_ROLE_COLUMNS or counts.get(axis) is None
    ):
        members = scope.get("members")
        counts[axis] = len(members) if isinstance(members, list) else None
    return tuple(
        OpenEntityAxis(column=column, member_count=member_count)
        for column, member_count in sorted(counts.items())
        if column not in bound
    )


def _provider_counted(resolved: Mapping[str, object]) -> str | None:
    """The label of the active option of `resolved`'s provider scope choice."""
    for choice in sequence(mapping(resolved.get("scope_choices")).get("choices")):
        if choice.get("axis") != "provider":
            continue
        active = text(choice.get("active"))
        for option in sequence(choice.get("options")):
            if text(option.get("option_id")) == active:
                return text(option.get("label"))
    return None


def _exact_codes(stat_vars: Mapping[str, object]) -> tuple[str, ...]:
    """The publisher codes `stat_vars.source_codes` states with `exact` true, stripped
    and upper-cased, in wire order."""
    codes = (
        text(entry.get("code"))
        for entry in sequence(stat_vars.get("source_codes"))
        if entry.get("exact") is True
    )
    return tuple(dict.fromkeys(code.strip().upper() for code in codes if code and code.strip()))


def _open_axes(resolved: Mapping[str, object]) -> tuple[OpenAxis, ...]:
    """The slots `resolved.slots` leaves open, each with whether the family sums over
    it: a slot naming a constraint property and not listed in `inapplicable_slots`,
    closed only when bound to one value with no expansion; summable when it says so
    and is not listed in `unresolved_slots`."""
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


def _slot_codes(resolved: Mapping[str, object]) -> dict[str, tuple[str, ...] | None] | None:
    """The codes each slot of `resolved.slots` admits, by constraint property: a
    `value` binding its ref and its expansion's codes, a `set` binding its refs and its
    expansion's codes, `None` for a set with no expansion; an unbound slot left out.
    `None` when it lists no slots, or a slot states an unknown binding kind or a value
    without a ref."""
    slots = sequence(resolved.get("slots"))
    if not slots:
        return None
    codes: dict[str, tuple[str, ...] | None] = {}
    for slot in slots:
        prop = text(mapping(mapping(slot.get("key")).get("property")).get("ref"))
        binding = mapping(slot.get("binding"))
        if prop is None or binding.get("kind") == "unbound":
            continue
        match binding.get("kind"):
            case "value":
                values = [binding.get("value")]
            case "set":
                values = sequence_of_any(binding.get("values"))
            case _:
                return None
        added = sequence_of_any(mapping(slot.get("expansion")).get("added"))
        refs = [text(mapping(mapping(value).get("ref")).get("ref")) for value in values]
        refs += [text(mapping(code).get("ref")) for code in added]
        if not values or None in refs:
            return None
        if binding.get("kind") == "set" and not added:
            codes[prop] = None
            continue
        codes[prop] = tuple(sorted({ref for ref in refs if ref is not None}))
    return codes
