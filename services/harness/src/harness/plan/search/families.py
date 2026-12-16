"""Family reads of a search source: slot codes, family overlap, stat-var readings and measures."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from enum import StrEnum

from common.apis.identity_view import engine_view
from common.canonical import canonical_digest
from dfo_analysis_engine.vocabulary.place_type import FLOW_ROLE_COLUMNS

from harness.plan.search.groups import (
    identity,
    is_country,
    mapping,
    sequence,
    sequence_of_any,
    text,
)
from harness.plan.terms.records import StatVarReading
from harness.plan.terms.workflow import (
    ElectedMeasure,
    MeasureAlternative,
    OpenEntityAxis,
    ReadingSetBy,
    SelectedSource,
)

# The `shape.kind` of an identity that describes its StatVars by schema and
# slot bindings, where a pinned one names them.
DESCRIBED_SHAPE_KIND = "statvar_schema"


def count(value: object) -> int | None:
    """`value` as a count, or `None` when it is not a whole number of zero or more.

    A JSON `true` is no count of one, though Python reads `bool` as an `int`.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def slot_codes(resolved: Mapping[str, object]) -> dict[str, tuple[str, ...] | None] | None:
    """The codes each slot of `resolved.slots` admits, by constraint property.

    A `value` binding admits its ref and every code its `expansion` added;
    Search states an expansion only when the walk added a code, so a value
    without one admits its ref alone. A `set` binding admits each of its
    values' refs and the codes its expansion added, and maps to `None` when
    it states no expansion, since nothing says its values admit no
    descendants and its codes are unknown. An unbound slot, and one with no
    constraint property (the place, time window or source), is left out.
    `None` when `resolved` lists no slots, or a slot carries a binding kind
    this reader does not know or a value without a ref.
    """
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


def entity_scopes_disjoint(left: SelectedSource, right: SelectedSource) -> bool:
    """Whether the entities two sources bind keep their rows apart.

    They do when a role both sources bind names only countries on each side,
    with no country in common: ODA to Kenya and ODA to Uganda bind
    `destination` to two countries, so no row of one is a row of the other,
    whatever StatVars they share. A role only one side binds, one a side
    leaves open, and one bound to anything but countries (a region holds
    countries) proves nothing.
    """
    for role in {entity.role for entity in left.entities} & {
        entity.role for entity in right.entities
    }:
        if countries_apart(
            *(
                {entity.ref for entity in source.entities if entity.role == role}
                for source in (left, right)
            )
        ):
            return True
    return False


def countries_apart(left: Collection[str], right: Collection[str]) -> bool:
    """Whether two sets of entity refs bound on one role name rows that never meet:
    both name countries alone (`is_country`), at least one each, and none in
    common. A region holds countries, so a ref that is no country proves nothing."""
    return (
        bool(left)
        and bool(right)
        and all(is_country(ref) for ref in (*left, *right))
        and set(left).isdisjoint(right)
    )


class FamilyOverlap(StrEnum):
    """What two described StatVar families share, as their identities show it."""

    DISJOINT = "disjoint"
    NESTED = "nested"
    UNDECIDED = "undecided"


def family_overlap(left: SelectedSource, right: SelectedSource) -> FamilyOverlap:
    """Whether two sources' described identities can bind a StatVar in common.

    A StatVar has one population type, measured property, stat type,
    measurement qualifier and denominator, which a described identity's
    `shape` pins, and one code on each constraint property, which a member
    carries from the codes its family's slot admits (`slot_codes`). So two
    families are `DISJOINT` when a shape field differs as both state it, or
    when a property both bind to stated codes admits no code in common.
    Health and education aid bind `crsPurpose` to two subtrees of the code
    index that share no code. They are `DISJOINT` too when one binds a
    property its own identity lists and the other's does not, since a member
    carries a code only on a property its family's schema lists. DAC2a aid
    binds `dac2aAidType`, which no IDS debt family lists, so no StatVar is
    both. A bound slot no identity lists, a where-classed constraint such as
    `comparisonRegion`, proves nothing (`_binds_unlisted`).

    A shape field differs only when both sides state it as a dcid string, or
    both as `{"ref": dcid}`, and the dcids differ. A field one side leaves out
    proves nothing, since a sparse shape omits what a draft never filled. A
    denominator stated as `{"unresolved": true}` proves nothing either. One
    family is written that way while its denominator node is provisional, and
    as `{"ref": dcid}` once the graph confirms it.

    Two families are `NESTED` when their shapes state every field concretely
    (a dcid string or `{"ref": dcid}`) and identically, and one binds every
    property the other binds, each to codes the other admits. A family holds
    every member of a family narrower than it, as all sectors holds health.
    Two identities that each pin one StatVar (`pinned_stat_var`) are `NESTED`
    when they pin the same one and `DISJOINT` otherwise.

    Everything else is `UNDECIDED`. That covers a side with no described shape
    or no `slot_codes`, a property bound to codes not stated (a `None` entry)
    where the verdict would rest on it, two families that each bind a property
    the other leaves open or whose identity lists no slots, and two that would
    nest but whose shapes differ in a field one side leaves out, leaves
    unresolved, or spells another way, since the open fields may name
    different nodes.
    """
    pinned = [pinned_stat_var(source.identity) for source in (left, right)]
    if pinned[0] is not None and pinned[1] is not None:
        return FamilyOverlap.NESTED if pinned[0] == pinned[1] else FamilyOverlap.DISJOINT
    return _described_overlap(left, right)


def _described_overlap(left: SelectedSource, right: SelectedSource) -> FamilyOverlap:
    """`family_overlap` for two sources that do not both pin a StatVar."""
    left_shape, right_shape = _described_shape(left), _described_shape(right)
    if left_shape is None or right_shape is None:
        return FamilyOverlap.UNDECIDED
    if any(
        _states_apart(left_shape.get(field), right_shape.get(field))
        for field in left_shape.keys() & right_shape.keys()
    ):
        return FamilyOverlap.DISJOINT
    if left.slot_codes is None or right.slot_codes is None:
        return FamilyOverlap.UNDECIDED
    if (
        any(
            codes is not None
            and (other := right.slot_codes.get(prop)) is not None
            and set(codes).isdisjoint(other)
            for prop, codes in left.slot_codes.items()
        )
        or _binds_unlisted(left, right)
        or _binds_unlisted(right, left)
    ):
        return FamilyOverlap.DISJOINT
    nested = _holds(left.slot_codes, right.slot_codes) or _holds(right.slot_codes, left.slot_codes)
    if nested and _same_shape(left_shape, right_shape):
        return FamilyOverlap.NESTED
    return FamilyOverlap.UNDECIDED


def _binds_unlisted(source: SelectedSource, other: SelectedSource) -> bool:
    """Whether `source` binds a property both identities could list and `other`'s does not.

    An identity lists the what and how slots alone: apis leaves every when,
    where and source slot out, a constraint property classed `where` such as
    `comparisonRegion` included (`search.engine.spec_id._EXCLUDED_SLOT_AXES`).
    So only a property `source`'s own identity lists counts, and a slot
    missing from both identities never reads as a binding difference.
    Proves nothing when either identity states no slot list.
    """
    own, listed = _listed_properties(source), _listed_properties(other)
    if own is None or listed is None:
        return False
    return any(prop in own and prop not in listed for prop in source.slot_codes or {})


def bound_codes(source: SelectedSource, prop: str) -> tuple[str, ...]:
    """The codes `source`'s identity binds `prop` to, in identity order.

    A `value` binding names one code and a `set` binding each of its refs, once;
    an unbound property, one the identity does not list, and a source with
    no identity name none. These are the codes the question named, before
    the code index widened them to their descendants (`slot_codes`).
    """
    slots = engine_view(source.identity or {}).get("slots")
    for slot in slots if isinstance(slots, list) else ():
        if not isinstance(slot, Mapping) or slot.get("property") != prop:
            continue
        binding = mapping(slot.get("binding"))
        match binding.get("state"):
            case "value":
                refs: Sequence[object] = [binding.get("ref")]
            case "set":
                refs = sequence_of_any(binding.get("refs"))
            case _:
                refs = []
        return tuple(dict.fromkeys(ref for ref in refs if isinstance(ref, str) and ref))
    return ()


def _listed_properties(source: SelectedSource) -> set[object] | None:
    """The properties `source`'s identity lists a slot for, or `None` when it lists none."""
    slots = engine_view(source.identity or {}).get("slots")
    if not isinstance(slots, list):
        return None
    return {slot.get("property") for slot in slots if isinstance(slot, Mapping)}


def _same_shape(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    """Whether two shapes state every field, and state it identically.

    A field is stated as a dcid string or `{"ref": dcid}`. An absent field or
    an `{"unresolved": true}` denominator leaves the StatVars it admits open.
    """
    return left.keys() == right.keys() and all(
        _stated(value) and value == right[field] for field, value in left.items()
    )


def _stated(value: object) -> bool:
    """Whether a shape field's value names one dcid: a string or `{"ref": dcid}`."""
    return isinstance(value, str) or isinstance(mapping(value).get("ref"), str)


def _states_apart(left: object, right: object) -> bool:
    """Whether two values of one shape field are both stated and differ.

    Both must be dcid strings, or both `{"ref": dcid}`. An `{"unresolved": true}`
    denominator, an absent field, or a value spelled differently on
    each side gives nothing to compare.
    """
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        left, right = mapping(left).get("ref"), mapping(right).get("ref")
    return isinstance(left, str) and isinstance(right, str) and left != right


def _described_shape(source: SelectedSource) -> Mapping[str, object] | None:
    """`source`'s identity `shape` when it describes a family by schema; `None` otherwise."""
    shape = mapping(engine_view(source.identity or {}).get("shape"))
    return shape if shape.get("kind") == DESCRIBED_SHAPE_KIND else None


def _holds(
    wider: Mapping[str, tuple[str, ...] | None], narrower: Mapping[str, tuple[str, ...] | None]
) -> bool:
    """Whether every property `wider` binds is bound in `narrower` to codes `wider` admits.

    A property either side binds to codes not stated proves nothing.
    """
    return all(
        codes is not None and (inner := narrower.get(prop)) is not None and set(inner) <= set(codes)
        for prop, codes in wider.items()
    )


def pinned_stat_var(identity: Mapping[str, object] | None) -> str | None:
    """The one StatVar dcid `identity` pins (`shape.kind` `stat_var`), or `None` for any other identity.

    A described identity (`statvar_schema`) names its members by schema and
    slots, so no dcid can be read from it.
    """
    shape = engine_view(identity or {}).get("shape")
    if not isinstance(shape, Mapping) or shape.get("kind") != "stat_var":
        return None
    dcid = shape.get("id")
    return dcid if isinstance(dcid, str) and dcid else None


def is_family(source: SelectedSource) -> bool:
    """Whether a retrieval of `source` holds a family of StatVars.

    A source is one StatVar exactly when `search` states it serves one
    (`served_count`), which it states only once the membership settled. Any
    other count, and a membership `search` did not settle, read as a family:
    the mint elects the members, and a family reading of one series serves
    the same frame.
    """
    return source.served_count != 1


def cuts_party_totals(source: SelectedSource) -> bool:
    """Whether a retrieval of `source` leaves out party totals: a flow role column is
    among its stated or open entity axes (`get_data`'s `without_party_totals`)."""
    axes = {entity.role for entity in source.entities}
    axes.update(axis.column for axis in source.open_entity_axes or ())
    return bool(axes & FLOW_ROLE_COLUMNS.keys())


def stat_var_count(source: SelectedSource) -> int:
    """How many StatVars `source` holds: `served_count` once settled, else the members `search` confirmed."""
    if source.served_count is not None:
        return source.served_count
    return source.stat_var_member_count or 0


def stat_var_count_is_floor(source: SelectedSource) -> bool:
    """Whether `stat_var_count(source)` is a floor: no served count, and `search` states its confirmed members as one."""
    return source.served_count is None and source.stat_var_member_count_exact is False


def member_digest(dcids: Iterable[str]) -> str:
    """Lowercase SHA-256 hex of the RFC 8785 canonical JSON of the sorted `dcids`.

    The digest `search` states as `resolved.shape.member_digest` (apis
    `statvar_members.digest.member_digest`). Callers pass bare dcids, without
    the `dcid:` prefix.
    """
    return canonical_digest(sorted(dcids))


def default_reading(source: SelectedSource) -> StatVarReading:
    """How a family is read when the plan does not say: summed when every open axis is summable.

    A family with no open axis has nothing to sum over, so it reads
    separately, unless apis's mint adds its members by a declared composite
    (`sums_components`), as it adds DAC2a's bilateral and imputed multilateral
    lines, or splices them by years (`splices_components`), as it serves the
    ONE headline series: those members are parts of one figure, whatever its
    slots bind. A family with any open axis apis may not sum over (a sex, a
    netting basis) reads separately either way, since its members are
    different measures.
    """
    if not all(axis.summable for axis in source.open_axes):
        return StatVarReading.SEPARATE
    if source.open_axes or source.sums_components or source.splices_components:
        return StatVarReading.SUM
    return StatVarReading.SEPARATE


def stat_var_reading_of(
    source: SelectedSource, requested: StatVarReading | None
) -> StatVarReading | None:
    """How a retrieval of `source` reads its StatVars, `requested` the requirement's reading.

    A source binding one StatVar has no reading. A family takes `requested`
    when it states one, and `default_reading` otherwise.
    """
    if not is_family(source):
        return None
    return requested if requested is not None else default_reading(source)


def stat_var_reading(source: SelectedSource, requested: StatVarReading | None) -> SelectedSource:
    """`source` stating how its retrieval reads it (`stat_var_reading_of`), and who
    said so: the plan where it stated the reading, the rule where `default_reading`
    settled it."""
    reading = stat_var_reading_of(source, requested)
    set_by = (
        None
        if reading is None
        else ReadingSetBy.PLAN
        if requested is not None
        else ReadingSetBy.RULE
    )
    return source.model_copy(
        update={"stat_var_reading": reading, "stat_var_reading_set_by": set_by}
    )


def open_entity_axes_of(resolved: Mapping[str, object]) -> tuple[OpenEntityAxis, ...]:
    """The entity axes a spec block's `resolved` leaves open, one per column, sorted by column.

    Two fields state one: `scope` lists every member of the axis `search`
    defaulted for a part that named no entity on it (the one member `Earth`
    for a worldwide total), and each `role_axis_facts` entry counts the members of
    a flow side the part left open. A count either field cannot state, such
    as a `members` that is not a list, is `None`, never 0. When both state
    one column, the fact's count wins on a flow side (`FLOW_ROLE_COLUMNS`),
    since `search` counts its parties there and leaves out the group totals
    the scope lists, which a flow retrieval does not return; on the place
    axis the scope's count wins, since it lists the members it counts. A
    column a `resolved.entities` entry binds is not open. Never
    raises: `harness.pipeline.contracts` reads the search envelope with it
    too, where a malformed field must not fail the digest.
    """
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
        OpenEntityAxis(column=column, member_count=count)
        for column, count in sorted(counts.items())
        if column not in bound
    )


def elected_measure(resolved: Mapping[str, object]) -> ElectedMeasure | None:
    """The measure `resolved.measure_label` names, with each of `resolved.alternative_measures`.

    `None` when the block states no measure label. An alternative whose
    `definition` names no spec id, or that states no label or axis, offers
    nothing to switch to and is left out of the source's alternatives.
    """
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


def measure_named_by_query(block: Mapping[str, object]) -> bool:
    """Whether the query's own words chose the measure a spec block's search elected.

    They did when, for each other count of the flow the block offers
    (`ElectedMeasure.other_counts`, the options
    `harness.agents.planner.submit.chain.measure_choices` offers), every measure axis on
    which that count's `measure_axis_values` differ from the block's own
    has its `resolved.trace.slot_filters` entries all of provenance
    `text_recognized`. An axis both counts agree on does not matter, so
    "gross ODA" names gross over net though the engine elected the flow
    type. A block stating no measure, no other count or no axis values, an
    offered count stating no axis values, and a differing axis with no
    filter or another provenance (`measure_elected`, `declared_default`,
    `binder`) mean the words did not name it.
    """
    resolved = mapping(block.get("resolved"))
    elected = elected_measure(resolved)
    offered = {alternative.spec_id for alternative in elected.other_counts()} if elected else set()
    ours = _axis_values(resolved.get("measure_axis_values"))
    if not offered or not ours:
        return False
    provenances: dict[str, set[object]] = {}
    for entry in sequence(mapping(resolved.get("trace")).get("slot_filters")):
        axis = text(mapping(mapping(entry.get("key")).get("property")).get("ref"))
        if axis is not None:
            provenances.setdefault(axis, set()).add(entry.get("provenance"))
    named = {axis for axis, found in provenances.items() if found == {_TEXT_RECOGNIZED}}
    for alternative in sequence(resolved.get("alternative_measures")):
        if text(mapping(alternative.get("definition")).get("spec_id")) not in offered:
            continue
        theirs = _axis_values(alternative.get("measure_axis_values"))
        differing = {
            axis for axis in ours.keys() | theirs.keys() if ours.get(axis) != theirs.get(axis)
        }
        if not theirs or not differing <= named:
            return False
    return True


# The slot filter provenance of a value the query's own text named.
_TEXT_RECOGNIZED = "text_recognized"


def _axis_values(values: object) -> dict[str, str | None]:
    """A `measure_axis_values` list as the value dcid on each axis property."""
    return {
        axis: text(mapping(entry.get("value")).get("ref"))
        for entry in sequence(values)
        if (axis := text(entry.get("axis"))) is not None
    }
