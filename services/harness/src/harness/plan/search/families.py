"""Family reads of a search source: slot codes, family overlap, stat-var readings and measures."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from enum import Enum, StrEnum
from typing import Final

from common.apis.identity_view import engine_view, is_version_2, unread_slots
from common.canonical import canonical_digest
from dfo_analysis_engine.vocabulary.place_type import FLOW_ROLE_COLUMNS

from harness.plan.search.groups import (
    is_country,
    mapping,
    sequence,
    sequence_of_any,
    text,
)
from harness.plan.terms.records import StatVarReading
from harness.plan.terms.workflow import (
    ReadingSetBy,
    ResolvedGroup,
    SelectedSource,
)


def count(value: object) -> int | None:
    """`value` as a count, or `None` when it is not a whole number of zero or more.

    A JSON `true` is no count of one, though Python reads `bool` as an `int`.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def entity_scopes_disjoint(left: SelectedSource, right: SelectedSource) -> bool:
    """Whether the entities two sources bind keep their rows apart.

    They do when a role both sources bind names only countries on each side,
    with no country in common: ODA to Kenya and ODA to Uganda bind
    `destination` to two countries, so no row of one is a row of the other,
    whatever StatVars they share. They do too when one side binds a set's
    published total alone and the other only countries, or another set's total,
    the graph shows are outside that set (`ResolvedGroup.outside`): ODA to Africa
    and ODA to India, or to Asia. A role only one side binds, one a side leaves
    open, and any other region or group proves nothing.
    """
    for role in {entity.role for entity in left.entities} & {
        entity.role for entity in right.entities
    }:
        ours, theirs = (
            {entity.ref for entity in source.entities if entity.role == role}
            for source in (left, right)
        )
        if (
            countries_apart(ours, theirs)
            or theirs <= shown_outside(left, role)
            or ours <= shown_outside(right, role)
        ):
            return True
    return False


def bound_total(source: SelectedSource, role: str) -> ResolvedGroup | None:
    """The named set whose published total is all `source` binds on `role`, by the total's
    node or the set's own, `None` where it binds anything else there."""
    bound = {entity.ref for entity in source.entities if entity.role == role}
    return next(
        (
            group
            for group in source.groups
            if group.role == role
            and group.total is not None
            and bound
            and bound <= {group.total, group.ref}
        ),
        None,
    )


def unlisted_beside(left: SelectedSource, right: SelectedSource) -> str | None:
    """The question nothing answers where one source binds a set's published total alone and
    the other binds other parties on the same role: whether the set holds them. `None` where
    no role is so, or the graph lists the set's countries and they hold one of the parties."""
    for source, other in ((left, right), (right, left)):
        for role in dict.fromkeys(entity.role for entity in source.entities):
            group = bound_total(source, role)
            beside = [entity for entity in other.entities if entity.role == role]
            if group is None or not beside or group.inside:
                continue
            own = {group.ref, group.total}
            if any(entity.ref in own for entity in beside):
                continue
            names = ", ".join(entity.label for entity in beside)
            return f"{group.label} holds {names}"
    return None


def shown_outside(source: SelectedSource, role: str) -> frozenset[str]:
    """The countries and sets the graph shows are outside the total `source` binds on `role`
    (`bound_total`), none where it binds no total alone."""
    group = bound_total(source, role)
    return frozenset(group.outside) if group is not None else frozenset()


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
    """What two described StatVar families share, as their definitions show it."""

    DISJOINT = "disjoint"
    NESTED = "nested"
    UNDECIDED = "undecided"


def family_overlap(left: SelectedSource, right: SelectedSource) -> FamilyOverlap:
    """Whether two sources' `/v2` definitions can bind a StatVar in common.

    Two definitions that each pin one StatVar (`pinned_stat_var`) are `NESTED`
    when they pin the same one and `DISJOINT` otherwise.

    A StatVar has one population type, measure, stat type, measurement
    qualifier and denominator, which a described definition's `shape` states
    (`_described_shape`), and at most one code on each constraint property,
    which `shape.slots` bounds (`_admitted`). So two families are `DISJOINT`
    when a shape field differs as both state it (`_states_apart`), or when a
    property admits no code in common on the two sides: health and education
    aid bind `crsPurpose` to two subtrees of the code index that share no
    code, and `{"absent": true}` admits no member a bound slot admits.

    A shape field differs only when both sides state it as a dcid string, or
    both as `{"ref": dcid}`, and the dcids differ. A field one side leaves out
    proves nothing, since a sparse shape omits what a draft never filled. A
    denominator stated as `{"unresolved": true}` proves nothing either. One
    family is written that way while its denominator node is provisional, and
    as `{"ref": dcid}` once the graph confirms it.

    Two families are `NESTED` when both definitions state the same `family`,
    their shapes state every field concretely and identically (`_same_shape`),
    and on every property one admits every code the other admits
    (`_holds_on`). A definition leaves an unbound slot out, and one family
    lists the same properties on both sides, so a slot one side leaves out
    admits every code: all-sector aid holds health aid. Under two different
    families, or with no family stated, a slot left out proves nothing.

    Everything else is `UNDECIDED`: a side with no described shape, a bound
    slot whose widened codes are not stated where the verdict rests on them,
    two families that each bind a property the other leaves open, and two
    that would nest but whose shapes differ in a field one side leaves out,
    leaves unresolved, or spells another way, and a definition binding a slot in a
    form no reader reads (`UnreadSlotBindingError`).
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
    family = _family(left)
    same_family = family is not None and family == _family(right)
    try:
        left_slots = _definition_slots(left.identity)
        right_slots = _definition_slots(right.identity)
    except UnreadSlotBindingError:
        return FamilyOverlap.UNDECIDED
    admitted = [
        (
            _admitted(left, left_slots.get(prop), prop, same_family=same_family),
            _admitted(right, right_slots.get(prop), prop, same_family=same_family),
        )
        for prop in sorted(left_slots.keys() | right_slots.keys())
    ]
    if any(_codes_apart(*pair) for pair in admitted):
        return FamilyOverlap.DISJOINT
    if (
        same_family
        and _same_shape(left_shape, right_shape)
        and (
            all(_holds_on(wider, narrower) for wider, narrower in admitted)
            or all(_holds_on(wider, narrower) for narrower, wider in admitted)
        )
    ):
        return FamilyOverlap.NESTED
    return FamilyOverlap.UNDECIDED


class _Open(Enum):
    """What a slot admits when no list of codes states it.

    `EVERY`: every code and none, a slot the definition leaves out of a family
    that lists it. `BOUND`: some codes, not stated, a slot bound to a node or a
    set whose widening `SelectedSource.slot_codes` does not state. `UNKNOWN`:
    nothing known, a slot left out under a family the other side does not
    share, or a binding of another form.
    """

    EVERY = "every"
    BOUND = "bound"
    UNKNOWN = "unknown"


# A slot's binding as the definition states it (`None` when unbound or left out),
# beside what it admits: the codes a member may carry on the property, with `None`
# for a member that carries none (`{"absent": true}`), or an `_Open` reading.
type _Admits = tuple[object, frozenset[str | None] | _Open]


def _admitted(source: SelectedSource, binding: object, prop: str, *, same_family: bool) -> _Admits:
    """What `source` admits on `prop`, beside its definition's `binding` there.

    A node or `{"set": [...]}` admits the codes `source.slot_codes` states for
    `prop`, the named codes widened to their descendants
    (`definition_slot_codes`), and is `_Open.BOUND` where it states none.
    `{"exact": node}` admits that code alone and `{"absent": true}` no code. A
    slot the definition leaves out (or states unbound) admits every code under
    a family both sides share (`_Open.EVERY`), and is `_Open.UNKNOWN` otherwise.
    """
    if binding is None:
        return binding, _Open.EVERY if same_family else _Open.UNKNOWN
    if isinstance(binding, str) or (isinstance(binding, Mapping) and binding.keys() == {"set"}):
        codes = (source.slot_codes or {}).get(prop)
        return binding, frozenset(codes) if codes is not None else _Open.BOUND
    if isinstance(binding, Mapping) and binding.keys() == {"exact"}:
        exact = binding.get("exact")
        return binding, frozenset({exact}) if isinstance(exact, str) else _Open.UNKNOWN
    if isinstance(binding, Mapping) and binding == {"absent": True}:
        return binding, frozenset({None})
    return binding, _Open.UNKNOWN


def _codes_apart(left: _Admits, right: _Admits) -> bool:
    """Whether two readings of one slot admit no member in common: two stated code
    lists that share none, or a slot no member asserts against a bound one."""
    (_, left_codes), (_, right_codes) = left, right
    if isinstance(left_codes, frozenset) and isinstance(right_codes, frozenset):
        return left_codes.isdisjoint(right_codes)
    for codes, other in ((left_codes, right_codes), (right_codes, left_codes)):
        if other is _Open.BOUND and isinstance(codes, frozenset) and codes <= {None}:
            return True
    return False


def _holds_on(wider: _Admits, narrower: _Admits) -> bool:
    """Whether every member `narrower` admits on one slot, `wider` admits too: `wider`
    admits every code, both state code lists and `wider`'s holds `narrower`'s, or both
    state one binding."""
    (wider_binding, wider_codes), (narrower_binding, narrower_codes) = wider, narrower
    if wider_codes is _Open.EVERY:
        return True
    if isinstance(wider_codes, frozenset) and isinstance(narrower_codes, frozenset):
        return narrower_codes <= wider_codes
    return wider_binding is not None and wider_binding == narrower_binding


def definition_slot_codes(
    definition: Mapping[str, object] | None, part: Mapping[str, object]
) -> dict[str, tuple[str, ...] | None] | None:
    """The codes each slot a `/v2` definition binds admits, by property, as
    `SelectedSource.slot_codes` holds them; `None` for any other identity.

    `part` is the route 4 part answering the definition. Its `expanded_to_children`
    assumption about `how:<property>` lists the codes the code index widened that
    slot's named codes to. A node admits itself and those codes, a node no such
    assumption widens is a leaf and admits itself alone, and `{"exact": node}`
    admits that code alone. `{"set": [...]}` admits its nodes and the codes they
    widened to, `None` where no assumption states a widening, since nothing then
    says whether its nodes have descendants. An unbound slot and `{"absent": true}`
    admit no stated code and are left out.

    Raises:
        UnreadSlotBindingError: If the definition binds a slot in a form no reader reads.
    """
    if not _is_definition(definition) or pinned_stat_var(definition) is not None:
        return None
    widened: dict[str, list[str]] = {}
    for assumption in sequence(part.get("assumptions")):
        if assumption.get("code") != "expanded_to_children":
            continue
        _, _, prop = (text(assumption.get("about")) or "").partition(":")
        added = [text(mapping(node).get("id")) for node in sequence_of_any(assumption.get("value"))]
        widened.setdefault(prop, []).extend(code for code in added if code is not None)
    codes: dict[str, tuple[str, ...] | None] = {}
    for prop, binding in _definition_slots(definition).items():
        if isinstance(binding, str):
            codes[prop] = tuple(sorted({binding, *widened.get(prop, ())}))
            continue
        bound = mapping(binding)
        if bound.keys() == {"exact"} and isinstance(exact := bound["exact"], str):
            codes[prop] = (exact,)
        elif bound.keys() == {"set"}:
            named = {ref for ref in sequence_of_any(bound["set"]) if isinstance(ref, str) and ref}
            codes[prop] = tuple(sorted(named | set(widened[prop]))) if prop in widened else None
    return codes


def bound_codes(source: SelectedSource, prop: str) -> tuple[str, ...]:
    """The codes `source`'s `/v2` definition binds `prop` to, in definition order.

    The definition states each slot under `shape.slots` (`_definition_slots`): a
    node binds one code, `{"set": [...]}` each of its nodes, and `{"exact": node}`
    that one code with no descendants. Each is named once; an unbound property, one
    the definition does not list, and a source with no definition name none. These
    are the codes the question named, before the code index widened them to their
    descendants (`SelectedSource.slot_codes`).

    Raises:
        UnreadSlotBindingError: If the definition binds a slot in a form no reader reads.
    """
    binding = _definition_slots(source.identity).get(prop)
    if isinstance(binding, str):
        refs: Sequence[object] = [binding]
    elif isinstance(binding, Mapping):
        refs = sequence_of_any(binding.get("set")) or [binding.get("exact")]
    else:
        refs = []
    return tuple(dict.fromkeys(ref for ref in refs if isinstance(ref, str) and ref))


def _is_definition(identity: Mapping[str, object] | None) -> bool:
    """Whether `identity` is a `/v2` definition: it states `"identity_version": 2`."""
    return is_version_2(identity or {})


class UnreadSlotBindingError(ValueError):
    """A `/v2` definition binds a slot in a form no reader of it reads, so what the slot
    admits is unknown. Only a definition dfo-apis refuses binds one."""

    def __init__(self, properties: Sequence[str]) -> None:
        self.properties = tuple(properties)
        super().__init__(f"the definition binds the slots {', '.join(properties)} unreadably")


def _definition_slots(identity: Mapping[str, object] | None) -> Mapping[str, object]:
    """The slots `identity` states as a `/v2` definition, by property, each binding in
    the definition's form (`_stated_binding`) as its engine view reads it
    (`common.apis.identity_view.engine_view`); empty for any other identity, and for a
    definition stating none.

    Raises:
        UnreadSlotBindingError: If the definition binds a slot the view cannot read
            (`common.apis.identity_view.unread_slots`), which a slot left out would
            read as admitting every code.
    """
    if not _is_definition(identity):
        return {}
    if unread := unread_slots(identity or {}):
        raise UnreadSlotBindingError(unread)
    slots = engine_view(identity or {}).get("slots")
    return {
        slot["property"]: _stated_binding(mapping(slot.get("binding")))
        for slot in (slots if isinstance(slots, list) else ())
        if isinstance(slot, Mapping) and isinstance(slot.get("property"), str)
    }


def _stated_binding(binding: Mapping[str, object]) -> object:
    """An engine slot binding as a `/v2` definition states it: a node, `{"set": [...]}`,
    `{"exact": node}`, `{"absent": true}`, or `None` for an unbound slot."""
    match binding.get("state"):
        case "value":
            return binding.get("ref")
        case "set":
            return {"set": binding.get("refs")}
        case "exact":
            return {"exact": binding.get("ref")}
        case "absent":
            return {"absent": True}
        case _:
            return None


def _family(source: SelectedSource) -> str | None:
    """The `family` `source`'s `/v2` definition states, `None` where it states none."""
    if not _is_definition(source.identity):
        return None
    return text((source.identity or {}).get("family"))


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
    """The five-tuple fields of `source`'s `/v2` definition, `shape` without its
    `slots`, when it describes a family; `None` for a pinned definition
    (`shape.variable`), a shape stating no field, and any other identity."""
    if not _is_definition(source.identity):
        return None
    shape = mapping(engine_view(source.identity or {}).get("shape"))
    if shape.get("kind") != "statvar_schema":
        return None
    fields = {field: value for field, value in shape.items() if field != "kind"}
    return fields or None


def pinned_stat_var(identity: Mapping[str, object] | None) -> str | None:
    """The one StatVar dcid a `/v2` definition pins (`shape.variable`), or `None` for
    a definition that describes a family and for any other identity."""
    if not _is_definition(identity):
        return None
    shape = mapping(engine_view(identity or {}).get("shape"))
    return text(shape.get("id")) if shape.get("kind") == "stat_var" else None


def is_family(source: SelectedSource) -> bool:
    """Whether a retrieval of `source` holds a family of StatVars.

    A source is one StatVar exactly when `search` states it serves one
    (`served_count`), which it states only once the membership settled. Any
    other count, and a membership `search` did not settle, read as a family:
    the mint elects the members, and a family reading of one series serves
    the same frame.
    """
    return source.served_count != 1


PARTY_TOTALS_LEFT_OUT: Final = "left_out"
"""The `party_totals` of a `/v2` definition whose versions leave out the group totals of
its open party roles, the default dfo-apis stores for a definition with an open role."""


def keeps_party_totals(identity: Mapping[str, object] | None) -> bool:
    """Whether `identity` is a `/v2` definition whose versions keep the group totals of
    its open party roles (`"party_totals": "kept"`). A definition stating none, which
    dfo-apis stores as `left_out` for one with an open role, and any other identity
    keep none."""
    return _is_definition(identity) and (identity or {}).get("party_totals") == "kept"


def cuts_party_totals(source: SelectedSource) -> bool:
    """Whether a retrieval of `source` holds no party totals: a flow role column is
    among its stated or open entity axes, and its definition does not keep the group
    totals (`keeps_party_totals`), so dfo-apis' version build left them out."""
    if keeps_party_totals(source.identity):
        return False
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


def varies_along(source: SelectedSource, prop: str) -> bool:
    """Whether `source`'s member StatVars state more than one value on `prop`: its answer
    lists the axis, whether its definition leaves the property open or binds it
    (`OpenAxis.bound`)."""
    return any(axis.property == prop for axis in source.open_axes)


def default_reading(source: SelectedSource) -> StatVarReading:
    """How a family is read when the plan does not say: summed when every axis its
    members differ on is summable, whether its definition leaves the axis open or binds
    it to several codes (`OpenAxis`).

    A family with no axis has nothing to sum over, so
    it reads separately, unless apis's mint adds its members by a declared composite
    (`sums_components`), as it adds DAC2a's bilateral and imputed multilateral
    lines, or splices them by years (`splices_components`), as it serves the
    ONE headline series: those members are parts of one figure, whatever its
    slots bind. A family with any axis apis may not sum over (a sex, an aid type, a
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
