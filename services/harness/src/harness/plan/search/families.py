"""Family reads of a search source: slot codes, overlap, `StatVar` readings and measures."""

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
    SelectedSource,
)


def count(value: object) -> int | None:
    """`value` as a whole number of zero or more. A JSON `true` is no count, though `bool` is an
    `int`.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def entity_scopes_disjoint(left: SelectedSource, right: SelectedSource) -> bool:
    """Whether the parties two sources bind keep their figures apart, whatever StatVars they share.

    They do when a role both bind names no party in common. One party can still contain the other,
    as Africa contains Kenya, which dfo-apis warns of. A side leaving a role open reads no set's
    published total. Any other role only one side binds proves nothing.
    """
    return (
        any(
            _parties_bound(left, role).isdisjoint(_parties_bound(right, role))
            for role in {entity.role for entity in left.entities}
            & {entity.role for entity in right.entities}
        )
        or _open_beside_totals(left, right)
        or _open_beside_totals(right, left)
    )


def _open_beside_totals(opened: SelectedSource, bound: SelectedSource) -> bool:
    named = {entity.role for entity in opened.entities}
    return any(
        axis.column not in named and _binds_totals(bound, axis.column)
        for axis in opened.open_entity_axes or ()
    )


def _binds_totals(source: SelectedSource, role: str) -> bool:
    bound = {entity.ref for entity in source.entities if entity.role == role}
    totals = {
        name
        for group in source.groups
        if group.role == role and group.total is not None
        for name in (group.ref, group.total)
    }
    return bool(bound) and bound <= totals


def _parties_bound(source: SelectedSource, role: str) -> frozenset[str]:
    """The refs `source` binds on `role`, a published total by its node and the set's."""
    bound = {entity.ref for entity in source.entities if entity.role == role}
    for group in source.groups:
        names = {group.ref, group.total} - {None}
        if group.role == role and group.total is not None and names & bound:
            bound.update(name for name in names if name is not None)
    return frozenset(bound)


def countries_apart(left: Collection[str], right: Collection[str]) -> bool:
    """Whether two sets of refs on one role are both countries alone, with none in common.

    A region contains countries, so a ref that is no country proves nothing.
    """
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
    """Whether two sources' `/v2` definitions can bind a `StatVar` in common, else `UNDECIDED`.

    A field one side leaves out proves nothing, since a sparse shape omits what a draft never
    filled, nor does an `{"unresolved": true}` denominator. Only under one family does a slot left
    out admit every code, so only there is one side `NESTED` in the other.
    """
    pinned = [pinned_stat_var(source.identity) for source in (left, right)]
    if pinned[0] is not None and pinned[1] is not None:
        return FamilyOverlap.NESTED if pinned[0] == pinned[1] else FamilyOverlap.DISJOINT
    return _described_overlap(left, right)


def _described_overlap(left: SelectedSource, right: SelectedSource) -> FamilyOverlap:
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


# A slot's binding as the definition states it, beside the codes it admits, with `None` among them
# for a member that has none (`{"absent": true}`).
type _Admits = tuple[object, frozenset[str | None] | _Open]


def _admitted(source: SelectedSource, binding: object, prop: str, *, same_family: bool) -> _Admits:
    """What `source` admits on `prop`, beside its definition's `binding` there."""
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
    (_, left_codes), (_, right_codes) = left, right
    if isinstance(left_codes, frozenset) and isinstance(right_codes, frozenset):
        return left_codes.isdisjoint(right_codes)
    for codes, other in ((left_codes, right_codes), (right_codes, left_codes)):
        if other is _Open.BOUND and isinstance(codes, frozenset) and codes <= {None}:
            return True
    return False


def _holds_on(wider: _Admits, narrower: _Admits) -> bool:
    (wider_binding, wider_codes), (narrower_binding, narrower_codes) = wider, narrower
    if wider_codes is _Open.EVERY:
        return True
    if isinstance(wider_codes, frozenset) and isinstance(narrower_codes, frozenset):
        return narrower_codes <= wider_codes
    return wider_binding is not None and wider_binding == narrower_binding


def definition_slot_codes(
    definition: Mapping[str, object] | None, part: Mapping[str, object]
) -> dict[str, tuple[str, ...] | None] | None:
    """The codes each slot a `/v2` definition binds admits, widened to their descendants.

    A `{"set": [...]}` with no widened codes is `None`, since nothing says whether its nodes have
    descendants.

    Raises:
        UnreadSlotBindingError: The definition binds a slot in a form no reader reads.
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
    """The codes `source`'s definition binds `prop` to, before widening to descendants."""
    binding = _definition_slots(source.identity).get(prop)
    if isinstance(binding, str):
        refs: Sequence[object] = [binding]
    elif isinstance(binding, Mapping):
        refs = sequence_of_any(binding.get("set")) or [binding.get("exact")]
    else:
        refs = []
    return tuple(dict.fromkeys(ref for ref in refs if isinstance(ref, str) and ref))


def _is_definition(identity: Mapping[str, object] | None) -> bool:
    return is_version_2(identity or {})


class UnreadSlotBindingError(ValueError):
    """A `/v2` definition binds a slot in an unknown form. Only one dfo-apis refuses does."""

    def __init__(self, properties: Sequence[str]) -> None:
        self.properties = tuple(properties)
        super().__init__(f"the definition binds the slots {', '.join(properties)} unreadably")


def _definition_slots(identity: Mapping[str, object] | None) -> Mapping[str, object]:
    """The slots `identity` states as a `/v2` definition, by property.

    Raises:
        UnreadSlotBindingError: A slot cannot be read. Left out, it would read as admitting every code.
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
    if not _is_definition(source.identity):
        return None
    return text((source.identity or {}).get("family"))


def _same_shape(left: Mapping[str, object], right: Mapping[str, object]) -> bool:
    return left.keys() == right.keys() and all(
        _stated(value) and value == right[field] for field, value in left.items()
    )


def _stated(value: object) -> bool:
    return isinstance(value, str) or isinstance(mapping(value).get("ref"), str)


def _states_apart(left: object, right: object) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        left, right = mapping(left).get("ref"), mapping(right).get("ref")
    return isinstance(left, str) and isinstance(right, str) and left != right


def _described_shape(source: SelectedSource) -> Mapping[str, object] | None:
    if not _is_definition(source.identity):
        return None
    shape = mapping(engine_view(source.identity or {}).get("shape"))
    if shape.get("kind") != "statvar_schema":
        return None
    fields = {field: value for field, value in shape.items() if field != "kind"}
    return fields or None


def pinned_stat_var(identity: Mapping[str, object] | None) -> str | None:
    if not _is_definition(identity):
        return None
    shape = mapping(engine_view(identity or {}).get("shape"))
    return text(shape.get("id")) if shape.get("kind") == "stat_var" else None


def is_family(source: SelectedSource) -> bool:
    """Whether a retrieval of `source` has a family of StatVars. An unsettled membership reads as
    one.
    """
    return source.served_count != 1


PARTY_TOTALS_LEFT_OUT: Final = "left_out"
"""The versions leave out the group totals of open party roles: dfo-apis' default."""


def keeps_party_totals(identity: Mapping[str, object] | None) -> bool:
    return _is_definition(identity) and (identity or {}).get("party_totals") == "kept"


def cuts_party_totals(source: SelectedSource) -> bool:
    """Whether a retrieval of `source` has no party totals, because dfo-apis' version build left
    them out.
    """
    if keeps_party_totals(source.identity):
        return False
    axes = {entity.role for entity in source.entities}
    axes.update(axis.column for axis in source.open_entity_axes or ())
    return bool(axes & FLOW_ROLE_COLUMNS.keys())


def stat_var_count(source: SelectedSource) -> int:
    if source.served_count is not None:
        return source.served_count
    return source.stat_var_member_count or 0


def stat_var_count_is_floor(source: SelectedSource) -> bool:
    return source.served_count is None and source.stat_var_member_count_exact is False


def member_digest(dcids: Iterable[str]) -> str:
    """The digest `search` states as `resolved.shape.member_digest`, over dcids with no `dcid:`
    prefix.

    It must match apis' function.
    """
    return canonical_digest(sorted(dcids))


def varies_along(source: SelectedSource, prop: str) -> bool:
    """Whether `source`'s StatVars have several values on `prop`, whether the slot is open or bound."""
    return any(axis.property == prop for axis in source.open_axes)


def default_reading(source: SelectedSource) -> StatVarReading:
    """How a family is read when the plan does not say: summed when every axis it varies on is
    summable.

    An axis apis may not sum over (a sex, an aid type) makes its members different measures. With no
    axis it reads separately, unless apis adds or splices its members into one figure.
    """
    if not all(axis.summable for axis in source.open_axes):
        return StatVarReading.SEPARATE
    if source.open_axes or source.sums_components or source.splices_components:
        return StatVarReading.SUM
    return StatVarReading.SEPARATE


def stat_var_reading_of(
    source: SelectedSource, requested: StatVarReading | None
) -> StatVarReading | None:
    if not is_family(source):
        return None
    return requested if requested is not None else default_reading(source)


def stat_var_reading(source: SelectedSource, requested: StatVarReading | None) -> SelectedSource:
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
