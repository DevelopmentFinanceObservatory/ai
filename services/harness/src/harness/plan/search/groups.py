"""Group, party and whole-side reads of a search block, with the wire readers they share."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from typing import NamedTuple, cast

from common.apis.identity_view import engine_view
from common.reading.lists import joined
from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES, PartyClass
from pydantic import JsonValue

from harness.plan.terms.parties import Party, flow_side, role_party
from harness.plan.terms.workflow import OpenEntityAxis, ResolvedGroup, SelectedSource, nodes_held

ANSWER_ENTRY_KEY = "_answer_entry"

# A country contains no other country, so two country refs that differ name rows that never meet.
_COUNTRY_PREFIX = "country/"


def is_country(ref: str) -> bool:
    """Whether `ref`'s dcid is under `country/`, as Search's catalogue counts countries.

    Search's `entity_type` is not read, since it is absent where the graph states no type.
    """
    return ref.startswith(_COUNTRY_PREFIX)


def party_class(ref: str) -> PartyClass | None:
    """`official` for a country, and `None` for any other party, whose class only Search's index
    states.

    Search classes a private provider by its OECD donor code, none of which names a country.
    """
    return "official" if is_country(ref) else None


_PARTY_COLUMNS = {"provider": "origin", "recipient": "destination"}
# The column a name on the `where` axis fills, the places a series is about or flows to.
_WHERE_COLUMNS = {"recipient": "destination", "place": "observationAbout"}


def name_column(name: Mapping[str, object], names: Sequence[object]) -> str | None:
    """The role column `name` of a `/v2` part fills, `None` where nothing states it.

    A member of a group read in its place states no `about`, and fills the column of its kind.
    """
    if column := _about_column(name):
        return column
    kind = name.get("kind")
    stated = (
        _about_column(other)
        for other in names
        if isinstance(other, Mapping) and other.get("kind") == kind
    )
    return next(filter(None, stated), None) or (
        _PARTY_COLUMNS.get(kind) if isinstance(kind, str) else None
    )


def _about_column(name: Mapping[str, object]) -> str | None:
    axis = (text(name.get("about")) or "").partition(":")[0]
    if axis == "where":
        kind = name.get("kind")
        return _WHERE_COLUMNS.get(kind) if isinstance(kind, str) else None
    return axis or None


def answer_groups(part: Mapping[str, object]) -> tuple[ResolvedGroup, ...]:
    """The named sets a `/v2` part reads, by the column they fill.

    A `total_of` makes the set even where no member names it. A group with no graph node states
    neither `total_of` nor `member_of`, and is no set here.
    """
    names = [name for name in sequence(part.get("names")) if isinstance(name, Mapping)]
    labels: dict[str, str | None] = {}
    for name in sorted(names, key=lambda name: text(name.get("total_of")) is not None):
        if node := text(name.get("node")):
            labels[node] = text(name.get("label"))
    found: dict[tuple[str, str], ResolvedGroup] = {}
    for name in names:
        total_of = text(name.get("total_of"))
        node = total_of or text(name.get("member_of"))
        column = name_column(name, names)
        if node is None or column is None:
            continue
        group = found.get((column, node)) or ResolvedGroup(
            role=column, label=labels.get(node) or node, ref=node
        )
        if total_of is not None:
            group = group.model_copy(update={"total": text(name.get("node"))})
        elif (member := text(name.get("node"))) is not None and member not in group.members:
            group = group.model_copy(update={"members": (*group.members, member)})
        found[column, node] = group
    return tuple(found.values())


def block_groups(block: Mapping[str, object]) -> tuple[ResolvedGroup, ...]:
    part = block.get(ANSWER_ENTRY_KEY)
    return answer_groups(cast(Mapping[str, object], part)) if isinstance(part, Mapping) else ()


def block_wire_groups(
    block: Mapping[str, object], *, leaving_out: str | None = None
) -> tuple[ResolvedGroup, ...]:
    """The named sets of `block` with only the fields `wire_groups` posts."""
    return tuple(
        ResolvedGroup(role=group.role, label=group.label, ref=group.ref)
        for group in block_groups(block)
        if group.role != leaving_out
    )


# The column a whole over every donor or recipient leaves open. Containment is checked only on
# these.
WHOLE_COLUMNS: Mapping[str, str] = {"donor": "origin", "recipient": "destination"}

_DECLARED_ROLE_AXIS = "role:"

# A residual names no party, so a total leaving it out still has every party a part names.
_NOT_A_PARTY_CLASS = "residual"


class WholeSide(NamedTuple):
    """What one dataset of a whole binds on one role column.

    `readable` is false where it states a set this release cannot read.
    """

    bound: tuple[str, ...]
    group: ResolvedGroup | None = None
    readable: bool = True


def identity_side(key: str) -> str:
    """The axis a role column names, `role:<key>` for a key dfo-apis declares.

    Such a key is compared only under the same role. The prefix keeps one named `place` off the
    place axis.
    """
    return IDENTITY_KEY_AXES.get(key) or f"{_DECLARED_ROLE_AXIS}{key}"


def open_side_column(axes: Iterable[OpenEntityAxis] | None, role: str) -> str | None:
    """The open role column of `axes` on the side of the flow `role` names, `None` where none is
    open.

    `None` for `axes`, a source recorded without the field, says nothing of the side.
    """
    side = flow_side(role)
    if side is None:
        return None
    return next((axis.column for axis in axes or () if flow_side(axis.column) == side), None)


def source_whole_side(source: SelectedSource, column: str) -> WholeSide | None:
    if source.identity is None:
        return None
    entities = engine_view(source.identity).get("entities")
    side = identity_side(column)
    bound: list[str] = []
    if isinstance(entities, Mapping):
        for key, refs in entities.items():
            if identity_side(str(key)) != side or not isinstance(refs, list):
                continue
            bound.extend(ref for ref in refs if isinstance(ref, str) and ref not in bound)
    group = next((group for group in source.groups if group.role == column), None)
    return WholeSide(bound=tuple(bound), group=group)


def stated_parties(source: SelectedSource, *, opened: Party | None = None) -> set[str]:
    held: set[str] = {
        entity.ref
        for entity in source.entities
        if opened is None or role_party(entity.role) != opened
    }
    for group in source.groups:
        if opened is None or role_party(group.role) != opened:
            held.update(key for key in (group.ref, group.total, group.group_id) if key)
    return held


def named_by_part(
    whole: SelectedSource, part: SelectedSource, *, opened: Party | None
) -> SelectedSource:
    """`whole`, a source answered with no words, with the name facts of `part`, answered in words.

    `part`'s names are added only for parties `whole` states outside the side `opened`, since
    elsewhere they would name parties it does not have. `whole`'s facts take precedence.
    """
    held = stated_parties(whole, opened=opened)
    bound = {key.casefold() for row in whole.bound_refs for key in (row.identity, row.text)}
    rows = [*whole.bound_refs]
    rows.extend(
        row
        for row in part.bound_refs
        if row.identity.casefold() not in bound
        and row.text.casefold() not in bound
        and held.intersection(row.refs)
    )
    refs = {name: ref for name, ref in part.entity_refs.items() if ref in held}
    return whole.model_copy(
        update={
            "bound_refs": tuple(rows),
            "entity_refs": {**refs, **whole.entity_refs},
            "left_out_nodes": nodes_held(part.left_out_nodes, whole.left_out_nodes),
        }
    )


def with_sets_of(copy: SelectedSource, base: SelectedSource) -> SelectedSource:
    """`copy`, a dataset dfo-apis copied from `base`'s, with each named set of `base` it still
    binds.

    A copy's describe answers no words, so it names a total by the total's label. A copy binding one
    member of a set keeps no set.
    """
    stated = {group.role for group in copy.groups}
    kept = [
        group
        for group in base.groups
        if group.role not in stated
        and (_binds_set(copy, group) or _same_parties(copy, base, group.role))
    ]
    if not kept:
        return copy
    return copy.model_copy(update={"groups": (*copy.groups, *kept)})


def _binds_set(source: SelectedSource, group: ResolvedGroup) -> bool:
    """Whether `source` binds `group` by its ref, total or registry id, or as exactly its members."""
    refs = {entity.ref for entity in source.entities if entity.role == group.role}
    if refs & {key for key in (group.ref, group.total, group.group_id) if key}:
        return True
    return bool(refs) and refs == set(group.members)


def _same_parties(copy: SelectedSource, base: SelectedSource, role: str) -> bool:
    held = {entity.ref for entity in copy.entities if entity.role == role}
    return bool(held) and held == {entity.ref for entity in base.entities if entity.role == role}


class Containment(NamedTuple):
    outside: tuple[str, ...] = ()
    unshown: tuple[str, ...] = ()


def _side_holds(  # noqa: PLR0911 -- one return per way a dataset shows what it holds
    whole: WholeSide, party: str, *, bound_is_exact: bool
) -> bool | None:
    if not whole.bound or party in whole.bound:
        return True
    if not whole.readable:
        return None
    group = whole.group
    if group is None:
        return False if bound_is_exact else None
    if party in group.members:
        return True
    if group.whole_of:
        if (held := party_class(party)) is not None:
            return held in group.whole_of
        classes = set(group.side_classes) - {_NOT_A_PARTY_CLASS}
        return True if classes and classes <= set(group.whole_of) else None
    if group.members or group.total not in whole.bound:
        return False
    return None


def parties_outside(
    named: Iterable[str],
    whole: Sequence[WholeSide],
    *,
    part_group: ResolvedGroup | None,
    part_readable: bool = True,
    bound_is_exact: bool,
) -> Containment:
    """Whether a whole has each party of `named`, the parties a part binds on one role column.

    A dataset binding nothing has every party. A party a population total's classes do not show is
    `unshown`, unless the total covers every class the side publishes. With no group stated, an
    unbound party is outside only when `bound_is_exact`, since a bound region has countries no group
    lists. `part_readable` is false where the part states a group this release cannot read.
    """

    def holds(party: str) -> bool | None:
        each = [_side_holds(side, party, bound_is_exact=bound_is_exact) for side in whole]
        if True in each:
            return True
        return False if each and all(held is False for held in each) else None

    outside: list[str] = []
    unshown: list[str] = []
    for party in named:
        held = holds(party)
        if held:
            continue
        if not part_readable:
            # The party may be the total of a group nothing here reads.
            held = None
        elif part_group is not None and party == part_group.total:
            each = [holds(member) for member in part_group.members]
            if not each:
                held = None
            elif all(each):
                continue
            else:
                held = False if False in each else None
        (outside if held is False else unshown).append(party)
    return Containment(outside=tuple(outside), unshown=tuple(unshown))


_WHOLE_OF_HOLDS: dict[tuple[str, PartyClass], str] = {
    ("origin", "official"): "all official donors",
    ("origin", "private"): "private donors",
    ("destination", "official"): "every recipient country",
    ("destination", "residual"): "aid the source allocates to no single country",
}


def _whole_scope(group: ResolvedGroup) -> str:
    """What `group`'s whole-population total covers, and the private donors it leaves out."""
    held = " and ".join(_WHOLE_OF_HOLDS.get((group.role, cls), cls) for cls in group.whole_of)
    if (
        group.role == "origin"
        and "private" in group.side_classes
        and "private" not in group.whole_of
    ):
        return f"{held} (private donors are outside it)"
    return held


def _whole_reading(group: ResolvedGroup, labels: Mapping[str, str]) -> str:
    scope = _whole_scope(group)
    if group.total is None:
        return (
            f"The figure for {group.label} adds up the totals the source publishes for "
            f"{scope}, not its members' figures."
        )
    party = labels.get(group.total, group.total)
    subject = (
        group.label if party.casefold() == group.label.casefold() else f"{group.label} are {party}"
    )
    return (
        f"The figures for {subject}, the total the source publishes for {scope}, "
        "not its members' figures added up."
    )


def total_reading(group: ResolvedGroup, labels: Mapping[str, str]) -> str | None:
    """The sentence saying `group` is read as its published total, or `None` when it binds members."""
    if group.whole_of:
        return _whole_reading(group, labels)
    if group.total is None:
        return None
    party = labels.get(group.total, group.total)
    named = "" if party.casefold() == group.label.casefold() else f" ({party})"
    return (
        f"The figures for {group.label} are the total the source publishes for the group "
        f"as a whole{named}, not its members' figures added up."
    )


class MembersAnswer(StrEnum):
    """How an answer reads a group bound as its members (`members_reading`).

    `EACH` keeps the column the group sits on, so each member keeps its own
    figure. `SUMMED` adds the members up into one figure, and `COMBINED`
    folds them into one by some other operation, or by one the plan does
    not show is a sum.
    """

    EACH = "each"
    SUMMED = "summed"
    COMBINED = "combined"


def members_reading(
    group: ResolvedGroup, *, answer: MembersAnswer | None, without: Sequence[str] = ()
) -> str | None:
    if group.reads_total:
        return None
    if without and answer is MembersAnswer.EACH:
        return (
            f"The figures for {group.label} are its members' figures without "
            f"{joined(without, oxford=False)}, each on its own."
        )
    if without:
        built = "adds up" if answer is MembersAnswer.SUMMED else "is computed from"
        return (
            f"The figure for {group.label} without {joined(without, oxford=False)} {built} its "
            f"other members' figures{_left_out(group)}."
        )
    published = (
        f" The source publishes its own figure for {group.label}, "
        "which can differ from one built from its members."
        if group.sum_differs
        else ""
    )
    if answer is None:
        return f"The figures for {group.label} come from its members' figures.{published}"
    if answer is MembersAnswer.EACH:
        return f"The figures for {group.label} are its members' figures, each on its own."
    built = "adds up" if answer is MembersAnswer.SUMMED else "is computed from"
    return (
        f"The figure for {group.label} {built} its members' figures{_left_out(group)}.{published}"
    )


def _left_out(group: ResolvedGroup) -> str:
    """The clause naming what `group`'s members leave out of its published total, empty for none."""
    if not group.left_out:
        return ""
    what = (
        "what the data allocates to no single country"
        if group.role == "destination"
        else f"what the source's total for {group.label} counts beside them"
    )
    return f" and leaves out {what}: " + "; ".join(group.left_out)


def wire_groups(groups: Sequence[ResolvedGroup]) -> dict[str, dict[str, str]]:
    """`groups` as `resolved.entity_groups` states them, by role column, for a resubmit to post.

    `total` is not posted, since Search recomputes it. `group_id` is, since a set with no graph node
    is kept only through it.
    """
    return {
        group.role: {
            "label": group.label,
            **({"ref": group.ref} if group.ref else {}),
            **({"group_id": group.group_id} if group.group_id else {}),
        }
        for group in groups
    }


def flag(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def mapping(value: object) -> Mapping[str, object]:
    return cast(Mapping[str, object], value) if isinstance(value, Mapping) else {}


def identity(value: object) -> dict[str, JsonValue] | None:
    if not isinstance(value, Mapping):
        return None
    return cast(dict[str, JsonValue], dict(cast(Mapping[str, object], value)))


def sequence(value: object) -> list[Mapping[str, object]]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        return []
    return [cast(Mapping[str, object], item) for item in value if isinstance(item, Mapping)]


def sequence_of_any(value: object) -> list[object]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        return []
    return list(value)


def strings(value: object) -> list[str]:
    return [item for item in sequence_of_any(value) if isinstance(item, str)]


def text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None
