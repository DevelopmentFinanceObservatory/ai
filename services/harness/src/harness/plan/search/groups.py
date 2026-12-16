"""Group, party and whole-side reads of a search block, with the wire readers they share."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from typing import NamedTuple, cast

from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES, PartyClass
from pydantic import JsonValue, TypeAdapter

from harness.plan.terms.parties import Party, flow_side, role_party
from harness.plan.terms.workflow import OpenEntityAxis, ResolvedGroup, SelectedSource

logger = logging.getLogger(__name__)


ANSWER_ENTRY_KEY = "_answer_entry"
"""The block key `harness.plan.search.answer.spec_block_view` keeps the `/v2` part or
candidate under, whole."""


# The dcid prefix of a country. A country holds no other country, so two
# country refs that differ name rows that never meet.
_COUNTRY_PREFIX = "country/"


def is_country(ref: str) -> bool:
    """Whether the resolved party `ref` is a country: its dcid is under `country/`,
    as Search's own catalogue counts countries. Search's `entity_type` is the
    graph's type of the node and is absent where the graph states none, so it is
    not read."""
    return ref.startswith(_COUNTRY_PREFIX)


def party_class(ref: str) -> PartyClass | None:
    """The class of party (`PartyClass`) the resolved party `ref` is of, where its ref
    shows it: `official` for a country (`is_country`), since Search's code index
    classes a private provider by its OECD private donor code, none of which names a
    country, and every other party it does not total or count as a residual as
    official. `None` for any other party, whose class only Search's index states."""
    return "official" if is_country(ref) else None


def groups(groups: Mapping[str, object]) -> tuple[ResolvedGroup, ...]:
    """The named sets `resolved.entity_groups` states, each keyed by the role column it fills.

    A group stating no name names nothing a requirement can ask for, so it is
    left out rather than failing the block. `group_id` is the membership
    registry's id for a set the graph holds no node for. `total` is the published total
    party the role binds for the set, absent or `null` when it binds members.
    `whole_of` is the classes of party a whole-population total holds, or a
    union of such totals, absent for any other set. `side_classes` is the
    classes of party, totals aside, the dataset publishes on such a set's side,
    absent for any other set and from a Search that predates it. `members` are
    the parties a bound total holds where Search lists them. `left_out` and
    `sum_differs` are, for a set read as its members, the residuals its
    published total counts that the members leave out, which Search sends only
    where there are some, and whether the source publishes its own figure for
    it, which Search sends only where it does.
    `holds_multilaterals` is whether a donor set read as a total or a whole
    population holds a multilateral organisation, absent where Search states
    nothing. A class outside
    `dfo_analysis_engine.vocabulary.place_type.PartyClass` fails the block.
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
                    whole_of=_party_classes(group.get("whole_of")),
                    side_classes=_party_classes(group.get("side_classes")),
                    members=tuple(strings(group.get("members"))),
                    left_out=tuple(strings(group.get("left_out"))),
                    sum_differs=flag(group.get("sum_differs")) is True,
                    holds_multilaterals=flag(group.get("holds_multilaterals")),
                )
            )
    return tuple(found)


# The role column a `/v2` provider or recipient name fills.
_PARTY_COLUMNS = {"provider": "origin", "recipient": "destination"}


def name_column(name: Mapping[str, object], names: Sequence[object]) -> str | None:
    """The role column `name`, one of a `/v2` part's `names`, fills: the axis its
    `about` states, else the one another name of its kind states, else the column of
    a provider or recipient; `None` for any other name stating none.

    A member of a group the part reads in its place states no `about`
    (`answer_groups`), and fills the column its group's words fill.
    """
    if column := (text(name.get("about")) or "").partition(":")[0]:
        return column
    kind = name.get("kind")
    stated = (
        (text(other.get("about")) or "").partition(":")[0]
        for other in names
        if isinstance(other, Mapping) and other.get("kind") == kind
    )
    return next(filter(None, stated), None) or (
        _PARTY_COLUMNS.get(kind) if isinstance(kind, str) else None
    )


def answer_groups(part: Mapping[str, object]) -> tuple[ResolvedGroup, ...]:
    """The named sets a `/v2` part reads as their members, keyed by the column they fill.

    Each group node a name's `member_of` states is one set, on the column its
    members fill (`name_column`). Its `ref` is that node, and its `label` is the
    label of the part's name for that node, else the node. A name stating `total_of`
    is the total the dataset publishes for the group that node names, which may be
    the name's own node; it is the set's `total`, and it makes the set even where no
    member names it. A group the graph holds no node for states no `total_of` and no
    `member_of`, and is no set here.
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
        found[column, node] = group
    return tuple(found.values())


def block_concept_label(block: Mapping[str, object] | None) -> str | None:
    """What Search says a spec block's series count (`resolved.concept_label`), `None`
    when it states none (`SelectedSource.concept_label`)."""
    return text(mapping(mapping(block).get("resolved")).get("concept_label"))


def block_groups(block: Mapping[str, object]) -> tuple[ResolvedGroup, ...]:
    """The named sets a spec block states (`SelectedSource.groups`): those the `/v2`
    part it keeps under `ANSWER_ENTRY_KEY` reads as their members (`answer_groups`),
    and for a version 1 envelope's block, keeping none, its `resolved.entity_groups`.

    Raises:
        ValueError: When a version 1 set it reads is not readable, as one naming a
            class of party outside `PartyClass`.
    """
    if isinstance(part := block.get(ANSWER_ENTRY_KEY), Mapping):
        return answer_groups(cast(Mapping[str, object], part))
    return groups(mapping(mapping(block.get("resolved")).get("entity_groups")))


def block_group(block: Mapping[str, object], role: str) -> ResolvedGroup | None:
    """The named set a spec block states on the role column `role` (`block_groups`),
    `None` where it states none there or the set names nothing.
    A set on another role is not read, so one there that is not readable does not
    hide this one.

    Raises:
        ValueError: When the set on `role` is not readable, as one naming a class
            of party outside `PartyClass`.
    """
    if isinstance(block.get(ANSWER_ENTRY_KEY), Mapping):
        return next((group for group in block_groups(block) if group.role == role), None)
    entity_groups = mapping(mapping(block.get("resolved")).get("entity_groups"))
    if role not in entity_groups:
        return None
    return next(iter(groups({role: entity_groups[role]})), None)


def block_wire_groups(
    block: Mapping[str, object], *, leaving_out: str | None = None
) -> tuple[ResolvedGroup, ...]:
    """The named sets a spec block states (`block_groups`), each holding only what a
    resubmit posts of it (`wire_groups`): its role, `label`, `ref` and, for a version 1
    envelope's set, `group_id`, skipping the set on the role column `leaving_out`. Every other field
    keeps its default and is not read, so a set naming a class of party outside
    `PartyClass` still reads here. A set stating no label is skipped, as
    `block_groups` skips it: it names nothing a resubmit can post. What this
    returns is for `wire_groups` alone.

    Raises:
        ValueError: When a labelled set's posted identity is not readable:
            `entity_groups` is not an object, or a set is not one, or states a `ref`
            or `group_id` that is not text. A resubmit posted without that set can
            bind another population.
    """
    if isinstance(block.get(ANSWER_ENTRY_KEY), Mapping):
        return tuple(
            ResolvedGroup(role=group.role, label=group.label, ref=group.ref)
            for group in block_groups(block)
            if group.role != leaving_out
        )
    raw = mapping(block.get("resolved")).get("entity_groups")
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise ValueError(f"entity_groups is not an object: {raw!r}")
    found = []
    for role, held in cast(Mapping[str, object], raw).items():
        if role == leaving_out:
            continue
        if not isinstance(held, Mapping):
            raise ValueError(f"the set on {role!r} is not an object: {held!r}")
        group = cast(Mapping[str, object], held)
        if (label := text(group.get("label"))) is None:
            continue
        found.append(
            ResolvedGroup(
                role=role,
                label=label,
                ref=_optional_text(group, "ref", role=role),
                group_id=_optional_text(group, "group_id", role=role),
            )
        )
    return tuple(found)


def readable_wire_groups(
    block: Mapping[str, object], *, leaving_out: str | None = None
) -> tuple[ResolvedGroup, ...] | None:
    """What a resubmit posts of each named set `block` states (`block_wire_groups`),
    skipping the set on the role column `leaving_out`, `None` with a warning logged
    where that is not readable. A caller refuses the resubmit on `None`, since a
    definition posted without its sets can bind another population."""
    try:
        return block_wire_groups(block, leaving_out=leaving_out)
    except ValueError as exc:
        logger.warning("posted named sets of %s are not readable: %s", block.get("spec_id"), exc)
        return None


def _optional_text(group: Mapping[str, object], key: str, *, role: str) -> str | None:
    """`group[key]`, `None` where it is absent, null or empty, as `groups` reads it,
    `group` the set on `role`.

    Raises:
        ValueError: When it is anything but text.
    """
    value = group.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"the set on {role!r} states a {key} that is not text: {value!r}")
    return text(value)


def readable_groups(block: Mapping[str, object]) -> tuple[ResolvedGroup, ...] | None:
    """The named sets `block` states (`block_groups`), `None` with a warning logged
    where they are not readable, as a set naming a class of party outside
    `PartyClass`, for a caller that reads them and goes on without. A resubmit
    posts only each set's identity (`readable_wire_groups`) and refuses where that is
    not readable, since a definition posted without its sets can bind another
    population."""
    try:
        return block_groups(block)
    except ValueError as exc:
        logger.warning("named sets of %s are not readable: %s", block.get("spec_id"), exc)
        return None


# The role column a whole over every donor or recipient leaves open, by
# `harness.plan.model.requirements.WholeOf.axis`. A part and its whole are checked for containment
# on these columns alone (`parties_outside`).
WHOLE_COLUMNS: Mapping[str, str] = {"donor": "origin", "recipient": "destination"}

# The prefix of the axis an identity key outside `IDENTITY_KEY_AXES` names (`identity_side`).
_DECLARED_ROLE_AXIS = "role:"

# A total holding a whole population can leave out this class of party and still
# hold every party a part names. A residual names no party (`dfo_analysis_engine.vocabulary.place_type`).
_NOT_A_PARTY_CLASS = "residual"


class WholeSide(NamedTuple):
    """What one dataset of a whole binds on one role column, for `parties_outside`.

    `bound` are the parties it binds there, none where it leaves the column open.
    `group` is the named set Search states there (`ResolvedGroup`), `None` where it
    states none, and `readable` is false where it states one this release cannot
    read (`block_group`).
    """

    bound: tuple[str, ...]
    group: ResolvedGroup | None = None
    readable: bool = True


def identity_side(key: str) -> str:
    """The axis a role column or a key of an identity's `entities` names
    (`dfo_analysis_engine.vocabulary.place_type.IDENTITY_KEY_AXES`), so `origin`, `financingProvider` and
    `creditor` are one axis. A key outside that table, such as a role dfo-apis
    declares as `reporter`, is an axis of its own, `role:reporter`, compared only
    with parties resolved under that same role. dfo-apis spells a role in letters,
    digits and underscores alone, so the colon keeps a declared role named `place`
    off the place axis."""
    return IDENTITY_KEY_AXES.get(key) or f"{_DECLARED_ROLE_AXIS}{key}"


def open_side_column(axes: Iterable[OpenEntityAxis] | None, role: str) -> str | None:
    """The role column of `axes`, the entity axes a spec block leaves open
    (`open_entity_axes_of`, `SelectedSource.open_entity_axes`), on the side of the
    flow `role` names, one row per party there; `None` where none is open there,
    the block binding that side to a total, or where `role` names no side.

    A whole (`harness.plan.model.requirements.WholeOf`) opening that side reads it open where Search
    leaves it so, as the CRS does over every donor, and an aggregate sums it
    (`harness.plan.checks.references.WholeSum`). Admission reads the axes off Search's block for the
    whole's pin (`harness.agents.planner.submit.chain._whole_sums`, which sums the side where
    route 5 states it summed it, `harness.plan.state.plan_slots.AlignedPin.whole`), and the
    compiler and the whole's
    coverage read them off the source the plan retrieves the whole from
    (`harness.pipeline.compilation.checks.coverage.CoverageChecks._check_whole_sum`,
    `harness.plan.model.requirements.whole_on_source`), which every answer for the whole's spec_id
    states, whole request or not. Axes that were never read (`None`, a source recorded without the
    field) say nothing of the side, and each reader decides what that means.
    """
    side = flow_side(role)
    if side is None:
        return None
    return next((axis.column for axis in axes or () if flow_side(axis.column) == side), None)


def source_whole_side(source: SelectedSource, column: str) -> WholeSide | None:
    """What `source` binds on the role column `column`: the parties its definition's
    identity binds on that axis (`identity_side`) and the named set it states there.
    `None` where it records no identity, so nothing says what it binds."""
    if source.identity is None:
        return None
    entities = source.identity.get("entities")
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
    """The parties `source` states, on every column outside the side `opened`:
    each entity's ref, and each set's ref, published total and registry id."""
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
    """`whole`, a source Search answered with no words, viewed with the name facts of
    `part`, a source of the same parties Search answered in words, on the parties
    `whole` keeps.

    `whole` is a derived whole's source, viewed with its part's for each reader
    (`harness.pipeline.compilation.state.sources_named_by_parts`), or a pin's source resolved again
    by its identity and stored with the rows of the search that found it
    (`harness.pipeline.translation.discovery.discover_source._recorded_source`,
    `harness.pipeline.translation.discovery.discover_source._licensed_outcome`).

    A source holds two kinds of fact: the parties its dataset binds (`entities`,
    `groups`), which belong to its spec_id, and which ref a request's words mean
    (`bound_refs`, `entity_refs`), which belong to a search's wording. A whole
    takes its names from its part and its dataset from a request with no words
    (`harness.agents.planner.reads.source_reads.compile_whole`), so its own source states the
    parties and its part's states the names. The view keeps `whole`'s parties and adds,
    after its own, each row of `part.bound_refs` and each `part.entity_refs` entry
    with a ref among the parties `whole` states (an entity's ref, a set's ref,
    published total or registry id) on a column outside the side `opened`, the side
    the whole widens (`harness.plan.model.requirements.whole_side`). The whole's own facts take
    precedence: a part row whose identity or words a row of the whole's binds, and a
    part entry for a name the whole's `entity_refs` holds, are not carried. A part's
    name for a party the whole does not state, as on the side it opens or a side
    Search rebinds to other parties, is not carried either, and reads on the whole's
    own source alone.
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
        update={"bound_refs": tuple(rows), "entity_refs": {**refs, **whole.entity_refs}}
    )


def with_sets_of(copy: SelectedSource, base: SelectedSource) -> SelectedSource:
    """`copy`, the source of a dataset dfo-apis copied from `base`'s over another window
    or scope option, with each named set `base` states on a role column `copy` states
    no set on, where `copy` binds that set: an entity of `copy` on the column is the
    set's ref, published total or registry id, or `copy`'s entities on the column are
    exactly the set's members, or exactly the parties `base` read the set over there,
    so a copy binding one member keeps no set.

    A copy keeps its base's parties, but its describe answers no words: dfo-apis names
    a published total by the total's own label ("DAC countries, total") and states its
    group only where the graph holds a node for it. The set `base` was read with
    ("DAC countries") names the same parties on the copy.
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
    """Whether `source`'s entities on `group`'s column are `group`, by its ref, published
    total or registry id, or as its members (`with_sets_of`)."""
    refs = {entity.ref for entity in source.entities if entity.role == group.role}
    if refs & {key for key in (group.ref, group.total, group.group_id) if key}:
        return True
    return bool(refs) and refs == set(group.members)


def _same_parties(copy: SelectedSource, base: SelectedSource, role: str) -> bool:
    """Whether `copy` binds exactly the parties `base` binds on the role column `role`,
    at least one (`with_sets_of`)."""
    held = {entity.ref for entity in copy.entities if entity.role == role}
    return bool(held) and held == {entity.ref for entity in base.entities if entity.role == role}


class Containment(NamedTuple):
    """The parties a part names on a role column that a whole shows are outside it
    (`outside`), and those nothing shows are inside or outside (`unshown`)
    (`parties_outside`)."""

    outside: tuple[str, ...] = ()
    unshown: tuple[str, ...] = ()


def _side_holds(  # noqa: PLR0911 -- one return per way a dataset shows what it holds
    whole: WholeSide, party: str, *, bound_is_exact: bool
) -> bool | None:
    """Whether the dataset `whole` describes holds `party` on its column, `None` where
    nothing shows it (`parties_outside`)."""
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
    """Whether a whole holds each party of `named`, the parties a part binds on one
    role column. `whole` is each dataset the whole reads on that column, and the
    whole holds a party one of them holds. `part_group` is the part's named set on
    the column, and `part_readable` false where it states one this release cannot
    read.

    A dataset binding nothing on the column counts every party its dataset holds
    there, so it holds every party the part names. One binding parties there holds
    those it binds, and of a total it binds, the members Search lists for the group
    naming it on the column (`ResolvedGroup.members`, DAC countries' total). A total
    holding a whole population (`ResolvedGroup.whole_of`) holds every party of its
    classes and no other. It holds the part's party where its ref shows it is of
    one (`party_class`, a country official), and not where its ref shows another.
    It holds a party whose ref shows no class where its classes are every class the
    side publishes (`ResolvedGroup.side_classes`), residuals aside. Where the side
    publishes another class, or Search states no classes for the side but
    residuals, nothing here says which class that party is, so it is unshown. Any
    other party is outside where Search lists the members of the total the dataset
    binds there or reads its group as members, and unshown where the total it binds
    states neither its members nor a whole class. Where the dataset states no group
    there, a party it does not bind is outside where `bound_is_exact` says what it
    binds is all it holds, as for a whole compiled from the part's own dataset, and
    unshown otherwise, since a bound region holds countries no group lists. Where
    its group is not readable, every party it does not bind is unshown.

    A party of the part no dataset of the whole holds is read through the part's
    own group where it is that group's total (the G7's). The whole holds that party
    where it holds every member Search lists for the group, does not where one is
    outside, and nothing shows it does where Search lists no members, or the part's
    group is not readable.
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


def alternative_definitions(block: Mapping[str, object]) -> dict[str, dict[str, JsonValue]]:
    """The identity of each measure a spec block's `resolved.alternative_measures` offers, by spec_id.

    Each is the block's own identity with its measure axes swapped, over the
    same places and years. An entry whose `definition` states no spec_id or
    identity is left out.
    """
    definitions: dict[str, dict[str, JsonValue]] = {}
    for alternative in sequence(mapping(block.get("resolved")).get("alternative_measures")):
        definition = mapping(alternative.get("definition"))
        spec_id = text(definition.get("spec_id"))
        identity_key = identity(definition.get("identity"))
        if spec_id is not None and identity_key is not None:
            definitions[spec_id] = identity_key
    return definitions


# What a whole-population total holds, by flow side and class of party.
_WHOLE_OF_HOLDS: dict[tuple[str, PartyClass], str] = {
    ("origin", "official"): "all official donors",
    ("origin", "private"): "private donors",
    ("destination", "official"): "every recipient country",
    ("destination", "residual"): "aid the source allocates to no single country",
}


def _whole_scope(group: ResolvedGroup) -> str:
    """What `group`'s whole-population total holds, and on the donor side the private
    donors it leaves out when the source publishes some there (`side_classes`). A group
    without `side_classes` says nothing it leaves out, since nothing says what the side
    holds."""
    held = " and ".join(_WHOLE_OF_HOLDS.get((group.role, cls), cls) for cls in group.whole_of)
    if (
        group.role == "origin"
        and "private" in group.side_classes
        and "private" not in group.whole_of
    ):
        return f"{held} (private donors are outside it)"
    return held


def _whole_reading(group: ResolvedGroup, labels: Mapping[str, str]) -> str:
    """The sentence saying `group` is read as the source's total for a whole population."""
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
    """The sentence saying `group` is read as its published total, or `None` when it binds members.

    `labels` maps a ref to its label, so the total party is named as the
    source names it ("Africa, Total") where that differs from the set's
    own name. A group with `whole_of` is read as the source's total for a
    whole population ("Official Donors, Total, the total the source publishes
    for all official donors (private donors are outside it)" where the source
    publishes private donors), or as the sum of such totals when it names no
    single party.
    """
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


def members_reading(group: ResolvedGroup, *, answer: MembersAnswer | None) -> str | None:
    """The sentence saying an answer reads `group` as its members, or `None` when it binds the total.

    `answer` is how the answer reads the members, `None` when the column
    the group sits on is not known. An answer combining the members leaves
    out the residuals Search says the group's total counts beside them
    (`ResolvedGroup.left_out`, "Africa, unallocated by country (DAC)"), named
    as Search names them (`_left_out`). Where Search names none, as for a
    set with no published total, the sentence names none.
    Where Search says the source publishes its own figure for the group
    (`ResolvedGroup.sum_differs`), a second sentence says that figure can
    differ, after every answer's sentence but `EACH`'s, so the residuals' list
    ends with the first.
    """
    if group.reads_total:
        return None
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
    """The clause naming what `group`'s members leave out of its published total,
    empty where Search names nothing left out (`ResolvedGroup.left_out`).

    On the recipient side the residuals are the money the data allocates to no
    single country ("Africa, unallocated by country (DAC)"); on any other side
    they are named as what the group's total counts beside its members.
    """
    if not group.left_out:
        return ""
    what = (
        "what the data allocates to no single country"
        if group.role == "destination"
        else f"what the source's total for {group.label} counts beside them"
    )
    return f" and leaves out {what}: " + "; ".join(group.left_out)


def wire_groups(groups: Sequence[ResolvedGroup]) -> dict[str, dict[str, str]]:
    """`groups` as `resolved.entity_groups` states them, keyed by role column,
    for a resubmit to post beside the identity they stand for (`groups`).

    `total` is not posted. Search recomputes it from what the role binds,
    and a server that predates the field refuses it. `group_id` is posted
    where set: a set the graph holds no node for, read as its members, is
    kept only through it, with the total its dataset publishes for it.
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
    """The envelope's identity document as the JSON object it is; `None` when there is none."""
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


_PARTY_CLASSES: TypeAdapter[tuple[PartyClass, ...]] = TypeAdapter(tuple[PartyClass, ...])


def _party_classes(value: object) -> tuple[PartyClass, ...]:
    """The classes of party `value` lists, none when it lists none.

    Raises:
        pydantic.ValidationError: When it lists a class outside `PartyClass`.
    """
    return _PARTY_CLASSES.validate_python(strings(value))


def text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None
