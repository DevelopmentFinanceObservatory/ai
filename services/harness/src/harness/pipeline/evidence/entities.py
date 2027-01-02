from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Literal

import pyarrow as pa
from common.apis.definition_roles import word_of
from common.reading.lists import joined
from pydantic import ConfigDict, Field, JsonValue, field_validator

from harness.pipeline.surface.frame_columns import columns_on_axes
from harness.pipeline.surface.retrieved import SummedDataset
from harness.plan.model.phrasing import pluralize
from harness.plan.model.requirements import DatasetRequirement, Entity, Unit
from harness.plan.search.breakdowns import BREAKDOWN_CODE_SYSTEMS
from harness.plan.terms.parties import (
    PARTY_ROLES,
    Party,
    across_party,
    flow_side,
    place_qualified_party,
)
from harness.plan.terms.records import (
    BreakdownDimension,
    EvidenceIssue,
    EvidenceIssueCode,
    LeftOut,
    Period,
    ResolvedSourceMention,
    Severity,
    SpecId,
    StrictModel,
)
from harness.plan.terms.workflow import (
    BoundEntity,
    LeftOutNode,
    OpenEntityAxis,
    ResolvedEntity,
    ResolvedGroup,
    SelectedSource,
)


class StatedUnit(Unit):
    """A unit a source states: a `Unit` that also names whose prices deflated a
    constant-price amount (`deflation_basis`), as the frame grammar's converted
    unit does. A requirement is a plain `Unit`, so the planner states no basis
    and a source that states one is read, worded and compared with it intact.

    A source's unit belongs to the platform, which adds members this check
    does not compare, so those are ignored. `deflation_basis` is any string;
    an empty one, or a value that is not a string, reads as none. A basis
    the frame grammar does not name is left out of the wording
    (`describe_unit`), and series stating different known ones merge into a unit that names
    none (`_collapse_bases`).
    `currency`, `prices` and `base_year` are validated strictly."""

    model_config = ConfigDict(extra="ignore")

    deflation_basis: str | None = Field(default=None, exclude_if=lambda basis: basis is None)

    @field_validator("deflation_basis", mode="before")
    @classmethod
    def _empty_basis_is_none(cls, value: object) -> object:
        return value if isinstance(value, str) and value else None


class RetrievalEvidence(StrictModel):
    """The facts known about a retrieval, from whichever side supplied them.

    Discovery supplies the source's own account of itself; the manifest, what
    was retrieved. `rows` and `series` are the manifest's alone. `has_data`
    and `identity` are `None` when the side that supplied the evidence stated
    nothing, which is unverified rather than fine; a manifest always counts
    its rows, so only discovery leaves `has_data` unknown.

    `summed` is the dataset the retrieval added up, from the definition of the
    calculation it read (`RetrievedCalculation.summed`), whose own id is `spec_id`.
    `None` for a stored dataset read as it stands and for any other calculation.

    `stat_vars` is coverage: the dcids of the series the fetched statistics
    actually carried observations for, used only by `series_issues`.

    `series` is the manifest's statistics artifact itself, in
    `data_mcp.frames.series_statistics.SERIES_STATISTICS_ARROW_SCHEMA` plus a
    `series` column, kept as Arrow: a retrieval can carry tens of thousands
    of series, and the checks read them column by column. A row is one series
    under one method, so a series the mint's estimates continue holds two
    rows; `series` names each row's series by its head row's position
    (`data_mcp.frames.series_statistics.series_index`).

    `open_entity_axes` are the axes the source states it left open, discovery's
    alone: a manifest names the entities it returned, and the approved
    source says which of its columns was open. `None` means they were never
    read, which is the state of every manifest and of a source recorded
    without them.

    `groups` are the named sets the source binds (`SelectedSource.groups`),
    `entity_refs` the refs the graph resolved the requirement's unmatched
    names to (`SelectedSource.entity_refs`), and `bound_refs` the refs
    Search bound for each entity row (`SelectedSource.bound_refs`), all discovery's alone: at run time
    the approved source's are read instead, as its open axes are.

    `axis_by_column` is the manifest's alone: each coverage dimension's label
    and the flow axis apis states for it. A source names a flow
    dataset's role columns by flow axis (`origin`), and the series
    statistics name each entity's role by the column the frame carries
    (`financingProvider`), so this is what ties the two together. `None` at
    discovery origin.

    A unit is stated in one of two forms. `unit_ref` and `unit_label` hold a
    unit named by reference (a Data Commons unit dcid such as `CurrencyUSD`)
    and its text. `stated_unit` holds a unit stated field by field, the
    frame grammar's `{currency, prices, base_year, deflation_basis}` object a
    mint serves when its definition binds the unit by request. A manifest reads
    it from the series it returned, with whose prices deflated a constant-price conversion
    (`deflation_basis`), and a discovered source from its definition's
    `facets.unit.request` (`requested_unit`), which states no basis.

    A manifest whose series differ only in stating two or more distinct
    `deflation_basis` values the frame grammar names states one unit and sets
    `mixed_deflation`, which words that different parties' prices deflated
    them. A manifest with no single readable unit leaves `stated_unit` and
    `unit_ref` empty. `unit_disagreement` marks readable units that differ.
    `disagreeing_units` words each readable unit when they differ or when an
    unreadable one stands beside them, so an issue's `found` is `None` only when
    no unit was readable. `unreadable_unit` holds the capped JSON of the first
    unit that could not be read, which also leaves the unit unknown beside
    readable ones. It appears in an issue's `detail` only, and `found` omits it.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    origin: Literal["discovery", "manifest"]
    spec_id: SpecId
    has_data: bool | None
    summed: SummedDataset | None = None
    stat_vars: tuple[str, ...] = ()
    entities: tuple[ResolvedEntity, ...] = ()
    open_entity_axes: tuple[OpenEntityAxis, ...] | None = None
    groups: tuple[ResolvedGroup, ...] = ()
    entity_refs: dict[str, str] = Field(default_factory=dict)
    bound_refs: tuple[BoundEntity, ...] = ()
    axis_by_column: dict[str, str | None] | None = None
    unit_ref: str | None = None
    unit_label: str | None = None
    stated_unit: StatedUnit | None = None
    unreadable_unit: str | None = None
    unit_disagreement: bool = False
    disagreeing_units: tuple[str, ...] = ()
    mixed_deflation: bool = False
    provenance_ref: str | None = None
    provenance_label: str | None = None
    resolved_sources: tuple[ResolvedSourceMention, ...] = ()
    window: Period | None = None
    rows: int | None = None
    series: pa.Table | None = None
    identity: dict[str, JsonValue] | None = None


def entity_matches(entity: Entity, resolved: Sequence[ResolvedEntity]) -> list[ResolvedEntity]:
    wanted = entity.name.casefold()
    return [one for one in resolved if one.label.casefold() == wanted]


def resolve_entity(entity: Entity, resolved: Sequence[ResolvedEntity]) -> ResolvedEntity | None:
    """The one resolved entity whose label answers `entity`, or `None` when none or several do. A
    match whose role column fits the stated role is preferred.
    """
    wanted = entity.name.casefold()
    matches = [one for one in resolved if one.label.casefold() == wanted]
    if len(matches) > 1:
        matches = [one for one in matches if role_fits(entity.role, one.role)]
    return matches[0] if len(matches) == 1 else None


def bound_refs_of(entity: Entity, source: SelectedSource | RetrievalEvidence) -> tuple[str, ...]:
    """The refs Search bound for the entity rows `entity` names, or none when it names no row.

    An entity with a `dcid` names the rows pinning that node first, so two written "Congo" and
    pinned apart each name their own. Otherwise rows whose role fits come before the rest, and among
    each, a match on identity before one on text. A row bound on the other side is still returned
    when none fits, so it is reported against the role asked.
    """
    if pinned := _pinned_refs(entity, source):
        return pinned
    wanted = entity.name.casefold()
    by_identity = [row for row in source.bound_refs if row.identity.casefold() == wanted]
    by_text = [row for row in source.bound_refs if row.text.casefold() == wanted]

    def fitting(rows: list[BoundEntity]) -> list[BoundEntity]:
        return [row for row in rows if row.role is None or role_fits(entity.role, row.role)]

    return _refs_of(fitting(by_identity) or fitting(by_text) or by_identity or by_text)


def _pinned_refs(entity: Entity, source: SelectedSource | RetrievalEvidence) -> tuple[str, ...]:
    if entity.dcid is None:
        return ()
    return _refs_of([row for row in source.bound_refs if row.identity == entity.dcid])


def _refs_of(rows: Sequence[BoundEntity]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ref for row in rows for ref in row.refs))


def resolve_bound(
    entity: Entity, source: SelectedSource | RetrievalEvidence
) -> ResolvedEntity | None:
    return _one_by_ref(entity, source.entities, bound_refs_of(entity, source))


def resolve_name(
    entity: Entity, source: SelectedSource | RetrievalEvidence
) -> ResolvedEntity | None:
    """The one entity of `source` that `entity` names, or `None`.

    The refs Search bound answer first, so "G7" names the total labelled "Group of Seven". Then its
    label does, then the refs the graph resolved the name to, so "United States" names "United
    States of America". An entity with a `dcid` names the one its pinned rows or the `dcid` itself
    name, and no other.
    """
    if entity.dcid is not None:
        refs = _pinned_refs(entity, source) or (entity.dcid,)
        return _one_by_ref(entity, source.entities, refs)
    bound = bound_refs_of(entity, source)
    resolved = _one_by_ref(entity, source.entities, bound) or resolve_entity(
        entity, source.entities
    )
    if resolved is not None or bound:
        return resolved
    name = entity.name.casefold()
    refs = (source.entity_refs[name],) if name in source.entity_refs else ()
    return _one_by_ref(entity, source.entities, refs)


def _one_by_ref(
    entity: Entity, resolved: Sequence[ResolvedEntity], refs: Sequence[str]
) -> ResolvedEntity | None:
    matches = [one for one in resolved if one.ref in refs]
    if len(matches) > 1:
        matches = [one for one in matches if role_fits(entity.role, one.role)]
    return matches[0] if len(matches) == 1 else None


def resolve_group(
    entity: Entity, source: SelectedSource | RetrievalEvidence
) -> ResolvedGroup | None:
    """The one named set of `source` that `entity` names, or `None` when none or several do.

    The refs Search bound for its rows decide, however Search labels the set. An entity without a
    row is matched by label, as in a source stored without rows. A stated role has to fit the set's
    role column, so "G7" as a recipient is not the G7 whose members give.
    """
    bound = bound_refs_of(entity, source)
    matches = [
        group
        for group in source.groups
        if role_fits(entity.role, group.role)
        and (
            _binds_group(bound, group, source)
            if bound
            else group.label.casefold() == entity.name.casefold()
        )
    ]
    return matches[0] if len(matches) == 1 else None


def _binds_group(
    bound: tuple[str, ...], group: ResolvedGroup, source: SelectedSource | RetrievalEvidence
) -> bool:
    """Whether the refs `bound` for one entity are `group`: its ref, total or registry id, or
    exactly the parties `source` binds on its role column.

    Those parties may come after one leading ref, since the row of a set read as its members starts
    with the set's ref or a total the set may not state. A set read as its published total binds
    that total alone, so other parties on the column belong to a set beside it.
    """
    if {group.ref, group.total, group.group_id} & set(bound):
        return True
    if group.total is not None:
        return False
    parties = {one.ref for one in held_as(group, source)}
    return bool(parties) and parties in (set(bound), set(bound[1:]))


def held_as(
    group: ResolvedGroup, source: SelectedSource | RetrievalEvidence
) -> tuple[ResolvedEntity, ...]:
    others = {
        one.total for one in source.groups if one.role == group.role and one.total != group.total
    }
    return tuple(one for one in parties_on(source, group.role) if one.ref not in others)


def named_members(
    entity: Entity, source: SelectedSource | RetrievalEvidence
) -> tuple[ResolvedEntity, ...]:
    """The entities of `source` that `entity` names, empty when it names none. A named set names
    every entity on its role column but another set's total. Compare the result by `ref`, since
    labels differ.
    """
    group = resolve_group(entity, source)
    if group is not None:
        return held_as(group, source)
    resolved = resolve_name(entity, source)
    return () if resolved is None else (resolved,)


def own_parties(
    entity: Entity, source: SelectedSource | RetrievalEvidence
) -> tuple[ResolvedEntity, ...]:
    """The parties of `source` that `entity` alone names, whoever else is on their column.

    A set read as its published total is that one party, at the total's node or, on a copy of a
    dataset, the set's. A set read as its members is the parties the source states as its members.
    """
    group = resolve_group(entity, source)
    if group is None:
        return named_members(entity, source)
    held = parties_on(source, group.role)
    if group.total is not None:
        keys = {group.ref, group.total, group.group_id}
        if total := tuple(one for one in held if one.ref in keys):
            return total
    return tuple(one for one in held if one.ref in group.members)


def parties_on(
    source: SelectedSource | RetrievalEvidence, column: str
) -> tuple[ResolvedEntity, ...]:
    return tuple(one for one in source.entities if one.role == column)


def left_out_node(left_out: LeftOut, source: SelectedSource) -> LeftOutNode | None:
    """The graph node of a member a sum over `source` leaves out or a filter keeps, or `None`.

    It is `None` where the source has several nodes for the name and `left_out` states no `dcid`,
    since only the user settles which it means, and for a group read by its members, which has no
    ref in the source.
    """
    held = [
        node
        for node in source.left_out_nodes
        if (node.name, node.role) == (left_out.name, left_out.role)
        and (left_out.dcid is None or left_out.dcid == node.ref)
    ]
    if held:
        return held[0] if len(held) == 1 else None
    role = next((role for role in PARTY_ROLES if role == left_out.role), None)
    entity = Entity(name=left_out.name, role=role, dcid=left_out.dcid)
    sector = left_out.role == BreakdownDimension.SECTOR
    if sector or resolve_group(entity, source) is not None:
        return None
    party = resolve_name(entity, source)
    if party is None:
        return None
    return LeftOutNode(name=left_out.name, role=left_out.role, ref=party.ref)


def left_out_codes(source: SelectedSource, left_out: Iterable[LeftOut]) -> tuple[str, ...]:
    dimensions = {dimension.value for dimension in BREAKDOWN_CODE_SYSTEMS}
    return tuple(
        ref
        for one in left_out
        if one.role in dimensions
        and (node := left_out_node(one, source)) is not None
        and (ref := node.ref) is not None
    )


def named_by_column(
    requirement: DatasetRequirement, source: SelectedSource | RetrievalEvidence
) -> dict[str, frozenset[str]]:
    """The refs `requirement`'s entities name on each role column of `source`. On a column absent
    here the requirement names nobody, so no filter keeping named parties could narrow it.
    """
    named: dict[str, set[str]] = {}
    for entity in requirement.entities:
        for member in own_parties(entity, source):
            named.setdefault(member.role, set()).add(member.ref)
    return {column: frozenset(refs) for column, refs in named.items()}


def binds_unnamed(
    source: SelectedSource | RetrievalEvidence,
    column: str,
    named: Mapping[str, Collection[str]],
) -> bool:
    held = named.get(column, ())
    return any(entity.role == column and entity.ref not in held for entity in source.entities)


def named_on_open_axes(
    requirement: DatasetRequirement, source: SelectedSource | RetrievalEvidence
) -> tuple[Entity, ...]:
    """The entities `requirement` names on a side of a flow `source` leaves open, that `source` does
    not resolve.

    An open side binds no party, and the run-time check resolves each name through the approved
    source, so it could never find these.
    """
    open_sides = {flow_side(axis.column) for axis in source.open_entity_axes or ()}
    return tuple(
        entity
        for entity in requirement.entities
        if entity.role is not None
        and (side := flow_side(entity.role)) is not None
        and side in open_sides
        and not named_members(entity, source)
    )


def role_fits(role: str | None, column: str) -> bool:
    if role is None or role.casefold() == column.casefold():
        return True
    side = flow_side(role)
    return side is not None and flow_side(column) == side


def coverage_severity(requirement: DatasetRequirement) -> Severity:
    return Severity.ERROR if requirement.coverage.on_missing == "fail" else Severity.WARNING


_PLACE_COLUMN = "observationAbout"
# One member is an entity, and there is nothing to rank or total.
_POPULATION_MINIMUM = 2


def _roles_conflict(phrase: str, column: str) -> bool:
    """Whether `phrase` and `column` name opposite sides of the flow. A word the lexicon does not
    know conflicts with nothing.
    """
    phrase_side, column_side = flow_side(phrase), flow_side(column)
    return phrase_side is not None and column_side is not None and phrase_side != column_side


def open_axes_for(
    across: Sequence[str], open_entity_axes: Sequence[OpenEntityAxis] | None
) -> tuple[OpenEntityAxis, ...] | str:
    """The open entity axis each `across` word covers, in `across` order, or the reason no such set
    exists, as a sentence a finding can use.

    A word narrower than a party, such as "African country", covers none, since an open axis ranks
    every member. Every covered axis needs at least two members by the source's count, so an
    uncounted axis is no population.

    Every other open axis needs exactly one member, or each row would repeat once per member of a
    party the requirement does not state.
    """
    parties: list[Party] = []
    for word in across:
        party = across_party(word)
        if party is None:
            return _not_a_party_reason(word)
        parties.append(party)
    if open_entity_axes is None:
        return (
            "the source was recorded without the axes it leaves open, so whether it holds "
            f"every {_quoted(across)} is unknown; discover the source again"
        )
    covered: dict[str, OpenEntityAxis] = {}
    for word, party in zip(across, parties, strict=True):
        if party == "place":
            continue
        matching = [axis for axis in open_entity_axes if _axis_party(axis.column) == party]
        if len(matching) != 1:
            return _off_party_reason(word, party, open_entity_axes)
        covered[word] = matching[0]
    for word, party in zip(across, parties, strict=True):
        if party == "place":
            place = _place_axis(word, open_entity_axes, taken=covered.values())
            if isinstance(place, str):
                return place
            covered[word] = place
    axes = tuple(covered[word] for word in across)
    return _no_population_reason(across, axes, open_entity_axes) or axes


def _place_axis(
    word: str, open_entity_axes: Sequence[OpenEntityAxis], *, taken: Iterable[OpenEntityAxis]
) -> OpenEntityAxis | str:
    """The open axis the place `word` covers, or why no one axis is it.

    `observationAbout` comes first. Without it the word names the one flow axis open over several
    members that no other word covers, as IDS has its debtors on `destination`. That axis keeps its
    flow role and every member, so a CRS donor axis covered by "country" includes agencies and the
    data's residuals. Group totals are left out.
    """
    if not open_entity_axes:
        return f"the source leaves no axis open, so it holds no population of every {word!r}"
    place = next((axis for axis in open_entity_axes if _axis_party(axis.column) == "place"), None)
    if place is not None and place.member_count != 1:
        return place
    taken_columns = {axis.column for axis in taken}
    flows = [
        axis
        for axis in open_entity_axes
        if axis.member_count != 1
        and axis.column not in taken_columns
        and _axis_party(axis.column) is not None
    ]
    if len(flows) == 1:
        return flows[0]
    columns = ", ".join(repr(axis.column) for axis in open_entity_axes)
    if flows:
        return (
            f"the source leaves {columns} open, each over several members, so {word!r} could "
            "be any of them; state each party the requirement covers in `across`, such as "
            "'donor' and 'recipient'"
        )
    # A place axis of one place is returned, so the population check says why it is none.
    if place is not None:
        return place
    return (
        f"the source leaves {columns} open, and none of them holds several places a "
        f"requirement over every {word!r} could cover"
    )


def _no_population_reason(
    across: Sequence[str],
    axes: Sequence[OpenEntityAxis],
    open_entity_axes: Sequence[OpenEntityAxis],
) -> str | None:
    covered = {axis.column for axis in axes}
    if extra := [
        axis for axis in open_entity_axes if axis.column not in covered and axis.member_count != 1
    ]:
        columns = ", ".join(repr(axis.column) for axis in extra)
        return (
            f"the source also leaves {columns} open over several members, a party `across` "
            f"does not state; add its party word to `across` to cover every member of it too, "
            f"or name the members the answer needs in `entities`, so each {_quoted(across)} is "
            "not repeated once per member of it"
        )
    for word, axis in zip(across, axes, strict=True):
        if axis.member_count is None:
            return (
                f"the source does not count the members of its open axis {axis.column!r}, so "
                f"it cannot be shown to hold every {word!r}; name the entities the answer needs "
                "in `entities` instead of stating that party in `across`"
            )
        if axis.member_count < _POPULATION_MINIMUM:
            return (
                f"the source holds {axis.member_count} "
                f"member{'' if axis.member_count == 1 else 's'} on its open axis "
                f"{axis.column!r}, which is no population of every {word!r}; name the entities "
                "the answer needs in `entities` instead of stating that party in `across`"
            )
    return None


def _quoted(across: Sequence[str]) -> str:
    return joined([repr(word) for word in across], oxford=False)


def _axis_party(column: str) -> Party | None:
    return flow_side(column) or ("place" if column == _PLACE_COLUMN else None)


def _not_a_party_reason(across: str) -> str:
    party_word = place_qualified_party(across)
    if party_word is not None:
        return (
            f"{across!r} narrows a party to its countries, and a source's open axis holds every "
            f"{party_word}, agencies included; state `across` as {pluralize(party_word)!r} to "
            "open that whole side, then add a direct `{kind:place_level, role:<party>, "
            "level:Country, strict:true}` filter bound to that role and redirect the calculation "
            "through that filter, or name the countries in `entities`"
        )
    return (
        f"{across!r} is not a party a source's open axis holds: an open axis ranks every "
        "member it holds, and each `across` word states that whole party, such as "
        "'donor', 'recipient' or 'country'; a narrower population (a region, an income "
        "group, a donor type) needs its members named in `entities`, or a filter the plan "
        "can express"
    )


def _off_party_reason(across: str, party: Party, open_entity_axes: Sequence[OpenEntityAxis]) -> str:
    if not open_entity_axes:
        return f"the source leaves no axis open, so it holds no population of every {across!r}"
    if len(open_entity_axes) > 1:
        columns = ", ".join(repr(axis.column) for axis in open_entity_axes)
        return (
            f"the source leaves {columns} open, and exactly one of them has to hold the "
            f"{party} side of the flow {across!r} names"
        )
    column = open_entity_axes[0].column
    column_party = _axis_party(column)
    if column_party is None:
        return (
            f"the source's one open axis, {column!r}, is a column no party word names, so it "
            f"cannot be read as holding every {across!r}"
        )
    if column_party == "place":
        return (
            f"{across!r} names the {party} side of a flow, and the source's one open axis, "
            f"{column!r}, is no side of a flow; state `across` as the place noun, such as "
            "'country'"
        )
    return (
        f"{across!r} names the other side of the flow from the source's one open axis, {column!r}"
    )


def _resolved_by_ref(
    entity: Entity, evidence: RetrievalEvidence, approved: SelectedSource | None
) -> ResolvedEntity | None:
    """A manifest names only refs, so at run time the approved source resolves the name and the
    retrieval has to have that ref.
    """
    if evidence.origin == "discovery":
        return resolve_name(entity, evidence)
    resolved = resolve_name(entity, approved) if approved is not None else None
    if resolved is None or all(one.ref != resolved.ref for one in evidence.entities):
        return None
    return resolved


def _resolved_by_bound(
    entity: Entity, evidence: RetrievalEvidence, approved: SelectedSource | None
) -> ResolvedEntity | None:
    if evidence.origin == "discovery":
        return resolve_bound(entity, evidence)
    return resolve_bound(entity, approved) if approved is not None else None


def _named_group(
    entity: Entity, evidence: RetrievalEvidence, approved: SelectedSource | None
) -> ResolvedGroup | None:
    """A manifest states no named sets and no bound rows, so at run time the approved source's
    answer.
    """
    if evidence.origin == "discovery":
        return resolve_group(entity, evidence)
    return resolve_group(entity, approved) if approved is not None else None


def _group_present(
    entity: Entity,
    evidence: RetrievalEvidence,
    approved: SelectedSource | None,
    group: ResolvedGroup,
) -> bool:
    """Whether the retrieval has `group`, the set `entity` names, as its members or its published
    total.

    At run time the retrieval needs one of the set's parties, since a party beside the set is no
    proof of it, or the set's ref or published total. A `/v2` definition binds the total, while an
    approved source in a stored conversation may state the set's node on the column, or no entity
    there at all.
    """
    if evidence.origin == "discovery":
        return True
    assert approved is not None  # `_named_group` finds no set without it at run time
    refs = {one.ref for one in own_parties(entity, approved)}
    refs.update(ref for ref in (group.ref, group.total) if ref is not None)
    return any(one.ref in refs for one in evidence.entities)


def _group_reading_issues(
    requirement: DatasetRequirement, entity: Entity, group: ResolvedGroup
) -> list[EvidenceIssue]:
    """The issues with how the source binds `group`. An entity with `members` set asks for each
    member, so a set bound as its total, or as the totals of a whole population, does not answer
    it.
    """
    if not entity.members or not group.reads_total:
        return []
    bound = (
        f"set's published total, {group.total!r}"
        if group.total is not None
        else f"published totals of {group.label!r}"
    )
    return [
        EvidenceIssue(
            code=EvidenceIssueCode.GROUP_READ_AS_TOTAL,
            severity=Severity.ERROR,
            requirement_id=requirement.id,
            detail=(
                f"{entity.name!r} is asked for member by member, but the source binds the "
                f"{bound}, and no member"
            ),
            found=group.total if group.total is not None else group.label,
            required=entity.name,
        )
    ]


def _search_bound(
    entity: Entity, evidence: RetrievalEvidence, approved: SelectedSource | None
) -> tuple[str, ...]:
    if evidence.origin == "discovery":
        return bound_refs_of(entity, evidence)
    return bound_refs_of(entity, approved) if approved is not None else ()


def _read_as_one_issue(
    requirement: DatasetRequirement, entity: Entity, resolved: ResolvedEntity
) -> EvidenceIssue:
    """The `group_read_as_entity` error for `entity`, asked for member by member, which the source
    binds as the one entity `resolved`.

    Call it only where Search bound at most one ref for the name. A row of several refs is a set
    read as its members, however many have data.
    """
    return EvidenceIssue(
        code=EvidenceIssueCode.GROUP_READ_AS_ENTITY,
        severity=Severity.ERROR,
        requirement_id=requirement.id,
        detail=(
            f"{entity.name!r} is asked for member by member, but the source binds it as "
            f"one entity, {resolved.label!r} ({resolved.ref}), and no member"
        ),
        found=resolved.ref,
        required=entity.name,
    )


def entity_issues(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    approved: SelectedSource | None = None,
) -> list[EvidenceIssue]:
    issues = _named_entity_issues(requirement, evidence, approved) if requirement.entities else []
    if requirement.across:
        issues.extend(_open_axis_issues(requirement, requirement.across, evidence, approved))
    else:
        issues.extend(_unstated_place_issues(requirement, evidence, approved))
    return issues


def opens_place_axis(open_entity_axes: Sequence[OpenEntityAxis] | None) -> bool:
    """Whether a source leaves its place axis open over more than one place. Such a retrieval has
    places at every level, so a rank, a total or a share over it keeps one level first. An
    uncounted axis may have every place.
    """
    return any(
        _axis_party(axis.column) == "place" and axis.member_count != 1
        for axis in open_entity_axes or ()
    )


def _unstated_place_issues(
    requirement: DatasetRequirement, evidence: RetrievalEvidence, approved: SelectedSource | None
) -> list[EvidenceIssue]:
    """An issue where a source opens its place axis under a requirement with no `across`, which is
    what the plan's level rule, the compiler's `place_types` request and the card read.
    """
    open_entity_axes = (
        approved.open_entity_axes if approved is not None else evidence.open_entity_axes
    )
    if not opens_place_axis(open_entity_axes):
        return []
    return [
        EvidenceIssue(
            code=EvidenceIssueCode.OPEN_AXIS_UNRESOLVED,
            severity=Severity.ERROR,
            requirement_id=requirement.id,
            detail=(
                f"source {evidence.spec_id} leaves its place axis {_PLACE_COLUMN!r} open, so "
                "its retrieval holds every place with data at every level, and the requirement "
                "states no `across`; state the place party, such as 'country', so the plan keeps "
                "one level before a rank or a total, or name the places in `entities`"
            ),
            found=[axis.column for axis in open_entity_axes or ()],
        )
    ]


def _open_axis_issues(
    requirement: DatasetRequirement,
    across: Sequence[str],
    evidence: RetrievalEvidence,
    approved: SelectedSource | None,
) -> list[EvidenceIssue]:
    """Whether the source has every member of each population `across` names.

    A manifest states no open axes, so at run time the approved source's answer `across`, and the
    retrieval needs at least two entities on each covered axis, or two members added up where a sum
    leaves the axis out.

    The axis's `member_count` is not compared, since it counts members with data in the years the
    source was resolved for, which an amended or rolled period no longer matches.
    """
    open_entity_axes = (
        approved.open_entity_axes if approved is not None else evidence.open_entity_axes
    )
    axes = open_axes_for(across, open_entity_axes)
    if isinstance(axes, str):
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.OPEN_AXIS_UNRESOLVED,
                severity=Severity.ERROR,
                requirement_id=requirement.id,
                detail=axes,
                found=[one.column for one in open_entity_axes or ()],
                required=list(across),
            )
        ]
    if evidence.origin == "discovery":
        return []
    issues: list[EvidenceIssue] = []
    for word, axis in zip(across, axes, strict=True):
        if (count := _added_up_count(axis, evidence, approved)) is not None:
            if count < _POPULATION_MINIMUM:
                issues.append(
                    EvidenceIssue(
                        code=EvidenceIssueCode.OPEN_AXIS_UNRESOLVED,
                        severity=Severity.ERROR,
                        requirement_id=requirement.id,
                        detail=(
                            f"the retrieval adds up {count} on the {axis.column!r} axis, which "
                            f"the plan was approved to read as every {word!r}; a population "
                            f"holds at least {_POPULATION_MINIMUM}"
                        ),
                        found=count,
                        required=word,
                    )
                )
            continue
        column = _retrieved_column(axis.column, evidence)
        found = sorted({one.ref for one in evidence.entities if one.role == column})
        if len(found) >= _POPULATION_MINIMUM:
            continue
        held = (
            "no entity" if not found else f"{len(found)} entit{'y' if len(found) == 1 else 'ies'}"
        )
        where = f"under the {column!r} column" if column else f"on the {axis.column!r} axis"
        issues.append(
            EvidenceIssue(
                code=EvidenceIssueCode.OPEN_AXIS_UNRESOLVED,
                severity=Severity.ERROR,
                requirement_id=requirement.id,
                detail=(
                    f"the retrieval holds {held} {where}, which the plan was approved to read "
                    f"as every {word!r}; a population holds at least {_POPULATION_MINIMUM}"
                ),
                found=found,
                required=word,
            )
        )
    return issues


def _added_up_count(
    axis: OpenEntityAxis, evidence: RetrievalEvidence, approved: SelectedSource | None
) -> int | None:
    """How many members of `axis` a sum of the `approved` dataset adds up, or `None` where the
    retrieval is no such sum or keeps the axis apart. A sum that states no count falls back to
    the count its dataset was approved with.
    """
    summed, word = evidence.summed, word_of(axis.column)
    if (
        summed is None
        or approved is None
        or summed.spec_id != approved.spec_id
        or word in summed.by
    ):
        return None
    return summed.added_up.get(word, axis.member_count)


def _retrieved_column(column: str, evidence: RetrievalEvidence) -> str | None:
    """The role column of the retrieval for the approved source's open `column`, or `None`. A flow
    axis (`origin`) may be under another name (`financingProvider`), found by the rule the
    executor binds a step's columns with.
    """
    if any(entity.role == column for entity in evidence.entities):
        return column
    axes = evidence.axis_by_column or {}
    return columns_on_axes(axes, axes.keys()).get(column)


def _named_entity_issues(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    approved: SelectedSource | None,
) -> list[EvidenceIssue]:
    """Whether the source resolves each entity `requirement` names, under the role it asks for.

    An entity asking for its members that is met as one entity is `group_read_as_entity` where
    Search bound at most one ref for it. World read member by member binds `Earth` alone, so a
    reader would take the world for its members.
    """
    if not evidence.entities:
        unbound = named_on_open_axes(requirement, evidence)
        unverified = [entity for entity in requirement.entities if entity not in unbound]
        issues = [_unbound_issue(requirement, entity, evidence) for entity in unbound]
        if unverified:
            issues.append(
                EvidenceIssue(
                    code=EvidenceIssueCode.ENTITY_UNVERIFIED,
                    severity=coverage_severity(requirement),
                    requirement_id=requirement.id,
                    detail="the source resolves no entities, so none of the required ones can be confirmed",
                    required=[entity.name for entity in unverified],
                )
            )
        return issues
    issues, missing = _entity_findings(requirement, evidence, approved)
    return [*issues, *(issue for _, issue in missing)]


def _unbound_issue(
    requirement: DatasetRequirement, entity: Entity, evidence: RetrievalEvidence
) -> EvidenceIssue:
    columns = sorted(
        axis.column
        for axis in evidence.open_entity_axes or ()
        if flow_side(axis.column) == flow_side(entity.role or "")
    )
    return EvidenceIssue(
        code=EvidenceIssueCode.ENTITY_MISSING,
        severity=Severity.ERROR,
        requirement_id=requirement.id,
        detail=(
            f"source {evidence.spec_id} leaves {', '.join(map(repr, columns))} open and binds no "
            f"entity named {entity.name!r}, so the run cannot find it; a source found with "
            "the name bound serves it"
        ),
        found=columns,
        required=entity.name,
    )


def _entity_findings(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    approved: SelectedSource | None,
) -> tuple[list[EvidenceIssue], list[tuple[ResolvedEntity | None, EvidenceIssue]]]:
    """The findings on the entities a source meets, and for each entity it misses the approved
    source's entity for it, or `None`, with its finding.

    A missing name is `entity_no_series` where the approved source resolved it, since the name is
    right and the retrieval has no series for it. Any other is `entity_missing`.
    """
    labels = [entity.label for entity in evidence.entities]
    issues: list[EvidenceIssue] = []
    missing: list[Entity] = []
    for entity in requirement.entities:
        group = _named_group(entity, evidence, approved)
        if group is not None and _group_present(entity, evidence, approved, group):
            issues.extend(_group_reading_issues(requirement, entity, group))
            continue
        rows = _search_bound(entity, evidence, approved) if entity.members else ()
        if (bound := _resolved_by_bound(entity, evidence, approved)) is not None:
            if evidence.origin == "discovery":
                issues.extend(_role_issues(requirement, entity, bound))
            elif all(one.ref != bound.ref for one in evidence.entities):
                missing.append(entity)
                continue
            if entity.members and len(rows) <= 1:
                issues.append(_read_as_one_issue(requirement, entity, bound))
            continue
        matches = entity_matches(entity, evidence.entities)
        if not matches:
            if (by_ref := _resolved_by_ref(entity, evidence, approved)) is not None:
                if evidence.origin == "discovery":
                    issues.extend(_role_issues(requirement, entity, by_ref))
                if entity.members and len(rows) <= 1:
                    issues.append(_read_as_one_issue(requirement, entity, by_ref))
                continue
            missing.append(entity)
            continue
        resolved = resolve_entity(entity, evidence.entities)
        if resolved is None:
            columns = sorted({one.role for one in matches})
            issues.append(
                EvidenceIssue(
                    code=EvidenceIssueCode.ENTITY_ROLE_AMBIGUOUS,
                    severity=Severity.ERROR,
                    requirement_id=requirement.id,
                    detail=(
                        f"{entity.name!r} resolves under more than one role ({', '.join(columns)}); "
                        + (
                            f"none matches the requirement's stated role {entity.role!r}"
                            if entity.role is not None
                            else "the requirement states no role to tell them apart"
                        )
                    ),
                    found=columns,
                    required=entity.role,
                )
            )
            continue
        issues.extend(_role_issues(requirement, entity, resolved))
        if entity.members and len(rows) <= 1:
            issues.append(_read_as_one_issue(requirement, entity, resolved))
    present = [entity for entity in requirement.entities if entity not in missing]
    gaps: list[tuple[ResolvedEntity | None, EvidenceIssue]] = []
    for entity in missing:
        resolved = None
        if approved is not None and (resolved := resolve_name(entity, approved)) is not None:
            code = EvidenceIssueCode.ENTITY_NO_SERIES
            severity = _left_out_severity(requirement, resolved, present, approved)
            detail = f"the retrieval holds no series for {entity.name!r}" + (
                ", so it is left out" if severity is Severity.WARNING else ""
            )
        else:
            code, severity = EvidenceIssueCode.ENTITY_MISSING, Severity.ERROR
            detail = f"the source resolves no entity named {entity.name!r}"
        gaps.append(
            (
                resolved,
                EvidenceIssue(
                    code=code,
                    severity=severity,
                    requirement_id=requirement.id,
                    detail=detail,
                    found=labels,
                    required=entity.name,
                ),
            )
        )
    return issues, gaps


def _left_out_severity(
    requirement: DatasetRequirement,
    resolved: ResolvedEntity,
    present: Sequence[Entity],
    approved: SelectedSource,
) -> Severity:
    """How a run-time retrieval with no series for `resolved` bears on `requirement`.

    It is a `WARNING` when `requirement` only reports gaps and another entity it names is `present`
    on the same column. Otherwise it is an `ERROR`, since a column with no named entity left has
    nothing to answer for.
    """
    if requirement.coverage.on_missing == "fail":
        return Severity.ERROR
    if any(_approved_column(other, approved) == resolved.role for other in present):
        return Severity.WARNING
    return Severity.ERROR


def _approved_column(entity: Entity, approved: SelectedSource) -> str | None:
    if (resolved := resolve_name(entity, approved)) is not None:
        return resolved.role
    group = resolve_group(entity, approved)
    return group.role if group is not None else None


def left_out_entities(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    approved: SelectedSource,
) -> dict[ResolvedEntity, EvidenceIssue]:
    """Each entity a run-time check of `evidence` left out, with its `entity_no_series` warning. Two
    entities written alike each have their finding.
    """
    if not requirement.entities or not evidence.entities:
        return {}
    _, missing = _entity_findings(requirement, evidence, approved)
    return {
        resolved: issue
        for resolved, issue in missing
        if resolved is not None and issue.severity is Severity.WARNING
    }


def _role_issues(
    requirement: DatasetRequirement, entity: Entity, resolved: ResolvedEntity
) -> list[EvidenceIssue]:
    """Whether the role column `entity` resolved under answers the role it asked for.

    It compares sides of the flow, so `debtor` against a `recipient` column is the same party. A
    phrase or a column the lexicon cannot place is unverified.
    """
    if entity.role is None or entity.role.casefold() == resolved.role.casefold():
        return []
    if _roles_conflict(entity.role, resolved.role):
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.ENTITY_ROLE_MISMATCH,
                severity=Severity.ERROR,
                requirement_id=requirement.id,
                detail=(
                    f"{entity.name!r} is asked for as {entity.role!r} but resolves under the "
                    f"{resolved.role!r} column, the other side of the flow"
                ),
                found=resolved.role,
                required=entity.role,
            )
        ]
    unplaced = [word for word in (entity.role, resolved.role) if flow_side(word) is None]
    if unplaced:
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.ENTITY_ROLE_UNVERIFIED,
                severity=Severity.WARNING,
                requirement_id=requirement.id,
                detail=(
                    f"{entity.name!r} is asked for as {entity.role!r} and resolves under the "
                    f"{resolved.role!r} column; the check cannot place "
                    f"{' or '.join(repr(word) for word in unplaced)} on either side of the "
                    "flow, so the column cannot be confirmed to answer the phrase"
                ),
                found=resolved.role,
                required=entity.role,
            )
        ]
    return []
