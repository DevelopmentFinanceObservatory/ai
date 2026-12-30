"""The compiled workflow: exactly what runs once a plan is approved.

`harness.pipeline.compilation.compile` builds one from a `Translation`. Each `WorkflowStep` names
its tool, the literal arguments the compiler wrote, and the `Binding`s that
take an earlier step's output where a value exists only once the plan runs --
a frame reference, above all. `Workflow.sources` records what discovery
selected for each retrieval, `evidence_bindings` which step's result is the
evidence for which requirement, so the executor knows where to check, and
`warnings` the caveats the compiler found and let through.

This is a record, not a program: the executor reads it in order and resolves
each binding from the results it has. Everything in it is hashed into the
plan's revision, so approving a plan approves these exact calls and caveats.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated, Literal

from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET
from dfo_analysis_engine.vocabulary.place_type import PartyClass
from pydantic import Field, JsonValue, model_validator

from harness.plan.terms.records import (
    EvidenceIssue,
    Identifier,
    Period,
    ResolvedSourceMention,
    SpecId,
    StatVarReading,
    StrictModel,
    TitlelessEnum,
)


class ArtifactKind(TitlelessEnum):
    """A kind of value that passes between steps."""

    SPEC_ID = "spec_id"
    FRAME_REF = "frame_ref"


class ToolId(StrictModel):
    """A tool, by the server that serves it and its name there."""

    server: Literal["data-mcp", "analysis-mcp"]
    name: str = Field(min_length=1)


class Binding(StrictModel):
    """Take an earlier step's output as this argument's value at run time."""

    from_step: Identifier
    output: ArtifactKind


class ResolvedEntity(StrictModel):
    """An entity as the selected source resolved it.

    `role` is the source's role column for this entity and `ref` its value
    there, which is what a tool's entity binding takes. `label` is the name
    the source gives it, which is what a requirement's `Entity.name` is
    matched against. A name that resolves under several role columns is
    told apart by `role` alone.
    """

    role: str = Field(min_length=1)
    ref: str = Field(min_length=1)
    label: str = Field(min_length=1)


class LeftOutNode(StrictModel):
    """The graph node of a member a sum leaves out, `name` on the side `role`
    (`harness.plan.terms.records.LeftOut`).

    `ref` is `None` where the graph ties the name to no one node, and `near` then lists the
    names it holds that are close. A `group` stands for its current `members`, empty where
    the graph lists none. `label` is the graph's own name for the node, held where `name`
    stands for several nodes.
    """

    name: str
    role: str
    ref: str | None = None
    group: bool = False
    members: tuple[str, ...] = ()
    near: tuple[str, ...] = ()
    label: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda label: label is None
    )

    @property
    def parties(self) -> frozenset[str]:
        """The node and, for a group, its members."""
        return frozenset({*self.members, *([] if self.ref is None else [self.ref])})


def nodes_held(*held: Iterable[LeftOutNode]) -> tuple[LeftOutNode, ...]:
    """The nodes of each of `held`, one for each node a name has, the later where two have
    it. One with no ref stands only for a name with no other."""
    nodes = {(node.name, node.role, node.ref): node for each in held for node in each}
    settled = {(name, role) for name, role, ref in nodes if ref is not None}
    return tuple(
        node
        for (name, role, ref), node in nodes.items()
        if ref is not None or (name, role) not in settled
    )


class ResolvedGroup(StrictModel):
    """A named set a source binds on one role column, read whole or as its members.

    `search` names the set it bound, keyed by the role column it fills
    (`resolved.entity_groups`). `label` is the set's name, and `ref` its own
    graph node, `None` when the graph holds none (a resolver group such as
    "G7"). `group_id` is the membership registry's id for a set the graph holds
    no node for ("groups/OECD.DAC.Region.Asia"), `None` when `ref` is set or
    the set is no registry group; a resubmit posts it so Search restores the
    set and the total its dataset publishes for it (`harness.plan.search.groups.wire_groups`).
    `total` is the party the dataset publishes as the set's own total
    (`GroupOfSeven`, `DACAfrica`) when the role binds that one party; `None`
    when the role binds the set's members, one entity each. `whole_of` names
    the classes of party (`dfo_analysis_engine.vocabulary.place_type.PartyClass`) the bound total holds
    in full, or all the totals of a union read as one population ("all donors
    including private"), whose `total` is `None`; empty for any other set.
    `side_classes` names the classes of party, totals aside, the source publishes
    on the side such a set is read on, so a reading can say what the population
    leaves out; empty for any other set and on a search answer without it.
    `members` are the parties of the set, as the source states them: each party the
    role binds for a set read as its members, and for a bound total the parties it
    holds where Search lists them (DAC countries' total lists the DAC members), empty
    where it lists none.
    `outside` and `inside` are on stored plans alone: the places a bound total does not
    hold and holds, of those the plan's other sources name. Nothing fills or reads them,
    and they stay declared so that such a plan loads and keeps its revision.
    For a set read as its members, `left_out` labels the residuals the set's
    published total counts that the members leave out ("Africa, unallocated
    by country (DAC)"). It is empty where Search names none, as for a set whose
    members leave nothing out of its total and for one with no published total.
    `sum_differs` says the source publishes its own figure for the set, which
    can differ from the members' sum, and is false where Search does not say
    so. `holds_multilaterals` says, for a donor set read
    as a published total or a whole population, whether that population holds a
    multilateral organisation; `None` where Search states nothing.
    A requirement's `Entity` names the set when the refs Search bound for its
    rows are the set (its ref, total or registry id, or exactly the parties
    its role column binds), or, where Search bound it no row, when its name
    is the label, case-folded. On the set's side of the flow it is met by the
    source under either reading (`harness.pipeline.evidence.entities.resolve_group`), except
    that one asking for the members is not met by the total.
    """

    role: str = Field(min_length=1)
    label: str = Field(min_length=1)
    ref: str | None = None
    # Left out of every dump while unset, so a source saved without it keeps
    # its serialised form.
    group_id: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda group_id: group_id is None
    )
    total: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda total: total is None
    )
    whole_of: Annotated[tuple[PartyClass, ...], HASHED_WHEN_SET] = Field(
        default=(), exclude_if=lambda classes: not classes
    )
    side_classes: Annotated[tuple[PartyClass, ...], HASHED_WHEN_SET] = Field(
        default=(), exclude_if=lambda classes: not classes
    )
    members: Annotated[tuple[str, ...], HASHED_WHEN_SET] = Field(
        default=(), exclude_if=lambda members: not members
    )
    outside: Annotated[tuple[str, ...], HASHED_WHEN_SET] = Field(
        default=(), exclude_if=lambda countries: not countries
    )
    inside: Annotated[tuple[str, ...], HASHED_WHEN_SET] = Field(
        default=(), exclude_if=lambda countries: not countries
    )
    left_out: Annotated[tuple[str, ...], HASHED_WHEN_SET] = Field(
        default=(), exclude_if=lambda labels: not labels
    )
    sum_differs: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False, exclude_if=lambda differs: not differs
    )
    holds_multilaterals: Annotated[bool | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda holds: holds is None
    )

    @property
    def reads_total(self) -> bool:
        """Whether the role binds a total, the set's own (`total`) or a whole
        population's (`whole_of`), and no member."""
        return self.total is not None or bool(self.whole_of)


class BoundEntity(StrictModel):
    """One entity row of a search part's restatement and the refs Search bound for it.

    `identity` is the row's identity within the part, as Search keys it:
    the `dcid` the row pins, else its `name`, else its `text`. `text` is
    the row's words and `role` its `role_text`, `None` when it states
    none. `refs` are the part's `entity_refs` entry at the row's position:
    a place's node, a set's own node or published total, or a set's ref
    followed by its members. Two rows written alike, "Congo" pinned to
    `country/COD` and to `country/COG`, are two entities.
    """

    identity: str = Field(min_length=1)
    text: str = Field(min_length=1)
    role: str | None = None
    refs: tuple[str, ...] = Field(min_length=1)


class OpenAxis(StrictModel):
    """One constraint property a source's family of StatVars varies along.

    `property` is the slot's constraint property dcid, as `search` resolved
    it. `summable` is whether apis may sum the family's members over it: a
    build of the dataset adds them into one complete series. `bound` marks an axis the
    dataset's definition binds, to several codes or to one with others inside it. It
    counts in whether the family sums, and is no choice left to the reader.
    """

    property: str = Field(min_length=1)
    summable: bool
    # Left out of every dump and hash while false, so a source saved without it keeps
    # its serialised form.
    bound: Annotated[bool, HASHED_WHEN_SET] = Field(
        default=False, exclude_if=lambda bound: not bound
    )


class ReadingSetBy(TitlelessEnum):
    """Who set a source's `StatVarReading`.

    `plan` is the dataset requirement's own `stat_vars`. `rule` is
    `harness.plan.search.families.default_reading`, applied where the requirement leaves
    it unset.
    """

    PLAN = "plan"
    RULE = "rule"


class OpenEntityAxis(StrictModel):
    """An entity axis the selected source covers in full, with no member named.

    `column` is the source's role column for the axis (`observationAbout`,
    `origin` or `destination`), the column a rank or a grouping over the
    population reads. `member_count` is how many entities the source holds
    on it: 193 for every country, 1 for a worldwide total, `None` when
    `search` could not count them.
    """

    column: str = Field(min_length=1)
    member_count: int | None = Field(default=None, ge=0)


class MeasureAlternative(StrictModel):
    """One other measure `search` offers for a source, a `measure` alternative of its
    `/v2` part (`harness.plan.search.answer.measure_alternatives`).

    `spec_id` is the alternative's dataset. `label` names the measure without its
    price basis ("net disbursements"), and `axis` the axis it differs on (`what`), a
    plain string, since the vocabulary belongs to apis and an unknown axis must not
    fail validation. `identity` is the definition a plan recorded beside the
    alternative; a `/v2` part states none, and route 6 holds the dataset's
    definition by its id.
    """

    spec_id: SpecId
    label: str = Field(min_length=1)
    axis: str = Field(min_length=1)
    identity: Annotated[dict[str, JsonValue] | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda identity: identity is None
    )


class UnitInForce(StrictModel):
    """The unit a `/v2` part serves, as the active option of its unit axis states it on
    `params.unit`: an ISO 4217 `currency`, the `prices`, and at constant prices the
    `base_year` (`harness.plan.search.answer.unit_in_force`)."""

    currency: str = Field(pattern=r"^[A-Z]{3}$")
    prices: Literal["current", "constant"]
    base_year: int | None = None

    @model_validator(mode="after")
    def _base_year_goes_with_constant_prices(self) -> UnitInForce:
        if (self.prices == "constant") != (self.base_year is not None):
            raise ValueError("constant prices state a base_year, and current prices none")
        return self


class ElectedMeasure(StrictModel):
    """The measure `search` elected for a source, and the others it could answer with.

    `label` is the label of the `/v2` part's `measure` name, named the way each
    `what` alternative is. Empty `alternatives` means `search` offers no other
    measure.
    """

    label: str = Field(min_length=1)
    alternatives: tuple[MeasureAlternative, ...] = ()

    def other_counts(self) -> tuple[MeasureAlternative, ...]:
        """Each alternative that counts the flow another way (axis `what`)."""
        return tuple(alternative for alternative in self.alternatives if alternative.axis == "what")


class SelectedSource(StrictModel):
    """The dataset definition discovery selected for one retrieval.

    Copied from the search result at compile time, so a plan carries what
    was known about the source when it was approved: its identity, the
    measures and entities it resolves, its unit, and the years it reports
    covering.

    `searched_as` is the phrase actually sent to `search` to find this
    source, recorded here so the words the source answered are inside the
    approved revision. `coverage_kind` is the envelope's
    `resolved.coverage.kind` -- `exact`, `breadth` or `bare` -- and only
    `exact` reports a real series window, so `coverage_window` is read
    against it. It is a plain string, not a closed set: the value comes from
    another service and an unknown kind must not fail validation. `has_data`
    is `None` when the envelope states no coverage, rather than an optimistic
    default. `identity` is the canonical identity document `spec_id` hashes;
    `None` when the search result carried none, which is not the same as an
    empty one -- drift detection compares an approved identity against a
    manifest's and cannot report drift from a value it never held.

    `measure_label` is `resolved.shape.label`, the name `search` gives what
    the definition measures; `None` when the envelope states none.

    `concept_label` is `resolved.concept_label`, what the series count in a
    reader's words with no basis, codes, provider scope or dataset ("health"
    for CRS 120, "official development assistance" for DAC1;
    `harness.plan.search.answer.concept_label` for a `/v2` part), and
    `published_tables` is `resolved.published_tables`, the tables the figures
    are published in, a composite's joined ("OECD Creditor Reporting System
    (CRS) and ONE Imputed Multilateral Sectors"), or the sources a `/v2` part
    serves where they are several (`harness.plan.search.answer.joined_sources`),
    which leaves `provenance_ref` and `provenance_label` unset. Each is `None` when
    neither states one, as from a Search that predates them or on a source
    recorded before them; the plan card then names the source by the labels
    Search composed (`harness.cards.plan_card.titles.concept_name`).

    `elected_measure` is the measure partition `search` elected among those
    the definition's family holds, with the others it offers in its place
    (`ElectedMeasure`); `None` when the envelope states no
    `resolved.measure_label`, as for a source with no measure family.

    `unit_in_force` is the unit the source's `/v2` part states it is served in
    (`UnitInForce`); `None` where the part leaves it unstated, as a part listing no
    unit option does, and on a source an entry the part offers states.

    `unit_per_series` is `True` when `resolved.facets.unit` selects a unit
    per series (`selection: per_series`), so each series states its own unit
    and the source names no one `unit_ref`; `None` otherwise.

    `provenance_account` is `resolved.facets.provenance.account`:
    `"provider"` (`harness.plan.search.envelope.PROVIDER_ACCOUNT`) for a table of the
    flows a provider reports, as the OECD and ONE aid tables are; `None`
    when the envelope states none.

    `stat_var_member_count` is `resolved.stat_vars.member_count`, the members
    of the definition's binding that `search` confirmed at the resolve's
    place, and `stat_var_member_count_exact` says whether that count is exact
    or a floor (`False`). `served_count` is `resolved.stat_vars.served_count`,
    how many StatVars the mint serves for the definition, which `search`
    states only once the membership settled; one makes the source a single
    series (`harness.plan.search.families.is_family`). Each is `None` when the envelope
    did not state it.

    The binding itself is the population `resolved.shape.member_count`
    counts, kept as `shape_member_count`, which can exceed the confirmed
    members. `shape_member_digest` is `resolved.shape.member_digest`, the
    digest of that population's sorted bare dcids
    (`harness.plan.search.families.member_digest`), which `search` states only when the
    population is exact; `None` when it is inexact or the envelope carries
    none. The membership check compares it against the binding a retrieval
    traces.

    `sums_components` is `True` when `resolved.stat_vars.sums_components`
    states that apis's mint adds the family's members into one figure by a
    declared composite (DAC2a's inclusive scope, bilateral plus imputed
    multilateral lines), however its slots are bound; `None` when the
    envelope states it false or omits it, as Search does for every other
    family. `splices_components` is `True` when
    `resolved.stat_vars.splices_components` states that the mint serves the
    family as one series spliced from members that each serve their own years
    (the ONE headline ODA series, net flows to 2017 and grant equivalents
    from 2018), so it reads as one figure as a summed composite does; `None`
    otherwise.

    `open_axes` are the constraint properties the family's members vary along, as the
    part's own `open_axes` lists them: those its definition leaves open, and those it
    binds to several codes or to one with others inside it (`OpenAxis.bound`).
    `stat_var_reading` is how the
    retrieval reads a family (`harness.plan.search.families.is_family`), `None` for a
    source binding one StatVar, and
    `stat_var_reading_set_by` who set it; the compiler states both
    (`harness.plan.search.families.stat_var_reading`).

    `slot_codes` holds, for each slot the dataset's `/v2` definition binds, every
    code it admits (`harness.plan.search.families.definition_slot_codes`): a node with
    the codes the part's `expanded_to_children` assumption on that slot widened it to,
    a node no such assumption widens alone, an `{"exact": node}` binding that code
    alone, and each node of a set with the codes they widened to. A member StatVar
    carries one of those codes on that property. A set no assumption widens maps to
    `None`: nothing states whether its nodes have descendants, so the codes it admits
    are unknown. An unbound slot is absent. The whole field is `None` when no
    definition was read or it pins one StatVar
    (`harness.plan.search.families.family_overlap` then cannot decide what two families
    share).

    `open_entity_axes` are the entity axes the source left open, one per column and
    sorted by column: the axis `search` defaulted for a part that named no
    entity on it, which the definition covers in full. A column a resolved
    entity binds is never among them. A source built from a `search` block
    carries a tuple, empty when it leaves no axis open. `None` means the
    axes were never read, as on a source recorded without the field, and
    `harness.pipeline.translation.discovery.log.DiscoveryLog.selectable` does not offer such a
    source to a requirement that states `across`.

    `years_beside` is the line counting its open axis's members in the year a latest
    read serves and in the years around it (`harness.plan.search.answer.years_beside`),
    absent where there is none to state.

    `provider_counted` is the label of the provider option the source counts,
    the active option of its block's provider scope choice, `None` where the
    block states none; the plan card names it beside a provider whole
    (`harness.cards.plan_card.display`). It is plain text, since the label comes from
    another service.

    `groups` are the named sets the source binds, one per role column at
    most, each read as its published total or as its members
    (`ResolvedGroup`); empty when the block names none.

    `entity_refs` maps a requirement's entity name, case-folded, that
    matches no label of `entities` to the graph ref it resolves to
    (`harness.pipeline.translation.discovery.definitions.resolve_entity_refs`), so "United States"
    finds the entity labelled "United States of America" by ref
    (`harness.pipeline.evidence.entities.named_members`). Empty until that resolve runs, and
    for a source whose names all match by label.

    `left_out_nodes` holds the graph node of each party, group or sector a sum over the
    source leaves out (`harness.pipeline.translation.discovery.definitions.resolve_left_out`).

    `bound_refs` holds one `BoundEntity` for each entity row of the search
    part that Search bound refs for, in row order
    (`harness.plan.search.answer.bound_rows`), so "G7" names the set
    Search labels "Group of Seven" by its ref `GroupOfSeven`, and two rows
    written "Congo" each name the Congo they pin
    (`harness.pipeline.evidence.entities.named_members`). Empty for a part that bound
    no row. A source Search answered for an identity, which
    restates no entity, holds the rows of the search that found the
    dataset: a pin resolved again over its period
    (`harness.pipeline.translation.discovery.discover_source._recorded_source`) or over its licensed
    years (`harness.pipeline.translation.discovery.discover_source._licensed_outcome`). Empty for
    one no such search is on record for, whose names match by label and the graph's resolve
    door alone.

    `code_paths` maps each code the identity binds on a breakdown's code
    system (`harness.plan.search.families.bound_codes`) to its path through the code
    hierarchy, from the root down to the code itself: `CRSPurposeCode120`
    (health) reads `("CRSPurposeCode100", "CRSPurposeCode120")`. A path's
    length less one is the code's level.
    `harness.pipeline.translation.discovery.definitions.fetch_code_paths` reads them from the
    graph's `specializationOf` parents for a requirement stating a breakdown, and
    `harness.plan.search.breakdowns.breakdown_level` sets the level the breakdown reads from
    them. Empty until that read runs, and for a source no breakdown reads. `leaf_codes` are those of
    the codes the same read found nothing below (the node states no `children` link): a leaf
    named alone has no breakdown. A named code missing from it has children, or was read
    before the field was recorded, and reads the level below it.

    `exact_codes` are the publisher series codes the source is exactly:
    the entries of `resolved.stat_vars.source_codes` that Search marks
    `exact`, meaning a `source_code` search for that code would accept this
    source as its answer. They are upper-cased as Search reads a code. Empty
    when the block marks none, as on a source recorded without the field. A
    code the family lists without that mark confirms nothing.

    `definition` is the description of the one StatVar a version 1 identity
    pinned, as data-mcp's `describe` read it; a source recorded over a `/v2`
    definition, which pins no StatVar, holds `None`.
    """

    spec_id: SpecId
    sentence: str
    searched_as: str | None = None
    confidence: str | None = None
    has_data: bool | None
    measure_label: Annotated[str | None, HASHED_WHEN_SET] = None
    # Left out of every dump while unset, so a source saved without them keeps
    # its serialised form.
    concept_label: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda label: label is None
    )
    published_tables: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda tables: tables is None
    )
    # Left out of every dump while unset, so a source saved without it keeps
    # its serialised form.
    elected_measure: Annotated[ElectedMeasure | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda measure: measure is None
    )
    stat_var_member_count: int | None = None
    stat_var_member_count_exact: Annotated[bool | None, HASHED_WHEN_SET] = None
    served_count: Annotated[int | None, HASHED_WHEN_SET] = None
    # Left out of every dump while unset, so a source saved without it keeps
    # its serialised form.
    sums_components: Annotated[bool | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda sums: sums is None
    )
    # Left out of every dump while unset, so a source saved without it keeps
    # its serialised form.
    splices_components: Annotated[bool | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda splices: splices is None
    )
    shape_member_count: int | None = None
    shape_member_digest: str | None = None
    entities: tuple[ResolvedEntity, ...] = ()
    groups: Annotated[tuple[ResolvedGroup, ...], HASHED_WHEN_SET] = ()
    # Left out of every dump while empty, so a source saved without it keeps
    # its serialised form.
    entity_refs: Annotated[dict[str, str], HASHED_WHEN_SET] = Field(
        default_factory=dict, exclude_if=lambda refs: not refs
    )
    # What each member a sum over the source leaves out is in the graph. Left out
    # of every dump while empty, so a source saved without it keeps its serialised form.
    left_out_nodes: Annotated[tuple[LeftOutNode, ...], HASHED_WHEN_SET] = Field(
        default=(), exclude_if=lambda nodes: not nodes
    )
    # Left out of every dump while empty, so a source saved without it keeps
    # its serialised form.
    bound_refs: Annotated[tuple[BoundEntity, ...], HASHED_WHEN_SET] = Field(
        default=(), exclude_if=lambda refs: not refs
    )
    # Left out of every dump while empty, so a source saved without it keeps
    # its serialised form.
    code_paths: Annotated[dict[str, tuple[str, ...]], HASHED_WHEN_SET] = Field(
        default_factory=dict, exclude_if=lambda paths: not paths
    )
    # Left out of every dump while empty, so a source saved without it keeps
    # its serialised form.
    leaf_codes: Annotated[tuple[str, ...], HASHED_WHEN_SET] = Field(
        default=(), exclude_if=lambda codes: not codes
    )
    open_entity_axes: Annotated[tuple[OpenEntityAxis, ...] | None, HASHED_WHEN_SET] = None
    years_beside: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda line: line is None
    )
    # Left out of every dump while unset, so a source saved without it keeps its
    # serialised form.
    provider_counted: Annotated[str | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda label: label is None
    )
    unit_ref: str | None = None
    unit_label: str | None = None
    # Left out of every dump while unset, so a source saved without it keeps
    # its serialised form.
    unit_in_force: Annotated[UnitInForce | None, HASHED_WHEN_SET] = Field(
        default=None, exclude_if=lambda unit: unit is None
    )
    unit_per_series: Annotated[bool | None, HASHED_WHEN_SET] = None
    provenance_ref: str | None = None
    provenance_label: str | None = None
    provenance_account: Annotated[str | None, HASHED_WHEN_SET] = None
    resolved_sources: Annotated[tuple[ResolvedSourceMention, ...], HASHED_WHEN_SET] = ()
    # Left out of every dump while empty, so a source saved without it keeps
    # its serialised form.
    exact_codes: Annotated[tuple[str, ...], HASHED_WHEN_SET] = Field(
        default=(), exclude_if=lambda codes: not codes
    )
    coverage_kind: str | None = None
    coverage_window: Period | None = None
    identity: dict[str, JsonValue] | None = None
    definition: str | None = None
    open_axes: tuple[OpenAxis, ...] = ()
    slot_codes: Annotated[dict[str, tuple[str, ...] | None] | None, HASHED_WHEN_SET] = None
    stat_var_reading: StatVarReading | None = None
    stat_var_reading_set_by: ReadingSetBy | None = None

    @model_validator(mode="after")
    def _open_entity_axes_are_distinct_and_unbound(self) -> SelectedSource:
        columns = [axis.column for axis in self.open_entity_axes or ()]
        if len(set(columns)) != len(columns):
            raise ValueError(f"every open entity axis must name its own column: {columns!r}")
        if bound := sorted(set(columns) & {entity.role for entity in self.entities}):
            raise ValueError(f"a column a resolved entity binds is not open: {bound!r}")
        return self


class WorkflowStep(StrictModel):
    """One tool call, with its literal arguments and its bindings kept apart.

    `input_schema_hash` is the structural hash (`harness.pipeline.surface.tool_surface.schema_hash`)
    of the tool's argument schema this step was compiled against, so the
    executor can tell when the tool has changed underneath an approved plan.
    `output_schema_hash` is the same, for the tool's declared output schema,
    when it declares one. A plan compiled before pins went structural holds
    the hash of the whole schema instead, which the executor still accepts
    against an unchanged schema (`harness.pipeline.surface.tool_surface.schema_matches_pin`).

    `expected_role_keys` is the compiler's own prediction of this step's
    output role columns, sorted the way `Frame.build` itself sorts role keys.
    It and the role columns in `args` are spelled in the approved source's
    vocabulary (a flow axis such as `origin`). At execution the executor
    binds them to the columns of the frame the step reads
    (`harness.pipeline.surface.frame_columns`): it spells the arguments the way that frame
    spells them, and compares a successful call's declared `role_keys`
    against `expected_role_keys` in that spelling, or, for a filter, against
    the role keys its input declared, since a filter keeps every role column
    of its input. A `/v2` result may leave out the columns that describe a role, such as a
    place's type. Any other difference refuses `SHAPE_MISMATCH`, and a role the frame
    carries no column for refuses `COLUMN_UNBOUND` before the call. Approving
    a plan approves the roles each step reads and produces; the column names
    those roles take, and the StatVars each frame holds, come from the
    retrieved frame (`harness.pipeline.surface.frame_columns.bound_stat_var_count`).

    `id` must equal `operation_id`. The compiler resolves a frame binding by
    naming the operation that produces it (`compile._frame_from`), and that
    binding only finds its step because the two are the same value. The day
    one operation compiles to several steps, `_frame_from` has to name the
    producing step and this validator comes off.
    """

    id: Identifier
    operation_id: Identifier
    tool: ToolId
    args: dict[str, JsonValue] = Field(default_factory=dict)
    bindings: dict[str, Binding] = Field(default_factory=dict)
    implementation_version: str | None = None
    input_schema_hash: str
    output_schema_hash: str | None = None
    expected_role_keys: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _an_argument_is_literal_or_bound(self) -> WorkflowStep:
        both = sorted(set(self.args) & set(self.bindings))
        if both:
            raise ValueError(f"arguments given both literally and by binding: {both!r}")
        return self

    @model_validator(mode="after")
    def _names_its_operation(self) -> WorkflowStep:
        if self.id != self.operation_id:
            raise ValueError(
                f"step id {self.id!r} must equal its operation_id {self.operation_id!r}"
            )
        return self


class EvidenceBinding(StrictModel):
    """Which step's result is the evidence for which requirement.

    `spec_id` is the source the step was approved to retrieve for that
    requirement, so the executor binds a step to its source by identity
    rather than by whatever the tool happened to return.
    """

    requirement_id: Identifier
    step_id: Identifier
    spec_id: SpecId


class Workflow(StrictModel):
    """The compiled steps, in the order they run, with what they rest on.

    `warnings` are the evidence findings that did not block compiling -- a
    coverage window short of the period where the requirement reports gaps,
    a unit that could not be verified. They are kept on the workflow so that
    they enter the plan's revision hash: approving a plan approves its
    caveats, not only its calls.
    """

    steps: tuple[WorkflowStep, ...] = Field(min_length=1)
    sources: tuple[SelectedSource, ...]
    evidence_bindings: tuple[EvidenceBinding, ...]
    terminal_steps: tuple[Identifier, ...] = Field(min_length=1)
    warnings: tuple[EvidenceIssue, ...] = ()

    @model_validator(mode="after")
    def _references_resolve(self) -> Workflow:
        step_ids = [step.id for step in self.steps]
        if len(set(step_ids)) != len(step_ids):
            raise ValueError("every step id must be unique")
        known = set(step_ids)
        unknown = sorted(
            {binding.step_id for binding in self.evidence_bindings} - known
            | set(self.terminal_steps) - known
            | {b.from_step for step in self.steps for b in step.bindings.values()} - known
        )
        if unknown:
            raise ValueError(f"the workflow refers to steps it does not hold: {unknown!r}")
        return self

    def source_of(self, step_id: str) -> SelectedSource | None:
        """The source retrieval `step_id` was compiled from, or `None` for a step that retrieves nothing.

        `harness.pipeline.compilation.compile` lists `sources` one per evidence binding, in binding
        order, so the source at the binding's own position is the step's even
        where two retrievals share a `spec_id` and read it differently. A
        workflow listing them otherwise names the source by `spec_id` alone.
        """
        for index, binding in enumerate(self.evidence_bindings):
            if binding.step_id != step_id:
                continue
            if index < len(self.sources) and self.sources[index].spec_id == binding.spec_id:
                return self.sources[index]
            return next((s for s in self.sources if s.spec_id == binding.spec_id), None)
        return None
