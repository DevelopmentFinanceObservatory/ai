"""Aligning each calculation's inputs on one basis (`aligned_bases`), with the derivation,
double-count and provider checks it runs.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple, get_args

import rfc8785
from pydantic import JsonValue

from harness.agents.planner.submit.alignment.bases import (
    Derivation,
    InputBasis,
    InputGroup,
    Proposer,
    ProviderRecord,
    Reads,
    SessionView,
    SourceReadings,
    Unservable,
    bases_unaligned,
    basis_unknown,
    basis_unservable_for_view,
    declared_claims,
    declared_wholes,
    declaring_option,
    half_declared,
    input_bases,
    origin_of,
    pinned,
    provider_records,
    read_inputs,
    reading,
    reads_on,
    realigned_pins,
    scope_unread,
    scope_unread_problem,
    searched_declarations,
    stated_drops_refused,
    summed_beside_unchosen,
    whole_parts,
    with_found,
)
from harness.agents.planner.submit.alignment.pins import (
    ALIGNED_AXES,
    MONEY_WORDS,
    PROVIDER_ALIGNED,
    Realignment,
    SearchedPin,
    Unpinned,
    unpinned,
)
from harness.pipeline.results import Outcome, ProblemCode, problem
from harness.pipeline.stated_scope import stated_uncompiled
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.plan.model.decisions import ScopeWords
from harness.plan.model.plan import DecisionPick
from harness.plan.model.requirements import (
    AggregateRequirement,
    ComparisonRequirement,
    DatasetRequirement,
    EvidenceRequirement,
    FilterRequirement,
    QuotientRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
    UnsupportedOperation,
    inputs_of,
    predicate_key,
    reached,
)
from harness.plan.search.alternatives import AxisAlternatives
from harness.plan.search.scope_choices import (
    ANY_REPORTERS,
    PROVIDER_AXIS,
    PROVIDER_STREAMS,
    ProviderMoney,
    ProviderScope,
    ProviderStream,
    block_dataset,
    holds_streams,
    in_compile_order,
    option_axis,
    scope_money,
)
from harness.plan.state.plan_slots import AlignedPin, PinSource
from harness.plan.terms.records import (
    DenominatorScope,
    EntityIn,
    GroupBy,
    Reduction,
    StatVarReading,
)
from harness.plan.terms.workflow import SelectedSource


def aligned_bases(
    requirements: Sequence[EvidenceRequirement],
    evidence_requirements: Sequence[EvidenceRequirement],
    *,
    shown: Mapping[str, PinSource],
    sources: SourceReadings,
    aligned: Sequence[AlignedPin],
    searched: Sequence[SearchedPin],
    pick: DecisionPick | None,
    words: ScopeWords | None,
    view: SessionView,
    proposer: Proposer,
) -> (
    tuple[list[EvidenceRequirement], dict[str, AlignedPin], dict[str, ProviderRecord]]
    | dict[str, object]
):
    """This call's requirements, and the compile that puts each input of a calculation on one measure basis and one provider scope, or the refusal that stops the plan.

    A dataset input the planner pinned no dataset for is pinned first to the
    dataset Search settled on for it (`searched`), since its basis is
    unknown until a dataset is pinned. An input of a calculation another of
    whose inputs carries a basis or provider choice, with no search of it
    held yet, answers `BASIS_UNKNOWN`, naming each to search for
    (`Unpinned`). `source_reads.with_source_reads` searches for them and
    proposes again. One whose search settled on no one dataset answers
    `OPERATION_UNSUPPORTED`, since one basis or provider scope cannot be
    guaranteed for it.

    A whole the planner declared (`DatasetRequirement.whole_of`) is pinned
    to the total Search derives from its part on the declared axis, asked for
    with no search whatever pin the planner wrote on it (`declared_wholes`).
    A part with no pin is searched for first. A declared whole is left
    out of alignment. Its calculation's other inputs are aligned among themselves
    first, and the whole is then compiled from its part's final pin, the
    one alignment moved the part to, so it follows its part by construction.
    Nothing reads a whole but the denominator of a share or quotient of its
    part (`whole_of_fault`), so alignment never reaches it
    through another input. A whole not compiled yet answers `BASES_UNALIGNED` naming it
    (`Realignment.whole_axis`), and a part whose whole Search does not derive
    answers `SHARE_WHOLE_UNDERIVABLE`. A share
    declaring nothing is left as written, and its inputs are aligned as any
    calculation's are.

    A calculation reading several inputs (a comparison, sum, share, quotient
    or join) contrasts sector and region, and keeps those as stated. On
    each axis of `ALIGNED_AXES`, the measure basis and the provider scope
    (`ProviderScope`), it contrasts its inputs only when the user stated different options on
    them (explicit or carried entries naming different options, an entry
    this planner compiled excluded, as `InputBasis.stated` reads them), and
    a comparison, share, quotient or sum contrasting provider scopes says so
    (`_difference_decisions`).
    Otherwise its dataset inputs with a choice on the axis are counted on
    one option, except a calculation's whose two sides would then read one
    series, which keep their own (`_sides_one_series`). Only a comparison, share, quotient or sum aligns the
    provider scope; a join keeps each input's own (`_aligns`). Calculations sharing
    an input, such as a sum read by a share, form one group and take one option for every input any of them
    combines (`_shared_basis`): the one the user stated on any of them, else
    the one the narrowest part is counted on (`_part_rank`), the first such
    input in plan order on a tie. A group whose inputs the user stated on
    different options has no one option, and each of its calculations takes
    its own. A sum whose inputs the user stated on different provider
    scopes is refused where two of them can count one flow (`_Flows.meet`: no donor,
    recipient or summable slot keeps them apart) in a year both read
    (`Reads.years_meet`), where they count one money (`_shared_money`), since an inclusive figure
    already holds the bilateral one and the sum would count it twice. An
    organisation's own outflows may count multilateral money
    (`_Origin.own_flows`), since a multilateral's spend the core contributions its
    funders paid it, so every donor's core contributions plus IDA's outflows is
    refused too. A sum over disjoint donors, such as France's
    bilateral aid plus Germany's inclusive aid, over disjoint sectors, such
    as US bilateral health aid plus US inclusive education aid, or over
    inputs sharing no money, such as US bilateral aid plus US core
    contributions to multilaterals, is served as stated. A sum whose inputs
    are aligned on one provider scope is refused the same way where their
    reporters differ (`_double_counted`): their own flows count different money,
    as DAC countries' inclusive aid plus IDA's outflows both count the donors' aid
    through multilaterals, or may, as two organisations Search marks nothing of
    may, unless their flows are apart. The same donors on one scope count each
    money by the same streams, so ODA to Kenya plus ODA to Africa, regional, from
    all donors on the inclusive scope is served.

    A calculation aligns each group of inputs it reads (`input_groups`). A
    share or quotient beneath another calculation is one figure, its own
    inputs left on the options it put them on, except that a calculation over
    ratios alone aligns their numerators with each other and their
    denominators with each other.

    A dataset input declaring a provider option (`DatasetRequirement.scope_options`)
    is counted on it whatever calculation reads it, and reads as stated there, so
    its calculation aligns its other inputs on it, and two inputs declaring
    different options keep their own (`declared_claims`). A pin that cannot count
    its option answers `STATED_PROVIDER_DROPPED`, and a share, quotient or
    comparison some of whose inputs declare an option and some do not answers
    `STATED_SCOPE_UNATTRIBUTED` (`half_declared`).

    An input already on its options keeps its pin. Another takes the pin
    compiled from its pin on the options it moves to, one per axis
    (`aligned`), and the requirement is restated, appended when only the
    plan this call amends states it, on the pin it states. `admit`
    derives its decisions there and pins it to the compile last. An input
    with no such compile yet answers `BASES_UNALIGNED`, naming each to
    compile with every option it moves to (`Realignment`). `source_reads.with_source_reads`
    compiles them and proposes again. An input whose choice does not offer
    the provider scope its calculation counts, or offers it unavailable,
    answers `PROVIDERS_UNALIGNED` (`_providers_unaligned`); the same on the
    measure basis, and an input two calculations want on different options
    of one axis, answer `OPERATION_UNSUPPORTED`, the latter once each move a
    calculation with two sides makes of it is compiled (`_conflicts_uncompiled`).

    Returns the requirements, each search's pin taken, the compile
    each input or whole moves to (`AlignedPin`), by requirement id, and each pinned
    dataset requirement's provider record (`provider_records`), by requirement id.

    Args:
        requirements: Every requirement the plan states once this call's
            patch lands (`_requirements_after`).
        evidence_requirements: This call's own requirements.
        shown: The spec blocks on record (`harness.plan.state.standing.held_sources`).
        sources: The proposal's readings of the blocks of `shown` (`SourceReadings`).
        aligned: The pins compiled so far (`aligned_pins`).
        searched: The searches made so far for unpinned inputs (`searched_pins`).
        pick: The decision the user picked on the plan card, which this entry
            replans for, `None` where none is held.
        words: The provider options the user's words name (`_scope_words`), which
            the plan card's lines are judged against (`provider_records`).
        view: The session, where an `unsupported` answer is recorded.
        proposer: The tool a refusal's `action` names.
    """
    held = {pin.requirement_key: pin for pin in searched}
    searchable = [
        requirement
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement)
        and requirement.source_spec_id is None
        and requirement.whole_of is None
    ]
    found = {
        requirement.id: pin.spec_id
        for requirement in searchable
        if (pin := held.get(requirement_revision(requirement))) is not None
        and pin.spec_id is not None
    }
    unsearched = {
        requirement.id: requirement
        for requirement in searchable
        if requirement_revision(requirement) not in held
    }
    unsettled = {
        requirement.id: pin
        for requirement in searchable
        if (pin := held.get(requirement_revision(requirement))) is not None and pin.spec_id is None
    }
    try:
        # Read on the plan's own pins, before each search's pin is taken.
        stated_drops_refused(
            searchable, held, requirements=requirements, view=view, proposer=proposer
        )
        requirements = [pinned(requirement, found) for requirement in requirements]
        evidence_requirements = [
            pinned(requirement, found) for requirement in evidence_requirements
        ]
        declared = whole_parts(requirements, unsearched=unsearched)
    except Unservable as exc:
        return exc.problem
    compiled = {(pin.origin, pin.option_ids): pin for pin in aligned if pin.whole_axis is None}
    # Alignment leaves a declared whole alone. It is compiled from its part's
    # final pin below.
    whole_ids = {whole.id for whole, _, _ in declared}
    aligning = [requirement for requirement in requirements if requirement.id not in whole_ids]
    inputs = read_inputs(
        aligning, sources=sources, picked=view.answers_since_referral().picked_ever
    )
    by_axis = {axis: input_bases(inputs, axis=axis) for axis in ALIGNED_AXES}
    steps = [step for step in requirements if len(inputs_of(step)) >= 2]
    groups = input_groups(requirements, source_of=sources.get)
    unpinned_inputs: dict[str, Unpinned] = {}
    for step in steps:
        under = set().union(*(group.members for group in groups[step.id]))
        if not any(bases.keys() & under for axis, bases in by_axis.items() if reads_on(step, axis)):
            continue
        for requirement_id in sorted(unsettled.keys() & under):
            return basis_unservable_for_view(
                view,
                proposer,
                step_id=step.id,
                requirement_id=requirement_id,
                reason=(
                    f"Search settles {requirement_id!r} on no one dataset, so how it is "
                    "counted cannot be matched to the other inputs'"
                ),
            )
        for requirement_id in sorted(unsearched.keys() & under):
            unpinned_inputs.setdefault(
                requirement_id, unpinned(unsearched[requirement_id], step.id)
            )
    if unpinned_inputs:
        return basis_unknown(list(unpinned_inputs.values()))
    try:
        unread = scope_unread(steps, groups, by_axis, aligning, sources=sources)
        if unread:
            raise Unservable(scope_unread_problem(unread, proposer))
        providers = by_axis[PROVIDER_AXIS]
        declaring = searched_declarations(aligning, providers, searched=found.keys())
        requirements, evidence_requirements, aligning = (
            [declaring_option(requirement, declaring) for requirement in listed]
            for listed in (requirements, evidence_requirements, aligning)
        )
        claims = declared_claims(
            aligning,
            providers,
            uncompiled=stated_uncompiled(view.state),
            permit=view.record_optional_decline,
            proposer=proposer,
        )
        half_declared(aligning, providers, proposer=proposer)
        by_axis = {
            **by_axis,
            PROVIDER_AXIS: {
                requirement_id: replace(basis, stated=True, wanted=claims[requirement_id])
                if requirement_id in claims
                else basis
                for requirement_id, basis in providers.items()
            },
        }
        targets = _alignment_targets(
            steps,
            groups,
            by_axis,
            requirements=requirements,
            claims=claims,
            reads={
                requirement_id: (read.series, read.reads) for requirement_id, read in inputs.items()
            },
            compiles={key: sources.series(pin.spec_id) for key, pin in compiled.items()},
            view=view,
            proposer=proposer,
        )
        wanted, realigned = realigned_pins(targets, by_axis, compiled=compiled)
        if wanted:
            raise Unservable(bases_unaligned(wanted, by_axis))
        wholes = declared_wholes(
            declared,
            realigned=realigned,
            compiled=[pin for pin in aligned if pin.whole_axis is not None],
        )
    except Unservable as exc:
        return exc.problem
    moved = {**wholes, **realigned}
    itself = _share_of_itself(requirements, moved=moved, sources=sources, pick=pick)
    if itself is not None:
        return itself
    counted = {
        requirement_id: option_id
        for requirement_id, pin in realigned.items()
        for option_id in pin.option_ids
        if option_axis(option_id) == PROVIDER_AXIS
    }
    return (
        with_found(evidence_requirements, requirements, found, restated=moved.keys()),
        moved,
        provider_records(requirements, providers, counted=counted, words=words),
    )


def _share_of_itself(
    requirements: Sequence[EvidenceRequirement],
    *,
    moved: Mapping[str, AlignedPin],
    sources: SourceReadings,
    pick: DecisionPick | None,
) -> dict[str, object] | None:
    """The `SHARE_OF_ITSELF` problem for the first share or quotient of `requirements`
    whose two sides read one series, `None` where none does.

    Two sides read one series where their derivations (`_side_derivations`) hold
    one shape and each pair of leaves at one position reads one series over the
    same reads (`Reads`: one period, one set of entities, one frame): the
    series each leaf's final pin holds (`SourceReadings.series`), the compile alignment
    moves it to (`moved`) or else the pin it states. So two requirements
    pinning the DAC1 total over the same years are refused however the planner
    wrote them, as is a share alignment would have put on one series, while one
    series over other years, a part over its whole on another row, and two
    series pass. A leaf pinning nothing reads what it searches for
    (`requirement_revision`, its entities taken in one order) as `Reads` reads
    it with no source, so two identical unpinned inputs, which Search settles
    on one series, read one, whatever order each lists its entities in. A leaf
    the plan does not state reads only itself.

    A pooled share (`DenominatorScope.POOLED`) divides each member by the
    members' total, and a quotient keyed by an axis with no `denominator_axis`
    divides each by the denominator's one total, so neither divides a figure by
    itself and both are left alone.

    A share whose sides the user's pick on the plan card put on one series is
    left alone too: every leaf of one side is a dataset requirement the replan
    for `pick` wrote, citing its decision, and every leaf of the other is one the
    pick keeps as the card holds it (`DecisionPick.kept_requirements`). The card
    shows the pick, and the planner cannot undo it (`_outside_pick`), so a
    refusal would only send it round again. Where the replan rewrote both sides,
    as a pick of the year both inputs cite does, the planner put them on one
    series, and the share is refused. A share the pick keeps whole, the step and
    every requirement it reads (`reached`) in `DecisionPick.kept_requirements`,
    is left alone: the card holds it as admitted before, such as one an earlier pick put
    on one series, and the planner may not change it while the pick stands.
    """
    by_id = {requirement.id: requirement for requirement in requirements}

    # An input the plan does not state reads nothing here, and `Plan` refuses it.
    reads: dict[str, Sequence[str]] = {
        input_id: () for requirement in requirements for input_id in inputs_of(requirement)
    }
    reads |= {requirement.id: inputs_of(requirement) for requirement in requirements}

    def kept_whole(step: EvidenceRequirement) -> bool:
        """Whether the pick keeps `step` and everything it reads as the card holds them."""
        return pick is not None and reached(step.id, reads) <= pick.kept_requirements.keys()

    def picked_onto(side: Derivation, other: Derivation) -> bool:
        """Whether the pick rewrote every leaf of `side` and kept every leaf of `other`."""
        if pick is None:
            return False
        return all(
            isinstance(requirement := by_id.get(requirement_id), DatasetRequirement)
            and pick.slot in requirement.decision_ids
            for requirement_id, _ in side.leaves
        ) and all(requirement_id in pick.kept_requirements for requirement_id, _ in other.leaves)

    def reading(leaf: tuple[str, str | None]) -> object:
        requirement_id, pin = leaf
        requirement = by_id.get(requirement_id)
        if not isinstance(requirement, DatasetRequirement):
            return requirement_id
        if pin is None:
            # The order the entities are listed in changes the revision and
            # none of the rows the requirement retrieves.
            listed = tuple(
                sorted(requirement.entities, key=lambda entity: entity.model_dump_json())
            )
            searched = requirement_revision(requirement.model_copy(update={"entities": listed}))
            return searched, Reads.of(requirement, None)
        held = moved.get(requirement_id)
        final = held.spec_id if held is not None else pin
        return sources.series(final), Reads.of(requirement, sources.get(pin))

    for step in requirements:
        if isinstance(step, ShareOfRequirement):
            if step.denominator_scope is DenominatorScope.POOLED:
                continue
        elif not isinstance(step, QuotientRequirement) or (
            step.axis is not None and step.denominator_axis is None
        ):
            continue
        sides = _side_derivations(step, by_id, sources.get)
        if sides is None or kept_whole(step):
            continue
        first, second = sides
        if (
            first.shape == second.shape
            and all(
                reading(one) == reading(other)
                for one, other in zip(first.leaves, second.leaves, strict=True)
            )
            and not picked_onto(first, second)
            and not picked_onto(second, first)
        ):
            pin = next((pin for _, pin in first.leaves if pin is not None), None)
            origin = None if pin is None else origin_of(pin, sources)
            return _share_of_itself_problem(
                step, provider=None if origin is None else origin.axes.get(PROVIDER_AXIS)
            )
    return None


def _share_of_itself_problem(
    step: ShareOfRequirement | QuotientRequirement, *, provider: AxisAlternatives | None
) -> dict[str, object]:
    """Return the `SHARE_OF_ITSELF` problem for `step`, whose two sides read one series.

    `provider` is the provider options of the numerator's first pin (`origin_of`),
    `None` where it pins none or states none. The planner has no tool to compile a pin onto an
    option, so the message names the route it can take: leave the numerator
    unpinned and name its part in Search's words, the labels of the other
    provider scopes Search serves on that pin. `detail.requirement_id` names the
    step, for the refusal's sentence (`harness.cards.plan_card.sentences`).
    """
    numerator, denominator = step.numerator.input_id, step.denominator.input_id
    words = (
        " or ".join(
            f"{option.label!r}"
            for option in provider.options
            if not option.active and option.status != "unavailable"
        )
        if provider is not None
        else ""
    )
    named = (
        f"in Search's words for it, such as {words}"
        if words
        else "(the provider scope, sector, donor or recipient it covers)"
    )
    return problem(
        ProblemCode.SHARE_OF_ITSELF,
        f"{step.id!r} divides {numerator!r} by {denominator!r}, and both read one series over "
        "the same years and entities, so it would answer 1 (100%) whatever the data hold. "
        f"Keep {denominator!r} on the whole, and give {numerator!r} the part the question "
        f"asks for: leave its `source_spec_id` unset and name the part in its `measure` "
        f"{named}, so Search finds that part.",
        outcome=Outcome.INVALID_INPUT,
        detail={"requirement_id": step.id, "numerator": numerator, "denominator": denominator},
    )


# The fields through which a derived requirement names a requirement it reads
# (`inputs_of`).
_READ_FIELDS = frozenset({"input_id", "left_id", "right_id"})


def _derivation(
    side: RequirementSide,
    requirements: Mapping[str, EvidenceRequirement],
    source_of: Callable[[str], SelectedSource | None],
) -> Derivation:
    """The derivation of `side` (`Derivation`): the requirement it reads, narrowed
    to its entity (`_narrowing`), down to every dataset requirement beneath it.

    A derived requirement is its every field but its id and decisions, each
    requirement it reads replaced by that requirement's own derivation, and
    each list whose order computes nothing in one order (`_canonical`). A step
    that leaves its input's frame as it is (`_passed_through`) is its input's
    derivation. A dataset requirement, or one the plan does not state, is a
    leaf. A requirement read twice, as by both sides of a sum, is derived once
    and written alike each time, so a dataset requirement is one leaf however
    often it is read and a chain whose steps each read the one below twice
    takes one derivation per step.
    """
    leaves: list[tuple[str, str | None]] = []
    read_once: dict[str, JsonValue] = {}

    def read(requirement_id: str) -> JsonValue:
        if requirement_id not in read_once:
            read_once[requirement_id] = derived(requirement_id)
        return read_once[requirement_id]

    def derived(requirement_id: str) -> JsonValue:
        requirement = requirements.get(requirement_id)
        if requirement is None or isinstance(requirement, DatasetRequirement):
            pin = None if requirement is None else requirement.source_spec_id
            leaves.append((requirement_id, pin))
            return {"leaf": len(leaves) - 1}
        if (through := _passed_through(requirement, requirements, source_of)) is not None:
            return read(through)
        return substituted(_canonical(requirement))

    def substituted(value: JsonValue) -> JsonValue:
        if isinstance(value, dict):
            return {
                key: read(held)
                if key in _READ_FIELDS and isinstance(held, str)
                else substituted(held)
                for key, held in value.items()
            }
        if isinstance(value, list):
            return [substituted(held) for held in value]
        return value

    shape = rfc8785.dumps(
        {"entity": _narrowing(side, requirements, source_of), "reads": read(side.input_id)}
    )
    return Derivation(shape, tuple(leaves))


def _narrowing(
    side: RequirementSide,
    requirements: Mapping[str, EvidenceRequirement],
    source_of: Callable[[str], SelectedSource | None],
) -> str | None:
    """The entity `side` narrows its input to, `None` where it narrows nothing.

    A side naming an entity of a dataset requirement it reads directly, which
    holds one series (`_one_series`), keeps every row, since that series is the
    entity's, as a filter naming it does (`_keeps_every_row`), so it narrows
    nothing.
    """
    dataset = requirements.get(side.input_id)
    if (
        side.entity is not None
        and isinstance(dataset, DatasetRequirement)
        and side.entity in {entity.name for entity in dataset.entities}
        and _one_series(dataset, _source_of_pin(dataset, source_of))
    ):
        return None
    return side.entity


def _canonical(requirement: EvidenceRequirement) -> dict[str, JsonValue]:
    """`requirement`'s fields but its id and decisions, each list whose order
    computes nothing sorted. These are a filter's predicates, each entity list
    among them too (`predicate_key`), since a row survives every
    predicate in any order, and an aggregate's `group_by`, whose order sets
    only the order of the result's columns."""
    fields = requirement.model_dump(mode="json", exclude={"id", "decision_ids"})
    if isinstance(requirement, FilterRequirement):
        fields["predicates"] = sorted(predicate_key(held) for held in requirement.predicates)
    if isinstance(requirement, AggregateRequirement):
        fields["group_by"] = sorted(held.value for held in requirement.group_by)
        if requirement.without:
            fields["without"] = [
                one.model_dump(mode="json")
                for one in sorted(
                    requirement.without, key=lambda one: (one.role, one.name, one.dcid or "")
                )
            ]
    return fields


def _passed_through(
    requirement: EvidenceRequirement,
    requirements: Mapping[str, EvidenceRequirement],
    source_of: Callable[[str], SelectedSource | None],
) -> str | None:
    """The dataset requirement `requirement` reads, where the plan proves it leaves
    that requirement's frame as it is; else `None`. `source_of` is the source
    of a pin, `None` where none is held.

    Two steps are proved so, each reading a dataset requirement directly:

    - A filter whose every predicate is an `entity_in` over a dataset
      requirement that covers no party whole (`across`), each predicate naming
      every entity, and only those, that the dataset states under the
      predicate's role. A predicate naming no role passes only where the
      dataset states every entity under one role. The frame's column for that
      role holds the entities the dataset states, each resolved as the filter
      resolves it, so every row matches.
    - An aggregate summing grouped by period over a dataset requirement holding
      one series (`_one_series`): each year holds one row, which its sum is.

    Every other step is kept, such as a sum by period folding several
    recipients, an across party or a breakdown into one figure a year.
    """
    if isinstance(requirement, AggregateRequirement):
        dataset = requirements.get(requirement.input_id)
        kept = (
            requirement.reduction is Reduction.SUM
            and not requirement.without
            and GroupBy.PERIOD in requirement.group_by
            and isinstance(dataset, DatasetRequirement)
            and _one_series(dataset, _source_of_pin(dataset, source_of))
        )
    elif isinstance(requirement, FilterRequirement):
        dataset = requirements.get(requirement.input_id)
        kept = isinstance(dataset, DatasetRequirement) and _keeps_every_row(requirement, dataset)
    else:
        return None
    return requirement.input_id if kept else None


def _source_of_pin(
    dataset: DatasetRequirement, source_of: Callable[[str], SelectedSource | None]
) -> SelectedSource | None:
    """The source `dataset` pins (`source_of`), `None` where it pins none."""
    return None if dataset.source_spec_id is None else source_of(dataset.source_spec_id)


def _keeps_every_row(requirement: FilterRequirement, dataset: DatasetRequirement) -> bool:
    """Whether `requirement`, a filter reading `dataset`, keeps every row of it
    (`_passed_through`)."""
    if dataset.across:
        return False
    roles = {entity.role for entity in dataset.entities}
    for predicate in requirement.predicates:
        if not isinstance(predicate, EntityIn) or (predicate.role is None and len(roles) != 1):
            return False
        named = {
            entity.name
            for entity in dataset.entities
            if predicate.role is None or entity.role == predicate.role
        }
        if set(predicate.names) != named:
            return False
    return True


def _one_series(dataset: DatasetRequirement, source: SelectedSource | None) -> bool:
    """Whether the plan shows `dataset` retrieves one series (one row a year),
    `source` its pin's source.

    It covers no party whole (`across`) and breaks nothing down, reads its
    StatVars as one measure, as the compiler reads them (`reading`: a family
    the plan leaves unset is read separately where the compiler's rule reads it
    so), and names at most one entity per role, none of them a set read member
    by member. This is the compiler's rule for a side read whole
    (`_names_on_column` in `harness.pipeline.compilation.checks.shares`: one entity per
    role column is one series) read from the plan, before any source resolves the names.
    """
    roles = [entity.role for entity in dataset.entities]
    return (
        not dataset.across
        and dataset.breakdown is None
        and reading(dataset, source) is not StatVarReading.SEPARATE
        and len(set(roles)) == len(roles)
        and not any(entity.members for entity in dataset.entities)
    )


def _side_derivations(
    step: EvidenceRequirement,
    requirements: Mapping[str, EvidenceRequirement],
    source_of: Callable[[str], SelectedSource | None],
) -> tuple[Derivation, Derivation] | None:
    """The derivations of the two sides of `step`, a comparison, sum, share or
    quotient (`_derivation`); `None` for any other."""
    if isinstance(step, ComparisonRequirement):
        sides = step.minuend, step.subtrahend
    elif isinstance(step, SumOfRequirement):
        sides = step.left, step.right
    elif isinstance(step, ShareOfRequirement | QuotientRequirement):
        sides = step.numerator, step.denominator
    else:
        return None
    return (
        _derivation(sides[0], requirements, source_of),
        _derivation(sides[1], requirements, source_of),
    )


def input_groups(
    requirements: Sequence[EvidenceRequirement],
    *,
    source_of: Callable[[str], SelectedSource | None] | None = None,
) -> dict[str, list[InputGroup]]:
    """The groups of requirements each calculation of `requirements` reading two or
    more inputs counts on one option, by its id. `source_of` is the source of a
    pin (`_passed_through`); a group reading its calculation's sides as one holds
    their derivations (`InputGroup.sides`) only where it is given, as alignment
    reads them and nothing else does.

    A calculation reads one group: what it reads, and what a calculation it
    reads reads, down to a share or quotient, which it reads as one figure,
    its inputs counted as the ratio itself settled them. One whose every input is a
    ratio, read directly or through calculations reading one input each,
    whose sides hold no ratio, reads the ratios position by position: their
    numerators as one group and their denominators as another. So
    comparing two shares of one total aligns the numerators with each other
    and leaves each share's own contract between numerator and denominator
    standing, and comparing gross ODA per person with net ODA per person
    counts the two ODA figures on one basis.
    """
    ratios = {
        requirement.id: requirement
        for requirement in requirements
        if isinstance(requirement, ShareOfRequirement | QuotientRequirement)
    }
    # An input the plan does not state reads nothing here, and `Plan` refuses it.
    reads: dict[str, Sequence[str]] = {
        input_id: () for requirement in requirements for input_id in inputs_of(requirement)
    }
    reads |= {requirement.id: inputs_of(requirement) for requirement in requirements}
    cut = {node: () if node in ratios else inputs for node, inputs in reads.items()}

    def ratio_of(node: str) -> str | None:
        """The one ratio `node` is, or reads through calculations reading one input each."""
        below = reached(node, cut)
        found = below & ratios.keys()
        chain = all(len(reads[other]) == 1 for other in below - found)
        return next(iter(found)) if len(found) == 1 and chain else None

    by_id = {requirement.id: requirement for requirement in requirements}
    groups: dict[str, list[InputGroup]] = {}
    for step in requirements:
        inputs = inputs_of(step)
        if len(inputs) < 2:
            continue
        under = [ratios[ratio] for input_id in inputs if (ratio := ratio_of(input_id))]
        sides = [inputs_of(ratio) for ratio in under]
        if len(sides) == len(inputs) and not any(
            reached(side, cut) & ratios.keys() for pair in sides for side in pair
        ):
            groups[step.id] = [
                InputGroup(frozenset().union(*(reached(pair[position], cut) for pair in sides)))
                for position in (0, 1)
            ]
        else:
            groups[step.id] = [
                InputGroup(
                    frozenset(reached(step.id, {**cut, step.id: inputs})),
                    sides=(
                        _side_derivations(step, by_id, source_of) if source_of is not None else None
                    ),
                )
            ]
    return groups


def _alignment_targets(
    steps: Sequence[EvidenceRequirement],
    input_groups: Mapping[str, Sequence[InputGroup]],
    by_axis: Mapping[str, Mapping[str, InputBasis]],
    *,
    requirements: Sequence[EvidenceRequirement],
    claims: Mapping[str, str],
    reads: Mapping[str, tuple[str, Reads]],
    compiles: Mapping[tuple[str, tuple[str, ...]], str],
    view: SessionView,
    proposer: Proposer,
) -> dict[tuple[str, str], tuple[str, str]]:
    """The option each input of `steps` is counted on, by its requirement id and axis, with the
    calculation that wants it (`aligned_bases`).

    Each step counts each of its groups of inputs (`input_groups`) on one option. On each axis,
    the calculations whose inputs share one option (`_shared_basis`) are joined into connected
    groups by the inputs they share, and each takes its group's option, or its own when the
    group's inputs were stated on different options.

    Alignment keeps the two sides of a comparison, sum, share or quotient on
    different series, whichever calculation moves them. Once an axis's options
    are chosen, a calculation whose two sides alignment has put on one series,
    each computed alike from inputs read as one series (`_sides_one_series`,
    each input read as `reads` holds it, its series and what it reads of it, by
    requirement id, and each pin compiled so far as the series `compiles` holds), has every group that moved one of those
    inputs left unaligned on that axis, and the options are chosen again until no
    group changes. The axis is what the calculation
    contrasts, as "what share of US ODA goes to multilaterals" reads US
    multilateral ODA over US total ODA, and counting the total on the
    multilateral row, whether for the share or for a comparison of the total
    with France's multilateral ODA, would answer 100%, the difference of the
    two 0, and their sum twice the multilateral row. Every input of a
    calculation left unaligned keeps its own option, so a group moving one of
    them is left unaligned too, and the outcome is the same in any step order.
    The inputs keep their own options, as those the user stated on different
    options do. The difference is stated on the axis kept apart
    (`_difference_decisions`), and a sum whose inputs then count one
    money is refused (`_refuse_double_count`), as US bilateral ODA plus US
    total ODA is, the total already holding the bilateral flows.

    Each input of `claims` is counted on the provider option it declares
    (`declared_claims`), named as its own step, before any calculation claims it, save a
    whole whose part the option names (`_wholes_claimed`).

    An input a sum adds to a side reading a dataset with no provider choice
    keeps its own provider scope (`summed_beside_unchosen`): moving it would
    leave the sum counting, on the new scope, what that side may already add.
    `requirements` are the plan's, whose sums are read.

    Raises:
        Unservable: When the inputs of one calculation cannot be counted on one
            option, or an input a sum adds to a dataset with no provider choice
            would be moved to another provider scope.
    """
    providers = by_axis.get(PROVIDER_AXIS, {})
    unchosen = summed_beside_unchosen(requirements, providers.keys())
    targets: dict[tuple[str, str], tuple[str, str]] = {}
    for requirement_id, option_id in claims.items():
        basis = providers[requirement_id]
        beside = unchosen.get(requirement_id)
        if option_id != basis.active and beside is not None:
            raise Unservable(_stated_summed(basis, option_id, *beside))
        targets[(requirement_id, PROVIDER_AXIS)] = (option_id, requirement_id)
    for axis, held_bases in by_axis.items():
        bases = held_bases
        if axis == PROVIDER_AXIS:
            released = _wholes_claimed(
                steps, input_groups, bases, reads, targets, claims, compiles=compiles
            )
            for requirement_id in released:
                del targets[(requirement_id, axis)]
            bases = {
                requirement_id: replace(basis, wanted=None, stated=basis.held.stated(axis))
                if requirement_id in released
                else basis
                for requirement_id, basis in bases.items()
            }
        candidates: list[_Aligning] = []
        for step in steps:
            if not reads_on(step, axis):
                continue
            for group in input_groups[step.id]:
                inputs = [
                    basis
                    for requirement_id, basis in bases.items()
                    if requirement_id in group.members
                ]
                if len(inputs) < 2:
                    continue
                aligns = _aligns(step, axis)
                own = _shared_basis(inputs) if aligns else None
                candidates.append(_Aligning(step, group, inputs, aligns, own))
        # Each candidate counting its inputs on one option, by its index in
        # `candidates`, with the option its inputs share.
        aligning = [
            (index, own)
            for index, candidate in enumerate(candidates)
            if (own := candidate.own) is not None
        ]
        while True:
            chosen = _chosen_options([(candidates[index], own) for index, own in aligning], bases)
            counted: dict[str, set[str]] = {}
            for (index, _), target in zip(aligning, chosen, strict=True):
                for basis in candidates[index].inputs:
                    counted.setdefault(basis.requirement_id, set()).add(target)
            moved = {
                move
                for candidate in candidates
                for move in _sides_one_series(
                    candidate.group, bases, reads, axis, targets, counted, compiles=compiles
                )
            }
            # The inputs of a calculation kept apart stay on their own options.
            aligned = {index for index, _ in aligning}
            held = {
                basis.requirement_id
                for index, candidate in enumerate(candidates)
                if candidate.own is not None and index not in aligned
                for basis in candidate.inputs
            }
            kept = [
                (index, own)
                for (index, own), target in zip(aligning, chosen, strict=True)
                if not any(
                    (basis.requirement_id, target) in moved
                    or (basis.requirement_id in held and target != basis.own)
                    for basis in candidates[index].inputs
                )
            ]
            if len(kept) == len(aligning):
                break
            aligning = kept
        uncompiled = _conflicts_uncompiled(
            [
                (candidates[index], target)
                for (index, _), target in zip(aligning, chosen, strict=True)
            ],
            axis,
            targets,
            compiles=compiles,
        )
        if uncompiled:
            raise Unservable(bases_unaligned(uncompiled, by_axis))
        aligned = {index for index, _ in aligning}
        for index, candidate in enumerate(candidates):
            if index in aligned:
                continue
            # A group left unaligned to keep two sides apart refuses as one
            # whose inputs declare different provider options does, on every input.
            kept_apart = candidate.own is not None
            _refuse_double_count(
                candidate.step,
                axis,
                [
                    _counted_on(basis, basis.own)
                    for basis in candidate.inputs
                    if basis.stated or not candidate.aligns or kept_apart
                ],
                view=view,
                proposer=proposer,
            )
        for (index, _), target in zip(aligning, chosen, strict=True):
            candidate = candidates[index]
            for basis in candidate.inputs:
                _claim(targets, basis, axis, target, candidate.step, view=view, proposer=proposer)
                beside = unchosen.get(basis.requirement_id)
                if axis == PROVIDER_AXIS and target != basis.active and beside is not None:
                    stated_on = any(other.wanted == target for other in candidate.inputs)
                    raise Unservable(
                        _summed_input_moved(
                            candidate.step, basis, target, *beside, stated=stated_on
                        )
                    )
            _refuse_double_count(
                candidate.step,
                axis,
                [_counted_on(basis, target) for basis in candidate.inputs],
                view=view,
                proposer=proposer,
            )
    return targets


def _wholes_claimed(
    steps: Sequence[EvidenceRequirement],
    input_groups: Mapping[str, Sequence[InputGroup]],
    bases: Mapping[str, InputBasis],
    reads: Mapping[str, tuple[str, Reads]],
    targets: Mapping[tuple[str, str], tuple[str, str]],
    claims: Mapping[str, str],
    *,
    compiles: Mapping[tuple[str, tuple[str, ...]], str],
) -> frozenset[str]:
    """The inputs of `claims` whose declared option names the other side of their
    calculation: a side is counted on it already, and counting this one there too would
    put both on one series (`_sides_one_series`).

    The user's words state one option for the question, and each read that offers it
    declares it. "What share of US ODA goes to multilaterals" states the multilateral
    option of its part, and the total it is a share of offers that option as well. Of a
    share only the denominator is released: a numerator released would be the whole over
    its part, above 100%."""
    unclaimed = {
        requirement_id: replace(basis, wanted=None) for requirement_id, basis in bases.items()
    }
    counted = {requirement_id: {option} for requirement_id, option in claims.items()}
    return frozenset(
        requirement_id
        for step in steps
        if reads_on(step, PROVIDER_AXIS)
        for group in input_groups[step.id]
        for requirement_id, option in _sides_one_series(
            group, unclaimed, reads, PROVIDER_AXIS, targets, counted, compiles=compiles
        )
        if any(bases[held].active == option for held in group.members & bases.keys())
        and not (
            isinstance(step, ShareOfRequirement)
            and group.sides is not None
            and requirement_id in {leaf for leaf, _ in group.sides[0].leaves}
        )
    )


def _conflicts_uncompiled(
    aligning: Sequence[tuple[_Aligning, str]],
    axis: str,
    targets: Mapping[tuple[str, str], tuple[str, str]],
    *,
    compiles: Mapping[tuple[str, tuple[str, ...]], str],
) -> list[Realignment]:
    """The compiles to ask for before an input two calculations want on different
    options of `axis` is refused (`_claim`): each move of such an input, by a
    calculation with two sides, onto options no pin is compiled on yet (`compiles`).

    Whether a move puts a calculation's two sides on one series is known only once
    its compile is read (`_sides_one_series`), and a calculation whose move would is
    left unaligned, which can settle the input on one option. So "what share of US
    ODA goes to multilaterals" beside a comparison of the total with France's
    bilateral ODA compiles the total on the multilateral row first: the compile is
    the numerator's own dataset, the share keeps the total where it is, and the
    comparison alone moves it. `aligning` holds each aligning group with the option
    it counts its inputs on, and `targets` the options taken on earlier axes and
    each declared one (`declared_claims`)."""
    wanted: dict[str, set[str]] = {}
    sided: dict[str, dict[str, str]] = {}
    bases: dict[str, InputBasis] = {}
    for candidate, target in aligning:
        for basis in candidate.inputs:
            bases[basis.requirement_id] = basis
            wanted.setdefault(basis.requirement_id, set()).add(target)
            if candidate.group.sides is not None:
                sided.setdefault(basis.requirement_id, {}).setdefault(target, candidate.step.id)
    realign: list[Realignment] = []
    for requirement_id, moves in sided.items():
        held = targets.get((requirement_id, axis))
        if len(wanted[requirement_id] | ({held[0]} if held is not None else set())) < 2:
            continue
        basis = bases[requirement_id]
        actives = dict(basis.held.actives)
        others = {
            other: targets.get((requirement_id, other), (active, ""))[0]
            for other, active in actives.items()
            if other != axis
        }
        for target, step_id in sorted(moves.items()):
            counted = {**others, axis: target}
            moved = in_compile_order(o for a, o in counted.items() if o != actives.get(a))
            if moved and (basis.pin, moved) not in compiles:
                realign.append(Realignment(basis.pin, moved, requirement_id, step_id))
    return realign


class _Aligning(NamedTuple):
    """One group of inputs a calculation reads on one axis (`_alignment_targets`).

    `aligns` says the calculation counts them on one option (`_aligns`), and
    `own` is the option they share (`_shared_basis`), `None` where it leaves
    them on their own.
    """

    step: EvidenceRequirement
    group: InputGroup
    inputs: list[InputBasis]
    aligns: bool
    own: str | None


def _chosen_options(
    aligning: Sequence[tuple[_Aligning, str]], bases: Mapping[str, InputBasis]
) -> list[str]:
    """The option each group of `aligning`, with the option its own inputs share,
    counts its inputs on, in order.

    The groups sharing an input are joined, and each takes the option its
    joined inputs share (`_shared_basis`), or its own where they were stated on
    different options, which `_claim` refuses where it moves an input another
    group counts on another option.
    """
    joined_groups: list[set[str]] = []
    for candidate, _ in aligning:
        joined = {basis.requirement_id for basis in candidate.inputs}
        for held in [held for held in joined_groups if held & joined]:
            joined |= held
            joined_groups.remove(held)
        joined_groups.append(joined)
    shared = {
        requirement_id: _shared_basis([b for r, b in bases.items() if r in joined])
        for joined in joined_groups
        for requirement_id in joined
    }
    return [shared[candidate.inputs[0].requirement_id] or own for candidate, own in aligning]


def _sides_one_series(
    group: InputGroup,
    bases: Mapping[str, InputBasis],
    reads: Mapping[str, tuple[str, Reads]],
    axis: str,
    targets: Mapping[tuple[str, str], tuple[str, str]],
    counted: Mapping[str, Collection[str]],
    *,
    compiles: Mapping[tuple[str, tuple[str, ...]], str],
) -> frozenset[tuple[str, str]]:
    """The moves alignment on `axis` makes that put the two sides of `group`, a
    comparison's, sum's, share's or quotient's, on one series: each input moved
    and the option it moves to.

    Two sides read one series where their derivations (`_side_derivations`)
    hold one shape and each pair of leaves at one position reads one series, so
    a total compared with an average of one series reads two, and a total by
    year over the series itself reads one. Two leaves with a choice on `axis`
    (`bases`) read one series where they read alike (`InputBasis.reads`: one
    period, one set of entities, one frame) and, on the options each is
    counted on, compile to one series (`_LeafReading`). Those options are, on
    `axis`, an option `counted` gives or the input's own, on an earlier axis
    the one in `targets`, and on any other its own (`_Origin.actives`). Where
    neither has a choice on `axis`, two leaves read one series where their pins hold
    one and they read it alike (`reads`, by requirement id), or, where
    `reads` holds nothing for either, as a declared whole, are one
    requirement. `counted` holds every option any aligning group counts an
    input on, so a pair is caught on whichever group moves it, in any step
    order. Two sides on one series before alignment moves an input are left
    alone, since alignment did not put them there. A group with no sides
    (`InputGroup.sides`) has none to keep apart.

    A leaf on its own options compiles to its pin's series (`_Origin.series`),
    and one moved to other options to the series of the pin compiled from its
    pin on them (`compiles`, by that pin and the options moved). Until that pin
    is compiled, only a leaf of its part on those options is known to read it,
    so the compile alignment asks for (`Realignment`) is read on the next
    proposal, and a move onto the other side's series is caught there.
    """
    if group.sides is None:
        return frozenset()
    first, second = group.sides
    if first.shape != second.shape:
        return frozenset()

    def readings(leaf: tuple[str, str | None]) -> list[tuple[str | None, object]]:
        """Each option `leaf` can be counted on along `axis`, with the series it reads there."""
        requirement_id, _ = leaf
        basis = bases.get(requirement_id)
        if basis is None:
            read = reads.get(requirement_id)
            # A leaf with nothing read of it, as a declared whole, is only itself.
            return [(None, read if read is not None else requirement_id)]
        actives = dict(basis.held.actives)
        others = {
            held: targets.get((requirement_id, held), (active, ""))[0]
            for held, active in actives.items()
            if held != axis
        }
        counted_on: list[tuple[str | None, object]] = []
        # An input claimed on an option (`InputBasis.wanted`) is counted on it alone.
        options_read = (
            {basis.own}
            if basis.wanted is not None
            else {basis.active, *counted.get(requirement_id, ())}
        )
        for option in sorted(options_read):
            options = {**others, axis: option}
            moved = in_compile_order(o for held, o in options.items() if o != actives[held])
            series = compiles.get((basis.pin, moved)) if moved else basis.held.series
            reading = _LeafReading(
                reads=basis.reads,
                origin=basis.held.series,
                options=frozenset(options.items()),
                series=series,
            )
            counted_on.append((option, reading))
        return counted_on

    pairs = list(zip(first.leaves, second.leaves, strict=True))

    def matched(
        position: int, chosen: dict[str, tuple[str | None, object]]
    ) -> Iterable[dict[str, tuple[str | None, object]]]:
        """Each reading of every leaf, extending `chosen`, under which the pairs from `position` on read one series."""
        if position == len(pairs):
            yield chosen
            return
        one, other = pairs[position]
        for one_reading in [chosen[one[0]]] if one[0] in chosen else readings(one):
            held = {**chosen, one[0]: one_reading}
            for other_reading in [held[other[0]]] if other[0] in held else readings(other):
                if _readings_meet(one_reading[1], other_reading[1]):
                    yield from matched(position + 1, {**held, other[0]: other_reading})

    moves = [
        {
            (requirement_id, option)
            for requirement_id, (option, _) in chosen.items()
            if option is not None and option != bases[requirement_id].own
        }
        for chosen in matched(0, {})
    ]
    # A reading moving nothing is the two sides on one series before alignment.
    if not all(moves):
        return frozenset()
    return frozenset().union(*moves)


@dataclass(frozen=True)
class _LeafReading:
    """One leaf of a calculation's side with a choice on the aligned axis, as it reads
    on the `options` it is counted on, by axis (`_sides_one_series`): what it
    reads of its pin (`reads`), the series its pin holds (`origin`), and the series those
    options compile to (`series`), `None` where no pin compiled on them is held."""

    reads: Reads
    origin: str
    options: frozenset[tuple[str, str]]
    series: str | None

    def one_series(self, other: _LeafReading) -> bool:
        """Whether `other` reads this series: read alike, and, of one origin, on one set
        of options, which is what an origin compiles from, or, of two, compiled to one
        series."""
        if self.reads != other.reads:
            return False
        if self.origin == other.origin:
            return self.options == other.options
        return self.series is not None and self.series == other.series


def _readings_meet(one: object, other: object) -> bool:
    """Whether two leaves' readings in `_sides_one_series` read one series."""
    if isinstance(one, _LeafReading) and isinstance(other, _LeafReading):
        return one.one_series(other)
    return one == other


def _counted_on(basis: InputBasis, option_id: str) -> InputBasis:
    """`basis` as its input is counted once aligned on `option_id` (`_alignment_targets`)."""
    if basis.active == option_id:
        return basis
    return replace(basis, active=option_id)


def _refuse_double_count(
    step: EvidenceRequirement,
    axis: str,
    inputs: Sequence[InputBasis],
    *,
    view: SessionView,
    proposer: Proposer,
) -> None:
    """Refuse a sum whose `inputs`, each on the option of `axis` it is counted on,
    count one provider's flows twice (`_double_counted`): of a sum aligning them,
    every input on the option it aligns to, or those the user stated where they
    stated different ones, and of one leaving a provider difference, every one.

    Raises:
        Unservable: When two such inputs, on scopes counting one money
            (`_shared_money`), can count one flow (`_Flows.meet`) in a year both
            read (`Reads.years_meet`).
    """
    if axis != PROVIDER_AXIS or not isinstance(step, SumOfRequirement):
        return
    pair = _double_counted(inputs)
    if pair is None:
        return
    first, other = pair
    money = _shared_money(first, other)
    shared = " and ".join(MONEY_WORDS[held] for held in sorted(money))
    wider = _wider(first, other)
    counted = (
        f"both count {shared}"
        if wider is None
        else f"the figure counted as {wider.label(wider.active)} already holds {shared}"
    )
    spending = next(
        (
            f", since the donors of {basis.requirement_id!r} "
            "may include multilateral organisations, whose outflows spend the core contributions "
            "their funders paid them"
            for basis in (first, other)
            if "multilateral" in basis.held.own_flows
            and "multilateral" in money
            and "bilateral" in _streams(basis)
        ),
        "",
    )
    raise Unservable(
        basis_unservable_for_view(
            view,
            proposer,
            step_id=step.id,
            requirement_id=other.requirement_id,
            spec_id=other.pin,
            option_id=first.active,
            reason=(
                f"{step.id!r} adds {first.requirement_id!r}, counted as "
                f"{first.label(first.active)}, to {other.requirement_id!r}, "
                f"counted as {other.label(other.active)}, and {counted}{spending}, "
                "so the sum counts them twice"
            ),
        )
    )


def _streams(basis: InputBasis) -> frozenset[ProviderStream]:
    """The streams `basis`'s active provider scope counts, every one where it states none."""
    scope = _active_scope(basis)
    return PROVIDER_STREAMS[scope] if scope is not None else frozenset(get_args(ProviderStream))


def _claim(
    targets: dict[tuple[str, str], tuple[str, str]],
    basis: InputBasis,
    axis: str,
    target: str,
    step: EvidenceRequirement,
    *,
    view: SessionView,
    proposer: Proposer,
) -> None:
    """Count `basis` on `target` along `axis` for `step` in `targets`, unless
    another calculation counts it on another option or its dataset does not
    serve `target`.

    Raises:
        Unservable: With `PROVIDERS_UNALIGNED` for a provider scope the input's
            dataset does not serve, else `OPERATION_UNSUPPORTED`.
    """
    held_target, held_by = targets.setdefault((basis.requirement_id, axis), (target, step.id))
    option = basis.choice.option(target)
    unserved = option is None or option.status == "unavailable"
    if held_target == target and unserved and axis == PROVIDER_AXIS:
        raise Unservable(
            _providers_unaligned(step, basis, target, permit=view.record_optional_decline)
        )
    if held_target != target:
        reason = (
            f"{basis.requirement_id!r} is also an input of {held_by!r}, which "
            f"counts it as {basis.label(held_target)}, and one dataset "
            "requirement is counted one way"
        )
    elif unserved:
        reason = (
            f"{step.id!r} counts its inputs as {basis.label(target)}, and "
            f"{basis.requirement_id!r}'s dataset, counted as "
            f"{basis.label(basis.active)}, is not served that way"
        )
    else:
        return
    raise Unservable(
        basis_unservable_for_view(
            view,
            proposer,
            step_id=step.id,
            requirement_id=basis.requirement_id,
            spec_id=basis.pin,
            option_id=target,
            reason=reason,
        )
    )


def _summed_input_moved(
    step: EvidenceRequirement,
    basis: InputBasis,
    target: str,
    summed: SumOfRequirement,
    unchosen: str,
    *,
    stated: bool,
) -> dict[str, object]:
    """The `PROVIDERS_UNALIGNED` problem for an input of `step` that aligning on
    `target` would move, which `summed` adds to `unchosen`, a dataset with no
    provider choice (`summed_beside_unchosen`). The repair states every side
    `step` combines one way, so nothing moves: each as a `sum_of`, or each as one
    dataset requirement counted as `target`, and only the second where `stated`,
    `target` being the provider option the user's words ask for, which a sum of
    bilateral aid and an imputed series does not state. `detail` names the input as
    `_providers_unaligned`'s does."""
    moved, label = basis.requirement_id, basis.label(target)
    each = (
        f"each as one dataset requirement declaring {target!r} in `scope_options`, with no "
        f"`sum_of`, {moved!r} pinning {basis.pin} in place of {summed.id!r} and its inputs"
        if stated
        else f"each as a `sum_of` as {summed.id!r} is, or each as one dataset requirement "
        f"counted as {label}, with no `sum_of`"
    )
    return problem(
        ProblemCode.PROVIDERS_UNALIGNED,
        f"{step.id!r} counts its inputs on one provider scope, {label}, which moves "
        f"{moved!r} off {basis.label(basis.active)}. {summed.id!r} adds {moved!r} to "
        f"{unchosen!r}, whose dataset has no provider choice, so nothing on record tells "
        f"whether {moved!r} counted as {label} already holds what {unchosen!r} adds. State "
        f"every side {step.id!r} combines the same way: {each}.",
        outcome=Outcome.INVALID_INPUT,
        detail={
            "requirement_id": moved,
            "provider": {
                "step_id": step.id,
                "requirement_id": moved,
                "spec_id": basis.pin,
                "option_id": target,
                "sum_id": summed.id,
                "unchosen_id": unchosen,
            },
        },
    )


def _stated_summed(
    basis: InputBasis, option_id: str, summed: SumOfRequirement, unchosen: str
) -> dict[str, object]:
    """The `PROVIDERS_UNALIGNED` problem for an input declaring `option_id`, which
    `summed` adds to `unchosen`, a dataset with
    no provider choice (`summed_beside_unchosen`). Counted as stated, the sum may
    count what `unchosen` adds twice, as bilateral plus imputed multilateral aid
    added to imputed multilateral aid does. The repair is one requirement counted as
    stated. `detail` names the input as `_summed_input_moved`'s does."""
    moved, label = basis.requirement_id, basis.label(option_id)
    return problem(
        ProblemCode.PROVIDERS_UNALIGNED,
        f"{moved!r} declares {label}, and {summed.id!r} "
        f"adds it to {unchosen!r}, whose dataset has no provider choice, so nothing on record "
        f"tells whether {moved!r} counted as {label} already holds what {unchosen!r} adds. "
        f"State {summed.id!r} as one dataset requirement under that id pinning {basis.pin} "
        f"declaring {option_id!r} in `scope_options`, in place of the sum and its inputs, "
        "and remove the decisions only they cite.",
        outcome=Outcome.INVALID_INPUT,
        detail={
            "requirement_id": moved,
            "provider": {
                "step_id": summed.id,
                "requirement_id": moved,
                "spec_id": basis.pin,
                "option_id": option_id,
                "sum_id": summed.id,
                "unchosen_id": unchosen,
            },
        },
    )


def _providers_unaligned(
    step: EvidenceRequirement,
    basis: InputBasis,
    target: str,
    *,
    permit: Callable[[UnsupportedOperation], None],
) -> dict[str, object]:
    """Record and return the `PROVIDERS_UNALIGNED` problem for an input of `step` its
    dataset does not serve on `target`, the provider scope `step`'s other inputs are
    counted on.

    The planner can repair it: declare a share's total the part over every
    provider, donor or recipient (`DatasetRequirement.whole_of`), or pin an
    input counted on that scope. A total over every sector has no `whole_of`,
    so the planner pins it as a total of its own. Declaring each input's own
    option is named only for a user who asked for that input's source, so the
    planner does not take it as a way past the refusal. Where no repair applies, the calculation is declined: `permit`
    records an `unsupported_ask` decline as optional, so the decline is earned
    and a repaired plan owes none. `detail.requirement_id` names the input, as
    every refusal about one requirement does, for its sentence
    (`harness.cards.plan_card.sentences`).
    """
    permit(UnsupportedOperation.UNSUPPORTED_ASK)
    return problem(
        ProblemCode.PROVIDERS_UNALIGNED,
        f"{step.id!r} subtracts, divides or adds its inputs, so they count one provider scope, "
        f"{basis.label(target)}, and {basis.requirement_id!r}'s dataset counts "
        f"{basis.label(basis.active)} and is not served that way. Align them: when "
        f"{step.id!r} is a share of a figure in its total over every donor or recipient, or over "
        "the whole flow_scope, state that total with `whole_of` naming its part and that axis. "
        "A total over every sector takes no `whole_of`: pin it as a total of its own. Otherwise pin "
        "for "
        f"{basis.requirement_id!r} a dataset counted as {basis.label(target)}. Declare "
        f"each input's own option in `scope_options` only when the user asked for "
        f"{basis.requirement_id!r}'s source as it stands. When none of these applies, record "
        f"the part of the question asking for {step.id!r} in `declined` with code "
        f"{UnsupportedOperation.UNSUPPORTED_ASK.value!r}.",
        outcome=Outcome.INVALID_INPUT,
        detail={
            "requirement_id": basis.requirement_id,
            "provider": {
                "step_id": step.id,
                "requirement_id": basis.requirement_id,
                "spec_id": basis.pin,
                "option_id": target,
            },
        },
    )


def _double_counted(kept: Sequence[InputBasis]) -> tuple[InputBasis, InputBasis] | None:
    """The first two inputs of `kept`, the inputs of a sum each on the option it is
    counted on, whose options count one money (`_shared_money`) by different
    streams and can count one flow, over the years both read (`Reads.years_meet`) in the
    parts both hold (`_Flows.meet`); `None` when none can.

    Two inputs count a money by different streams where they hold different
    options. On one option they do only where their reporters differ: Search
    states different money for their own flows (`_Origin.own_flows`), as DAC
    countries' inclusive aid and IDA's outflows on the inclusive scope both count
    the donors' aid through multilaterals, one as an imputed share and one as what
    IDA spends; or their own flows' money is unknown (`ANY_REPORTERS`) and the two
    bind different donors (`_same_donors`), as two organisations Search states
    nothing of may be one's outflows beside the other's imputed share of them. The
    same donors on one option count each money by the same streams, whatever those
    donors are, so ODA to Kenya plus ODA to Africa, regional, from all donors on the
    inclusive scope counts nothing twice by provider scope; whether the two parts'
    flows overlap is no question of provider scope.

    `_refuse_double_count` gives the inputs (`_alignment_targets`)."""
    return next(
        (
            (first, other)
            for index, first in enumerate(kept)
            for other in kept[index + 1 :]
            if (
                first.active != other.active
                or first.held.own_flows != other.held.own_flows
                or (first.held.own_flows == ANY_REPORTERS and not _same_donors(first, other))
            )
            and _shared_money(first, other)
            and first.reads.years_meet(other.reads)
            and first.held.flows.meet(other.held.flows)
        ),
        None,
    )


def _same_donors(first: InputBasis, other: InputBasis) -> bool:
    """Whether `first` and `other` bind one donor population: the same donors
    (`_Flows.donors`), or both leave the donor role open on one dataset
    (`block_dataset`). A dataset Search names on neither
    block reads as two populations."""
    donors = first.held.flows.donors
    if donors != other.held.flows.donors:
        return False
    if donors:
        return True
    dataset = block_dataset(first.held.block).ref
    return dataset is not None and dataset == block_dataset(other.held.block).ref


def _wider(first: InputBasis, other: InputBasis) -> InputBasis | None:
    """Of `first` and `other`, the input whose active provider scope holds every stream
    the other's counts (`holds_streams`) and every money
    (`_money`); `None` where neither does or an input's active option states no
    scope."""
    first_scope, other_scope = _active_scope(first), _active_scope(other)
    if first_scope is None or other_scope is None:
        return None
    if holds_streams(first_scope, other_scope) and _money(other) <= _money(first):
        return first
    if holds_streams(other_scope, first_scope) and _money(first) <= _money(other):
        return other
    return None


def _shared_money(first: InputBasis, other: InputBasis) -> frozenset[ProviderMoney]:
    """The money `first` and `other`, on the provider options they hold active, both
    count by different streams (`_money`).

    On different options, or one stating no scope, that is every money both count.
    On one option a stream both count counts each input's money the same way, so
    they share money only where one input's reporters' own flows, the bilateral
    stream, count the multilateral money the option's other streams count for the
    other: IDA's outflows beside the US's imputed share of them. US bilateral aid
    beside IDA's, both counting bilateral flows alone, share none, whatever IDA is,
    and neither do two inputs on an option that counts no reporter's own flows
    (`flow_scope:multilateral`, core contributions alone)."""
    scope = _active_scope(first)
    if first.active != other.active or scope is None:
        return _money(first) & _money(other)
    if "bilateral" not in PROVIDER_STREAMS[scope]:
        return frozenset()
    # No own flows: the money the option's streams other than the bilateral one count.
    pooled = scope_money(scope, own_flows=frozenset())
    return (first.held.own_flows | other.held.own_flows) & pooled


def _money(basis: InputBasis) -> frozenset[ProviderMoney]:
    """The money `basis` counts on the provider option it holds active
    (`scope_money`), its reporters' own flows counting what
    its donors are (`_Origin.own_flows`); any money where the option states no scope."""
    return scope_money(_active_scope(basis), own_flows=basis.held.own_flows)


def _active_scope(basis: InputBasis) -> ProviderScope | None:
    """The provider scope `basis`'s active option counts (`ScopeAlternative.provider_scope`),
    `None` where the option states none or the choice lists no such option."""
    option = basis.active_option
    return option.provider_scope if option is not None else None


def _shared_basis(inputs: Sequence[InputBasis]) -> str | None:
    """The option `inputs` are counted on together on their axis, or `None` when the user stated different ones.

    The one option the user stated on any of them (`InputBasis.stated`),
    else the one the narrowest part is counted on (`_part_rank`), the first
    such input on a tie.
    """
    stated = {basis.own for basis in inputs if basis.stated}
    if len(stated) > 1:
        return None
    return next(iter(stated)) if stated else max(inputs, key=lambda b: b.held.rank).own


def _aligns(step: EvidenceRequirement, axis: str) -> bool:
    """Whether `step` counts its inputs on one option of `axis`: every calculation
    on the measure basis, and on the provider scope a comparison, share,
    quotient or sum (`PROVIDER_ALIGNED`). Inputs declaring different options keep
    their own (`_shared_basis`)."""
    if axis != PROVIDER_AXIS:
        return True
    return isinstance(step, PROVIDER_ALIGNED)
