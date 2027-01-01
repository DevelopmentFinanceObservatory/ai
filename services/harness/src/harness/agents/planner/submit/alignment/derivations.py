"""Aligning each calculation's inputs on one basis, with the derivation, double-count and provider
checks it runs.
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
    """This call's requirements, the compile each input or declared whole moves to, and each pinned
    input's provider record; or the refusal that stops the plan.

    On each axis of `ALIGNED_AXES` a calculation's inputs are counted on one option, unless the user
    stated different ones or its two sides would then read one series. Some refusals ask
    `with_source_reads` for a read, after which the plan is proposed again.

    An unpinned input is pinned first, since its basis is unknown until then. A declared whole is
    left out of alignment and compiled last, from its part's final pin. A moved input is restated on
    the pin it states, since `admit` derives its decisions there and pins it to the compile last.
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
    # Alignment leaves a declared whole alone. It is compiled from its part's final pin below.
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
    """The `SHARE_OF_ITSELF` problem for the first share or quotient whose two sides read one
    series.

    Sides read one series where they have one shape and each pair of leaves reads one series alike,
    on the pins alignment moves them to. A pooled share, and a quotient by the denominator's one
    total, divide by a sum of members and are left alone.

    So is a share the user's pick on the plan card put on one series, or keeps whole: the planner
    cannot undo the pick. Where the replan rewrote both sides, the planner put them there, and the
    share is refused.
    """
    by_id = {requirement.id: requirement for requirement in requirements}

    reads: dict[str, Sequence[str]] = {
        input_id: () for requirement in requirements for input_id in inputs_of(requirement)
    }
    reads |= {requirement.id: inputs_of(requirement) for requirement in requirements}

    def kept_whole(step: EvidenceRequirement) -> bool:
        return pick is not None and reached(step.id, reads) <= pick.kept_requirements.keys()

    def picked_onto(side: Derivation, other: Derivation) -> bool:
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
            # The order the entities are listed in changes the revision and none of the rows
            # retrieved.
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
    """The `SHARE_OF_ITSELF` problem for `step`. The planner has no tool to compile a pin onto an
    option, so the message names the route it can take: leave the numerator unpinned and name its
    part in Search's words.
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


# The fields through which a derived requirement names a requirement it reads.
_READ_FIELDS = frozenset({"input_id", "left_id", "right_id"})


def _derivation(
    side: RequirementSide,
    requirements: Mapping[str, EvidenceRequirement],
    source_of: Callable[[str], SelectedSource | None],
) -> Derivation:
    """The derivation of `side`, down to every dataset requirement beneath it.

    A step that leaves its input's frame as it is counts as its input. Each requirement is derived
    once, so a dataset requirement is one leaf however often it is read, and a chain whose steps
    each read the one below twice takes one derivation per step.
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
    """The entity `side` narrows its input to, `None` where it narrows nothing. Naming an entity of
    a dataset requirement with one series keeps every row, so it narrows nothing.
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
    """`requirement`'s fields but its id and decisions, each list whose order computes nothing
    sorted: a filter's predicates and their entities, and an aggregate's `group_by`.
    """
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
    """The dataset requirement `requirement` reads, where the plan proves it leaves that frame as it
    is; else `None`. Two steps are proved so, each reading a dataset requirement directly:

    - a filter on every entity the dataset states under the predicate's role, and only those, where
      the dataset covers no party whole. With no role named, every entity must be under one role.
    - an aggregate summing by period over one series, since each year has one row.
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
    return None if dataset.source_spec_id is None else source_of(dataset.source_spec_id)


def _keeps_every_row(requirement: FilterRequirement, dataset: DatasetRequirement) -> bool:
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
    """Whether `dataset` retrieves one series. Must match the compiler's `_names_on_column`."""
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
    """The derivations of the two sides of a comparison, sum, share or quotient; `None` for any
    other step.
    """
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
    """The groups of requirements each calculation reading two or more inputs counts on one option,
    by its id. `InputGroup.sides` is set only where `source_of` is given.

    A share or quotient beneath another calculation is one figure, its inputs counted as the ratio
    settled them. A calculation over ratios alone aligns their numerators with each other and their
    denominators with each other, which leaves each ratio's contract between its two sides standing.
    """
    ratios = {
        requirement.id: requirement
        for requirement in requirements
        if isinstance(requirement, ShareOfRequirement | QuotientRequirement)
    }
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
    """The option each input of `steps` is counted on, by requirement id and axis, with the
    calculation that wants it.

    Calculations sharing an input take one option together. A calculation whose sides alignment
    would put on one series is left unaligned on that axis, which is what it contrasts, with every
    group that moved one of its inputs, until no group changes.

    Raises:
        Unservable: When one calculation's inputs cannot be counted on one option, or an input
            summed beside a dataset with no provider choice would change provider scope.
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
            # The inputs of a calculation kept apart stay on their options.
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
            # A group left unaligned to keep two sides apart refuses as one whose inputs declare
            # different provider options does, on every input.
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
    """The inputs of `claims` whose declared option names the other side of their calculation, where
    counting this one there too would put both on one series.

    The user's words state one option for the question, and each read that offers it declares it. Of
    a share only the denominator is released: a released numerator would be the whole over its part,
    above 100%.
    """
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
    """The compiles to ask for before an input two calculations want on different options of `axis`
    is refused.

    Whether a move puts a calculation's two sides on one series is known only once its compile is
    read, and such a calculation is left unaligned, which can settle the input on one option.
    """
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
    """One group of inputs on one axis. `own` is the option they share, if any."""

    step: EvidenceRequirement
    group: InputGroup
    inputs: list[InputBasis]
    aligns: bool
    own: str | None


def _chosen_options(
    aligning: Sequence[tuple[_Aligning, str]], bases: Mapping[str, InputBasis]
) -> list[str]:
    """The option each group of `aligning` counts its inputs on, in order. Groups sharing an input
    take the one their joined inputs share, or each its own where the user stated different ones,
    which `_claim` refuses on a conflict.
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
    """The moves alignment on `axis` makes that put the two sides of `group` on one series.

    `counted` has every option any group counts an input on, so a pair is caught on whichever group
    moves it. Two sides on one series before alignment are left alone. A move may be caught only on
    the next proposal, once its pin is compiled (`compiles`).
    """
    if group.sides is None:
        return frozenset()
    first, second = group.sides
    if first.shape != second.shape:
        return frozenset()

    def readings(leaf: tuple[str, str | None]) -> list[tuple[str | None, object]]:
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
    """One leaf read on `options`. `series` is `None` where no such compile is stored."""

    reads: Reads
    origin: str
    options: frozenset[tuple[str, str]]
    series: str | None

    def one_series(self, other: _LeafReading) -> bool:
        """Whether `other` reads this series: read alike and, of one origin, on one set of options,
        or, of two, compiled to one series.
        """
        if self.reads != other.reads:
            return False
        if self.origin == other.origin:
            return self.options == other.options
        return self.series is not None and self.series == other.series


def _readings_meet(one: object, other: object) -> bool:
    if isinstance(one, _LeafReading) and isinstance(other, _LeafReading):
        return one.one_series(other)
    return one == other


def _counted_on(basis: InputBasis, option_id: str) -> InputBasis:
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
    """Refuse a sum whose `inputs`, each on the option it is counted on, count one provider's flows
    twice.

    Raises:
        Unservable: When two inputs on scopes counting one money can count one flow in a year
            both read.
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
    """The streams `basis`'s provider scope counts, every one where it states none."""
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
    """Count `basis` on `target` along `axis` for `step`.

    Raises:
        Unservable: `PROVIDERS_UNALIGNED` for a provider scope the input's dataset does not serve,
            else `OPERATION_UNSUPPORTED`, also where another calculation counts it on
            another option.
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
    """The `PROVIDERS_UNALIGNED` problem for an input aligning on `target` would move, which
    `summed` adds to a dataset with no provider choice. The repair states every side of `step`
    one way, so nothing moves: each as a `sum_of`, or each as one requirement counted as
    `target`. Only the second is offered where the user's words ask for `target` (`stated`),
    which a sum with an imputed series does not state.
    """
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
    """The `PROVIDERS_UNALIGNED` problem for an input declaring `option_id`, which `summed` adds to
    a dataset with no provider choice. Counted as stated, the sum may count what that dataset
    adds twice.
    """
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
    """The `PROVIDERS_UNALIGNED` problem for an input its dataset does not serve on `target`.

    Declaring each input's option is named only for a user who asked for that input's source, so the
    planner does not take it as a way past the refusal. `permit` records an optional decline, so a
    repaired plan owes none.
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
    """The first two inputs of a sum that count one money by different streams and can count one
    flow in a year both read.

    Two inputs on different options count by different streams. On one option they do only where
    their reporters differ: DAC countries' inclusive aid and IDA's outflows both count the donors'
    aid through multilaterals. Donors whose money is unknown may too, unless they are the same
    donors, who count each money alike. Whether two parts' flows overlap otherwise is no question of
    provider scope.
    """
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
    """Whether both bind the same donors, or leave the role open on one dataset."""
    donors = first.held.flows.donors
    if donors != other.held.flows.donors:
        return False
    if donors:
        return True
    dataset = block_dataset(first.held.block).ref
    return dataset is not None and dataset == block_dataset(other.held.block).ref


def _wider(first: InputBasis, other: InputBasis) -> InputBasis | None:
    """The input whose provider scope has every stream and money of the other's, if any."""
    first_scope, other_scope = _active_scope(first), _active_scope(other)
    if first_scope is None or other_scope is None:
        return None
    if holds_streams(first_scope, other_scope) and _money(other) <= _money(first):
        return first
    if holds_streams(other_scope, first_scope) and _money(first) <= _money(other):
        return other
    return None


def _shared_money(first: InputBasis, other: InputBasis) -> frozenset[ProviderMoney]:
    """The money both inputs count by different streams, on their active provider options.

    On different options that is every money both count. On one option they share money only where
    one's reporters' flows count the multilateral money the option's other streams count for the
    other: IDA's outflows beside the US's imputed share of them. US bilateral aid beside IDA's
    shares none.
    """
    scope = _active_scope(first)
    if first.active != other.active or scope is None:
        return _money(first) & _money(other)
    if "bilateral" not in PROVIDER_STREAMS[scope]:
        return frozenset()
    # The money the option's streams other than the bilateral one count.
    pooled = scope_money(scope, own_flows=frozenset())
    return (first.held.own_flows | other.held.own_flows) & pooled


def _money(basis: InputBasis) -> frozenset[ProviderMoney]:
    return scope_money(_active_scope(basis), own_flows=basis.held.own_flows)


def _active_scope(basis: InputBasis) -> ProviderScope | None:
    option = basis.active_option
    return option.provider_scope if option is not None else None


def _shared_basis(inputs: Sequence[InputBasis]) -> str | None:
    """The option `inputs` are counted on together on their axis, `None` when the user stated
    different ones: the one the user stated on any, else that of the narrowest part, the first on
    a tie.
    """
    stated = {basis.own for basis in inputs if basis.stated}
    if len(stated) > 1:
        return None
    return next(iter(stated)) if stated else max(inputs, key=lambda b: b.held.rank).own


def _aligns(step: EvidenceRequirement, axis: str) -> bool:
    """Whether `step` counts its inputs on one option of `axis`. On the provider scope only a
    comparison, share, quotient or sum does.
    """
    if axis != PROVIDER_AXIS:
        return True
    return isinstance(step, PROVIDER_ALIGNED)
