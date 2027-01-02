"""The session, proposer and admission records, the measure basis and provider scope of each
calculation input, and the refusals they raise.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from typing import Any, Literal, NamedTuple, Protocol, cast

from common.apis.identity_view import engine_view
from pydantic import JsonValue

from harness.agents.planner.submit.alignment.pins import (
    ALIGNED_AXES,
    BASIS_AXIS,
    MIXED,
    NARROWING_SLOTS,
    PROVIDER_ALIGNED,
    Realignment,
    ScopeRead,
    SearchedPin,
    Unpinned,
    WindowWanted,
    unpinned,
)
from harness.pipeline.evidence.entities import own_parties
from harness.pipeline.prices import AbsorbedRows, PricesAnswers
from harness.pipeline.results import Action, Outcome, ProblemCode, problem
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.pipeline.translation.stated_drop import (
    STATED_DROP_STATUS,
    StatedDropAnswer,
    accepted_drops,
    note_stated_drop,
    offers_current_prices,
    stated_drop_answer,
)
from harness.plan.model.decisions import ScopeWords
from harness.plan.model.plan import DecisionPick, Plan, exact_codes
from harness.plan.model.requirements import (
    AlignedInput,
    ComparisonRequirement,
    DatasetRequirement,
    EvidenceRequirement,
    QuotientRequirement,
    ShareOfRequirement,
    SumOfRequirement,
    Unit,
    UnsupportedOperation,
    UnsupportedPlanError,
    inputs_of,
    reached,
    whole_of_fault,
)
from harness.plan.search.alternatives import (
    SWITCHED,
    AxisAlternatives,
    HeldScope,
    ScopeAlternative,
    answered_part,
    part_held,
)
from harness.plan.search.answer import (
    answer_exact_codes,
    dataset_id,
    source_of_answer,
)
from harness.plan.search.envelope import readable_source
from harness.plan.search.families import (
    UnreadSlotBindingError,
    countries_apart,
    definition_slot_codes,
    stat_var_reading_of,
)
from harness.plan.search.groups import is_country, mapping
from harness.plan.search.scope_choices import (
    ANY_REPORTERS,
    BILATERAL_REPORTERS,
    PROVIDER_AXIS,
    ProviderMoney,
    in_compile_order,
    option_axis,
    planner_axes,
)
from harness.plan.state.plan_slots import (
    SCOPE_UNREAD_BLOCK_KEY,
    AlignedPin,
    OwedAsk,
    PinSource,
    PinVerdict,
    WindowedPin,
    series_key,
)
from harness.plan.state.slot import SessionState
from harness.plan.terms.records import Breakdown, Period, StatVarReading
from harness.plan.terms.workflow import SelectedSource

type Combination = tuple[str, frozenset[str]]

logger = logging.getLogger(__name__)


class ReferralAnswers(NamedTuple):
    """What the user said to the asks raised after the pending referral.

    `picked` is in the order given, so a later answer about a choice comes after the one it
    replaces. `unanswered` has every candidate id of an ask with no answer, a skip included; an ask
    the tool refused offered nothing. `picked_ever` has the standing picks under any referral, each
    with the ids its question offered.
    """

    answered: bool
    picked: tuple[str, ...]
    unanswered: frozenset[str]
    picked_ever: Mapping[str, frozenset[str]]


class SessionView(Protocol):
    """The session a proposal is checked against. The four writes are the chain's only side effects;
    all but `record_admission` are made even though the call is refused.
    """

    @property
    def state(self) -> SessionState: ...

    def elected_spec_ids(self) -> frozenset[str]: ...

    def answers_since_referral(self) -> ReferralAnswers: ...

    def combination_picks(self) -> tuple[dict[Combination, str | None], bool]: ...

    def user_spoke_since(self, version: int) -> bool: ...

    def prices_answers(self) -> PricesAnswers:
        """The prices the user picked, by part, until released, with what was answered or released
        since the plan on record was recorded. A revision of the plan in code reads neither.
        """
        ...

    def switched_units(self) -> Mapping[str, Unit]:
        """Empty outside a revision that switches a unit row."""
        ...

    def revised_in_code(self) -> bool:
        """Whether the proposal is a card switch the server applies, with no model to answer a
        refusal.
        """
        ...

    def decision_pick(self) -> DecisionPick | None:
        """The option picked on the plan card that this entry replans for."""
        ...

    def record_unsupported(
        self, operation: UnsupportedOperation, owed: Sequence[OwedAsk] = ()
    ) -> None:
        """Record that a proposal was answered `unsupported`, owed by the asks `owed`."""
        ...

    def record_optional_decline(self, operation: UnsupportedOperation) -> None:
        """Permit a decline of `operation` for the rest of this planner entry, without requiring
        one.
        """
        ...

    def record_reduction_refused(self, asks: Iterable[int]) -> None: ...

    def record_admission(self, admission: Admission) -> None: ...


@dataclass(frozen=True)
class Proposer:
    """The tool a proposal came through. `call` is the tool a refusal's `action` names."""

    call: str

    def action(
        self, arguments: Mapping[str, JsonValue] | None = None, needs: tuple[str, ...] = ()
    ) -> Action:
        return Action(call=self.call, arguments=arguments or None, needs=needs)


@dataclass(frozen=True)
class Admission:
    """A plan the chain admitted, and what recording it writes.

    Each field replaces what is on record. `windowed_pins` is `None` when neither this plan nor the
    session has any, so nothing is written. `alignments` belong to this plan, so a fresh plan with
    none clears them. `rounds` is the proposal count the call brings the entry to.
    """

    plan: Plan
    rounds: int
    windowed_pins: tuple[WindowedPin, ...] | None
    alignments: tuple[AlignedInput, ...]
    pin_verdicts: tuple[PinVerdict, ...]
    unit_rows: AbsorbedRows


def invalid_plan(message: str) -> dict[str, object]:
    return problem(ProblemCode.INVALID_PLAN, message, outcome=Outcome.INVALID_INPUT)


def unsupported(exc: UnsupportedPlanError, proposer: Proposer) -> dict[str, object]:
    """The `UNSUPPORTED` problem for a calculation no plan can state. The `action` leaves the
    decline's `ask`, the user's words, to the model.
    """
    code = exc.operation.value
    return problem(
        ProblemCode.OPERATION_UNSUPPORTED,
        f"Unsupported: {exc}. This is a limit of the system, not a fault in the plan, so no "
        f"reshaping makes it work. Record the part of the question that asks for it in "
        f"`declined` with code {code!r}, in the user's words and, when the brief lists asks, "
        "with the ask's number as `ask_ref`, and plan only what can still be answered, such "
        "as each series on its own; when nothing can, propose `declined` alone, with no "
        "requirements. The user is told that part was not computed.",
        outcome=Outcome.UNSUPPORTED,
        action=proposer.action({"declined": [{"code": code}]}, needs=("declined.ask",)),
        detail={
            "operation": code,
            "requirement_ids": list(exc.requirement_ids),
            "reason": str(exc),
        },
    )


class SourceReadings:
    """The spec block and source of each spec_id, each read once. Every site of one proposal reads
    through one of these, so an unreadable block logs its warning once.
    """

    def __init__(
        self,
        block_of: Callable[[str], Mapping[str, Any] | None],
        answered_of: Callable[[str], PinSource | None] | None = None,
    ) -> None:
        self._block_of = block_of
        self._answered_of = answered_of
        self._blocks: dict[str, Mapping[str, Any] | None] = {}
        self._sources: dict[str, SelectedSource | None] = {}

    @classmethod
    def of_shown(cls, shown: Mapping[str, PinSource]) -> SourceReadings:
        return cls(
            lambda spec_id: pin_block(spec_id, shown), lambda spec_id: answered_pin(spec_id, shown)
        )

    def answered(self, spec_id: str) -> PinSource | None:
        return self._answered_of(spec_id) if self._answered_of is not None else None

    def block(self, spec_id: str) -> Mapping[str, Any] | None:
        if spec_id not in self._blocks:
            self._blocks[spec_id] = self._block_of(spec_id)
        return self._blocks[spec_id]

    def series(self, spec_id: str) -> str:
        shown = self.answered(spec_id)
        part = (shown.answer if shown is not None else None) or answered_part(self.block(spec_id))
        return series_key(
            shown.definition if shown is not None else None,
            dataset=dataset_id(part or {}) or spec_id,
        )

    def get(self, spec_id: str) -> SelectedSource | None:
        if spec_id not in self._sources:
            answered = self._answered_of(spec_id) if self._answered_of is not None else None
            if answered is not None and answered.answer:
                block = answered.block
                self._sources[spec_id] = (
                    readable_source(block, definition=answered.definition)
                    if block is not None
                    else _answer_source(answered.answer, answered.definition)
                )
            else:
                block = self.block(spec_id)
                self._sources[spec_id] = readable_source(block) if block is not None else None
        return self._sources[spec_id]


def _answer_source(
    part: Mapping[str, Any], definition: Mapping[str, Any] | None
) -> SelectedSource | None:
    try:
        return source_of_answer(part, definition=definition)
    except ValueError as exc:
        logger.warning("a /v2 part shown to the planner is not readable as a source: %s", exc)
        return None


@dataclass(frozen=True)
class InputBasis:
    """The option one requirement's pin is counted on, on one aligned axis.

    `pin` and `choice` are those the requirement states, before alignment moves it. `stated` is
    whether the user stated the option. `wanted` is the provider option the requirement declares.
    """

    requirement_id: str
    pin: str
    choice: AxisAlternatives
    active: str
    stated: bool
    held: _Origin
    reads: Reads
    wanted: str | None = None
    switched: bool = False

    @property
    def own(self) -> str:
        return self.wanted if self.wanted is not None else self.active

    @property
    def active_option(self) -> ScopeAlternative | None:
        return self.choice.option(self.active)

    def label(self, option_id: str) -> str:
        return self.choice.label(option_id)


class Reads(NamedTuple):
    """What one dataset requirement reads of the part its pin compiles to.

    `period` includes whether its end is open. `entities` are the refs the pin's source resolves the
    names to, so "United States" and "United States of America" read alike, or the case-folded name
    where it resolves none. The other fields shape the frame: each recipient's aid and the
    recipients' total read different series.
    """

    period: tuple[Period, bool]
    entities: frozenset[frozenset[tuple[str, str]] | str]
    across: frozenset[str]
    breakdown: Breakdown | None
    stat_vars: StatVarReading | None

    @classmethod
    def of(cls, requirement: DatasetRequirement, source: SelectedSource | None) -> Reads:
        return cls(
            period=(requirement.period, requirement.period_end_open),
            entities=frozenset(
                frozenset((member.role, member.ref) for member in members)
                if source is not None and (members := own_parties(entity, source))
                else entity.name.casefold()
                for entity in requirement.entities
            ),
            across=frozenset(requirement.across),
            breakdown=requirement.breakdown,
            stat_vars=reading(requirement, source),
        )

    def years_meet(self, other: Reads) -> bool:
        """Whether the two read a year in common, an open end reaching every later year."""
        (period, is_open), (theirs, is_theirs_open) = self.period, other.period
        return (is_open or theirs.start <= period.end) and (
            is_theirs_open or period.start <= theirs.end
        )


def reading(
    requirement: DatasetRequirement, source: SelectedSource | None
) -> StatVarReading | None:
    requested = (
        StatVarReading.SEPARATE if requirement.breakdown is not None else requirement.stat_vars
    )
    return requested if source is None else stat_var_reading_of(source, requested)


@dataclass(frozen=True)
class _Flows:
    """Where one part's flows lie, as its stored definition binds them.

    `donors` and `recipients` are empty for a part counting every one. A summable slot's code system
    gives each record one code and sibling codes add up to their parent, so two bindings sharing no
    code count no record in common. Other slots are left out, such as DAC1's aid type, where the
    total line includes the bilateral one.
    """

    donors: frozenset[str]
    recipients: frozenset[str]
    slots: Mapping[str, frozenset[str] | None]

    @classmethod
    def of_definition(
        cls, definition: Mapping[str, Any] | None, part: Mapping[str, Any] | None
    ) -> _Flows:
        """The flows of a `/v2` dataset. With no definition on record, or a slot bound in a form no
        reader reads, nothing is known, which keeps two parts together.
        """
        roles = _definition_roles(definition)
        try:
            codes = definition_slot_codes(definition, part or {}) or {}
        except UnreadSlotBindingError:
            codes = dict.fromkeys(NARROWING_SLOTS)
        return cls(
            donors=frozenset(roles.get("origin", ())),
            recipients=frozenset(roles.get("destination", ())),
            slots={
                prop: frozenset(admitted) if admitted is not None else None
                for prop, admitted in codes.items()
                if prop in NARROWING_SLOTS
            },
        )

    def meet(self, other: _Flows) -> bool:
        if countries_apart(self.donors, other.donors) or countries_apart(
            self.recipients, other.recipients
        ):
            return False
        for slot, codes in self.slots.items():
            theirs = other.slots.get(slot)
            if codes is not None and theirs is not None and codes.isdisjoint(theirs):
                return False
        return True


def _definition_rank(definition: Mapping[str, Any] | None) -> int:
    """How narrow a dataset is: 2 by a narrowing slot, 1 by a recipient, else 0."""
    bound = {
        slot.get("property")
        for slot in engine_view(definition or {}).get("slots") or ()
        if isinstance(slot, Mapping)
        and mapping(slot.get("binding")).get("state") in ("value", "set")
    }
    if bound & NARROWING_SLOTS:
        return 2
    return 1 if _definition_roles(definition).get("destination") else 0


def _definition_roles(definition: Mapping[str, Any] | None) -> dict[str, tuple[str, ...]]:
    return {
        column: tuple(party for party in parties if isinstance(party, str))
        for column, parties in mapping(engine_view(definition or {}).get("entities")).items()
        if isinstance(parties, list)
    }


@dataclass(frozen=True)
class _Origin:
    """A pin's origin as alignment reads it on every axis, parsed once per proposal.

    `rank` is how narrow its part is, `flows` where the part's flows lie, and `own_flows` the money
    its reporters' flows count. `basis_picked` is whether the user picked the dataset among ones
    counted on different measure bases, which states its basis.
    """

    pin: str
    series: str
    block: Mapping[str, Any] | None
    held: HeldScope
    answer: Mapping[str, Any] | None = None
    definition: Mapping[str, Any] | None = None
    basis_picked: bool = False

    @functools.cached_property
    def axes(self) -> dict[str, AxisAlternatives]:
        return {axis.axis: axis for axis in self.held.alternatives.axes}

    @functools.cached_property
    def rank(self) -> int:
        return _definition_rank(self.definition)

    @functools.cached_property
    def flows(self) -> _Flows:
        return _Flows.of_definition(self.definition, self.answer)

    @functools.cached_property
    def own_flows(self) -> frozenset[ProviderMoney]:
        donors = _definition_roles(self.definition).get("origin", ())
        if not donors:
            return ANY_REPORTERS
        return frozenset().union(*(_donor_money(donor) for donor in donors))

    @functools.cached_property
    def actives(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (axis.axis, axis.active.id) for axis in self.axes.values() if axis.active is not None
        )

    def settled(self, axis: str) -> str | None:
        return self.held.settled_by(axis)

    def stated(self, axis: str) -> bool:
        """Whether the user stated the option of `axis`: by the question's words, a switch or an
        earlier choice, on an axis not marked as the planner's, by the provider option of the
        searched words, or by a pick among datasets on different measure bases.
        """
        if axis == BASIS_AXIS and self.basis_picked:
            return True
        how = self.settled(axis)
        if how in (None, "assumed", "held"):
            return False
        read_in_words = axis == PROVIDER_AXIS and how == "asked"
        return axis not in planner_axes(self.block) or read_in_words

    def switched(self, axis: str) -> bool:
        """Whether the user switched `axis` on the plan card. A compile alignment asks for also
        reads as a switch, on an axis the block marks as the planner's.
        """
        return self.settled(axis) == SWITCHED and axis not in planner_axes(self.block)

    def chosen_earlier(self, axis: str) -> bool:
        return self.settled(axis) == "carried" and axis not in planner_axes(self.block)


class _Input(NamedTuple):
    """One requirement's pin. `held` is `None` with no choice on an aligned axis."""

    pin: str
    series: str
    held: _Origin | None
    reads: Reads


def read_inputs(
    requirements: Sequence[EvidenceRequirement],
    *,
    sources: SourceReadings,
    picked: Mapping[str, frozenset[str]] | None = None,
) -> dict[str, _Input]:
    picked = picked or {}
    held: dict[str, _Origin | None] = {}
    inputs: dict[str, _Input] = {}
    for requirement in requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.source_spec_id is None:
            continue
        pin = requirement.source_spec_id
        if pin not in held:
            origin = origin_of(pin, sources)
            held[pin] = origin and replace(
                origin, basis_picked=_basis_picked(picked.get(pin, frozenset()), sources)
            )
        inputs[requirement.id] = _Input(
            pin=pin,
            series=sources.series(pin),
            held=held[pin],
            reads=Reads.of(requirement, sources.get(pin)),
        )
    return inputs


def _basis_picked(offered: frozenset[str], sources: SourceReadings) -> bool:
    """Whether the `offered` datasets differ in measure basis, so that a pick states one."""
    bases = {
        dict(origin.actives).get(BASIS_AXIS)
        for spec_id in offered
        if (origin := origin_of(spec_id, sources)) is not None
    }
    return len(bases - {None}) > 1


def held_origin(pin: str, sources: SourceReadings) -> _Origin | None:
    block = sources.block(pin)
    shown = sources.answered(pin)
    answer = (shown.answer if shown is not None else None) or answered_part(block)
    if answer is not None:
        return _Origin(
            pin=pin,
            series=sources.series(pin),
            block=block,
            held=part_held(answer, block),
            answer=answer,
            definition=shown.definition if shown is not None else None,
        )
    return None


def origin_of(pin: str, sources: SourceReadings) -> _Origin | None:
    """`pin` as alignment reads it, `None` where it states no option on an aligned axis."""
    origin = held_origin(pin, sources)
    return origin if origin is not None and origin.axes.keys() & set(ALIGNED_AXES) else None


def input_bases(inputs: Mapping[str, _Input], *, axis: str) -> dict[str, InputBasis]:
    bases: dict[str, InputBasis] = {}
    for requirement_id, read in inputs.items():
        held = read.held
        if held is None:
            continue
        choice = held.axes.get(axis)
        if choice is None or choice.active is None:
            continue
        bases[requirement_id] = InputBasis(
            requirement_id=requirement_id,
            pin=read.pin,
            choice=choice,
            active=choice.active.id,
            stated=held.stated(axis),
            held=held,
            reads=read.reads,
            switched=held.switched(axis),
        )
    return bases


def _donor_money(donor: str) -> frozenset[ProviderMoney]:
    """The money `donor`'s flows count: bilateral for a country, else either."""
    return BILATERAL_REPORTERS if is_country(donor) else ANY_REPORTERS


def stated_drop_held(pin: SearchedPin | None, *, state: SessionState) -> StatedDropAnswer | None:
    """The stated choices the search `pin` left out, less those the user accepted this turn."""
    if pin is None or pin.status != STATED_DROP_STATUS or pin.spec_id is None:
        return None
    block = (pin.digest or {}).get("spec_block")
    return stated_drop_answer(
        pin.spec_id,
        block if isinstance(block, Mapping) else None,
        answer=pin.answer,
        accepted=accepted_drops(state),
    )


def stated_drops_refused(
    searchable: Sequence[DatasetRequirement],
    held: Mapping[str, SearchedPin],
    *,
    requirements: Sequence[EvidenceRequirement],
    view: SessionView,
    proposer: Proposer,
) -> None:
    """Refuse the first unpinned input whose search left out choices its words state that the user
    has not accepted. No dataset found counts the input as its words state, so the user picks a
    reading, or the planner removes the figure and declines the part asking for it.

    Raises:
        Unservable: `STATED_CHOICE_NOT_APPLIED` naming the input, every drop and the readings
            that may serve it.
    """
    for requirement in searchable:
        dropped = stated_drop_held(held.get(requirement_revision(requirement)), state=view.state)
        if dropped is not None:
            offered = dropped._replace(
                current_prices=offers_current_prices(requirement.id, requirements)
            )
            raise Unservable(
                _stated_choice_refused(requirement, offered, view=view, proposer=proposer)
            )


def _stated_choice_refused(
    requirement: DatasetRequirement,
    dropped: StatedDropAnswer,
    *,
    view: SessionView,
    proposer: Proposer,
) -> dict[str, object]:
    view.record_optional_decline(UnsupportedOperation.UNSUPPORTED_ASK)
    note_stated_drop(view.state, requirement, dropped)
    return problem(
        ProblemCode.STATED_CHOICE_NOT_APPLIED,
        dropped.reason(requirement),
        outcome=Outcome.INVALID_INPUT,
        action=proposer.action(needs=("evidence_requirements",)),
        detail=dropped.detail(requirement),
    )


def scope_unread(
    steps: Sequence[EvidenceRequirement],
    groups: Mapping[str, Sequence[InputGroup]],
    by_axis: Mapping[str, Mapping[str, InputBasis]],
    requirements: Sequence[EvidenceRequirement],
    *,
    sources: SourceReadings,
) -> list[ScopeRead]:
    """The read each input alignment could move needs, where its pin is a candidate whose scope
    choices Search did not state, in plan order.

    Left unread, the input would keep its dataset's basis whatever its calculation's other inputs
    share. Alignment needs two inputs with a choice, so a candidate is read only where its group has
    another input with one, or another candidate: a share of two candidates aligns once both are
    read.
    """
    pins = {
        requirement.id: requirement.source_spec_id
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement) and requirement.source_spec_id is not None
    }
    candidates = {
        requirement_id
        for requirement_id, spec_id in pins.items()
        if (block := sources.block(spec_id)) is not None and block.get(SCOPE_UNREAD_BLOCK_KEY)
    }
    unread: dict[str, ScopeRead] = {}
    for step in steps:
        for group in groups[step.id]:
            offered = group.members & candidates
            if not any(
                len(offered | (group.members & bases.keys())) >= 2
                for axis, bases in by_axis.items()
                if reads_on(step, axis)
            ):
                continue
            for requirement_id in sorted(offered):
                unread.setdefault(
                    requirement_id,
                    ScopeRead(
                        spec_id=pins[requirement_id], requirement_id=requirement_id, step_id=step.id
                    ),
                )
    return [unread[r.id] for r in requirements if r.id in unread]


class InputGroup(NamedTuple):
    """Inputs one calculation counts on one option.

    `sides` are the derivations of the two sides of a calculation that reads them as one group, so
    alignment can keep them apart; `None` for any other group.
    """

    members: frozenset[str]
    sides: tuple[Derivation, Derivation] | None = None


class Derivation(NamedTuple):
    """What one side of a calculation computes, from its sources up.

    `shape` is the canonical JSON of every operation between the sources and the calculation, each
    source written as its position in `leaves`. Two sides of one `shape` read one series where each
    pair of leaves at one position does.
    """

    shape: bytes
    leaves: tuple[tuple[str, str | None], ...]


def summed_beside_unchosen(
    requirements: Sequence[EvidenceRequirement], chosen: Collection[str]
) -> dict[str, tuple[SumOfRequirement, str]]:
    """Each input with a provider choice that a sum adds to a side reading a dataset with none, with
    the first such sum and that dataset's id.

    A dataset with no provider choice, as the imputed multilateral series is, states nothing of the
    scopes its figure counts, so admission cannot tell what an input moved onto another scope adds
    twice beside it.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    reads = {
        requirement_id: inputs_of(requirement) if requirement is not None else ()
        for requirement_id in {*by_id, *chain.from_iterable(map(inputs_of, requirements))}
        for requirement in [by_id.get(requirement_id)]
    }
    found: dict[str, tuple[SumOfRequirement, str]] = {}
    for step in requirements:
        if not isinstance(step, SumOfRequirement):
            continue
        sides = [reached(side.input_id, reads) for side in (step.left, step.right)]
        for side, other in (sides, sides[::-1]):
            datasets = sorted(
                requirement_id
                for requirement_id in other
                if isinstance(by_id.get(requirement_id), DatasetRequirement)
                and requirement_id not in chosen
            )
            if not datasets:
                continue
            for requirement_id in sorted(side & set(chosen)):
                found.setdefault(requirement_id, (step, datasets[0]))
    return found


def realigned_pins(
    targets: Mapping[tuple[str, str], tuple[str, str]],
    by_axis: Mapping[str, Mapping[str, InputBasis]],
    *,
    compiled: Mapping[tuple[str, tuple[str, ...]], AlignedPin],
) -> tuple[list[Realignment], dict[str, AlignedPin]]:
    """The inputs still to compile on their `targets`, and the compiles already made."""
    moves: dict[str, list[tuple[str, str]]] = {}
    for (requirement_id, axis), (target, step_id) in targets.items():
        moved = moves.setdefault(requirement_id, [])
        if by_axis[axis][requirement_id].active != target:
            moved.append((target, step_id))
    wanted: list[Realignment] = []
    realigned: dict[str, AlignedPin] = {}
    for requirement_id, moved in moves.items():
        if not moved:
            continue
        basis = next(bases[requirement_id] for bases in by_axis.values() if requirement_id in bases)
        option_ids = in_compile_order(target for target, _ in moved)
        pin = compiled.get((basis.pin, option_ids))
        if pin is None:
            # A compile names the requirement as its step only where the provider option it declares
            # is its one move.
            step_id = next((step for _, step in moved if step != requirement_id), moved[0][1])
            stated_option = next((t for t, step in moved if step == requirement_id), None)
            wanted.append(
                Realignment(
                    basis.pin, option_ids, requirement_id, step_id, stated_option=stated_option
                )
            )
        elif pin.spec_id != basis.pin:
            realigned[requirement_id] = pin
    return wanted, realigned


class Unservable(Exception):  # noqa: N818 -- carries the refusal `_aligned_bases` answers
    """A refusal raised out of an alignment helper."""

    def __init__(self, problem: dict[str, object]) -> None:
        super().__init__(problem.get("code"))
        self.problem = problem


def reads_on(step: EvidenceRequirement, axis: str) -> bool:
    return axis != PROVIDER_AXIS or isinstance(step, PROVIDER_ALIGNED)


def declared_claims(
    requirements: Sequence[EvidenceRequirement],
    bases: Mapping[str, InputBasis],
    *,
    uncompiled: Mapping[tuple[str, str], str],
    permit: Callable[[UnsupportedOperation], None],
    proposer: Proposer,
) -> dict[str, str]:
    """The provider option each pinned dataset requirement declares, by id. Alignment counts it
    there whatever calculation reads it.

    Left out are a pin with no provider choice, a declared whole, which follows its part, and a pin
    whose choice the user switched on the plan card, their later word. A pin Search refused to
    compile on the option cannot count it, whatever its choice offers.

    Raises:
        Unservable: `STATED_PROVIDER_DROPPED` naming every requirement whose pin cannot count
            its option.
    """
    claims: dict[str, str] = {}
    faults: list[str] = []
    unserved: list[dict[str, JsonValue]] = []
    causes: dict[str, JsonValue] = {}
    for requirement in requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.whole_of is not None:
            continue
        option_id = requirement.provider_option
        basis = bases.get(requirement.id)
        if option_id is None or basis is None or _switched_by_user(basis):
            continue
        offered = [
            option.id
            for option in basis.choice.options
            if option.status != "unavailable" and (basis.pin, option.id) not in uncompiled
        ]
        if option_id == basis.active or option_id in offered:
            claims[requirement.id] = option_id
            continue
        offered_option = basis.choice.option(option_id)
        refused = uncompiled.get((basis.pin, option_id))
        if refused is not None:
            cause, code = "Search does not compile it counted that way", refused
        elif offered_option is not None:
            cause = "Search does not publish it counted that way"
            code = offered_option.reason or "unavailable"
        else:
            cause, code = "the dataset has no option counting it that way", "not_offered"
        causes[requirement.id] = code
        faults.append(
            f"{requirement.id!r} declares {option_id!r}, which its pin {basis.pin} cannot "
            f"count ({cause}); it offers {', '.join(offered) or 'no other option'}"
        )
        unserved.append(
            {"requirement_id": requirement.id, "spec_id": basis.pin, "option_id": option_id}
        )
    if faults:
        permit(UnsupportedOperation.UNSUPPORTED_ASK)
        raise Unservable(
            problem(
                ProblemCode.STATED_PROVIDER_DROPPED,
                f"{'; '.join(faults)}. Declare an option its pin offers, pin a dataset that "
                "counts the option declared, or declare none; or remove the figure and "
                "record the part of the question asking for it in `declined` with code "
                f"{UnsupportedOperation.UNSUPPORTED_ASK.value!r}.",
                outcome=Outcome.INVALID_INPUT,
                action=proposer.action(needs=("evidence_requirements",)),
                detail={
                    "requirement_id": unserved[0]["requirement_id"],
                    "unserved": unserved,
                    "causes": causes,
                },
            )
        )
    return claims


def _contrasted_inputs(
    requirements: Sequence[EvidenceRequirement], chosen: Collection[str]
) -> dict[str, frozenset[str]]:
    """The requirements each share, quotient or comparison sets against each other, by its id."""
    by_id = {requirement.id: requirement for requirement in requirements}

    def leaves(requirement_id: str) -> set[str]:
        requirement = by_id.get(requirement_id)
        if requirement is None or isinstance(requirement, SumOfRequirement):
            return set()
        if isinstance(requirement, DatasetRequirement):
            judged = requirement.id in chosen and requirement.whole_of is None
            return {requirement.id} if judged else set()
        return set().union(*(leaves(i) for i in inputs_of(requirement)))

    return {
        requirement.id: frozenset(members)
        for requirement in requirements
        if isinstance(requirement, ShareOfRequirement | QuotientRequirement | ComparisonRequirement)
        and len(members := set().union(*(leaves(i) for i in inputs_of(requirement)))) >= 2
    }


def half_declared(
    requirements: Sequence[EvidenceRequirement],
    bases: Mapping[str, InputBasis],
    *,
    proposer: Proposer,
) -> None:
    """Refuse a share, quotient or comparison some of whose inputs declare a provider option and
    some do not. An input the user's entry already settles is neither: alignment keeps it on the
    user's option.

    Raises:
        Unservable: `STATED_SCOPE_UNATTRIBUTED` for the first such calculation in plan order.
    """
    declared = {
        requirement.id
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement) and requirement.provider_option is not None
    }
    users = {requirement_id for requirement_id, basis in bases.items() if basis.stated}
    for step_id, members in _contrasted_inputs(requirements, bases.keys()).items():
        stating = sorted(members & declared)
        left = sorted(members - declared - users)
        if not stating or not left:
            continue
        own = ", ".join(f"{rid!r} {bases[rid].active!r}" for rid in left)
        raise Unservable(
            problem(
                ProblemCode.STATED_SCOPE_UNATTRIBUTED,
                f"{step_id!r} sets {', '.join(map(repr, stating))}, which declare a provider "
                f"option in `scope_options`, against {', '.join(map(repr, left))}, which "
                f"declare none. Declare one on every dataset input of {step_id!r}: the option "
                "the user's words ask for where they qualify it, else the option its pin is "
                f"counted on ({own}). Or declare none on any of them.",
                outcome=Outcome.INVALID_INPUT,
                action=proposer.action(needs=("evidence_requirements",)),
                detail={"requirement_id": step_id, "declared": stating, "undeclared": left},
            )
        )


def searched_declarations(
    requirements: Sequence[EvidenceRequirement],
    bases: Mapping[str, InputBasis],
    *,
    searched: Collection[str],
) -> dict[str, str]:
    declared = {
        requirement.id: requirement.provider_option
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement)
    }
    found: dict[str, str] = {}
    for members in _contrasted_inputs(requirements, bases.keys()).values():
        options = {option for rid in members if (option := declared[rid]) is not None}
        if len(options) != 1:
            continue
        (option_id,) = options
        for rid in members & set(searched):
            option = bases[rid].choice.option(option_id)
            if declared[rid] is None and option is not None and option.status != "unavailable":
                found.setdefault(rid, option_id)
    return found


_Settled = Literal["switched", "chosen", "declared", "aligned", "search"]
_Words = Literal["named", "not_named", "not_read"]


@dataclass(frozen=True)
class ProviderRecord:
    """How one pinned requirement with a provider choice is counted, and how the user's words stand
    to it.

    `basis` is the choice before alignment and `counted` the option after it. `offered` are the
    options the words name that no figure is counted on and the card can switch to, `unpublished`
    those the pin offers only as unavailable. `combined` is whether a calculation reads it.
    """

    basis: InputBasis
    declared: str | None
    counted: str
    settled: _Settled
    words: _Words
    offered: tuple[str, ...]
    unpublished: tuple[str, ...]
    combined: bool


def _total_datasets(requirements: Sequence[EvidenceRequirement]) -> frozenset[str]:
    by_id = {requirement.id: requirement for requirement in requirements}
    shares = [r for r in requirements if isinstance(r, ShareOfRequirement)]
    if not shares:
        return frozenset(r.id for r in requirements if isinstance(r, DatasetRequirement))
    found: set[str] = set()
    pending = [share.denominator.input_id for share in shares]
    while pending:
        node = by_id.get(pending.pop())
        if node is None:
            continue
        if isinstance(node, DatasetRequirement):
            found.add(node.id)
        else:
            pending.extend(inputs_of(node))
    return frozenset(found)


def provider_records(
    requirements: Sequence[EvidenceRequirement],
    bases: Mapping[str, InputBasis],
    *,
    counted: Mapping[str, str],
    words: ScopeWords | None,
) -> dict[str, ProviderRecord]:
    """The provider record of each dataset requirement whose pin has a provider choice, by id. A
    declared whole follows its part and has none.

    `counted` is the option alignment moved each input to. Words asking for a total count as naming
    an option in `words` only: wanting one would make a dataset that does not publish it read as
    lacking it. An input a sum adds to a series with no provider choice counts the words' option
    through the sum.
    """
    dataset = [
        requirement
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement)
        and requirement.whole_of is None
        and requirement.id in bases
    ]
    own = {r.id: counted.get(r.id, bases[r.id].active) for r in dataset}
    mentions = frozenset(words.mentions) if words is not None else frozenset()
    summing = words.summing if words is not None else None
    totals = _total_datasets(requirements) if words is not None and words.total else frozenset()

    def summing_options(basis: InputBasis) -> frozenset[str]:
        return frozenset(
            option.id for option in basis.choice.options if option.provider_scope == "contributions"
        )

    contributions = frozenset().union(*(summing_options(bases[r.id]) for r in dataset))
    summed = summed_beside_unchosen(requirements, bases.keys())
    held = set(own.values())
    combined = {input_id for requirement in requirements for input_id in inputs_of(requirement)}

    def named(basis: InputBasis) -> frozenset[str]:
        options = summing_options(basis)
        return (mentions - {summing}) | options if summing is not None and options else mentions

    def holds(option_id: str) -> bool:
        return option_id in held or (option_id == summing and bool(held & contributions))

    records: dict[str, ProviderRecord] = {}
    for requirement in dataset:
        basis = bases[requirement.id]
        counted_on = own[requirement.id]
        # An option alignment left to the other side of a calculation says nothing of this figure,
        # and a switch says more.
        option = requirement.provider_option
        declared = option if option == counted_on else None
        unmoved = counted_on == basis.active
        if unmoved and _switched_by_user(basis):
            settled: _Settled = "switched"
        elif unmoved and basis.held.chosen_earlier(PROVIDER_AXIS):
            settled = "chosen"
        elif declared is not None:
            settled = "declared"
        elif not unmoved:
            settled = "aligned"
        else:
            settled = "search"
        wanted = (
            []
            if requirement.id in summed
            else [
                option
                for option in basis.choice.options
                if option.id in named(basis) and not holds(option.id)
            ]
        )
        records[requirement.id] = ProviderRecord(
            basis=basis,
            declared=declared,
            counted=counted_on,
            settled=settled,
            words=(
                "not_read"
                if words is None
                else "named"
                if counted_on in named(basis)
                or (requirement.id in totals and counted_on in summing_options(basis))
                else "not_named"
            ),
            offered=tuple(sorted(o.id for o in wanted if _reachable(o))),
            unpublished=tuple(sorted(o.id for o in wanted if not _reachable(o))),
            combined=requirement.id in combined,
        )
    return records


def _reachable(option: ScopeAlternative) -> bool:
    return option.status != "unavailable" or option.reason == "conflicts_with"


def _switched_by_user(basis: InputBasis) -> bool:
    return basis.switched


def whole_parts(
    requirements: Sequence[EvidenceRequirement], *, unsearched: Mapping[str, DatasetRequirement]
) -> list[tuple[DatasetRequirement, DatasetRequirement, str]]:
    """Each declared whole, with its part and the axis it leaves open.

    Raises:
        Unservable: `INVALID_PLAN` for a whole that cannot name its part so or that another
            calculation reads, `BASIS_UNKNOWN` for parts pinned to no dataset and not searched for
            yet, or `SHARE_WHOLE_UNDERIVABLE` when Search settled a part on no one dataset.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    wholes = [
        requirement
        for requirement in requirements
        if isinstance(requirement, DatasetRequirement) and requirement.whole_of is not None
    ]
    for whole in wholes:
        if (fault := whole_of_fault(whole, by_id)) is not None:
            raise Unservable(invalid_plan(fault))
    declared: list[tuple[DatasetRequirement, DatasetRequirement, str]] = [
        (whole, cast(DatasetRequirement, by_id[whole.whole_of.part]), whole.whole_of.axis)
        for whole in wholes
        if whole.whole_of is not None
    ]
    searches = {
        part.id: unpinned(unsearched[part.id], whole.id)
        for whole, part, _ in declared
        if part.id in unsearched
    }
    if searches:
        raise Unservable(basis_unknown(list(searches.values())))
    for whole, part, _ in declared:
        if part.source_spec_id is None:
            raise Unservable(
                share_whole_underivable(
                    whole_id=whole.id,
                    part_spec_id=None,
                    reason=f"Search settled {part.id!r} on no one dataset",
                    cause=PART_UNPINNED,
                )
            )
    return declared


def declared_wholes(
    declared: Sequence[tuple[DatasetRequirement, DatasetRequirement, str]],
    *,
    realigned: Mapping[str, AlignedPin],
    compiled: Sequence[AlignedPin],
) -> dict[str, AlignedPin]:
    """The compile of each declared whole, by requirement id. It is derived from its part's final
    pin, the one alignment moved the part to (`realigned`), else the one it states.

    Raises:
        Unservable: `BASES_UNALIGNED`, naming each whole not compiled yet, once per part pin
            and axis.
    """
    pins = {pin.key: pin for pin in compiled}
    wanted: dict[tuple[str, str], Realignment] = {}
    wholes: dict[str, AlignedPin] = {}
    for whole, part, axis in declared:
        moved = realigned.get(part.id)
        pin = moved.spec_id if moved is not None else cast(str, part.source_spec_id)
        held = pins.get((pin, (), axis))
        if held is not None:
            wholes[whole.id] = held
        else:
            wanted.setdefault(
                (pin, axis), Realignment(pin, (), whole.id, whole.id, whole_axis=axis)
            )
    if wanted:
        raise Unservable(bases_unaligned(list(wanted.values()), {}))
    return wholes


def answered_pin(pin: str, shown: Mapping[str, PinSource]) -> PinSource | None:
    source = shown.get(pin)
    return source if source is not None and source.answer is not None else None


def pin_block(pin: str, shown: Mapping[str, PinSource]) -> Mapping[str, Any] | None:
    source = shown.get(pin)
    return source.spec_block(pin) if source is not None else None


def pin_exact_codes(pin: str, shown: Mapping[str, PinSource]) -> frozenset[str]:
    source = shown.get(pin)
    if source is not None and source.answer is not None:
        return frozenset(answer_exact_codes(source.answer))
    return exact_codes(pin_block(pin, shown))


def bound_parties(origin: _Origin, column: str) -> tuple[str, ...]:
    return _definition_roles(origin.definition).get(column, ())


# The causes of a `SHARE_WHOLE_UNDERIVABLE` the harness states. Neither is dfo-apis refusing the
# whole, so neither earns an `unsupported_ask` decline.
PART_UNPINNED = "part_unpinned"
WHOLE_REFUSED = "whole_refused"
HARNESS_WHOLE_CAUSES = frozenset({PART_UNPINNED, WHOLE_REFUSED})


def share_whole_underivable(
    *,
    whole_id: str,
    part_spec_id: str | None,
    reason: str,
    cause: str | None,
    alternatives: Sequence[Mapping[str, Any]] = (),
) -> dict[str, object]:
    """The `SHARE_WHOLE_UNDERIVABLE` problem for a declared whole dfo-apis does not derive from its
    part.

    The planner can leave the whole unpinned, so `propose_plan` searches for its total, or decline
    the share, unless the harness states the refusal. `reason` is a clause, and `cause` a code:
    dfo-apis' cause, `None` where it states none, or one of `HARNESS_WHOLE_CAUSES`.

    `alternatives` are wholes dfo-apis offers instead. None is posted: the planner cannot ask for
    one as the whole, so it searches for a total counted that way.
    """
    counted = (
        " Search would count the whole as "
        f"{', '.join(str(alternative['label']) for alternative in alternatives)} instead."
        if alternatives
        else ""
    )
    return problem(
        ProblemCode.SHARE_WHOLE_UNDERIVABLE,
        f"{whole_id!r} states `whole_of`, the total Search derives from its part on one "
        f"axis, every other choice held. {reason}.{counted} Drop `whole_of` from "
        f"{whole_id!r}, state the parties its total covers, and leave it unpinned so a "
        f"search finds that total{' counted that way' if alternatives else ''}"
        + (
            "."
            if cause in HARNESS_WHOLE_CAUSES
            else "; or record the share in `declined` with code "
            f"{UnsupportedOperation.UNSUPPORTED_ASK.value!r}."
        ),
        outcome=Outcome.INVALID_INPUT,
        detail={
            "requirement_id": whole_id,
            "whole": {
                "whole_id": whole_id,
                "part_spec_id": part_spec_id,
                "cause": cause,
                "alternatives": [
                    {
                        key: alternative[key]
                        for key in ("ref", "label", "edit")
                        if key in alternative
                    }
                    for alternative in alternatives
                ],
            },
        },
    )


def pinned(requirement: EvidenceRequirement, pins: Mapping[str, str]) -> EvidenceRequirement:
    if isinstance(requirement, DatasetRequirement) and requirement.id in pins:
        return requirement.model_copy(update={"source_spec_id": pins[requirement.id]})
    return requirement


def declaring_option(
    requirement: EvidenceRequirement, options: Mapping[str, str]
) -> EvidenceRequirement:
    if isinstance(requirement, DatasetRequirement) and requirement.id in options:
        return requirement.model_copy(update={"scope_options": (options[requirement.id],)})
    return requirement


def with_found(
    evidence_requirements: Sequence[EvidenceRequirement],
    requirements: Sequence[EvidenceRequirement],
    pins: Mapping[str, str],
    *,
    restated: Collection[str],
) -> list[EvidenceRequirement]:
    own = {requirement.id for requirement in evidence_requirements}
    return [
        *(pinned(requirement, pins) for requirement in evidence_requirements),
        *(
            pinned(requirement, pins)
            for requirement in requirements
            if (requirement.id in pins or requirement.id in restated) and requirement.id not in own
        ),
    ]


def basis_unknown(unpinned: Sequence[Unpinned]) -> dict[str, object]:
    """The `BASIS_UNKNOWN` problem. The planner sees it only where no surface reaches Search."""
    named = "; ".join(f"{item.requirement_id!r}, an input of {item.step_id!r}" for item in unpinned)
    return problem(
        ProblemCode.BASIS_UNKNOWN,
        f"A calculation's inputs must share one measure basis and provider scope, and these "
        f"pin no dataset, so how they are counted is unknown: {named}. Search is asked for each before the plan is "
        "recorded, and could not be reached to do so; propose the plan again.",
        outcome=Outcome.REFUSED,
        detail={"search": [item.model_dump(mode="json") for item in unpinned]},
    )


def scope_unread_problem(reads: Sequence[ScopeRead], proposer: Proposer) -> dict[str, object]:
    """The `SCOPE_UNREAD` problem naming each candidate pin to read before alignment.

    `with_source_reads` answers it by reading each and proposing again, so the planner sees it only
    where no tool surface reaches Search. The same plan would be refused again there, so the refusal
    asks for inputs pinned to a series Search stated in full.
    """
    named = "; ".join(
        f"{item.requirement_id!r}, an input of {item.step_id!r}, pins {item.spec_id}"
        for item in reads
    )
    return problem(
        ProblemCode.SCOPE_UNREAD,
        f"A calculation's inputs must share one measure basis and provider scope, and Search "
        f"offered these as candidates without saying how each is counted: {named}. No read "
        "of them can be made here, so pin each to a series a search answered in full, or "
        "leave it out of the calculation.",
        outcome=Outcome.REFUSED,
        action=proposer.action(needs=("evidence_requirements",)),
        detail={
            "requirement_id": reads[0].requirement_id,
            "read": [item._asdict() for item in reads],
        },
    )


def windows_unminted(wanted: Sequence[WindowWanted], proposer: Proposer) -> dict[str, object]:
    """The `WINDOW_UNMINTED` problem. The planner sees it only where no surface reaches dfo-apis."""
    named = "; ".join(f"{item.requirement_id!r} pins {item.spec_id}" for item in wanted)
    return problem(
        ProblemCode.WINDOW_UNMINTED,
        f"These datasets are pinned over other years than the ones each read covers, or "
        f"with group totals a rank or an aggregate would count, or without a side a step "
        f"names members of, and no copy could be made here: {named}. Pin each to a dataset a "
        "search answered over the years it reads.",
        outcome=Outcome.REFUSED,
        action=proposer.action(needs=("evidence_requirements",)),
        detail={
            "requirement_id": wanted[0].requirement_id,
            "window": [item.detail() for item in wanted],
        },
    )


def bases_unaligned(
    wanted: Sequence[Realignment], by_axis: Mapping[str, Mapping[str, InputBasis]]
) -> dict[str, object]:
    """The `BASES_UNALIGNED` problem. The planner sees it only where no surface reaches Search."""

    def move(item: Realignment) -> str:
        if item.whole_axis is not None:
            return (
                f"{item.requirement_id!r} is wanted as the total over every "
                f"{item.whole_axis} of {item.spec_id}, its part's dataset"
            )
        bases = [
            (by_axis[option_axis(option_id)][item.requirement_id], option_id)
            for option_id in item.option_ids
        ]
        wanted = " and as ".join(
            f"{basis.label(option_id)} in place of {basis.label(basis.active)}"
            for basis, option_id in bases
        )
        return f"{item.requirement_id!r}, an input of {item.step_id!r}, is wanted as {wanted}"

    moves = "; ".join(move(item) for item in wanted)
    return problem(
        ProblemCode.BASES_UNALIGNED,
        f"A calculation's inputs are counted on different measure bases or provider scopes: "
        f"{moves}. Search compiles each on its calculation's options before the plan is "
        "recorded, and could not be reached to do so; propose the plan again.",
        outcome=Outcome.REFUSED,
        detail={
            "requirement_id": wanted[0].requirement_id,
            "realign": [item.detail() for item in wanted],
        },
    )


def basis_unservable_for_view(
    view: SessionView,
    proposer: Proposer,
    *,
    step_id: str,
    requirement_id: str,
    spec_id: str | None = None,
    option_id: str | None = None,
    reason: str,
) -> dict[str, object]:
    """`basis_unservable` recorded on `view`. An input no search found a dataset for permits the
    decline and does not require it, since a plan that finds the figures another way answers the
    ask.
    """
    return basis_unservable(
        spec_id=spec_id,
        option_ids=(option_id,) if option_id is not None else (),
        requirement_id=requirement_id,
        step_id=step_id,
        reason=reason,
        record=view.record_unsupported if spec_id is not None else view.record_optional_decline,
        proposer=proposer,
    )


def basis_unservable(
    *,
    spec_id: str | None,
    option_ids: Sequence[str],
    requirement_id: str,
    step_id: str,
    reason: str,
    record: Callable[[UnsupportedOperation], None],
    proposer: Proposer,
) -> dict[str, object]:
    """Record and return the `OPERATION_UNSUPPORTED` problem for an input. `reason` is a clause."""
    axes = {option_axis(option_id) for option_id in option_ids}
    mixed = MIXED[next(iter(axes)) if len(axes) == 1 else None]
    operation = UnsupportedOperation.UNSUPPORTED_ASK
    record(operation)
    refused = unsupported(
        UnsupportedPlanError(
            operation,
            f"{reason}, so {step_id!r} would mix figures {mixed}",
            requirement_ids=[step_id],
        ),
        proposer,
    )
    detail = cast("dict[str, object]", refused["detail"])
    detail["basis"] = {
        "spec_id": spec_id,
        "option_ids": list(option_ids),
        "requirement_id": requirement_id,
        "step_id": step_id,
    }
    return refused
