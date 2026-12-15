"""The session, proposer and admission records, the measure basis and provider scope of each
calculation input, and the refusals they raise.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Any, Literal, NamedTuple, Protocol, cast

import rfc8785
from data_mcp.search.scope import ChoiceOrigin
from pydantic import JsonValue

from harness.agents.planner.submit.alignment.pins import (
    ALIGNED_AXES,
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
from harness.pipeline.evidence.entities import named_members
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
    stated_drop_of_answer,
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
    ScopeAlternative,
    answered_part,
    choice_alternatives,
    part_alternatives,
    settled_axes,
)
from harness.plan.search.answer import answer_exact_codes, dataset_id, source_of_answer
from harness.plan.search.envelope import readable_source
from harness.plan.search.families import countries_apart, slot_codes, stat_var_reading_of
from harness.plan.search.groups import block_group, is_country, mapping
from harness.plan.search.scope_choices import (
    ANY_REPORTERS,
    BILATERAL_REPORTERS,
    MULTILATERAL_REPORTERS,
    PROVIDER_AXIS,
    PartScope,
    ProviderMoney,
    option_axis,
    part_scope,
    planner_axes,
)
from harness.plan.state.plan_slots import (
    SCOPE_UNREAD_BLOCK_KEY,
    AlignedPin,
    PinSource,
    PinVerdict,
    WindowedPin,
    dataset_of,
)
from harness.plan.state.slot import SessionState
from harness.plan.terms.records import Breakdown, StatVarReading
from harness.plan.terms.workflow import SelectedSource

# What a combination ask asks about: the `sum_of` requirement's id and the
# datasets its sides read (`_sum_datasets`).
type Combination = tuple[str, frozenset[str]]

logger = logging.getLogger(__name__)


class ReferralAnswers(NamedTuple):
    """What the user said to the asks raised after the pending referral (`SessionView.answers_since_referral`).

    `answered` says whether any of those asks has an answer. `picked` holds the
    candidate ids the answers picked, in the order they were given, so a later
    answer about the same choice comes after the one it replaces. `unanswered`
    holds every candidate id an ask offered that has no answer, skipped or
    dismissed included; an ask the tool refused offered nothing.
    `picked_ever` holds the user's standing picks from asks raised under any
    referral of the session, which a later referral does not clear: a later
    answer to an ask offering the same ids replaces them, and a message the
    user typed or an amendment of the approval card releases them all.
    """

    answered: bool
    picked: tuple[str, ...]
    unanswered: frozenset[str]
    picked_ever: tuple[str, ...]


class SessionView(Protocol):
    """The session a proposal is checked against, as the chain reads and writes it.

    `state` holds the slots the plan state (`harness.plan.state`) and the
    translation keep (the recorded plan, its rounds, pins shown and windowed, histories read,
    asks, the pending referral, the discovery log), read through their own
    loaders. The four readers answer from what the user was asked and
    answered in this session, and `decision_pick` names the pick on the plan
    card a planner entry replans for. The four writes are the chain's only side
    effects: an `unsupported` answer, an optional decline and the asks a
    `PERIOD_REDUCTION_UNSTATED` refusal names, each recorded even though the
    call is refused, and an admitted plan.
    """

    @property
    def state(self) -> SessionState:
        """The session's state slots."""
        ...

    def elected_spec_ids(self) -> frozenset[str]:
        """Every spec_id the user chose answering an ask that offered it."""
        ...

    def answers_since_referral(self) -> ReferralAnswers:
        """What the user answered to the asks raised after the pending referral."""
        ...

    def combination_picks(self) -> tuple[dict[Combination, str | None], bool]:
        """The option the user last picked for each combination asked about, and whether any answer declined to add."""
        ...

    def user_spoke_since(self, version: int) -> bool:
        """Whether the user has said anything (an answer, an amendment, a new message) since plan `version` was recorded."""
        ...

    def prices_answers(self) -> PricesAnswers:
        """The prices the user picked answering an ask, by the part each
        prices, until released, with the parts an answer given since the plan
        on record was recorded priced, and whether the user's words since then
        release its unit rows. A revision of the plan in code reads neither."""
        ...

    def switched_units(self) -> Mapping[str, Unit]:
        """The whole unit a switch of a unit row on the plan card picked, by
        the row's slot (`unit_slot` in `harness.pipeline.prices`), which the plan
        this proposal revises states in place of the one it held. Empty
        outside such a revision."""
        ...

    def decision_pick(self) -> DecisionPick | None:
        """The option the user picked on the plan card that this proposal's planner entry replans to hold, or `None`."""
        ...

    def record_unsupported(self, operation: UnsupportedOperation) -> None:
        """Record that a proposal in this planner entry was answered `unsupported` for `operation`."""
        ...

    def record_optional_decline(self, operation: UnsupportedOperation) -> None:
        """Permit a decline of `operation` for the rest of this planner entry, without requiring one."""
        ...

    def record_reduction_refused(self, asks: Iterable[int]) -> None:
        """Record `asks` as named by a `PERIOD_REDUCTION_UNSTATED` refusal in this planner entry."""
        ...

    def record_admission(self, admission: Admission) -> None:
        """Record `admission`'s plan, its round count and its windowed pins, and clear the referral it supersedes."""
        ...


@dataclass(frozen=True)
class Proposer:
    """The tool a proposal came through, as the chain's answers address it.

    `call` is the tool a refusal's `action` names to propose again.
    """

    call: str

    def action(
        self, arguments: Mapping[str, JsonValue] | None = None, needs: tuple[str, ...] = ()
    ) -> Action:
        """The call to this tool that states `arguments` and leaves `needs` to the model.

        An action stating no arguments leaves `arguments` unset.
        """
        return Action(call=self.call, arguments=arguments or None, needs=needs)


@dataclass(frozen=True)
class Admission:
    """A plan the chain admitted, and what recording it writes.

    `rounds` is the proposal count the call brings the planner entry to.
    `windowed_pins` is every windowed copy the plan pins, to replace those
    on record, or `None` when neither this plan nor the session holds any,
    so nothing is written. `alignments` is every requirement the plan pins
    to a compile in place of the pin it states (`AlignedInput`),
    to replace those on record: they belong to this plan, so a fresh plan
    holding none writes none. `pin_verdicts` are admission's verdicts on the
    plan's pins (`_pin_verdicts`), to replace those on record. `unit_rows`
    is what each unit row has absorbed of the user's unit answers, those on
    record with this plan's (`absorbed` in `harness.pipeline.prices`), to
    replace them.
    """

    plan: Plan
    rounds: int
    windowed_pins: tuple[WindowedPin, ...] | None
    alignments: tuple[AlignedInput, ...]
    pin_verdicts: tuple[PinVerdict, ...]
    unit_rows: AbsorbedRows


def invalid_plan(message: str) -> dict[str, object]:
    """Return the `INVALID_PLAN` problem carrying `message`."""
    return problem(ProblemCode.INVALID_PLAN, message, outcome=Outcome.INVALID_INPUT)


def unsupported(exc: UnsupportedPlanError, proposer: Proposer) -> dict[str, object]:
    """Return the `UNSUPPORTED` problem for a calculation no plan can state.

    The `action` carries the decline's `code` and leaves its `ask`, the user's
    own words, to the model.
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
        detail={"operation": code},
    )


class SourceReadings:
    """The spec block each spec_id has and the source it states
    (`readable_source`), each looked up and read once, on first use.

    One proposal reads its pins' sources through one of these at every site
    that names, labels or resolves by a pin's source, so each block is parsed
    once and an unreadable one logs its warning once.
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
        """The readings of the datasets the planner was shown: each one's `/v2` part
        with its stored definition (`answered_pin`), else its block (`pin_block`)."""
        return cls(
            lambda spec_id: pin_block(spec_id, shown), lambda spec_id: answered_pin(spec_id, shown)
        )

    def answered(self, spec_id: str) -> PinSource | None:
        """The source of `spec_id` holding its `/v2` part (`PinSource.answer`), `None`
        when none is held."""
        return self._answered_of(spec_id) if self._answered_of is not None else None

    def block(self, spec_id: str) -> Mapping[str, Any] | None:
        """The spec block of `spec_id`, `None` when none is held."""
        if spec_id not in self._blocks:
            self._blocks[spec_id] = self._block_of(spec_id)
        return self._blocks[spec_id]

    def get(self, spec_id: str) -> SelectedSource | None:
        """The source `spec_id`'s `/v2` part and stored definition state
        (`source_of_answer`), else its block; `None` where neither is held or the one
        held is not readable."""
        if spec_id not in self._sources:
            answered = self._answered_of(spec_id) if self._answered_of is not None else None
            if answered is not None and answered.answer:
                self._sources[spec_id] = _answer_source(answered.answer, answered.definition)
            else:
                block = self.block(spec_id)
                self._sources[spec_id] = readable_source(block) if block is not None else None
        return self._sources[spec_id]


def _answer_source(
    part: Mapping[str, Any], definition: Mapping[str, Any] | None
) -> SelectedSource | None:
    """The source `part`, a `/v2` part whose dataset's stored definition is `definition`,
    states; `None`, logged, when it is not readable."""
    try:
        return source_of_answer(part, part=part, definition=definition)
    except ValueError as exc:
        logger.warning("a /v2 part shown to the planner is not readable as a source: %s", exc)
        return None


@dataclass(frozen=True)
class InputBasis:
    """The option one dataset requirement's pin is counted on, on one aligned axis.

    `pin` is the spec_id the requirement states, before alignment moves it
    (`statement`). `choice` is the pin's choice on the axis (`ALIGNED_AXES`),
    so an option the user stated reads as theirs whatever alignment moves the
    requirement to. `stated` says the user stated it: an explicit entry settled the
    choice, or a carried one, the user's choice earlier in the conversation,
    and the pin's block does not mark the axis as the planner's
    (`PLANNER_AXES_BLOCK_KEY` in `harness.plan.search.scope_choices`), or the words
    Search searched settled the provider row (`_Origin.stated`). `held`
    is the pin as alignment reads it on every axis (`_Origin`), and `reads`
    what the requirement reads of it (`Reads`), which alignment sees before
    `_window_pins` puts each pin on its own period, so two inputs holding one
    `held.part`, one option on every axis and one `reads` read one series.
    `wanted` is the provider option the requirement declares, which it is counted on
    whatever calculation reads it (`declared_claims`); `None` for any other input.

    `choice` is the pin's options on the axis as the typed reader reads them
    (`harness.plan.search.alternatives.AxisAlternatives`), from its `/v2` part or its
    block's scope record, and `active` the option the input is counted on.
    `switched` says the user switched the axis on the plan card (`_Origin.switched`).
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
        """The option this input is counted on before a calculation aligns it:
        `wanted`, else the one its pin is counted on."""
        return self.wanted if self.wanted is not None else self.active

    @property
    def active_option(self) -> ScopeAlternative | None:
        """The option `active` names; `None` when the choice lists none by that id."""
        return self.choice.option(self.active)

    def label(self, option_id: str) -> str:
        """The reader's label of `option_id` on this input, or the id when the choice lists none."""
        return self.choice.label(option_id)


class Reads(NamedTuple):
    """What one dataset requirement reads of the part its pin compiles to (`InputBasis.reads`).

    `period` is the requirement's period and whether its end is open.
    `entities` holds each entity it names as the refs of the members its pin's
    source resolves the name to (`named_members`), so
    "United States" and "United States of America" bound to one ref read
    alike, or as its case-folded name where the source resolves none.
    `across`, `breakdown` and `stat_vars` are what else shapes the frame its
    retrieval carries: the sides it
    keeps open, the classification it splits the total by, and how it reads a
    family of StatVars, as the compiler settles it (`stat_var_reading_of`), so
    each recipient's aid and the recipients' total read different series.
    """

    period: tuple[str, bool]
    entities: frozenset[frozenset[tuple[str, str]] | str]
    across: frozenset[str]
    breakdown: Breakdown | None
    stat_vars: StatVarReading | None

    @classmethod
    def of(cls, requirement: DatasetRequirement, source: SelectedSource | None) -> Reads:
        """What `requirement` reads, its names resolved against `source`, its pin's
        source, `None` where its block is not held or not readable."""
        return cls(
            period=(requirement.period.model_dump_json(), requirement.period_end_open),
            entities=frozenset(
                frozenset((member.role, member.ref) for member in members)
                if source is not None and (members := named_members(entity, source))
                else entity.name.casefold()
                for entity in requirement.entities
            ),
            across=frozenset(requirement.across),
            breakdown=requirement.breakdown,
            stat_vars=reading(requirement, source),
        )


def reading(
    requirement: DatasetRequirement, source: SelectedSource | None
) -> StatVarReading | None:
    """How a retrieval for `requirement` reads its StatVars, `source` its pin's source:
    as the compiler settles it (`stat_var_reading_of`), a breakdown
    read separately, and as the plan states it where no source is held."""
    requested = (
        StatVarReading.SEPARATE if requirement.breakdown is not None else requirement.stat_vars
    )
    return requested if source is None else stat_var_reading_of(source, requested)


@dataclass(frozen=True)
class _Flows:
    """Where one part's flows lie, as its scope record binds them.

    `donors` and `recipients` are the parties the part binds on its `origin`
    and `destination` roles (`_compiled_parties`), empty for a part counting every
    one. `slots` are the codes each summable slot the part binds admits, the
    codes the code index widened its bound codes to included, by constraint
    property (`slot_codes`), a slot whose codes are unknown
    mapping to `None`, and empty where the block lists no readable slots.
    Search marks a slot summable (`Slot.summable`) where its code system gives
    each record one code and sibling codes add up to their parent, so two
    summable bindings sharing no code count no record in common. Other slots,
    such as DAC1's aid type, where the total line holds the bilateral one, or
    the netting basis, which counts one flow gross and net, are left out.
    `years` are the first and last year its identity requests, the last
    `None` for a window open at its end, and `years` is `None` for a window
    stating no range.
    """

    donors: frozenset[str]
    recipients: frozenset[str]
    slots: Mapping[str, frozenset[str] | None]
    years: tuple[int, int | None] | None

    @classmethod
    def of_definition(cls, definition: Mapping[str, Any] | None) -> _Flows:
        """The flows of a `/v2` dataset whose stored definition is `definition`: the
        parties its roles bind and the years its window requests. A `/v2` part states
        no summable slot, so none keeps two parts apart; a definition not on record
        states nothing, which keeps them together."""
        roles = _definition_roles(definition)
        window = mapping((definition or {}).get("window"))
        start, end = window.get("from"), window.get("to")
        return cls(
            donors=frozenset(roles.get("origin", ())),
            recipients=frozenset(roles.get("destination", ())),
            slots={},
            years=(start, end if isinstance(end, int) else None)
            if window.get("kind") == "range" and isinstance(start, int)
            else None,
        )

    @classmethod
    def of(cls, scope: PartScope, block: Mapping[str, Any] | None) -> _Flows:
        """The flows of the part `scope` records, `block` its spec block."""
        resolved = (block or {}).get("resolved") or {}
        summable = {
            slot["key"]["property"].get("ref")
            for slot in resolved.get("slots") or ()
            if isinstance(slot, Mapping)
            and slot.get("summable") is True
            and isinstance(slot.get("key"), Mapping)
            and isinstance(slot["key"].get("property"), Mapping)
        }
        codes = slot_codes(resolved) or {}
        window = scope.base.identity.get("requested_window") or {}
        start, end = window.get("start_year"), window.get("end_year")
        return cls(
            donors=frozenset(_compiled_parties(scope, "origin")),
            recipients=frozenset(_compiled_parties(scope, "destination")),
            slots={
                slot: frozenset(refs) if refs is not None else None
                for slot, refs in codes.items()
                if slot in summable
            },
            years=(start, end)
            if window.get("kind") == "range" and isinstance(start, int)
            else None,
        )

    def meet(self, other: _Flows) -> bool:
        """Whether one flow can lie in both parts: no axis keeps them apart.

        Two parts are apart on donors or recipients when both bind countries
        alone with none in common (`countries_apart`), on a
        summable slot both bind to known codes sharing none, as grants and
        loans are, and on years when both request ranges that share none.
        Anything a part leaves open or does not state, and a slot whose codes
        are unknown, keeps them together.
        """
        if countries_apart(self.donors, other.donors) or countries_apart(
            self.recipients, other.recipients
        ):
            return False
        for slot, codes in self.slots.items():
            theirs = other.slots.get(slot)
            if codes is not None and theirs is not None and codes.isdisjoint(theirs):
                return False
        if self.years is None or other.years is None:
            return True
        (start, end), (other_start, other_end) = self.years, other.years
        return (end is None or other_start <= end) and (other_end is None or start <= other_end)


def _part_rank(identity: Mapping[str, Any]) -> int:
    """How narrow a part of `identity` is: 2 when it binds a sector or restriction
    (`NARROWING_SLOTS`), 1 when it binds a recipient, 0 for a donor-only total."""
    bound = {
        slot.get("property")
        for slot in identity.get("slots") or ()
        if isinstance(slot, Mapping)
        and (slot.get("binding") or {}).get("state") in ("value", "set")
    }
    if bound & NARROWING_SLOTS:
        return 2
    return 1 if (identity.get("entities") or {}).get("destination") else 0


def _definition_rank(definition: Mapping[str, Any] | None) -> int:
    """How narrow a `/v2` dataset whose stored definition is `definition` is, as
    `_part_rank` reads an identity: 2 when its shape binds a narrowing slot, 1 when it
    binds a recipient, 0 otherwise or with no definition on record."""
    slots = mapping(mapping((definition or {}).get("shape")).get("slots"))
    if any(
        isinstance(binding, str) or "set" in mapping(binding)
        for slot, binding in slots.items()
        if slot in NARROWING_SLOTS
    ):
        return 2
    return 1 if _definition_roles(definition).get("destination") else 0


def _definition_roles(definition: Mapping[str, Any] | None) -> dict[str, tuple[str, ...]]:
    """The parties each role of `definition`, a `/v2` stored definition, binds."""
    return {
        role: tuple(party for party in parties if isinstance(party, str))
        for role, parties in mapping((definition or {}).get("roles")).items()
        if isinstance(parties, list)
    }


@dataclass(frozen=True)
class _Origin:
    """A pin's origin as alignment reads it on every axis (`input_bases`), parsed once
    per proposal: its spec block, `None` where it was not shown, and how its part was
    counted: the `/v2` part it holds (`answer`) with its dataset's stored definition
    (`definition`), else the scope record the block states (`scope`).

    `axes` holds the part's options on each axis as the typed reader reads them
    (`harness.plan.search.alternatives.part_alternatives`, `choice_alternatives` for
    a scope record). `rank` is how narrow its part is (`_part_rank`), `flows` where
    the part's flows lie (`_Flows`) and `own_flows` the money its reporters' own
    flows count (`_own_flows`), read on first use, since only the provider axis reads
    it. `part` is the spec_id of the part before any choice (`PartScope.base`), the
    dataset's own id for a `/v2` part, and `actives` the option each of its axes
    holds. The two together are what the origin compiles to, and `series` the series
    that is (`Series`).
    """

    block: Mapping[str, Any] | None
    scope: PartScope | None = None
    answer: Mapping[str, Any] | None = None
    definition: Mapping[str, Any] | None = None

    @functools.cached_property
    def axes(self) -> dict[str, AxisAlternatives]:
        if self.answer is not None:
            return {axis.axis: axis for axis in part_alternatives(self.answer).axes}
        if self.scope is None:
            return {}
        return {choice.axis: choice_alternatives(choice) for choice in self.scope.choices}

    @functools.cached_property
    def rank(self) -> int:
        if self.scope is None:
            return _definition_rank(self.definition)
        return _part_rank(self.scope.base.identity)

    @functools.cached_property
    def flows(self) -> _Flows:
        if self.scope is None:
            return _Flows.of_definition(self.definition)
        return _Flows.of(self.scope, self.block)

    @functools.cached_property
    def own_flows(self) -> frozenset[ProviderMoney]:
        if self.scope is None:
            donors = _definition_roles(self.definition).get("origin", ())
            if not donors:
                return ANY_REPORTERS
            return frozenset().union(*(_donor_money(donor, None) for donor in donors))
        return _own_flows(self.scope, self.block)

    @property
    def part(self) -> str:
        if self.scope is None:
            return str(dataset_id(self.answer or {}))
        return self.scope.base.spec_id

    @functools.cached_property
    def actives(self) -> tuple[tuple[str, str], ...]:
        return tuple(
            (axis.axis, axis.active.id) for axis in self.axes.values() if axis.active is not None
        )

    @functools.cached_property
    def series(self) -> Series:
        if self.scope is None:
            return Series.of_dataset(self.part)
        return Series.of(self.scope, self.block)

    def settled(self, axis: str) -> str | None:
        """What settled `axis`: the harness's record of the edit that stored a `/v2`
        part (`settled_axes`), else the part's own `settled_by`; for a scope record,
        `SWITCHED` for a choice an entry from a choice settled (`ChoiceOrigin`), as a
        switch or a compile the harness posted, else its provenance as a `/v2` part
        states it."""
        held = self.axes.get(axis)
        active = held.active if held is not None else None
        if self.scope is None:
            return settled_axes(self.block).get(axis) or (
                active.settled_by if active is not None else None
            )
        choice = next((c for c in self.scope.choices if c.axis == axis), None)
        if choice is None:
            return None
        if choice.provenance == "explicit" and any(
            entry.axis == axis and isinstance(entry.origin, ChoiceOrigin)
            for entry in self.scope.entries
        ):
            return SWITCHED
        return active.settled_by if active is not None else None

    def stated(self, axis: str) -> bool:
        """Whether the user stated the option `axis` holds (`InputBasis.stated`): what
        settled it is the question's words, a switch or an earlier choice, on an axis
        the block does not mark as the planner's, or the provider option the words
        Search searched picked (settled as `asked`)."""
        how = self.settled(axis)
        if how in (None, "assumed", "held"):
            return False
        read_in_words = axis == PROVIDER_AXIS and how == "asked"
        return axis not in planner_axes(self.block) or read_in_words

    def switched(self, axis: str) -> bool:
        """Whether the user switched `axis` on the plan card: a switch settled it, on
        an axis the block does not mark as the planner's, as a compile alignment asks
        for does."""
        return self.settled(axis) == SWITCHED and axis not in planner_axes(self.block)


@dataclass(frozen=True)
class Series:
    """The series a pin compiles to: `core`, every field of its compiled identity
    (`CompiledScope.identity`) but the facets and the years (`dataset_of`), as
    canonical JSON, and `facets`, the value of each facet its read takes, by axis.
    A pin's years are those of the search that found it, which alignment runs
    before re-windowing (`_window_pins`), so the years read are compared apart
    (`Reads.period`).

    A facet's value is the one Search resolved for the read (`resolved.facets`),
    bound or the fallback the data picks, else the one the identity binds. So
    multilateral ODA searched with its source named, which binds DAC1's
    provenance, and total ODA compiled onto the multilateral row, which leaves it
    to the fallback that picks DAC1, are one series under two spec_ids, while CRS
    health aid and the same aid with imputed multilateral flows, which binds a
    composite provenance, are two. The order of slots, of a set's codes and of a
    role's entities does not change the series.
    """

    core: bytes
    facets: frozenset[tuple[str, object]]

    @classmethod
    def of_dataset(cls, dataset: str) -> Series:
        """The series of the `/v2` dataset `dataset`: its id, the hash of its whole
        definition, facets and years included."""
        return cls(core=rfc8785.dumps({"dataset": dataset}), facets=frozenset())

    @classmethod
    def of(cls, scope: PartScope, block: Mapping[str, Any] | None) -> Series:
        """The series of the part `scope` records, `block` its spec block."""
        identity = scope.compiled.identity
        slots = [
            {**slot, "binding": {**binding, "refs": sorted(binding["refs"])}}
            if isinstance(binding := slot.get("binding"), Mapping)
            and isinstance(binding.get("refs"), list)
            else slot
            for slot in identity.get("slots") or ()
        ]
        core = {
            **{key: value for key, value in dataset_of(identity).items() if key != "facets"},
            "slots": sorted(slots, key=rfc8785.dumps),
            "entities": {
                role: sorted(refs) for role, refs in (identity.get("entities") or {}).items()
            },
        }
        read = ((block or {}).get("resolved") or {}).get("facets") or {}
        facets = {
            axis: facet.get("ref")
            for axis, facet in {**(identity.get("facets") or {}), **read}.items()
            if isinstance(facet, Mapping)
        }
        return cls(core=rfc8785.dumps(core), facets=frozenset(facets.items()))


class _Input(NamedTuple):
    """One dataset requirement's pin as alignment reads it on every axis (`read_inputs`):
    the spec_id it states, that pin as read (`held`), `None` where it carries no
    choice on an aligned axis (`ALIGNED_AXES`), and what the requirement reads of
    it (`reads`)."""

    pin: str
    held: _Origin | None
    reads: Reads


def read_inputs(
    requirements: Sequence[EvidenceRequirement], *, sources: SourceReadings
) -> dict[str, _Input]:
    """Each pinned dataset requirement among `requirements`, its pin as
    `input_bases` reads it on every axis, by requirement id. Each pin is parsed
    once, its block and source read off `sources`."""
    held: dict[str, _Origin | None] = {}
    inputs: dict[str, _Input] = {}
    for requirement in requirements:
        if not isinstance(requirement, DatasetRequirement) or requirement.source_spec_id is None:
            continue
        pin = requirement.source_spec_id
        if pin not in held:
            held[pin] = origin_of(pin, sources)
        inputs[requirement.id] = _Input(
            pin=pin, held=held[pin], reads=Reads.of(requirement, sources.get(pin))
        )
    return inputs


def held_origin(pin: str, sources: SourceReadings) -> _Origin | None:
    """`pin` as `sources` hold it (`_Origin`): its `/v2` part with its stored
    definition, else its block's scope record; `None` where it states neither."""
    block = sources.block(pin)
    shown = sources.answered(pin)
    answer = (shown.answer if shown is not None else None) or answered_part(block)
    if answer is not None:
        return _Origin(
            block=block,
            answer=answer,
            definition=shown.definition if shown is not None else None,
        )
    if (scope := part_scope(pin, block)) is not None:
        return _Origin(block=block, scope=scope)
    return None


def origin_of(pin: str, sources: SourceReadings) -> _Origin | None:
    """`pin` as alignment reads it on every axis (`held_origin`); `None` where it states
    no option on an aligned axis (`ALIGNED_AXES`)."""
    origin = held_origin(pin, sources)
    return origin if origin is not None and origin.axes.keys() & set(ALIGNED_AXES) else None


def input_bases(inputs: Mapping[str, _Input], *, axis: str) -> dict[str, InputBasis]:
    """The option each dataset requirement of `inputs` is counted on along `axis`, by requirement id.

    `inputs` holds each requirement as `read_inputs` read it. A requirement
    whose pin carries no choice on `axis` has none.
    """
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


def _own_flows(scope: PartScope, block: Mapping[str, Any] | None) -> frozenset[ProviderMoney]:
    """The money the reporters' own flows count in the part `scope` records, `block`
    its spec block: bilateral money where every donor is a country, multilateral
    money where every donor is a multilateral organisation, whose outflows spend
    the core contributions its funders paid it, and either where some are or may
    be.

    Search states it on the donor side. Each donor bound there counts what the set
    naming it states (`ResolvedGroup.holds_multilaterals`), where it is that
    set's total or one of its members, or where the set names neither and Search
    does not mark the donor a multilateral; any other donor counts `multilateral`
    where Search marks it one (`_donor_money`), as IDA bound beside a set of DAC
    members does. The part counts every money any of its donors counts, so DAC
    countries' total beside IDA counts both. For a donor role left open, the donors there state it
    (`role_axis_facts`). Search marks only parties the graph types `Organization`,
    so an unmarked country (`is_country`) is none. Anything else states nothing: an unmarked
    organisation or total, or an open role stating nothing, may hold one, as an
    unreadable axis counts as overlapping. Where Search's donor set is not readable
    (`block_group`), its marker is not read, so each donor
    counts what Search marks of it alone (`_donor_money`).
    """
    resolved = (block or {}).get("resolved") or {}
    donors = _compiled_parties(scope, "origin")
    if not donors:
        fact = next(
            (
                fact
                for fact in resolved.get("role_axis_facts") or ()
                if isinstance(fact, Mapping) and fact.get("role") == "origin"
            ),
            {},
        )
        stated = fact.get("holds_multilaterals")
        if isinstance(stated, bool):
            return ANY_REPORTERS if stated else BILATERAL_REPORTERS
        return ANY_REPORTERS
    try:
        group = block_group(block or {}, "origin")
    except ValueError:
        group = None
    marker = group.holds_multilaterals if group is not None else None
    named = {group.total, *group.members} - {None} if group is not None else set()
    entities = {
        entity.get("ref"): entity
        for entity in resolved.get("entities") or ()
        if isinstance(entity, Mapping) and entity.get("role") == "origin"
    }
    money: set[ProviderMoney] = set()
    for donor in donors:
        entity = entities.get(donor)
        # A set naming no one speaks for every donor but one Search marks a
        # multilateral of its own, bound beside the set.
        covered = donor in named or (not named and (entity or {}).get("multilateral") is not True)
        if marker is not None and covered:
            money |= ANY_REPORTERS if marker else BILATERAL_REPORTERS
        else:
            money |= _donor_money(donor, entity)
    return frozenset(money)


def _donor_money(donor: str, entity: Mapping[str, Any] | None) -> frozenset[ProviderMoney]:
    """The money the bound donor `donor`'s own flows count, `entity` its resolved
    entity where Search states one (`_own_flows`): multilateral money where Search
    marks it a multilateral, bilateral money where it is a country
    (`is_country`), which Search never marks one, else either."""
    if entity is not None and entity.get("multilateral") is True:
        return MULTILATERAL_REPORTERS
    if is_country(donor):
        return BILATERAL_REPORTERS
    return ANY_REPORTERS


def stated_drop_held(pin: SearchedPin | None, *, state: SessionState) -> StatedDropAnswer | None:
    """The stated choices `pin`, a search held for an unpinned input, left out, read
    off its `/v2` part (`stated_drop_of_answer`), else its digest's block, less those
    the user accepted this turn (`accepted_drops`); `None` for a pin held with none."""
    if pin is None or pin.status != STATED_DROP_STATUS or pin.spec_id is None:
        return None
    if pin.answer is not None:
        return stated_drop_of_answer(pin.spec_id, pin.answer, accepted=accepted_drops(state))
    block = (pin.digest or {}).get("spec_block")
    return stated_drop_answer(
        pin.spec_id,
        block if isinstance(block, Mapping) else None,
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
    """Refuse the first of `searchable`, the unpinned inputs of `requirements`, whose
    held search left out choices its words state that the user has not accepted
    (`stated_drop_held`). The question offers the stated option in current prices
    only where the planner can read the input so beside the calculation's other
    inputs as `requirements` pin them (`offers_current_prices`).

    No dataset found counts the input as its words state, so the user picks a reading
    (`harness.pipeline.translation.stated_drop`), or the planner removes the figure and declines the
    part asking for it (`UNSUPPORTED_ASK`).

    Raises:
        Unservable: `STATED_CHOICE_NOT_APPLIED` naming the input, every drop and the
            readings that may serve it.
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
    """The `STATED_CHOICE_NOT_APPLIED` problem for `requirement`
    (`stated_drops_refused`), held for the planner to put to the user
    (`note_stated_drop`)."""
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
    """The read each input alignment could move needs, where its pin's block is a found
    candidate's (`SCOPE_UNREAD_BLOCK_KEY`), in plan order.

    Search states no scope choices on a candidate, so how the input is counted
    is unknown, and left unread it would keep the basis its dataset counts it
    on whatever its calculation's other inputs share. Alignment counts a group
    of a calculation's inputs (`input_groups`) on one option of an axis the
    calculation reads on (`reads_on`) once two of them carry a choice there
    (`_alignment_targets`), so a candidate is read where its group holds
    another input that carries one (`by_axis`) or is a candidate too: a share
    of two candidates aligns once both are read. A candidate whose group holds
    no other input with a choice on any such axis is left unread, as alignment
    would leave it as it stands. `source_reads.read_scope` makes each read.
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
    """Inputs one calculation counts on one option (`input_groups`).

    `members` are requirement ids, the datasets among them the inputs. `sides` are the
    derivations of the two sides of a comparison, sum, share or quotient
    (`_side_derivations`), for one reading its sides as one group, so alignment can
    keep the two sides apart (`_sides_one_series`); `None` for any other group,
    and for every group read without a source (`input_groups`).
    """

    members: frozenset[str]
    sides: tuple[Derivation, Derivation] | None = None


class Derivation(NamedTuple):
    """What one side of a calculation computes, from its sources up (`_derivation`).

    `shape` is the canonical JSON of every operation between the sources and
    the calculation, except the steps `_passed_through` drops, with its
    parameters and entity selectors, each source written as its position in
    `leaves`. `leaves` are the dataset requirements read, each once, in the order
    first read, each with the spec_id it pins. Two sides of one `shape` read one series where
    each pair of leaves at one position does.
    """

    shape: bytes
    leaves: tuple[tuple[str, str | None], ...]


def summed_beside_unchosen(
    requirements: Sequence[EvidenceRequirement], chosen: Collection[str]
) -> dict[str, tuple[SumOfRequirement, str]]:
    """Each dataset input with a provider choice (`chosen`, by requirement id) that a sum of
    `requirements` adds, on one side, to a side reading a dataset with no provider
    choice, by requirement id, with the first such sum and that dataset's id.

    Such a dataset, as the imputed multilateral series is, states nothing of the
    provider scopes its figure counts, so admission cannot tell what an input moved
    onto another scope adds twice beside it. G7 bilateral aid moved onto bilateral
    plus imputed multilateral aid, added to G7 imputed multilateral aid, would
    count the imputed aid twice. A side reads every dataset requirement beneath it
    (`reached`).
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    # An input the plan does not state reads nothing here, and `Plan` refuses it.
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
    """The inputs still to compile on their `targets`, and the compiles of the inputs compiled
    already, by requirement id (`aligned_bases`).

    An input is compiled from its pin once on every option it moves to,
    one per axis, so a gross inclusive total wanted net and bilateral is
    one compile, and `compiled` holds it under the pin and those options.
    """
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
        option_ids = tuple(sorted(target for target, _ in moved))
        pin = compiled.get((basis.pin, option_ids))
        if pin is None:
            # A calculation's move names the calculation, so a compile names the
            # requirement as its own step (`Realignment.stated`) only where the
            # provider option it declares is its one move.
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
    """Carries the refusal `aligned_bases` answers out of an alignment helper."""

    def __init__(self, problem: dict[str, object]) -> None:
        super().__init__(problem.get("code"))
        self.problem = problem


def reads_on(step: EvidenceRequirement, axis: str) -> bool:
    """Whether `step` reads its inputs' options on `axis`: every calculation on the
    measure basis, and on the provider scope a comparison, share, quotient or
    sum (`PROVIDER_ALIGNED`), whether it aligns them (`_aligns`) or keeps the
    options its inputs declare, where a sum refuses counting flows twice and the
    difference is stated (`_difference_decisions`)."""
    return axis != PROVIDER_AXIS or isinstance(step, PROVIDER_ALIGNED)


def declared_claims(
    requirements: Sequence[EvidenceRequirement],
    bases: Mapping[str, InputBasis],
    *,
    uncompiled: Mapping[tuple[str, str], str],
    permit: Callable[[UnsupportedOperation], None],
    proposer: Proposer,
) -> dict[str, str]:
    """The provider option each pinned dataset requirement declares
    (`DatasetRequirement.scope_options`), by requirement id. Alignment counts it there
    whatever calculation reads it, and moves its calculation's other inputs to it.

    A pin whose provider choice (`bases`) offers the option, other than unavailable,
    is counted on it. Left as they stand are a requirement not yet pinned, a pin with
    no provider choice (GNI, the imputed multilateral series), a declared whole, which
    follows its part, and a pin whose provider choice the user switched on the plan
    card (`_switched_by_user`), which is their later word. A pin Search refused to
    compile on the option (`uncompiled`, `harness.pipeline.stated_scope.stated_uncompiled`)
    cannot count it, whatever its choice offers.

    Raises:
        Unservable: `STATED_PROVIDER_DROPPED` naming every requirement whose pin
            cannot count the option it declares, with the options the pin offers;
            `detail.causes` holds Search's code for each. The planner may then
            remove the figure and decline the part asking for it (`permit`,
            `UNSUPPORTED_ASK`).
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
    """The dataset requirements each share, quotient or comparison of `requirements`
    sets against each other, by its id: those whose pin has a provider choice
    (`chosen`), reached through any calculation but a `sum_of`, whose inputs count
    different streams by design. A declared whole follows its part and is left out."""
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
    """Refuse a share, quotient or comparison some of whose dataset inputs declare a
    provider option (`DatasetRequirement.scope_options`) and some do not
    (`_contrasted_inputs`): either every input of such a calculation states how it is
    counted, or none does and alignment counts them alike. An input the user's own
    entry already settles (`InputBasis.stated`, a switch on the plan card among them)
    is neither: alignment holds it on the user's option. The repair is fixed: each
    input left declares its pin's own option, or the declarations go.

    Raises:
        Unservable: `STATED_SCOPE_UNATTRIBUTED` for the first such calculation in
            plan order.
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


_Settled = Literal["switched", "stated", "declared", "aligned", "default"]
_Words = Literal["named", "not_named", "not_read"]


@dataclass(frozen=True)
class ProviderRecord:
    """How one pinned dataset requirement whose pin has a provider choice is counted,
    and how the user's words stand to it (`provider_records`). Every reader of a
    requirement's provider row takes this record: the row's words (`_provider_line`)
    and the caveat the reply states (`_unpublished_caveat`).

    `basis` is the requirement's provider choice before alignment, `declared` the
    option it declares (`DatasetRequirement.scope_options`), `counted` the option it
    is counted on once alignment has moved it. `settled` says who settled that: the
    user's switch on the plan card, the user's own entry (`InputBasis.stated`), the
    planner's declaration, alignment beside the calculation's other inputs, or
    Search's default. `words` says how the user's words (`Plan.scope_words`) stand to
    `counted`: they name it, name other options and not it, or were never read.
    `offered` are the options the words name that no figure of the plan is counted
    on and the card can switch to (`_reachable`), and `unpublished` those the pin
    offers only as unavailable, which it cannot. `combined` says a calculation reads
    it.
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
    """The dataset requirements words asking for a total can name an option for: those
    a share's denominators read, or every dataset requirement where the plan holds no
    share."""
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
    """The provider record of each dataset requirement of `requirements`, every one
    the plan states, whose pin has a provider choice (`bases`), by requirement id. A
    declared whole follows its part and has none, and so has an input whose dataset
    has no provider choice, such as GNI.

    `counted` holds the option alignment moved each input to. `words` are the options
    the user's words name (`_scope_words`); words summing the bilateral and
    multilateral lines name a choice's option counting core contributions, which
    stands for the option Search read. Words asking for a total (`ScopeWords.total`) read as
    naming the option a row is counted on that counts core contributions, in
    `words` only: no option is wanted for it, since a dataset that does not publish
    one would then read as one the words name and it lacks. An option is held
    when some figure is counted on it. An input a sum adds to a series with no
    provider choice, bilateral aid plus imputed multilateral aid, counts the words'
    option through the sum (`summed_beside_unchosen`), so it is offered none.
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
    # Words asking for a total name contributions on the figure that is the total:
    # a share's denominator, else every figure of a plan holding no share.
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
        declared = requirement.provider_option
        if _switched_by_user(basis):
            settled: _Settled = "switched"
        elif basis.stated:
            settled = "stated"
        elif declared is not None:
            settled = "declared"
        elif counted_on != basis.active:
            settled = "aligned"
        else:
            settled = "default"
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
    """Whether the plan card can switch to `option`: it is served, whole or for some
    years, or blocked only by another choice the user can change (`conflicts_with`),
    as `_scope_decision` reads it."""
    return option.status != "unavailable" or option.reason == "conflicts_with"


def _switched_by_user(basis: InputBasis) -> bool:
    """Whether the user switched `basis`'s provider choice on the plan card
    (`_Origin.switched`)."""
    return basis.switched


def whole_parts(
    requirements: Sequence[EvidenceRequirement], *, unsearched: Mapping[str, DatasetRequirement]
) -> list[tuple[DatasetRequirement, DatasetRequirement, str]]:
    """Each whole the planner declared (`DatasetRequirement.whole_of`), with its part and the
    axis it leaves open (`aligned_bases`).

    A whole is read only as the denominator of a share or quotient of its
    part, so alignment never reaches it through any other calculation.

    Raises:
        Unservable: With `INVALID_PLAN` for a whole that cannot name its
            part so or that another calculation reads (`whole_of_fault`),
            `BASIS_UNKNOWN`, naming each part pinned to no
            dataset and not searched for yet (`unsearched`), the whole as the
            step wanting it, or `SHARE_WHOLE_UNDERIVABLE` when Search settled a
            part on no one dataset.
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
    """The compile of each declared whole of `declared` (`whole_parts`), by requirement id
    (`aligned_bases`).

    A declared whole is the whole Search derives from its part's final pin,
    the one alignment moved the part to (`realigned`) else its own, on the
    declared axis (`source_reads.compile_whole`). `compiled` holds the
    wholes compiled so far (`AlignedPin.key`), so wholes declaring one part and
    axis share one compile. Every whole `compiled` holds states Search's derived
    whole (`aligned_pins` leaves out one an earlier release
    compiled), so one compiled is held as it is, and one not on record is asked
    for.

    Raises:
        Unservable: With `BASES_UNALIGNED`, naming each whole not compiled
            yet, once per part pin and axis (`Realignment.whole_axis`).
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
    """The source of `pin` among the datasets the planner was shown when it holds a `/v2`
    part (`PinSource.answer`); `None` when not shown or shown from the resolve route."""
    source = shown.get(pin)
    return source if source is not None and source.answer is not None else None


def pin_block(pin: str, shown: Mapping[str, PinSource]) -> Mapping[str, Any] | None:
    """The spec block of `pin` among the datasets the planner was shown, `None` when not shown."""
    source = shown.get(pin)
    return source.spec_block(pin) if source is not None else None


def pin_exact_codes(pin: str, shown: Mapping[str, PinSource]) -> frozenset[str]:
    """The publisher codes the dataset of `pin` among the datasets the planner was shown is
    exactly: its `/v2` part's (`answer_exact_codes`) or its block's (`exact_codes`); none
    when it was not shown."""
    source = shown.get(pin)
    if source is not None and source.answer is not None:
        return frozenset(answer_exact_codes(source.answer))
    return exact_codes(pin_block(pin, shown))


def bound_parties(origin: _Origin, column: str) -> tuple[str, ...]:
    """The parties the part `origin` holds binds on the role column `column`: those its
    `/v2` stored definition's roles bind, else those of the identity its scope
    record's active options compile to (`_compiled_parties`); none where it holds a
    `/v2` part with no definition on record."""
    if origin.scope is None:
        return _definition_roles(origin.definition).get(column, ())
    return _compiled_parties(origin.scope, column)


def _compiled_parties(scope: PartScope, column: str) -> tuple[str, ...]:
    """The parties the part `scope` records binds on the role column `column`: those
    of the identity its active options compile to (`PartScope.compiled`), so a party
    a choice's option adds there (`EntitiesBinding`), as a region option adds its
    donors, counts as the base identity's own do."""
    return tuple((scope.compiled.identity.get("entities") or {}).get(column) or ())


# The causes of a `SHARE_WHOLE_UNDERIVABLE` the harness states: before dfo-apis is
# asked for the whole, the part has no pin (`declared_wholes`); after, dfo-apis
# answers no whole this release reads (`source_reads.compile_whole`). Neither is
# dfo-apis refusing the whole, so neither earns an `unsupported_ask` decline.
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
    """Return the `SHARE_WHOLE_UNDERIVABLE` problem for a declared whole dfo-apis does not derive from its part.

    The planner can repair it: drop `whole_of` and leave the whole unpinned,
    so `propose_plan` searches for its total (`pin_by_search`), on the scope
    an alternative names where dfo-apis offers one, or, where dfo-apis refused the
    whole, decline the share, a decline the refusal earns
    (`source_reads.with_source_reads`). `part_spec_id` is the
    part's pin, `None` where it has none, `reason` says why no whole was
    compiled, as a clause, and `cause` names that reason as a code: dfo-apis'
    own cause for refusing the whole (`part_outside_whole`, `part_is_whole`,
    `whole_moves_provider`, `option_not_covered` and the others route 5 states),
    `None` where it states none; or, before dfo-apis is asked, `part_unpinned` (the
    part has no pin); or `whole_refused` where dfo-apis answers no whole this release
    reads. A refusal the harness states (`HARNESS_WHOLE_CAUSES`) offers no decline.
    `alternatives` are the wholes dfo-apis offers in place of the one refused, each
    `{ref, label, edit}`: the option it takes, named as what dfo-apis would count,
    and the ready route 5 edit that mints it. None is posted: the planner cannot ask
    for one as the whole, so it searches for a total counted that way.
    `detail.requirement_id` names the whole for the refusal's sentence
    (`harness.cards.plan_card.sentences`).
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
    """`requirement` pinned to the dataset `pins` names for it, or as it stands."""
    if isinstance(requirement, DatasetRequirement) and requirement.id in pins:
        return requirement.model_copy(update={"source_spec_id": pins[requirement.id]})
    return requirement


def with_found(
    evidence_requirements: Sequence[EvidenceRequirement],
    requirements: Sequence[EvidenceRequirement],
    pins: Mapping[str, str],
    *,
    restated: Collection[str],
) -> list[EvidenceRequirement]:
    """This call's requirements, each pinned as `pins` says, then every other requirement `pins` re-pins or `restated` names, restated.

    The others are requirements only the plan this call amends states.
    """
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
    """Return the `BASIS_UNKNOWN` problem naming each unpinned input of a calculation to search for.

    `source_reads.with_source_reads` answers it by searching for each and
    proposing again, so the planner sees it only where no tool surface
    reaches Search.
    """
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
    """Return the `SCOPE_UNREAD` problem naming each candidate pin to read before alignment.

    `source_reads.with_source_reads` answers it by reading each
    (`source_reads.read_scope`) and proposing again, and answers a read
    that leaves a pin unread as `OPERATION_UNSUPPORTED`, so the planner sees
    it only where no tool surface reaches Search. No read can be made there,
    so the same plan would be refused again, and the refusal asks for each
    input pinned to a series Search stated in full. `detail.requirement_id`
    names the first input for the refusal's sentence (`harness.cards.plan_card.sentences`).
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
    """Return the `WINDOW_UNMINTED` problem naming each copy of a `/v2` dataset over a
    requirement's period that dfo-apis has not stored yet.

    `source_reads.with_source_reads` answers it by posting each to route 5
    (`source_reads.mint_window`) and proposing again, so the planner sees it only where
    no tool surface reaches dfo-apis. `detail.requirement_id` names the first
    requirement for the refusal's sentence (`harness.cards.plan_card.sentences`).
    """
    named = "; ".join(f"{item.requirement_id!r} pins {item.spec_id}" for item in wanted)
    return problem(
        ProblemCode.WINDOW_UNMINTED,
        f"These datasets are pinned over other years than the ones each read covers, and "
        f"no copy over those years could be made here: {named}. Pin each to a dataset a "
        "search answered over the years it reads.",
        outcome=Outcome.REFUSED,
        action=proposer.action(needs=("evidence_requirements",)),
        detail={
            "requirement_id": wanted[0].requirement_id,
            "window": [item._asdict() for item in wanted],
        },
    )


def bases_unaligned(
    wanted: Sequence[Realignment], by_axis: Mapping[str, Mapping[str, InputBasis]]
) -> dict[str, object]:
    """Return the `BASES_UNALIGNED` problem naming each input to compile on its calculation's basis or provider scope.

    `by_axis` holds each input's choice by axis. `source_reads.with_source_reads`
    answers it by compiling each and proposing again, so the planner sees it
    only where no tool surface reaches Search. `detail.requirement_id` names
    the first input for the refusal's sentence (`harness.cards.plan_card.sentences`).
    """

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
    """Record and return the `OPERATION_UNSUPPORTED` problem for a calculation whose inputs cannot share one basis or provider scope.

    `detail.basis` names the calculation, the input, and its pin and the
    option it cannot be counted on, `None` and no option for an input with
    no pin.
    """
    return basis_unservable(
        spec_id=spec_id,
        option_ids=(option_id,) if option_id is not None else (),
        requirement_id=requirement_id,
        step_id=step_id,
        reason=reason,
        record=view.record_unsupported,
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
    """Record and return the `OPERATION_UNSUPPORTED` problem for an input that cannot be counted on its calculation's basis or provider scope.

    The arguments are a `Realignment`'s fields: the calculation
    (`step_id`), the input, its pin, `None` where it has none, and the
    options it is wanted on. Figures mixed on one axis are named by that
    axis, and with no option or options on both axes by either (`MIXED`).
    `reason` says why, as a clause. `record` records the `unsupported`
    answer. `detail.basis` holds the fields.
    """
    axes = {option_axis(option_id) for option_id in option_ids}
    mixed = MIXED[next(iter(axes)) if len(axes) == 1 else None]
    operation = UnsupportedOperation.UNSUPPORTED_ASK
    record(operation)
    refused = unsupported(
        UnsupportedPlanError(operation, f"{reason}, so {step_id!r} would mix figures {mixed}"),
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
