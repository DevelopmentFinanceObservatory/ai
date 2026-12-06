"""The admission checks that read what the session holds: the user's prices and units, the plan the
proposal means, and the round budget.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from typing import NamedTuple, get_args

from data_mcp.search.scope import ScopeAxis

from harness.agents.planner.submit.alignment.bases import (
    Proposer,
    SessionView,
    SourceReadings,
    _invalid_plan,
)
from harness.agents.planner.submit.alignment.pins import _BASIS_AXIS
from harness.pipeline.prices import (
    USER_PRICES_SLOT_PREFIXES,
    AnsweredPart,
    Parts,
    PricesAnswers,
    PricesChoice,
    _wanted,
    absorbed_rows,
    plan_held_choices,
    row_members_left,
)
from harness.pipeline.results import Action, Outcome, ProblemCode, problem
from harness.plan.model.decisions import (
    Decision,
    DecisionDraft,
    DifferenceCaveat,
    is_code_written,
    scope_choice_slot,
    search_pin_slot,
)
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import EvidenceRequirement, Unit
from harness.plan.search.scope_choices import PROVIDER_AXIS
from harness.plan.state.plan_slots import MAX_PLAN_ROUNDS, pin_sources
from harness.plan.state.standing import held_sources
from harness.plan.terms.records import MAX_IDENTIFIER_CHARS
from harness.turn.slots.units import units_reread, units_served


def held_prices(view: SessionView, previous: Plan | None) -> Mapping[str, PricesChoice]:
    """The prices admission holds a proposal amending `previous`, the plan as the
    planner states it (`statement`), to: the user's answers on prices as `view`
    reads them (`SessionView.prices_answers`), with every unit row `previous`
    holds (`_user_prices`)."""
    return _user_prices(view, view.prices_answers(), previous)


def held_units(view: SessionView, previous: Plan | None) -> dict[str, Unit]:
    """The unit admission holds a read pinning each part the user chose prices for
    to, by the part's spec id: each choice `held_prices` holds, put as a unit by the
    rule `prices_decisions` checks a requirement pinning the part itself against
    (`submission.prices_choice._wanted`). A part whose prices only another series
    serves, or that no series shown serves, has none, and admission says what such a
    read needs."""
    chosen = held_prices(view, previous)
    if not chosen:
        return {}
    sources = SourceReadings.of_shown(held_sources(view.state))
    parts = Parts.of_shown(
        pin_sources(view.state), sources.get, sources.block, pinned=list(chosen)
    ).priced_by(chosen)
    units: dict[str, Unit] = {}
    for part, choice in chosen.items():
        wanted = _wanted(part, None, part, choice, parts)
        if wanted.unit is not None and wanted.pin is None:
            units[part] = wanted.unit
    return units


def _user_prices(
    view: SessionView, answers: PricesAnswers, previous: Plan | None
) -> Mapping[str, PricesChoice]:
    """The prices the user chose (`answers`, `SessionView.prices_answers`), each unit row
    `previous`, the plan amended as the planner states it, holds read off it
    (`submission.prices_choice.plan_held_choices`), a row a switch of the
    card moved in the unit it picked (`SessionView.switched_units`).

    The unit question's answer seeds the plan that first states its row.
    From then on every member of the row with a series in the row's unit,
    each part the answer put on it (`harness.graph.state.units_served`),
    read in that unit by a switch of the row when the plan does not read it
    (`harness.graph.state.units_reread`), and each pin citing it, holds the
    row's unit, whether or not the turn still holds the answer. The plan's
    pins stand for each part the row absorbed
    (`submission.prices_choice.absorbed_rows`), so a count or scope switch
    that moves a pin moves the series the unit holds, and a member answered
    since the plan was recorded (`PricesAnswers.fresh`) holds its answer. A
    message the user typed or an amendment of the card since then releases
    its rows (`PricesAnswers.released`), as it releases every choice. A
    revision of the plan in code reads neither (`SessionView.prices_answers`).
    """
    if previous is None or answers.released:
        return answers.chosen
    return plan_held_choices(
        answers.chosen,
        previous,
        units=view.switched_units(),
        answered=_answered_parts(view),
        rows=absorbed_rows(view.state),
        fresh=answers.fresh,
    )


def _rows_left(
    view: SessionView, answers: PricesAnswers, previous: Plan | None
) -> dict[str, frozenset[str]]:
    """The unit row slots each requirement of `previous` stops citing, by its
    id, as a member it read left its row (`submission.prices_choice.row_members_left`),
    under the same reading of the user's answers as `_user_prices`."""
    if previous is None or answers.released:
        return {}
    return row_members_left(
        answers.chosen,
        previous,
        answered=_answered_parts(view),
        rows=absorbed_rows(view.state),
        fresh=answers.fresh,
    )


def _answered_parts(view: SessionView) -> dict[str, AnsweredPart]:
    """Each part a unit question's answer put on a unit row, with the series
    fetched for it and the one a switch of its row re-read it as."""
    reread = units_reread(view.state)
    return {
        part: AnsweredPart(
            served.row,
            served.spec_id,
            served.unit,
            (read.spec_id, read.unit) if (read := reread.get(part)) is not None else None,
        )
        for part, served in units_served(view.state).items()
        if served.row is not None
    }


def _without_user_prices(drafts: Sequence[DecisionDraft]) -> list[DecisionDraft]:
    """`drafts` less any under a slot of the prices the user chose (`USER_PRICES_SLOT_PREFIXES`).

    Code alone writes those (`prices_decisions`). A draft there can only copy
    the user's decision or change it, and none may change it, so the user's
    decision stands as code derives or carries it, whatever a draft restates.
    """
    return [draft for draft in drafts if not draft.slot.startswith(USER_PRICES_SLOT_PREFIXES)]


def _units_the_user_holds(
    requirements: Sequence[EvidenceRequirement],
    decisions: Sequence[Decision],
    *,
    whole_units: Collection[str],
) -> dict[str, frozenset[str]]:
    """The planner's decisions fixing a unit the user's whole unit answer
    holds, by each requirement citing them.

    A requirement citing a decision recording a whole unit the user chose
    (`whole_units`, `submission.prices_choice.whole_unit_slots`) states the
    unit that answer holds it to, which code writes and a switch of its plan
    card row moves. A decision the planner wrote
    (`planner.plan.is_code_written`) fixing `unit` on such a requirement
    states that choice a second time: one fixing the unit alone is not cited
    there, and one fixing other fields too is refused
    (`_unit_fixed_with_more`). A requirement the user's answer does not hold
    keeps citing it whole, so its fixes and wording stay true of every
    requirement citing it. The plan card shows the user's answer once, and a
    switch of it is not held back by the planner's copy. A bare prices
    answer, current or constant, holds no unit, so the planner's decision
    stating one stands.
    """
    by_slot = {decision.slot: decision for decision in decisions}
    held: dict[str, frozenset[str]] = {}
    for requirement in requirements:
        if not any(slot in whole_units for slot in requirement.decision_ids):
            continue
        slots = frozenset(
            slot
            for slot in requirement.decision_ids
            if (decision := by_slot.get(slot)) is not None
            and not is_code_written(decision)
            and decision.fixes is not None
            and decision.fixes.unit is not None
        )
        if slots:
            held[requirement.id] = slots
    return held


def _unit_fixed_with_more(
    held: Mapping[str, frozenset[str]], decisions: Sequence[Decision], proposer: Proposer
) -> dict[str, object] | None:
    """The `USER_DECISION_CONTRADICTED` refusal of the first planner decision
    `held` names (`_units_the_user_holds`) that fixes more than the unit, or
    `None`.

    Admission takes a decision fixing the unit alone off each requirement
    the user's whole unit holds. One fixing other fields too states them on
    that requirement, which code cannot keep while dropping its `unit`, as
    its wording names the unit, so the planner restates it without `unit`
    or stops citing it there. `detail` names the decision's `slot`, the
    `requirement_id` citing it and the other `fields` it fixes.
    """
    by_slot = {decision.slot: decision for decision in decisions}
    for requirement_id, slots in held.items():
        for slot in sorted(slots):
            fixes = by_slot[slot].fixes
            assert fixes is not None
            fields = sorted(set(fixes.model_dump(exclude_none=True)) - {"unit", "prices"})
            if not fields:
                continue
            return problem(
                ProblemCode.USER_DECISION_CONTRADICTED,
                f"{requirement_id!r} states the unit the user chose, and it cites "
                f"{slot!r}, which fixes `unit` with {', '.join(fields)}. Restate "
                f"{slot!r} without `unit`, or cite it on {requirement_id!r} no longer.",
                outcome=Outcome.REFUSED,
                action=Action(call=proposer.call, needs=("decisions", "evidence_requirements")),
                detail={"slot": slot, "requirement_id": requirement_id, "fields": fields},
            )
    return None


def _without_held_unit_citations(
    requirements: Sequence[EvidenceRequirement],
    patch: Sequence[EvidenceRequirement],
    *,
    held: Mapping[str, frozenset[str]],
) -> list[EvidenceRequirement]:
    """`patch` with each requirement `held` names restated without citing the
    slots it maps that requirement to (`_units_the_user_holds`).

    `requirements` is every requirement the patched plan states. One `patch`
    states is replaced in place; a carried one is appended, so `Plan.amend`
    replaces it.
    """
    rewritten = {
        requirement.id: requirement.model_copy(
            update={
                "decision_ids": tuple(
                    slot for slot in requirement.decision_ids if slot not in held[requirement.id]
                )
            }
        )
        for requirement in requirements
        if requirement.id in held
    }
    stated = {requirement.id for requirement in patch}
    return [
        *(rewritten.get(requirement.id, requirement) for requirement in patch),
        *(requirement for rid, requirement in rewritten.items() if rid not in stated),
    ]


def _unmade_prices_citations(
    requirements: Sequence[EvidenceRequirement], decisions: Sequence[Decision]
) -> frozenset[str]:
    """Each slot of the prices the user chose that `requirements` cite and `decisions` do not hold.

    Code owns those citations as it owns the decisions (`_without_user_prices`):
    `prices_decisions` writes a part's decision, and cites it, while some
    requirement reads the part. A citation of one it did not write this call,
    and the plan does not carry, names no decision, so admission drops it, and
    the user's choice stays on record for any later requirement reading the
    part. Restating the decision could never make it.
    """
    made = {decision.slot for decision in decisions}
    return frozenset(
        slot
        for requirement in requirements
        for slot in requirement.decision_ids
        if slot.startswith(USER_PRICES_SLOT_PREFIXES) and slot not in made
    )


def _slot_code_writes(slot: str) -> bool:
    """Whether `slot` has the form of a decision `propose_plan` writes itself.

    Those are a pin's measure and scope decisions (`search_pin_slot`,
    `scope_choice_slot`), the decisions a compiled whole or a calculation
    whose inputs differ on an aligned axis states (`_whole_slot`, `_DIFFERENCES`),
    and the prices the user chose (`submission.prices_choice.decision_slots`).
    """
    return slot.startswith(
        (
            search_pin_slot(""),
            *(scope_choice_slot("", axis) for axis in get_args(ScopeAxis)),
            _whole_slot(""),
            *(difference.prefix for difference in _DIFFERENCES.values()),
            *USER_PRICES_SLOT_PREFIXES,
        )
    )


# The refusal for a `propose_plan` call after `MAX_PLAN_ROUNDS` proposals in one
# entry into the planner. The plan's version can exceed the cap, since only the
# count restarts on a new entry. It names what remains possible: approving the
# recorded version when it compiled, and the user's next message.
_BUDGET_EXHAUSTED = (
    f"{MAX_PLAN_ROUNDS} plans have been proposed in this planner run, each with its own "
    "discovery budget; no further version will be recorded."
)

# What follows that refusal. The approval is offered only where the recorded plan
# compiled, since a plan that never did has no card for the user to approve.
_BUDGET_APPROVABLE = (
    "The last version that compiled can still be approved, and the user's next message "
    "opens a fresh budget."
)
_BUDGET_FRESH = "The user's next message opens a fresh budget."


def _resolve_intent(
    existing: Plan | None,
    *,
    amends_version: int | None,
    rounds_so_far: int,
    question: str | None = None,
) -> tuple[Plan | None, int] | dict[str, object]:
    """Which plan a `propose_plan` call means, from what the call states.

    Returns `(previous, rounds)` (the plan to patch, and the proposal count
    this call brings the entry to) or, when the call does not state its
    intent unambiguously, the problem to answer with. Which of the two a call
    is comes from the call's own `amends_version` alone, regardless of how
    `question`'s wording compares to the recorded plan's. A model that rewords
    the question while meaning to amend would otherwise be read as starting a
    fresh plan and drop every item it did not restate.

    With nothing recorded, the call is a first draft. With a plan recorded, an
    `amends_version` naming the recorded version patches it. Anything else is
    refused, naming the version to pass so the next call is correct.
    `rounds_so_far` counts the proposals made in this entry into the planner.
    `PlannerAdapter` zeroes it on every entry that is not a mid-turn resume. An
    amendment increments it, since every version opens a fresh discovery
    budget, and past `MAX_PLAN_ROUNDS` the call is refused rather than
    recorded, with no `action` named, since any tool named there would restart
    the loop.

    The turn's question is fixed, so an amendment whose own `question` states
    something other than what is recorded (`existing.question`) is refused as
    `INVALID_PLAN`, checked after the round cap like the shape checks: a
    correctly-shaped amendment that merely lost the race for the last round in
    this entry is exactly what the cap exists to stop, so the round check takes
    priority.
    """
    if existing is None:
        return None, 1
    blocked = _round_cap_blocked(existing, rounds_so_far=rounds_so_far)
    if blocked is not None:
        return blocked
    invalid = _amendment_version_invalid(existing, amends_version) or _question_changed(
        existing, question=question
    )
    if invalid is not None:
        return invalid
    return existing, rounds_so_far + 1


def _round_cap_blocked(existing: Plan, *, rounds_so_far: int) -> dict[str, object] | None:
    """Return the `BUDGET_EXHAUSTED` refusal past `MAX_PLAN_ROUNDS`, or `None`.

    Split out of `_resolve_intent` to keep its branch count within this
    project's `PLR0911` budget.
    """
    if rounds_so_far + 1 <= MAX_PLAN_ROUNDS:
        return None
    return problem(
        ProblemCode.BUDGET_EXHAUSTED,
        f"{_BUDGET_EXHAUSTED} "
        f"{_BUDGET_APPROVABLE if existing.translation is not None else _BUDGET_FRESH}",
        outcome=Outcome.REFUSED,
        detail={
            "scope": "plan_rounds",
            "rounds": MAX_PLAN_ROUNDS,
            "version": existing.version,
        },
    )


def _amendment_version_invalid(
    existing: Plan, amends_version: int | None
) -> dict[str, object] | None:
    """Return the `INVALID_PLAN` refusal for an amendment naming no version, or the wrong
    one, or `None` when `amends_version` is exactly `existing.version`.

    Split out of `_resolve_intent` for the same reason as
    `_round_cap_blocked`, above.
    """
    if amends_version is None:
        return _invalid_plan(
            f"A plan is already recorded (version {existing.version}), so this call has "
            "to say which it is: pass "
            f"`amends_version={existing.version}` to patch that plan. A patch states only "
            "what changes; everything it does not mention is carried forward.",
        )
    if amends_version != existing.version:
        return _invalid_plan(
            f"This call amends version {amends_version}, but version {existing.version} is "
            f"the one recorded. Pass `amends_version={existing.version}`.",
        )
    return None


def _question_changed(existing: Plan, *, question: str | None) -> dict[str, object] | None:
    """Return the `INVALID_PLAN` refusal for an amendment that rewords a fixed question, or `None`.

    Split out of `_resolve_intent` for the same reason as
    `_round_cap_blocked`, above.
    """
    if question is None or question == existing.question:
        return None
    return _invalid_plan(
        f"This call amends version {existing.version}, but its `question` "
        f"({question!r}) does not match the one recorded ({existing.question!r}) -- "
        "the question is fixed for this turn, so a patch may not change it. Omit "
        "`question` to leave it as recorded, or restate it unchanged.",
    )


def _whole_slot(requirement_id: str) -> str:
    """The `Decision.slot` of the decision the whole `requirement_id`, compiled from
    its part, states (`_whole_decisions`). Nothing reads the slot back, since such a
    decision is known by its `caveat`."""
    return _derived_slot("share_whole_", requirement_id)


def _derived_slot(prefix: str, requirement_id: str) -> str:
    """The `Decision.slot` of a decision the requirement `requirement_id` states
    (`_whole_slot`, `_difference_decisions`): `prefix` and the id, or `prefix`
    and a digest of the id where both pass an identifier's 64 characters."""
    slot = f"{prefix}{requirement_id}"
    if len(slot) <= MAX_IDENTIFIER_CHARS:
        return slot
    return f"{prefix}{hashlib.sha256(requirement_id.encode()).hexdigest()[:16]}"


class _Difference(NamedTuple):
    """How a calculation states that its inputs differ on one axis (`_difference_decisions`).

    `prefix` starts the decision's slot (`_derived_slot`), `caveat` is its
    `Decision.caveat`, `description` and `options` its question and options,
    the first chosen, and `lead` its rationale's first sentence. `counts` and
    `unstated` end the sentence naming what one input counts, the first
    formatted with the label of the option its pin holds active, the second
    for an input whose pin holds none (`_difference_sentence`).
    """

    prefix: str
    caveat: DifferenceCaveat
    description: str
    options: tuple[str, str]
    lead: str
    counts: str
    unstated: str


# What each aligned axis's difference decision says (`_difference_decisions`).
_DIFFERENCES: Mapping[str, _Difference] = {
    PROVIDER_AXIS: _Difference(
        prefix="providers_differ_",
        caveat="providers_differ",
        description="Whether the inputs count the same providers' spending.",
        options=("each input as its dataset counts it", "every input on one provider scope"),
        lead="The inputs are set to different provider scopes, so they count different "
        "providers' spending.",
        counts="counts {label}",
        unstated="does not say which providers it counts",
    ),
    _BASIS_AXIS: _Difference(
        prefix="bases_differ_",
        caveat="bases_differ",
        description="Whether the inputs are counted on one measure basis.",
        options=("each input on its own measure basis", "every input on one measure basis"),
        lead="The inputs are counted on different measure bases, so their figures "
        "are not measured alike.",
        counts="is counted as {label}",
        unstated="does not say which measure basis it is counted on",
    ),
}
