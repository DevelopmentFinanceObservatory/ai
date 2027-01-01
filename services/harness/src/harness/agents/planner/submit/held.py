"""The admission checks that read what the session has: the user's prices and units, the recorded
plan, and the round budget.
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
    invalid_plan,
)
from harness.agents.planner.submit.alignment.pins import BASIS_AXIS
from harness.pipeline.prices import (
    USER_PRICES_SLOT_PREFIXES,
    AnsweredPart,
    Parts,
    PricesAnswers,
    PricesChoice,
    absorbed_rows,
    plan_held_choices,
    row_members_left,
    wanted,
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
from harness.plan.state.plan_slots import MAX_PLAN_ROUNDS, PIN_SOURCES_SLOT
from harness.plan.state.standing import held_sources
from harness.plan.terms.records import MAX_IDENTIFIER_CHARS
from harness.turn.slots.units import (
    compiled_counts,
    definitions_on_record,
    units_reread,
    units_served,
)


def held_prices(view: SessionView, previous: Plan | None) -> Mapping[str, PricesChoice]:
    return _user_prices(view, view.prices_answers(), previous)


def held_units(view: SessionView, previous: Plan | None) -> dict[str, Unit]:
    """The unit a read of each part must be pinned in, by the part's spec id. A part that does not
    itself serve the prices chosen for it is left out.
    """
    chosen = held_prices(view, previous)
    if not chosen:
        return {}
    sources = SourceReadings.of_shown(held_sources(view.state))
    parts = Parts.of_shown(
        PIN_SOURCES_SLOT.read(view.state),
        sources.get,
        sources.block,
        pinned=list(chosen),
        definitions=definitions_on_record(view.state),
        compiled=compiled_counts(view.state),
    ).priced_by(chosen)
    units: dict[str, Unit] = {}
    for part, choice in chosen.items():
        want = wanted(part, None, part, choice, parts)
        if want.unit is not None and want.pin is None:
            units[part] = want.unit
    return units


def _user_prices(
    view: SessionView, answers: PricesAnswers, previous: Plan | None
) -> Mapping[str, PricesChoice]:
    """The prices the user chose, with each unit row read off `previous`, the amended plan as the
    planner states it.

    The unit question's answer seeds the plan that first states its row. From then on the plan's
    pins stand for the row, so a count or scope switch that moves a pin moves the series the unit
    applies to. A member answered since the plan was recorded (`answers.fresh`) keeps its answer,
    and a typed message or a card amendment since then releases the rows (`answers.released`).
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


def rows_left(
    view: SessionView, answers: PricesAnswers, previous: Plan | None
) -> dict[str, frozenset[str]]:
    """The unit row slots requirements stop citing, as a member they read left its row."""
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


def without_user_prices(drafts: Sequence[DecisionDraft]) -> list[DecisionDraft]:
    """Code alone writes these decisions: a draft could only copy the user's or change it."""
    return [draft for draft in drafts if not draft.slot.startswith(USER_PRICES_SLOT_PREFIXES)]


def units_the_user_holds(
    requirements: Sequence[EvidenceRequirement],
    decisions: Sequence[Decision],
    *,
    whole_units: Collection[str],
) -> dict[str, frozenset[str]]:
    """The planner's decisions fixing a unit the user's whole unit answer already fixes, by each
    requirement citing them.

    Code writes the user's unit under a slot of `whole_units`, which a card switch moves. A planner
    decision fixing `unit` there states the choice twice and would hold back the switch. A bare
    prices answer, current or constant, fixes no unit, so the planner's decision stating one stands.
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


def unit_fixed_with_more(
    held: Mapping[str, frozenset[str]], decisions: Sequence[Decision], proposer: Proposer
) -> dict[str, object] | None:
    """Admission cannot drop only the `unit` of such a decision, since its wording names the unit,
    so the planner restates it without `unit` or stops citing it there.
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


def without_held_unit_citations(
    requirements: Sequence[EvidenceRequirement],
    patch: Sequence[EvidenceRequirement],
    *,
    held: Mapping[str, frozenset[str]],
) -> list[EvidenceRequirement]:
    """A requirement `patch` does not state is appended, so that `Plan.amend` replaces it."""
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


def unmade_prices_citations(
    requirements: Sequence[EvidenceRequirement], decisions: Sequence[Decision]
) -> frozenset[str]:
    """Only code writes those decisions, and only while some requirement reads the part, so the
    planner could never repair such a citation. Admission drops it, and the user's choice stays
    on record.
    """
    made = {decision.slot for decision in decisions}
    return frozenset(
        slot
        for requirement in requirements
        for slot in requirement.decision_ids
        if slot.startswith(USER_PRICES_SLOT_PREFIXES) and slot not in made
    )


def slot_code_writes(slot: str) -> bool:
    """Whether `slot` has the form of a decision `propose_plan` writes itself."""
    return slot.startswith(
        (
            search_pin_slot(""),
            *(scope_choice_slot("", axis) for axis in get_args(ScopeAxis)),
            whole_slot(""),
            *(difference.prefix for difference in DIFFERENCES.values()),
            *USER_PRICES_SLOT_PREFIXES,
        )
    )


# The plan's version can exceed the cap, since only the count restarts on a new entry.
_BUDGET_EXHAUSTED = (
    f"{MAX_PLAN_ROUNDS} plans have been proposed in this planner run, each with its own "
    "discovery budget; no further version will be recorded."
)

# Offered only where the recorded plan compiled, since a plan that never did has no card for the
# user to approve.
_BUDGET_APPROVABLE = (
    "The last version that compiled can still be approved, and the user's next message "
    "opens a fresh budget."
)
_BUDGET_FRESH = "The user's next message opens a fresh budget."


def resolve_intent(
    existing: Plan | None,
    *,
    amends_version: int | None,
    rounds_so_far: int,
    question: str | None = None,
) -> tuple[Plan | None, int] | dict[str, object]:
    """The plan a `propose_plan` call patches and the proposal count it brings the entry to, or the
    problem to answer with.

    `amends_version` alone decides whether a call is an amendment. A model that rewords the question
    while meaning to amend would otherwise start a fresh plan, and drop every item it did not
    restate.

    Past `MAX_PLAN_ROUNDS` the refusal names no `action`, since any tool named there would restart
    the loop. The cap is checked before the other faults, so a correct amendment past it is refused
    too.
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
    if amends_version is None:
        return invalid_plan(
            f"A plan is already recorded (version {existing.version}), so this call has "
            "to say which it is: pass "
            f"`amends_version={existing.version}` to patch that plan. A patch states only "
            "what changes; everything it does not mention is carried forward.",
        )
    if amends_version != existing.version:
        return invalid_plan(
            f"This call amends version {amends_version}, but version {existing.version} is "
            f"the one recorded. Pass `amends_version={existing.version}`.",
        )
    return None


def _question_changed(existing: Plan, *, question: str | None) -> dict[str, object] | None:
    if question is None or question == existing.question:
        return None
    return invalid_plan(
        f"This call amends version {existing.version}, but its `question` "
        f"({question!r}) does not match the one recorded ({existing.question!r}) -- "
        "the question is fixed for this turn, so a patch may not change it. Omit "
        "`question` to leave it as recorded, or restate it unchanged.",
    )


def whole_slot(requirement_id: str) -> str:
    """Nothing reads the slot back, since such a decision is known by its `caveat`."""
    return derived_slot("share_whole_", requirement_id)


def derived_slot(prefix: str, requirement_id: str) -> str:
    """Uses a digest of the id where `prefix` and the id pass an identifier's 64 characters."""
    slot = f"{prefix}{requirement_id}"
    if len(slot) <= MAX_IDENTIFIER_CHARS:
        return slot
    return f"{prefix}{hashlib.sha256(requirement_id.encode()).hexdigest()[:16]}"


class Difference(NamedTuple):
    """How a calculation states that its inputs differ on one axis.

    The first of `options` is the one chosen. `counts` is formatted with the label of the option an
    input's pin has active, and `unstated` is for an input whose pin has none.
    """

    prefix: str
    caveat: DifferenceCaveat
    description: str
    options: tuple[str, str]
    lead: str
    counts: str
    unstated: str


DIFFERENCES: Mapping[str, Difference] = {
    PROVIDER_AXIS: Difference(
        prefix="providers_differ_",
        caveat="providers_differ",
        description="Whether the inputs count the same providers' spending.",
        options=("each input as its dataset counts it", "every input on one provider scope"),
        lead="The inputs are set to different provider scopes, so they count different "
        "providers' spending.",
        counts="counts {label}",
        unstated="does not say which providers it counts",
    ),
    BASIS_AXIS: Difference(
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
