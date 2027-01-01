"""The option a user picks for a planner decision on the plan card, read off the plan the card
showed.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from harness.agents.planner.submit.pins import statement
from harness.cards.plan_card.display import (
    DECISION_CHOICE_PREFIX,
    chosen_count_decision,
    decision_option_id,
    switchable_decision,
)
from harness.plan.model.plan import DecisionPick, Plan
from harness.plan.model.requirements import AlignedInput


def is_decision_choice(choice_id: str) -> bool:
    return choice_id.startswith(DECISION_CHOICE_PREFIX)


def decision_pick(
    plan: Plan,
    *,
    choice_id: str,
    option_id: str,
    to_origin: Mapping[str, str],
    alignments: Mapping[str, AlignedInput],
    offered: Collection[str] | None = None,
) -> DecisionPick | None:
    """The pick a switch of row `choice_id` to option `option_id` makes on `plan`.

    `plan` is read as the planner states it, since every proposal of the replan is held against the
    pick in that view. `None` when `choice_id` names no switchable planner decision among `offered`,
    or `option_id` names none of its options or the one it has chosen.
    """
    if not is_decision_choice(choice_id):
        return None
    slot = choice_id.removeprefix(DECISION_CHOICE_PREFIX)
    decision = next((d for d in plan.decisions if d.slot == slot), None)
    if decision is None or not switchable_decision(decision, offered=offered):
        return None
    option = next((o for o in decision.options if decision_option_id(o) == option_id), None)
    if option is None or option == decision.chosen:
        return None
    return DecisionPick.on_card(
        statement(plan, to_origin=to_origin, alignments=alignments),
        slot=slot,
        chosen=option,
        sited=offered is not None and slot in offered,
    )


def picks_the_chosen_option(plan: Plan, *, choice_id: str, option_id: str) -> bool:
    counted = chosen_count_decision(plan, choice_id)
    if counted is not None:
        return decision_option_id(counted.chosen) == option_id
    if not is_decision_choice(choice_id):
        return False
    slot = choice_id.removeprefix(DECISION_CHOICE_PREFIX)
    return any(d.slot == slot and decision_option_id(d.chosen) == option_id for d in plan.decisions)
