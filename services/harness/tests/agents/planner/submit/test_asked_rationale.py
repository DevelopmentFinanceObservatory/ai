"""The reason a plan gives for a count that Search's words settled
(`harness.agents.planner.submit.chain.scope_choice_decisions`)."""

import json
from pathlib import Path

from harness.agents.planner.submit.chain import scope_choice_decisions
from harness.pipeline.surface.context import current_user_message
from harness.plan.search.answer import spec_block_view
from harness.plan.state.plan_slots import PinSource

# US total ODA from 2018 to 2022 as dfo-apis answered the search text "total ODA grant
# equivalents", which the assistant wrote for a question naming no basis.
_PART = json.loads(
    (Path(__file__).parents[3] / "fixtures/turn/oda-grant-equivalents-us.part.json").read_text()
)


def test_a_count_that_searchs_words_settled_is_not_credited_to_the_user() -> None:
    """The user's message holds the words of the count and turns it down, so the plan
    states what the figure is counted as, and no asking."""
    source = PinSource(block=spec_block_view(_PART), answer=_PART, settled=True)
    token = current_user_message.set("Total ODA, but not in grant equivalents")
    try:
        decisions = scope_choice_decisions({_PART["dataset"]["id"]: source})
    finally:
        current_user_message.reset(token)

    (basis,) = [
        decision
        for decision in decisions[_PART["dataset"]["id"]]
        if decision.chosen == "grant equivalents, current USD"
    ]
    assert basis.rationale == "Counted as grant equivalents."
