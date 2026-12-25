"""The reason a plan gives for a count that Search's words settled
(`harness.agents.planner.submit.chain.scope_choice_decisions`)."""

import json
from pathlib import Path

import pytest
from harness.agents.planner.submit.chain import scope_choice_decisions
from harness.pipeline.surface.context import current_user_message
from harness.plan.search.answer import spec_block_view
from harness.plan.state.plan_slots import PinSource

# US total ODA from 2018 to 2022 as dfo-apis answered the search text "total ODA grant
# equivalents", which the assistant wrote for a question naming no basis.
_PART = json.loads(
    (
        Path(__file__).parents[3] / "fixtures/answers_v2/oda-grant-equivalents-us.part.json"
    ).read_text()
)


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        pytest.param(
            "Do the same for each year from 2018 to 2022.",
            "Counted as grant equivalents.",
            id="the-assistants-words",
        ),
        pytest.param(
            "US less UK total ODA from 2018 to 2022, on a grant equivalent basis?",
            "The user's question asked for grant equivalents.",
            id="the-users-words",
        ),
        pytest.param(None, "Counted as grant equivalents.", id="no-words"),
    ],
)
def test_a_plan_says_the_user_asked_for_a_count_only_where_their_message_names_it(
    message: str | None, reason: str
) -> None:
    source = PinSource(block=spec_block_view(_PART), answer=_PART, settled=True)
    token = current_user_message.set(message)
    try:
        decisions = scope_choice_decisions({_PART["dataset"]["id"]: source})
    finally:
        current_user_message.reset(token)

    (basis,) = [
        decision
        for decision in decisions[_PART["dataset"]["id"]]
        if decision.chosen == "grant equivalents, current USD"
    ]
    assert basis.rationale == reason
