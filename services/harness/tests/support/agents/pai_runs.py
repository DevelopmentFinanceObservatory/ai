"""Drives the Pydantic AI orchestrator over a scripted google-genai client.

`run_scenario` replays one of the four turns `fixtures/orchestrator_requests`
recorded: the same model replies, the same search result, the same hand-back.
It returns every request the client was sent and every event the run yielded,
so a test can hold them against the recording.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

from harness.agents.models.gemini_model import gemini_model
from harness.agents.orchestrator.agent import orchestrator_agent
from harness.agents.orchestrator.run import (
    HandBack,
    HandedOff,
    Opening,
    OrchestratorEvent,
    run_orchestrator,
)
from harness.tools.build import build_orchestrator_tools
from harness.turn.budget import TurnBudget
from testkit.harness.scripted_genai import (
    ScriptedGenai,
    Step,
    call_part,
    reply,
    text_part,
    thought_part,
)
from testkit.harness.scripted_tools import CannedSearch, definite_envelope

RECORDED = Path(__file__).parents[2] / "fixtures" / "agents" / "orchestrator_requests"
TODAY = date(2026, 11, 17)
DIGESTS = {
    "canvas_digest": json.dumps({"cards": 2, "hidden": 0}),
    "conversation_digest": json.dumps([{"turn": 1, "asked": "Kenya's GDP"}]),
}
# The model replies of each recorded turn, as the recorder scripted them.
SCENARIOS: dict[str, list[Any]] = {
    "answer": [
        reply(
            thought_part("Search first."),
            call_part("search", {"parts": [{"variable": "life expectancy"}]}),
        ),
        reply(text_part("Life expectancy in Kenya "), text_part("was 62 years.")),
    ],
    "plan": [
        reply(call_part("search", {"parts": [{"variable": "life expectancy"}]})),
        reply(
            thought_part("A ranking needs a plan."),
            call_part("plan", {"brief": "rank Kenya", "asks": ["rank"], "left_out": []}),
        ),
        reply(text_part("The plan could not be drafted.")),
    ],
    "ask": [
        reply(
            thought_part("Which Congo?", signature=b"sig-ask"),
            call_part(
                "ask_user",
                {
                    "questions": [
                        {
                            "question": "Which Congo?",
                            "options": [{"label": "Republic of the Congo"}, {"label": "DR Congo"}],
                        }
                    ]
                },
            ),
        ),
        reply(text_part("The Republic of the Congo it is.")),
    ],
    "ask_search": [
        reply(
            call_part("search", {"parts": [{"variable": "life expectancy"}]}),
            call_part(
                "ask_user",
                {
                    "questions": [
                        {
                            "question": "Which years?",
                            "options": [{"label": "2021 to the latest"}, {"label": "2015 to 2020"}],
                        }
                    ]
                },
            ),
        ),
        reply(text_part("From 2021, life expectancy rose.")),
    ],
}

QUESTIONS = {
    "answer": "Life expectancy in Kenya?",
    "plan": "Rank Kenya's life expectancy",
    "ask": "GDP of Congo?",
    "ask_search": "Life expectancy in Kenya since the election?",
}


def recorded(scenario: str) -> list[dict[str, Any]]:
    return json.loads((RECORDED / f"hydrogen_{scenario}.json").read_text())


def _life_expectancy() -> dict[str, Any]:
    """dfo-apis' route 4 answer for life expectancy in Kenya
    (`testkit.harness.scripted_tools.definite_envelope`), its part stating the words it
    was asked as, as the recorded search result reads them."""
    answer = definite_envelope()
    answer["parts"][0]["question"] = "Life expectancy in Kenya"
    return answer


async def _no_executor(**kwargs: Any) -> Any:
    raise AssertionError("no executor call expected")


def hand_back_of(scenario: str) -> HandBack | None:
    """The hand-back the recording's last request showed as the deferred call's result."""
    tool = {"plan": "plan", "ask": "ask_user", "ask_search": "ask_user"}.get(scenario)
    if tool is None:
        return None
    last = recorded(scenario)[-1]
    (result,) = [
        part["function_response"]["response"]
        for content in last["contents"]
        for part in content["parts"]
        if part.get("function_response", {}).get("name") == tool
    ]
    return HandBack(answers=tool, result=result)


async def run_scenario(
    scenario: str,
    replies: Sequence[Step],
    *,
    budget: TurnBudget | None = None,
    store: bool = True,
    hand_back: HandBack | None = None,
) -> tuple[ScriptedGenai, list[OrchestratorEvent], dict[str, Any]]:
    """Run `scenario`'s turn on the Pydantic AI orchestrator: its first run, and
    when it hands off, a second run from the stored history, serialised to JSON
    and back when `store`. The second run reads `hand_back`, by default the one
    the recording showed (`hand_back_of`)."""
    scripted = ScriptedGenai(list(replies))
    tools = build_orchestrator_tools(
        resolver=CannedSearch(_life_expectancy(), _life_expectancy()), executor=_no_executor
    )
    orchestrator = orchestrator_agent(tools)
    state: dict[str, Any] = {"surface": "studio", **DIGESTS}

    def model() -> Any:
        return gemini_model(
            "gemini-test",
            client=scripted.client,
            budget=budget,
            role="orchestrator",
            passes_text=True,
        )

    events: list[OrchestratorEvent] = [
        event
        async for event in run_orchestrator(
            orchestrator,
            history=None,
            state=state,
            turn_id="turn-1",
            model=model(),
            opening=Opening(question=QUESTIONS[scenario], today=TODAY, **DIGESTS),
        )
    ]
    handed = [e for e in events if isinstance(e, HandedOff)]
    if hand_back is None:
        hand_back = hand_back_of(scenario)
    if handed and hand_back is not None:
        history = handed[0].history
        if store:
            history = type(history).model_validate_json(history.model_dump_json())
        events += [
            event
            async for event in run_orchestrator(
                orchestrator,
                history=history,
                state=state,
                turn_id="turn-1",
                model=model(),
                hand_back=hand_back,
            )
        ]
    return scripted, events, state
