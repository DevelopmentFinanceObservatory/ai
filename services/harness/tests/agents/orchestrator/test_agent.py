"""The orchestrator agent (`harness.agents.orchestrator.agent`): its instruction, thinking and
the request it opens a turn with, through a scripted google-genai client."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Any

import pytest
from data_mcp.search.tool import SEARCH_PARTS_RULE
from google.genai import types
from harness.agents.models.gemini_model import gemini_model
from harness.agents.models.gemini_wire import model_retry_options
from harness.agents.orchestrator.agent import orchestrator_agent
from harness.agents.orchestrator.instructions import INSTRUCTION
from harness.agents.orchestrator.run import Opening, run_orchestrator
from harness.tools.build import build_orchestrator_tools
from harness.turn.slots.budgets import BUDGETS
from testkit.harness.scripted_genai import ScriptedGenai, reply, text_part


async def _unused(**kwargs: Any) -> Any:
    raise AssertionError("no call expected")


async def _first_request(
    *,
    thinking_level: Any = None,
    canvas_digest: str | None = None,
    conversation_digest: str | None = None,
) -> Any:
    scripted = ScriptedGenai([reply(text_part("done"))])
    tools = build_orchestrator_tools(resolver=_unused, executor=_unused)
    orchestrator = (
        orchestrator_agent(tools)
        if thinking_level is None
        else orchestrator_agent(tools, thinking_level=thinking_level)
    )
    async for _ in run_orchestrator(
        orchestrator,
        history=None,
        state={"surface": "studio"},
        turn_id="t",
        model=gemini_model(
            "gemini-test",
            client=scripted.client,
            budget=None,
            role="orchestrator",
            passes_text=True,
        ),
        opening=Opening(
            question="and Ghana?",
            today=date(2026, 10, 5),
            canvas_digest=canvas_digest,
            conversation_digest=conversation_digest,
        ),
    ):
        pass
    return scripted.requests[0]


async def test_every_request_carries_the_model_retries() -> None:
    request = await _first_request()

    http_options = request.generate_config.http_options
    assert http_options is not None
    assert http_options.retry_options == model_retry_options()


@pytest.mark.parametrize(
    ("level", "expected"),
    [
        ("LOW", types.ThinkingLevel.LOW),
        ("MEDIUM", types.ThinkingLevel.MEDIUM),
        ("HIGH", types.ThinkingLevel.HIGH),
    ],
)
async def test_the_thinking_level_reaches_the_request(level: str, expected: Any) -> None:
    thinking = (await _first_request(thinking_level=level)).generate_config.thinking_config

    assert thinking.thinking_level == expected
    assert thinking.include_thoughts is True


async def test_an_agent_built_without_a_thinking_level_runs_at_low() -> None:
    thinking = (await _first_request()).generate_config.thinking_config

    assert thinking.thinking_level == types.ThinkingLevel.LOW


def _prefix_hash(request: Any) -> str:
    config = request.generate_config
    prefix = [
        config.system_instruction,
        [tool.model_dump(mode="json") for tool in config.tools or []],
    ]
    return hashlib.sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest()


async def test_the_static_prefix_is_the_same_whatever_the_canvas() -> None:
    kenya = json.dumps({"blocks": [{"title": "Debt service, Kenya"}]})
    ghana = json.dumps({"blocks": [{"title": "Debt service, Ghana"}]})
    history = json.dumps({"turns": [{"user": "Kenya's debt service"}]})

    first = await _first_request(canvas_digest=kenya)
    second = await _first_request(canvas_digest=ghana, conversation_digest=history)

    assert _prefix_hash(first) == _prefix_hash(second)
    assert first.generate_config.automatic_continuation is True
    assert first.content_list[0].parts[0].text == (
        f"Today's date (UTC): 2026-10-05\n\nThe user's canvas: {kenya}"
    )
    assert second.content_list[0].parts[0].text == (
        f"Today's date (UTC): 2026-10-05\n\nThe user's canvas: {ghana}"
        f"\n\nEarlier turns in this conversation: {history}"
    )
    assert [content.parts[0].text for content in first.content_list[1:]] == ["and Ghana?"]


async def test_the_model_reads_the_instruction_as_written() -> None:
    """No identity line or other text is added to the instruction; Pydantic AI
    strips its trailing newline."""
    request = await _first_request()

    assert request.generate_config.system_instruction == INSTRUCTION.rstrip("\n")


async def test_a_turn_with_no_digest_opens_on_the_date_and_the_question() -> None:
    request = await _first_request()

    assert [content.parts[0].text for content in request.content_list] == [
        "Today's date (UTC): 2026-10-05",
        "and Ghana?",
    ]


def test_the_instruction_says_what_the_canvas_digests_focus_card_is():
    """`focus_component_id` is how a card's "Ask follow up" reaches the
    model; unexplained, the model may answer about every card."""
    assert "focus_component_id" in INSTRUCTION


def test_the_instruction_states_how_a_question_divides_into_search_parts():
    """The search declaration keeps only its short texts, so the model reads the rule here."""
    searching = INSTRUCTION.split("# Searching", 1)[1].split("\n# ", 1)[0]
    assert SEARCH_PARTS_RULE in searching


def test_the_instruction_says_when_cards_come_off_and_that_pinned_ones_stay():
    """Cards accumulate across turns. The model takes them off when the user
    asks or the conversation changes subject, and pinned cards stay."""
    text = " ".join(INSTRUCTION.split())
    assert "each turn's cards join the ones already on the canvas" in text
    assert "when the conversation turns to another subject" in text
    assert "remove_cards leaves pinned cards on the canvas and names them as kept_pinned" in text
    assert "A pinned card comes off once the user unpins it from the card's menu" in text
    # The ids of the earlier subject's cards come from the canvas listing.
    assert (
        "or turns to another subject so the earlier subject's cards come off, call recall "
        "with part canvas first to see them and their ids" in text
    )


def test_the_instruction_keeps_a_measures_creditor_scope_in_the_reply():
    text = " ".join(INSTRUCTION.split())
    assert (
        "keeping the label's words on whose flows or creditors it covers "
        '(debt service "owed to all creditors")' in text
    )


def test_the_instruction_lets_a_reply_about_dfo_state_the_figures_explain_dfo_gives():
    assert "stating only the figures it gives" in INSTRUCTION
    text = " ".join(INSTRUCTION.split())
    assert "Do not state a figure in a reply to a greeting or small talk" in text


def test_the_instruction_has_a_reply_state_only_the_figures_a_drawn_card_returns():
    """The reply states a drawn card's `reply_figures` and nothing else of
    it, the chart names the series the user asked a value of, an empty list
    gets what the card holds, and the conclusion comes from `holds`."""
    rules = [
        "state only the values its reply_figures list, each with its period",
        "Name in state_values_for only a series the user asked a value of",
        "make_charts on a card already drawn returns its figures without redrawing",
        "With empty reply_figures and no `extremes`, say what the card holds and state no value",
        "Close with one conclusion from holds",
        "Compute nothing yourself",
    ]
    text = " ".join(INSTRUCTION.split())
    assert [rule for rule in rules if rule not in text] == []
    assert "state its last value and period from the card's facts" not in text


def test_the_instruction_tells_the_agent_to_state_the_years_an_event_period_reads_as():
    rules = [
        "the period is named by an event or administration, not years",
        "when they fall after the data, say it ends earlier",
    ]
    text = " ".join(INSTRUCTION.split())
    assert [rule for rule in rules if rule not in text] == []
    assert "the reading search chose" not in text


def test_the_instruction_keeps_a_share_of_the_same_parties_out_of_plan() -> None:
    planning = INSTRUCTION.split("# Planning", 1)[1].split("\n# ", 1)[0]
    rules = [
        "nothing to divide when search answers both with one dataset over the same parties",
        "Do not call plan for it",
        "Do not give each party's share unless the user asked for it",
    ]
    text = " ".join(planning.split())
    assert [rule for rule in rules if rule not in text] == []


def test_the_limits_state_each_tool_budget() -> None:
    limits = " ".join(INSTRUCTION.split("# Limits", 1)[1].split("\n\n", 2)[1].split())

    for tool in ("search", "fetch", "ask_user", "plan", "get_skill", "sources", "recall"):
        assert f" {BUDGETS[tool]} {tool}" in f" {limits.removeprefix('Per turn: ')}", tool
