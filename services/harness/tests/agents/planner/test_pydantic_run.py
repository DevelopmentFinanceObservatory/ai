"""The planner's Pydantic AI run (`harness.agents.planner.pydantic_run.run_planner`) on a scripted
client.

Each test drives `run_planner` over a few small tools, declared as the served
planner declares its own (`harness.agents.models.gemini_agent.declared_tool`), whose functions
say what each call does, so each test reads the run loop alone: what it yields,
when it stops, what it keeps, and what it logs.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from google.genai import types
from harness.agents.models.gemini_agent import GEMINI_PROFILE, as_function_response, declared_tool
from harness.agents.models.settings import agent_thinking_config
from harness.agents.planner.pydantic_run import (
    PlannerAnswers,
    PlannerDeps,
    PlannerItem,
    PlannerResponse,
    PydanticPlanner,
    gemini_planner,
    run_planner,
)
from pydantic_ai import RunContext, Tool
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider
from testkit.harness.scripted_genai import (
    Reply,
    ScriptedGenai,
    blocked_reply,
    call_part,
    empty_reply,
    reply,
    text_part,
    thought_part,
    usage_metadata,
)

_MODEL = "gemini-3.8-flash"
_BRIEF = "Context for this question: the readings."
_ACCEPTED = {"outcome": "ok", "status": "ready"}
_REFUSED = {"outcome": "refused", "code": "plan_invalid", "message": "Pin a source."}
_PROPOSE = "propose"


def _tool(
    name: str,
    answer: Callable[[], dict[str, Any]],
    *,
    ends: Callable[[dict[str, Any]], bool] = lambda answer: False,
) -> Tool[PlannerDeps]:
    """A tool whose call answers `answer()` and ends the run when `ends` says its
    answer does."""

    async def call(ctx: RunContext[PlannerDeps], **raw: Any) -> dict[str, Any]:
        result = answer()
        if ends(result):
            ctx.deps.end_run()
        return as_function_response(result)

    call.__name__ = name
    return declared_tool(
        call, name=name, declaration=types.FunctionDeclaration(name=name, description=name)
    )


def _propose(*answers: dict[str, Any]) -> Tool[PlannerDeps]:
    """A `propose` tool answering `answers` in turn, ending the run on an `ok` one."""
    left = list(answers)

    def answer() -> dict[str, Any]:
        return left.pop(0)

    return _tool(_PROPOSE, answer, ends=lambda result: result.get("outcome") == "ok")


def _google_model(scripted: ScriptedGenai) -> GoogleModel:
    return GoogleModel(
        _MODEL, provider=GoogleProvider(client=scripted.client), profile=GEMINI_PROFILE
    )


def _planner(tools: Sequence[Tool[PlannerDeps]], scripted: ScriptedGenai) -> PydanticPlanner:
    return gemini_planner(
        tools,
        instruction="Plan.",
        thinking=agent_thinking_config("LOW"),
        model=_google_model(scripted),
    )


async def _run(
    tools: Sequence[Tool[PlannerDeps]],
    replies: Sequence[Reply],
) -> tuple[list[PlannerItem], ScriptedGenai]:
    scripted = ScriptedGenai(replies)
    planner = _planner(tools, scripted)
    items = [item async for item in run_planner(planner, PlannerDeps(), brief=_BRIEF)]
    return items, scripted


def _kinds(items: Sequence[PlannerItem]) -> list[str]:
    return [
        "response"
        if isinstance(item, PlannerResponse)
        else "answers:" + ",".join(answer.name or "" for answer in item.answers)
        for item in items
    ]


def _answers(*answers: tuple[str, str, dict[str, Any]]) -> PlannerAnswers:
    """The answers of a response's calls, each given as its tool, id and answer."""
    return PlannerAnswers(
        answers=tuple(
            types.FunctionResponse(id=call_id, name=name, response=answer)
            for name, call_id, answer in answers
        )
    )


async def test_an_accepted_proposal_ends_the_run_after_one_model_request() -> None:
    signed = thought_part("Weighing the sources.", signature=b"sig-1")
    call = call_part(_PROPOSE, {"question": "q"}, id="p1", signature=b"sig-2")

    items, scripted = await _run(
        [_propose(_ACCEPTED)],
        [
            reply(signed, call, usage=usage_metadata(prompt=40, candidates=5)),
            reply(text_part("x")),
        ],
    )

    assert len(scripted.requests) == 1
    assert _kinds(items) == ["response", f"answers:{_PROPOSE}"]
    response, answers = items
    assert isinstance(response, PlannerResponse)
    assert response.parts == (signed, call)
    assert answers == _answers((_PROPOSE, "p1", _ACCEPTED))


async def test_a_refused_proposal_goes_on_to_a_second_request_that_sees_the_refusal() -> None:
    items, scripted = await _run(
        [_propose(_REFUSED, _ACCEPTED)],
        [
            reply(call_part(_PROPOSE, {}, id="p1")),
            reply(call_part(_PROPOSE, {"question": "q"}, id="p2")),
        ],
    )

    assert len(scripted.requests) == 2
    assert _kinds(items) == ["response", f"answers:{_PROPOSE}"] * 2
    returned = scripted.requests[1].content_list[-1].parts[0].function_response
    assert (returned.id, returned.name, returned.response) == ("p1", _PROPOSE, _REFUSED)


async def test_the_warning_for_a_refused_response_carries_no_model_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sentinel = "SENTINEL-thought-text-7f3a"
    filtered = reply(thought_part(sentinel), finish_reason=types.FinishReason.SAFETY)

    with caplog.at_level(logging.WARNING, logger="harness.agents.planner.pydantic_run"):
        await _run([_propose(_ACCEPTED)], [filtered])

    warnings = [r for r in caplog.records if r.name == "harness.agents.planner.pydantic_run"]
    assert len(warnings) == 1
    assert "ContentFilterError" in warnings[0].getMessage()
    assert all(sentinel not in r.getMessage() for r in caplog.records)


_ENDINGS = {
    "a response with no parts": (empty_reply(), ["response"]),
    "a stream with no chunk": (Reply(chunks=[]), []),
    "a blocked prompt": (blocked_reply(), ["response"]),
}


@pytest.mark.parametrize(("ending", "then"), _ENDINGS.values(), ids=_ENDINGS.keys())
async def test_a_run_ends_with_what_it_had_said(ending: Reply, then: list[str]) -> None:
    # A refused proposal first, so the run has something to keep when it ends.
    script = [reply(call_part(_PROPOSE, {}, id="p1")), ending, reply(text_part("never"))]

    items, scripted = await _run([_propose(_REFUSED)], script)

    assert len(scripted.requests) == 2
    assert _kinds(items) == ["response", f"answers:{_PROPOSE}", *then]
