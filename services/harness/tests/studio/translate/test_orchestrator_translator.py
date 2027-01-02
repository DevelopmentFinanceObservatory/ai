from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import pytest
from analysis_mcp.summary.result import VerbResult
from data_mcp.upstream.catalogue_counts import COUNTS_UNAVAILABLE
from dfo_analysis_engine.run.artifact import Observation
from evals.studio import checks
from google.genai import types
from harness.agents.host.events import (
    AgentStatus,
    CardsExpected,
    PlannerStarted,
    QuestionsJudged,
    SessionTitled,
    StepProgress,
    StepSettled,
)
from harness.agents.orchestrator.run import ModelResponded, TextDelta, ToolsAnswered
from harness.cards.charts.binding import TopMembers
from harness.cards.charts.reply_figures import DrawnSeries, card_holds
from harness.cards.frames.provenance import ProvenanceStore
from harness.cards.plan_card.sentence_tables import StopCode, decline_reason, refusal_sentence
from harness.cards.plan_card.sentences import failure_sentence
from harness.pipeline.execution.records import current_step_id
from harness.pipeline.results import ProblemCode
from harness.pipeline.surface.context import current_conversation_id
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult, ToolSchema
from harness.plan.model.plan import plan_revision
from harness.plan.model.requirements import UnsupportedOperation
from harness.studio.translate.details import (
    MODEL_SWITCH_LABEL,
    MODEL_SWITCH_NOTE,
    tool_call_label,
)
from harness.studio.translate.recording import (
    ExecutorRecord,
    RecordingExecutor,
    RecordingSurface,
    record_detail,
    record_label,
)
from harness.studio.translate.translator import _RECOVERED, EventRecords, Translator
from harness.tools.arguments import validated_arguments
from harness.tools.build import build_orchestrator_tools
from harness.tools.call import HANDED_OFF, OrchestratorCall
from harness.turn.budget import ModelSwitched
from harness.turn.conversation.state import (
    ConversationState,
    land_component,
    next_manifest,
    remove_cards,
)
from harness.turn.conversation.store.serialize import apply_delta, serialize_durable
from harness.turn.conversation.store.store import StudioStore
from harness.turn.events import NodeDone, Paused
from harness.turn.segment import wire_id
from harness.turn.slots.keys import (
    ORCHESTRATOR_PLAN_FAILED_STATUS,
    ORCHESTRATOR_PLAN_RAN_STATUS,
)
from harness.wire.cards import CompositionActor, CompositionManifest
from harness.wire.frames import ActivityStep, ExpectedCard, StepStatus
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.scripted_plan import scripted_plan
from testkit.harness.translating import translated
from testkit.harness.turn_driver import unconnected_store

from ...support.cards.v2_units import v2_block
from ...support.pipeline.version_results import version_facts, version_result
from ...support.studio.failure_text import classed_sentence, is_user_sentence

pytestmark = pytest.mark.usefixtures("in_a_segment")


async def _no_executor(*, tool: str, args: dict[str, object]) -> dict[str, object]:
    raise AssertionError(f"no tool call expected, got {tool}")


def _translator() -> Translator:
    return Translator(
        conversation=ConversationState(conversation_id="c1"),
        recorder=RecordingExecutor(_no_executor, store=unconnected_store()),
    )


def _event(
    *parts: types.Part, partial: bool = False
) -> TextDelta | ModelResponded | ToolsAnswered | None:
    if partial:
        text = "".join(part.text or "" for part in parts if part.text and not part.thought)
        return TextDelta(text) if text else None
    answers = tuple(part.function_response for part in parts if part.function_response)
    if answers:
        return ToolsAnswered(answers=answers, state={})
    return ModelResponded(parts=parts)


def _status(text: str, failure: dict[str, Any] | None = None) -> AgentStatus:
    return AgentStatus(text=text, failure=failure)


def _handed_off(kind: str) -> NodeDone:
    return NodeDone(node="orchestrate", label=kind, output={"kind": kind})


async def _frames(translator: Translator, *events: Any) -> list:
    return [
        frame
        for event in events
        if event is not None
        for frame in await translated(translator, event)
    ]


def _steps(frames: list) -> list[tuple[str, StepStatus]]:
    return [(f.label, f.status) for f in frames if f.event == "activity.step"]


async def test_streamed_text_is_sent_once_and_completed_whole():
    translator = _translator()

    frames = await _frames(
        translator,
        _event(types.Part(text="Life expectancy was "), partial=True),
        _event(types.Part(text="54.5 years."), partial=True),
        _event(types.Part(text="Life expectancy was 54.5 years.")),
    )
    closing = await translator.finish()

    assert [f.text for f in frames if f.event == "message.delta"] == [
        "Life expectancy was ",
        "54.5 years.",
    ]
    assert [f.text for f in closing if f.event == "message.complete"] == [
        "Life expectancy was 54.5 years."
    ]
    assert closing[-1].event == "done"


async def test_the_closing_message_ends_with_a_note_on_each_loose_match_the_turn_used():
    translator = _translator()
    conversation = translator._conversation
    conversation.turn.readings = [
        {
            "text": "climate finance",
            "status": "chosen",
            "spec_id": "spec_c",
            "sentence": "Climate support worldwide.",
            "departures": [{"code": "closest_match", "text": "This shows the closest."}],
            "asked_roles": ["recipient"],
            "fetch": {"summary": "12 observations"},
        }
    ]
    conversation.turn.specs = {"spec_c": v2_block(spec_id="spec_c")}

    frames = await _frames(translator, _event(types.Part(text="Climate support grew.")))
    closing = await translator.finish()

    deltas = [f.text for f in frames + closing if f.event == "message.delta"]
    complete = [f.text for f in closing if f.event == "message.complete"]
    assert complete == [
        'Climate support grew.\n\nThe closest series to "climate finance" is a loose '
        "match: Climate support worldwide, with no donor or recipient detail."
    ]
    assert "".join(deltas) == complete[0]
    assert conversation.turn.final_text == complete[0]


@pytest.mark.parametrize(
    ("name", "args", "answer", "step", "reading"),
    [
        (
            "search",
            {"parts": [{"variable": "life expectancy in Kenya"}]},
            {"parts": []},
            "Searching for data",
            "Reading what the search found",
        ),
        ("fetch", {"spec_id": "spec_x"}, {"frames": []}, "Fetching data", "Looking at the data"),
        (
            "make_charts",
            {"charts": [{}]},
            {"charts": [{"title": "A"}]},
            "Making 1 chart",
            "Going over the charts",
        ),
        (
            "recall",
            {"part": "plan"},
            {"plans": []},
            "Looking back at an earlier turn",
            "Reading the earlier turn",
        ),
    ],
)
async def test_a_tool_call_completes_on_its_response_and_a_line_names_what_the_model_reads(
    name, args, answer, step, reading
):
    translator = _translator()
    call = types.FunctionCall(id="call_1", name=name, args=args)
    response = types.FunctionResponse(id="call_1", name=name, response=answer)

    frames = await _frames(
        translator,
        _event(types.Part(function_call=call)),
        _event(types.Part(function_response=response)),
    )

    assert [(f.label, f.status, f.tool) for f in frames if f.event == "activity.step"] == [
        (step, StepStatus.RUNNING, name),
        (step, StepStatus.COMPLETE, name),
        (reading, StepStatus.RUNNING, None),
    ]


async def test_text_before_a_tool_call_is_interim_and_the_last_text_is_the_answer():
    translator = _translator()
    call = types.FunctionCall(id="call_1", name="fetch", args={"spec_id": "spec_x"})
    response = types.FunctionResponse(id="call_1", name="fetch", response={"frames": []})

    await _frames(
        translator,
        _event(types.Part(text="Let me look that up."), partial=True),
        _event(types.Part(text="Let me look that up."), types.Part(function_call=call)),
        _event(types.Part(function_response=response)),
        _event(types.Part(text="Kenya's GDP was $101 billion.")),
    )
    closing = await translator.finish()

    assert [f.text for f in closing if f.event == "message.complete"] == [
        "Kenya's GDP was $101 billion."
    ]


async def test_text_after_a_hand_off_is_not_shown_until_the_next_run_starts():
    translator = _translator()
    call = types.FunctionCall(id="call_1", name="ask_user", args={"question": "Which Congo?"})

    frames = await _frames(
        translator,
        _event(types.Part(function_call=call)),
        _handed_off("ask"),
        _status("Reading your answer"),
        _event(types.Part(text="The Republic of the Congo's GDP was $15.7 billion."), partial=True),
    )

    assert [f.text for f in frames if f.event == "message.delta"] == [
        "The Republic of the Congo's GDP was $15.7 billion."
    ]
    assert ("Reading your answer", StepStatus.RUNNING) in _steps(frames)
    assert ("Reading your answer", StepStatus.COMPLETE) in _steps(frames)


@pytest.mark.parametrize(
    ("answer", "code", "retry_mode"),
    [
        ({"error": "search is down"}, None, None),
        (
            {"refusal": "request_invalid: /input/scope/window", "code": "request_invalid"},
            "request_invalid",
            None,
        ),
        ({"refusal": None, "code": "over_ceiling"}, "over_ceiling", None),
        (
            {
                "error": "fetch has been called 6 time(s) this turn, its limit.",
                "code": "tool_budget_spent",
                "retry_mode": "do_not_retry",
            },
            "tool_budget_spent",
            "do_not_retry",
        ),
        (
            {
                "outcome": "refusal",
                "refusal": {"code": "empty_result", "message": "no observations for country/KEN"},
            },
            "empty_result",
            None,
        ),
    ],
    ids=["no-code", "refusal-prose", "no-reason", "budget", "refusal-body"],
)
async def test_a_tool_that_returned_an_error_or_a_refusal_is_a_failed_step_with_its_codes_sentence(
    answer, code, retry_mode
):
    translator = _translator()
    call = types.FunctionCall(id="call_1", name="fetch", args={"spec_id": "spec_x"})
    failed = types.FunctionResponse(id="call_1", name="fetch", response=answer)

    frames = await _frames(
        translator,
        _event(types.Part(function_call=call)),
        _event(types.Part(function_response=failed)),
    )

    running, failed = [f for f in frames if f.event == "activity.step"][:2]
    assert (running.status, running.detail) == (StepStatus.RUNNING, None)
    assert (failed.status, failed.detail) == (StepStatus.FAILED, failure_sentence(code, retry_mode))
    assert is_user_sentence(failed.detail)


async def test_step_ids_stay_unique_across_the_segments_of_one_turn():
    """Studio keys a turn's Activity entry by `step_id`, and each segment gets a fresh translator."""
    conversation = ConversationState(conversation_id="c1")
    recorder = RecordingExecutor(_no_executor, store=unconnected_store())
    first = Translator(conversation=conversation, recorder=recorder)
    second = Translator(conversation=conversation, recorder=recorder)
    ask = types.FunctionCall(id="call_1", name="ask_user", args={"question": "Which?"})
    explain = types.FunctionCall(id="call_2", name="explain_dfo", args={})
    status = _status("Reading your answer")

    before = await _frames(first, _event(types.Part(function_call=ask)), status)
    after = await _frames(second, _event(types.Part(function_call=explain)), status)

    ids = [f.step_id for f in [*before, *after] if f.event == "activity.step"]
    assert len(ids) == len(set(ids)) == 4


@pytest.mark.parametrize(
    "answer",
    [
        {"error": "plan has been called 1 time(s) this turn, its limit."},
        {"refusal": "plan recorded nothing: asks lists 7 outputs, more than 6.", "code": "x"},
    ],
)
async def test_a_refused_hand_off_leaves_the_models_text_showing(answer):
    translator = _translator()
    call = types.FunctionCall(id="call_1", name="plan", args={"brief": "b"})
    refused = types.FunctionResponse(id="call_1", name="plan", response=answer)

    frames = await _frames(
        translator,
        _event(types.Part(function_call=call)),
        _event(types.Part(function_response=refused)),
        _event(types.Part(text="I cannot plan this; here is what I found."), partial=True),
        _event(types.Part(text="I cannot plan this; here is what I found.")),
    )
    closing = await translator.finish()

    assert [f.text for f in frames if f.event == "message.delta"] == [
        "I cannot plan this; here is what I found."
    ]
    assert [f.text for f in closing if f.event == "message.complete"] == [
        "I cannot plan this; here is what I found."
    ]
    assert ("Working on a plan", StepStatus.FAILED) in _steps(frames)


async def test_the_models_thinking_sends_no_thought_text():
    translator = _translator()
    call = types.FunctionCall(id="call_1", name="explain_dfo", args={})

    frames = await _frames(
        translator,
        _event(
            types.Part(text="**Reviewing the System Instructions**\n\nspec_x", thought=True),
            partial=True,
        ),
        _event(types.Part(function_call=call)),
        _event(
            types.Part(
                function_response=types.FunctionResponse(
                    id="call_1", name="explain_dfo", response={}
                )
            )
        ),
        _event(types.Part(text="**Next** frame f07", thought=True), partial=True),
        _event(types.Part(text="Here it is."), partial=True),
    )

    assert _steps(frames) == [
        ("Reading about DFO", StepStatus.RUNNING),
        ("Reading about DFO", StepStatus.COMPLETE),
        ("Going over the notes on DFO", StepStatus.RUNNING),
        ("Going over the notes on DFO", StepStatus.COMPLETE),
    ]


@pytest.mark.parametrize(
    ("counts", "detail"),
    [
        ("DFO holds 92 datasets.", "DFO holds 92 datasets."),
        (COUNTS_UNAVAILABLE, None),
    ],
)
async def test_explain_dfos_step_shows_the_counts_it_read(counts, detail):
    call = types.FunctionCall(id="call_1", name="explain_dfo", args={})
    read = types.FunctionResponse(
        id="call_1", name="explain_dfo", response={"explainer": "DFO is", "counts": counts}
    )

    frames = await _frames(
        _translator(),
        _event(types.Part(function_call=call)),
        _event(types.Part(function_response=read)),
    )

    assert [(f.status, f.detail) for f in frames if f.tool == "explain_dfo"] == [
        (StepStatus.RUNNING, None),
        (StepStatus.COMPLETE, detail),
    ]


_FILLED_DETAIL = {
    "tool": "propose_plan",
    "reference": "4f2a9c0d1e7b4a55",
    "requirement_id": "aid_by_donor",
    "kind": "no_data",
    "rounds": 7,
    "declined": [{"ask": "forecast U.S. aid to 2030"}],
}
_FILLED_VALUES = ("propose", "4f2a9c0d", "aid_by_donor", "forecast", "U.S.", "7")


async def _plan_failed_step(failure: object) -> ActivityStep:
    frames = await _frames(
        _translator(),
        _status("Reading your question"),
        _status(ORCHESTRATOR_PLAN_FAILED_STATUS, failure),
    )
    assert _steps(frames) == [
        ("Reading your question", StepStatus.RUNNING),
        ("Reading your question", StepStatus.COMPLETE),
        ("No plan could be made", StepStatus.FAILED),
        (ORCHESTRATOR_PLAN_FAILED_STATUS, StepStatus.RUNNING),
    ]
    return next(f for f in frames if f.event == "activity.step" and f.status is StepStatus.FAILED)


_PROPOSAL_REFUSALS = (
    ProblemCode.BUDGET_EXHAUSTED,
    ProblemCode.QUESTION_FIXED,
    ProblemCode.NOTHING_TO_PLAN,
    ProblemCode.PRICES_UNSERVED,
    ProblemCode.STATED_SCOPE_UNREADABLE,
    ProblemCode.STATED_SCOPE_UNAVAILABLE,
    ProblemCode.STATED_COMPILE_UNREACHABLE,
)


@pytest.mark.parametrize("code", [*StopCode, *_PROPOSAL_REFUSALS])
async def test_a_plan_the_planner_refused_shows_its_code_s_sentence_and_none_of_its_detail(code):
    """The refusal's sentence names tools and ids for the agent, so the step reads the failure table
    by the code alone.
    """
    refused = {"code": code, "detail": _FILLED_DETAIL}
    reason = refusal_sentence(refused)

    failed = await _plan_failed_step({"code": code, "reason": reason})

    assert failed.detail == classed_sentence(code)
    assert not [value for value in _FILLED_VALUES if value in failed.detail]
    assert is_user_sentence(failed.detail)


async def test_a_plan_declined_whole_shows_the_cause_its_declines_share():
    because = decline_reason(UnsupportedOperation.UNSUPPORTED_ASK, "timed_out")

    failed = await _plan_failed_step({"code": "nothing_to_plan", "fix": {"because": because}})

    assert because in failed.detail
    assert is_user_sentence(failed.detail)


async def test_a_hand_back_for_constant_prices_reads_as_a_search_for_them():
    failed = await _plan_failed_step({"code": "prices_unserved"})

    assert failed.detail == failure_sentence("prices_unserved")
    assert failed.detail != failure_sentence("coverage_gaps")


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (
            {"code": "internal_error", "reason": "the planner ran past 400 events"},
            "internal_error",
        ),
        ({"code": None, "reason": "the pair did not converge"}, None),
        (None, None),
    ],
    ids=["failure-code", "no-code", "no-failure"],
)
async def test_a_plan_the_planner_could_not_make_shows_as_a_failed_step_with_its_reason(
    failure, code
):
    failed = await _plan_failed_step(failure)

    assert failed.detail == failure_sentence(code)
    assert is_user_sentence(failed.detail)


async def test_a_plan_that_ran_is_read_from_the_execute_nodes_result_through_the_hand_back():
    translator = _translator()
    executed = NodeDone(node="execute", label="ok", output={"frame_refs": []})
    hand_back = _status(ORCHESTRATOR_PLAN_RAN_STATUS)
    call = types.FunctionCall(id="call_1", name="make_charts", args={"charts": [{}]})

    frames = await _frames(translator, executed, hand_back, _event(types.Part(function_call=call)))

    assert _steps(frames) == [
        ("Reading the plan's results", StepStatus.RUNNING),
        ("Reading the plan's results", StepStatus.COMPLETE),
        ("Making 1 chart", StepStatus.RUNNING),
    ]


async def test_thinking_leaves_the_reading_line_running_until_the_answer_text():
    """Studio hides thought text, so only the answer's first text completes the line the model reads
    under.
    """
    translator = _translator()
    call = types.FunctionCall(id="call_1", name="make_charts", args={"charts": [{}]})
    response = types.FunctionResponse(
        id="call_1", name="make_charts", response={"charts": [{"title": "A"}]}
    )
    thought = types.Part(text="**Weighing the charts**", thought=True)

    thinking = await _frames(
        translator,
        _event(types.Part(function_call=call)),
        _event(types.Part(function_response=response)),
        _event(thought, partial=True),
        _event(thought),
    )
    answering = await _frames(translator, _event(types.Part(text="Here it is."), partial=True))

    assert _steps(thinking)[-1] == ("Going over the charts", StepStatus.RUNNING)
    assert _steps(answering) == [("Going over the charts", StepStatus.COMPLETE)]


async def test_a_plan_sent_back_for_a_replan_opens_no_reading_line():
    executed = NodeDone(node="execute", label="replan", output={"refusal": {"code": "x"}})

    assert _steps(await _frames(_translator(), executed)) == []


async def test_a_successful_hand_off_to_the_planner_shows_only_the_planner_status_line():
    translator = _translator()
    call = types.FunctionCall(id="call_1", name="plan", args={"brief": "b", "asks": ["a"]})

    frames = await _frames(translator, _event(types.Part(function_call=call)), _handed_off("plan"))

    assert _steps(frames) == [("Working on a plan", StepStatus.RUNNING)]


_LONG_ASK = (
    "Total official development assistance from the United Kingdom to health in Kenya, "
    "by year since 2015, as a share of its total aid"
)


@pytest.mark.parametrize(
    ("asks", "detail"),
    [
        ([{"text": "ODA to Kenya since 2015"}], "ODA to Kenya since 2015"),
        (
            [{"text": "ODA to Kenya since 2015"}, {"text": "a chart"}, {"text": "the top 5"}],
            "ODA to Kenya since 2015 \u00b7 +2 more",
        ),
        (
            [{"text": _LONG_ASK}, {"text": "a chart"}],
            "Total official development assistance from the United Kingdom to health in "
            "Kenya, by year since\u2026 \u00b7 +1 more",
        ),
        ([{"text": " "}, {"text": "a chart"}], "a chart"),
        (["ODA to Kenya"], None),
        ("ODA to Kenya", None),
        (None, None),
    ],
    ids=["one", "several", "long", "first-blank", "strings", "a-string", "none"],
)
async def test_the_planning_line_names_what_the_plan_is_drafted_for(asks, detail):
    translator = _translator()
    args = {"brief": "b", **({"asks": asks} if asks is not None else {})}
    call = types.FunctionCall(id="call_1", name="plan", args=args)

    frames = await _frames(
        translator,
        _event(types.Part(function_call=call)),
        _handed_off("plan"),
        PlannerStarted(revising=False),
    )

    assert _reading_lines(frames) == [("Working on a plan", StepStatus.RUNNING, detail)]
    assert all(len(line[2] or "") <= 110 for line in _reading_lines(frames))


async def test_a_failed_skill_read_shows_and_a_successful_one_does_not():
    translator = _translator()
    read = types.FunctionCall(id="call_1", name="get_skill", args={"skill_id": "oda-measures"})
    missing = types.FunctionCall(id="call_2", name="get_skill", args={"skill_id": "nope"})

    frames = await _frames(
        translator,
        _event(types.Part(function_call=read), types.Part(function_call=missing)),
        _event(
            types.Part(
                function_response=types.FunctionResponse(
                    id="call_1", name="get_skill", response={"text": "notes"}
                )
            ),
            types.Part(
                function_response=types.FunctionResponse(
                    id="call_2", name="get_skill", response={"error": "no skill nope"}
                )
            ),
        ),
    )

    (failed,) = [f for f in frames if f.event == "activity.step"]
    assert (failed.label, failed.status) == ("Reading background notes", StepStatus.FAILED)
    assert is_user_sentence(failed.detail)
    assert "nope" not in failed.detail


_FAULT = {"error": "boom", "code": "internal_error"}
_SLIP = {
    "error": "open_roles word 'purpose' names no recognised role",
    "code": "request_invalid",
    "retry_mode": "correct_and_retry",
}
_SEARCH = {"parts": [{"variable": "ODA to Kenya"}]}


def _call(call_id: str, name: str, args: dict[str, Any]) -> Any:
    return _event(types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args)))


def _response(call_id: str, name: str, answer: dict[str, Any]) -> Any:
    return _event(
        types.Part(function_response=types.FunctionResponse(id=call_id, name=name, response=answer))
    )


def _plan_card() -> Paused:
    plan = scripted_plan("kenya life expectancy", spec_id=None)
    payload = {**plan.model_dump(mode="json"), "revision": plan_revision(plan)}
    return Paused(kind="approve", interrupt_id=wire_id("int"), round=1, payload=payload)


def _no_plan() -> AgentStatus:
    return _status(ORCHESTRATOR_PLAN_FAILED_STATUS, {"code": "internal_error"})


def _settled_failures(frames: list) -> list[ActivityStep]:
    steps = [frame for frame in frames if frame.event == "activity.step"]
    failed = {frame.step_id for frame in steps if frame.status is StepStatus.FAILED}
    latest = {frame.step_id: frame for frame in steps if frame.step_id in failed}
    assert latest, "no step failed"
    return list(latest.values())


# The ask lists donors one by one and also totals across them, which the orchestrator refuses.
_ASKED_TWICE = {"brief": "b", "asks": [{"by": ["donor"], "over": ["donor"], "across": "2022"}]}
_ASK_SLIP = {
    "error": "plan: asks.0: `by` lists donor and `over` totals across donor.",
    "code": "tool_arguments_invalid",
    "retry_mode": "correct_and_retry",
}


@pytest.mark.parametrize(
    "events",
    [
        lambda: [
            _call("c1", "plan", _ASKED_TWICE),
            _response("c1", "plan", _ASK_SLIP),
            _call("c2", "plan", {"brief": "b", "asks": [{"by": ["donor"], "across": "2022"}]}),
            _handed_off("plan"),
        ],
        lambda: [
            _call("c1", "get_skill", {"name": "wrong"}),
            _response("c1", "get_skill", {**_SLIP, "code": "skill_not_found"}),
            _call("c2", "get_skill", {"name": "right"}),
            _response("c2", "get_skill", {"skill": "text"}),
        ],
    ],
    ids=["hand-off", "skill-read"],
)
async def test_a_quiet_call_the_model_corrects_shows_no_failed_step(events):
    """A refusal the model corrects is no failure, and a line stating one reads as a fault in the
    system.
    """
    translator = _translator()

    frames = [*await _frames(translator, *events()), *await translator.finish()]

    steps = [frame for frame in frames if frame.event == "activity.step"]
    assert [frame for frame in steps if frame.status is StepStatus.FAILED] == []


@pytest.mark.parametrize(
    "events",
    [
        lambda: [
            _call("c1", "search", _SEARCH),
            _response("c1", "search", _FAULT),
            _call("c2", "search", _SEARCH),
            _response("c2", "search", {"parts": []}),
        ],
        lambda: [
            _call("c1", "search", {**_SEARCH, "open_roles": ["purpose"]}),
            _response("c1", "search", _SLIP),
            _call("c2", "search", _SEARCH),
            _response("c2", "search", {"parts": []}),
        ],
        lambda: [
            _call("c1", "plan", {"brief": "b", "asks": ["a"]}),
            _response("c1", "plan", _FAULT),
            _call("c2", "plan", {"brief": "b again", "asks": ["a"]}),
            _handed_off("plan"),
        ],
        lambda: [
            _no_plan(),
            _call("c2", "plan", {"brief": "b"}),
            _handed_off("plan"),
            _plan_card(),
        ],
    ],
    ids=[
        "search-retried",
        "search-corrected",
        "hand-off-retried",
        "replanned",
    ],
)
async def test_a_failed_step_a_later_try_made_good_settles_as_complete(events):
    """A failed line beside an answer reads as a failure the user must weigh."""
    translator = _translator()

    frames = await _frames(translator, *events())

    (settled,) = _settled_failures([*frames, *await translator.finish()])
    assert settled.status is StepStatus.COMPLETE
    assert is_user_sentence(settled.detail)


async def test_a_search_with_nothing_to_search_settles_when_a_corrected_search_succeeds():
    async def resolver(**_: Any) -> dict[str, Any]:
        return {"part_digests": []}

    (search,) = [
        tool
        for tool in build_orchestrator_tools(resolver=resolver, executor=None)
        if tool.__name__ == "search"
    ]
    missing = await validated_arguments(search)(
        call=OrchestratorCall(state={}, turn_id="turn-1"), parts=[]
    )
    assert missing["invalid"] == [{"loc": "parts", "type": "too_short"}]
    translator = _translator()

    frames = await _frames(
        translator,
        _call("c1", "search", {"parts": []}),
        _response("c1", "search", missing),
        _call("c2", "search", _SEARCH),
        _response("c2", "search", {"parts": []}),
    )

    (settled,) = _settled_failures([*frames, *await translator.finish()])
    assert (settled.status, settled.detail) == (StepStatus.COMPLETE, _RECOVERED)


@pytest.mark.parametrize(
    "events",
    [
        lambda: [
            _call("c1", "search", _SEARCH),
            _response("c1", "search", _FAULT),
            _call("c2", "search", {"parts": [{"variable": "FDI to Kenya"}]}),
            _response("c2", "search", {"parts": []}),
        ],
        lambda: [
            _no_plan(),
            _call("c2", "fetch", {"spec_id": "spec_x"}),
            _response("c2", "fetch", {"summary": "12 observations"}),
            _event(types.Part(text="Here are both figures.")),
        ],
        lambda: [
            _call("c1", "plan", {"brief": "b"}),
            _handed_off("plan"),
            _no_plan(),
        ],
        lambda: [_call("c1", "search", _SEARCH), _response("c1", "search", _FAULT)],
        lambda: [
            _call("c1", "plan", _ASKED_TWICE),
            _response("c1", "plan", _ASK_SLIP),
            _event(types.Part(text="Here is what I found.")),
        ],
    ],
    ids=[
        "other-search",
        "answered-without-a-plan",
        "no-plan-after-hand-off",
        "terminal",
        "hand-off-never-corrected",
    ],
)
async def test_a_failure_no_later_try_made_good_stays_failed(events):
    translator = _translator()

    frames = await _frames(translator, *events())

    settled = _settled_failures([*frames, *await translator.finish()])
    assert [frame.status for frame in settled] == [StepStatus.FAILED] * len(settled)


_SLIPPED = {**_SEARCH, "open_roles": ["purpose"]}
_FOUND = {"parts": []}
_CHARTS = {"charts": [{"title": "Aid to Kenya"}]}
_OTHER_CHARTS = {"charts": [{"title": "Aid to Kenya by donor"}]}
_BAR = {"frame": "f1", "type": "bar_chart"}
_NAMED_CHARTS = {"charts": [{**_BAR, "title": "Aid to Kenya in 2024"}]}
_CORRECTED_CHARTS = {"charts": [{**_BAR, "title": "Aid to Kenya"}]}
_TITLE_REFUSED = {
    "charts": [
        {
            "title": "Aid to Kenya in 2024",
            "error": "The title names 2024.",
            "code": "title_names_period",
            "retry_mode": "correct_and_retry",
        }
    ]
}


def _calls(*calls: tuple[str, str, dict[str, Any]]) -> Any:
    return _event(
        *(
            types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args))
            for call_id, name, args in calls
        )
    )


def _responses(*responses: tuple[str, str, dict[str, Any]]) -> Any:
    return _event(
        *(
            types.Part(
                function_response=types.FunctionResponse(id=call_id, name=name, response=answer)
            )
            for call_id, name, answer in responses
        )
    )


@pytest.mark.parametrize(
    ("events", "settled"),
    [
        (
            lambda: [
                _call("c1", "search", _SLIPPED),
                _response("c1", "search", _SLIP),
                _call("c2", "search", {**_SEARCH, "open_roles": ["sector"]}),
                _response("c2", "search", _SLIP),
                _call("c3", "search", _SEARCH),
                _response("c3", "search", _FOUND),
            ],
            [StepStatus.COMPLETE, StepStatus.COMPLETE],
        ),
        # A correction that hits a fault leaves the slip waiting.
        (
            lambda: [
                _call("c1", "search", _SLIPPED),
                _response("c1", "search", _SLIP),
                _call("c2", "search", {**_SEARCH, "open_roles": ["sector"]}),
                _response("c2", "search", _FAULT),
                _call("c3", "search", _SEARCH),
                _response("c3", "search", _FOUND),
            ],
            [StepStatus.COMPLETE, StepStatus.FAILED],
        ),
        (
            lambda: [
                _call("c1", "search", _SLIPPED),
                _response("c1", "search", _SLIP),
                _call("c2", "search", _SEARCH),
                _response("c2", "search", _FAULT),
            ],
            [StepStatus.FAILED, StepStatus.FAILED],
        ),
        (
            lambda: [
                _call("c1", "search", _SLIPPED),
                _response("c1", "search", _SLIP),
                _calls(
                    ("c2", "search", _SEARCH),
                    ("c3", "search", {"parts": [{"variable": "FDI to Kenya"}]}),
                ),
                _responses(("c2", "search", _FAULT), ("c3", "search", _FOUND)),
            ],
            [StepStatus.COMPLETE, StepStatus.FAILED],
        ),
        (
            lambda: [
                _call("c1", "search", _SLIPPED),
                _response("c1", "search", _SLIP),
                _calls(
                    ("c2", "search", _SEARCH),
                    ("c3", "search", {"parts": [{"variable": "FDI to Kenya"}]}),
                ),
                _responses(("c2", "search", _FOUND), ("c3", "search", _FAULT)),
            ],
            [StepStatus.COMPLETE, StepStatus.FAILED],
        ),
        (
            lambda: [
                _call("c1", "search", _SLIPPED),
                _response("c1", "search", _SLIP),
                _call("c2", "recall", {}),
                _response("c2", "recall", {"turns": []}),
            ],
            [StepStatus.FAILED],
        ),
        # A call in the same batch as the refused one is no correction of it.
        (
            lambda: [
                _calls(
                    ("c1", "search", _SLIPPED),
                    ("c2", "search", {"parts": [{"variable": "FDI to Kenya"}]}),
                ),
                _responses(("c1", "search", _SLIP), ("c2", "search", _FOUND)),
            ],
            [StepStatus.FAILED],
        ),
        # A correction can fail by its outcome, with no error in its answer.
        (
            lambda: [
                _call("c1", "make_charts", {"charts": "Aid to Kenya"}),
                _response("c1", "make_charts", {**_SLIP, "code": "tool_arguments_invalid"}),
                _call("c2", "make_charts", _OTHER_CHARTS),
                _response(
                    "c2",
                    "make_charts",
                    {"charts": [{"title": "Aid to Kenya by donor", **_FAULT}]},
                ),
                _call("c3", "make_charts", _CHARTS),
                _response("c3", "make_charts", _CHARTS),
            ],
            [StepStatus.COMPLETE, StepStatus.FAILED],
        ),
        (
            lambda: [
                _call("c1", "make_charts", _NAMED_CHARTS),
                _response("c1", "make_charts", _TITLE_REFUSED),
                _call("c2", "make_charts", _CORRECTED_CHARTS),
                _response("c2", "make_charts", _CORRECTED_CHARTS),
            ],
            [StepStatus.COMPLETE],
        ),
        (
            lambda: [
                _call("c1", "make_charts", _NAMED_CHARTS),
                _response("c1", "make_charts", _TITLE_REFUSED),
                _call(
                    "c2",
                    "make_charts",
                    {"charts": [{"frame": "f2", "type": "table"}, *_CORRECTED_CHARTS["charts"]]},
                ),
                _response("c2", "make_charts", {"charts": [{"title": "t"}, {"title": "Aid"}]}),
            ],
            [StepStatus.COMPLETE],
        ),
        (
            lambda: [
                _call("c1", "make_charts", _NAMED_CHARTS),
                _response("c1", "make_charts", _TITLE_REFUSED),
            ],
            [StepStatus.FAILED],
        ),
        # A chart of another frame or type does not correct the refused one.
        (
            lambda: [
                _call("c1", "make_charts", _NAMED_CHARTS),
                _response("c1", "make_charts", _TITLE_REFUSED),
                _call("c2", "make_charts", {"charts": [{**_BAR, "type": "table"}]}),
                _response("c2", "make_charts", _CHARTS),
            ],
            [StepStatus.FAILED],
        ),
        (
            lambda: [
                _call("c1", "make_charts", _NAMED_CHARTS),
                _response("c1", "make_charts", _TITLE_REFUSED),
                _call("c2", "make_charts", {"charts": [{**_BAR, "frame": "f2"}]}),
                _response("c2", "make_charts", _CHARTS),
            ],
            [StepStatus.FAILED],
        ),
        # A chart the platform failed beside it is no slip to correct.
        (
            lambda: [
                _call(
                    "c1",
                    "make_charts",
                    {"charts": [*_NAMED_CHARTS["charts"], {"frame": "f2", "type": "table"}]},
                ),
                _response(
                    "c1",
                    "make_charts",
                    {
                        "charts": [
                            *_TITLE_REFUSED["charts"],
                            {"title": "Aid to Kenya by donor", **_FAULT},
                        ]
                    },
                ),
                _call("c2", "make_charts", _CORRECTED_CHARTS),
                _response("c2", "make_charts", _CORRECTED_CHARTS),
            ],
            [StepStatus.FAILED],
        ),
    ],
    ids=[
        "slip-slip-success",
        "slip-fault-success",
        "slip-fault-end",
        "parallel-fault-first",
        "parallel-success-first",
        "other-tool",
        "beside-the-slip",
        "keyless-failure-then-success",
        "chart-refused-then-corrected",
        "chart-corrected-beside-others",
        "chart-refused-uncorrected",
        "chart-refused-then-another-type",
        "chart-refused-then-another-frame",
        "chart-refused-beside-a-fault",
    ],
)
async def test_a_later_call_of_its_tool_that_completes_settles_a_slip(events, settled):
    translator = _translator()

    frames = await _frames(translator, *events())

    steps = _settled_failures([*frames, *await translator.finish()])
    assert [frame.status for frame in steps] == settled


@pytest.mark.parametrize(
    ("args", "led_by"),
    [
        (
            {"parts": [{"variable": "ODA"}, {"variable": "GDP"}, {}]},
            "ODA, GDP",
        ),
        ({"parts": "aid to Kenya"}, None),
        ({"parts": {"variable": "ODA"}}, None),
        ({"parts": ["ODA", None, {"variable": "GDP"}]}, "GDP"),
        ({"parts": [{"variable": 5}, {"variable": ["ODA"]}, {"variable": " "}]}, None),
        (
            {
                "parts": [
                    {"variable": "ODA", "entities": [{"text": "Kenya"}]},
                    {"variable": "ODA", "entities": [{"text": "Uganda"}]},
                    {"variable": "ODA", "entities": [{"text": "Kenya"}]},
                ]
            },
            "ODA (Kenya), ODA (Uganda)",
        ),
        (
            {
                "parts": [
                    {
                        "variable": "life expectancy",
                        "entities": [{"text": "Kenya"}, {"text": "Uganda"}],
                    }
                ]
            },
            "life expectancy (Kenya, Uganda)",
        ),
        ({"parts": [{"variable": "GDP", "entities": "Kenya"}]}, "GDP"),
        ({"parts": [{"variable": "GDP", "entities": {"text": "Kenya"}}]}, "GDP"),
        (
            {"parts": [{"variable": "GDP", "entities": ["Kenya", None, {"text": "Ghana"}]}]},
            "GDP (Ghana)",
        ),
        ({"parts": [{"variable": "GDP", "entities": [{"text": 5}, {"text": " "}, {}]}]}, "GDP"),
    ],
    ids=[
        "parts",
        "parts-a-string",
        "parts-a-mapping",
        "parts-holding-strings-and-none",
        "variables-not-strings",
        "parts-by-place-each-once",
        "one-part-two-places",
        "entities-a-string",
        "entities-a-mapping",
        "entities-holding-strings-and-none",
        "entity-texts-not-strings",
    ],
)
async def test_a_search_step_leads_with_the_words_searched_for(args, led_by):
    search = types.FunctionCall(id="call_1", name="search", args=args)
    answer = types.FunctionResponse(id="call_1", name="search", response={"parts": []})

    frames = await _frames(
        _translator(),
        _event(types.Part(function_call=search)),
        _event(types.Part(function_response=answer)),
    )

    steps = [f for f in frames if f.event == "activity.step" and f.tool == "search"]
    assert [f.detail for f in steps] == [led_by, led_by]


async def test_a_long_search_line_is_cut_within_the_cap_while_it_runs():
    variable = "total official development assistance from the United Kingdom to health " * 3
    args = {"parts": [{"variable": variable.strip()}]}
    search = types.FunctionCall(id="call_1", name="search", args=args)

    frames = await _frames(_translator(), _event(types.Part(function_call=search)))

    steps = [f for f in frames if f.event == "activity.step" and f.tool == "search"]
    assert [(f.label, f.status) for f in steps] == [("Searching for data", StepStatus.RUNNING)]
    assert 0 < len(steps[0].detail or "") <= 110


async def test_a_fetch_names_the_measure_its_search_found_and_carries_its_summary():
    translator = _translator()
    search = types.FunctionCall(
        id="call_1",
        name="search",
        args={"parts": [{"variable": "life expectancy"}, {"variable": "infant mortality"}]},
    )
    found = {
        "parts": [
            {
                "variable": "life expectancy",
                "status": "definite",
                "spec_id": "spec_le",
                "resolved": "Life expectancy at birth in Rwanda",
            },
            {"variable": "infant mortality", "status": "definite", "spec_id": "spec_im"},
            {
                "variable": "maternal deaths",
                "status": "no_data",
                "spec_id": None,
                "reason": "no_observations",
            },
            {"variable": "aid per person", "status": "unsupported", "spec_id": None},
        ]
    }
    fetches = [
        types.FunctionCall(id="call_2", name="fetch", args={"spec_id": "spec_le"}),
        types.FunctionCall(id="call_3", name="fetch", args={"spec_id": "spec_im"}),
    ]
    summary = "24 observations, 2000-2023 · World Development Indicators"
    answers = {"call_2": {"summary": summary}, "call_3": {"summary": summary}}
    translator._conversation.turn.readings = [
        {"text": "life expectancy", "status": "definite", "spec_id": "spec_le"},
        {"text": "infant mortality", "status": "definite", "spec_id": "spec_im"},
    ]

    frames = await _frames(
        translator,
        _event(types.Part(function_call=search)),
        _event(
            types.Part(
                function_response=types.FunctionResponse(id="call_1", name="search", response=found)
            )
        ),
        _event(*(types.Part(function_call=call) for call in fetches)),
        _event(
            *(
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call.id, name="fetch", response=answers[call.id or ""]
                    )
                )
                for call in fetches
            )
        ),
    )

    lines = [(f.label, f.detail) for f in frames if f.event == "activity.step" and f.tool is None]
    assert lines[-1] == (
        "Looking at the data",
        f"life expectancy: {summary}; infant mortality: {summary}",
    )
    steps = [(f.label, f.status, f.detail) for f in frames if f.event == "activity.step" and f.tool]
    assert steps == [
        (
            "Searching for data",
            StepStatus.RUNNING,
            "life expectancy, infant mortality",
        ),
        (
            "Searching for data",
            StepStatus.COMPLETE,
            "life expectancy, infant mortality · "
            "Found Life expectancy at birth in Rwanda, infant mortality; "
            "no data for maternal deaths; "
            "no supported dataset for aid per person",
        ),
        ("Fetching life expectancy", StepStatus.RUNNING, None),
        ("Fetching infant mortality", StepStatus.RUNNING, None),
        ("Fetching life expectancy", StepStatus.COMPLETE, summary),
        ("Fetching infant mortality", StepStatus.COMPLETE, summary),
    ]


async def test_a_fetch_names_its_measure_from_the_conversations_readings_after_a_resume():
    conversation = ConversationState(conversation_id="c1")
    conversation.turns = [
        {
            "user": "q1",
            "assistant": "a1",
            "readings": [
                {"text": "GDP", "status": "definite", "spec_id": "spec_gdp"},
                {"text": "spec_seeded", "status": "definite", "spec_id": "spec_seeded"},
                {"text": "spec_seeded", "status": "definite", "spec_id": "spec_switched"},
            ],
        },
    ]
    conversation.turn.readings = [
        {
            "text": "debt",
            "status": "candidates",
            "spec_id": None,
            "candidates": [{"spec_id": "spec_debt_gni", "label": "External debt (% of GNI)"}],
        },
    ]
    resumed = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_no_executor, store=unconnected_store()),
    )
    calls = [
        types.FunctionCall(id="call_1", name="fetch", args={"spec_id": "spec_debt_gni"}),
        types.FunctionCall(id="call_2", name="fetch", args={"spec_id": "spec_gdp"}),
        types.FunctionCall(id="call_3", name="fetch", args={"spec_id": "spec_unknown"}),
        types.FunctionCall(id="call_4", name="fetch", args={"spec_id": "spec_seeded"}),
        types.FunctionCall(id="call_5", name="fetch", args={"spec_id": "spec_switched"}),
    ]

    frames = await _frames(resumed, _event(*(types.Part(function_call=call) for call in calls)))

    assert [f.label for f in frames if f.event == "activity.step"] == [
        "Fetching debt",
        "Fetching GDP",
        "Fetching data",
        "Fetching data",
        "Fetching data",
    ]


def _refused_chart(title: str, code: str) -> dict[str, Any]:
    return {"title": title, "error": "no such column", "code": code, "retry_mode": "do_not_retry"}


@pytest.mark.parametrize(
    ("asked", "answer", "reasons"),
    [
        (
            ["A", "B"],
            {
                "charts": [
                    {"title": "A", "holds": {}, "reply_figures": []},
                    _refused_chart("B", "binding_invalid"),
                ]
            },
            [("binding_invalid", ["B"])],
        ),
        (
            ["A", "B"],
            {
                "charts": [{"title": "A", "holds": {}, "reply_figures": []}],
                "not_drawn": "1 charts past the 1 one call may draw",
            },
            [("chart_not_drawn", ["B"])],
        ),
        (
            ["A", "B", "C"],
            {
                "charts": [
                    _refused_chart("A", "resource_exhausted"),
                    _refused_chart("B", "transient_unavailable"),
                    _refused_chart("C", "resource_exhausted"),
                ]
            },
            [("resource_exhausted", ["A", "C"]), ("transient_unavailable", ["B"])],
        ),
    ],
    ids=["refused", "past-the-limit", "two-reasons"],
)
async def test_a_chart_call_that_drew_only_some_of_its_charts_fails(asked, answer, reasons):
    translator = _translator()
    charts = [{"title": title} for title in asked]
    call = types.FunctionCall(id="call_1", name="make_charts", args={"charts": charts})

    frames = await _frames(
        translator,
        _event(types.Part(function_call=call)),
        _event(
            types.Part(
                function_response=types.FunctionResponse(
                    id="call_1", name="make_charts", response=answer
                )
            )
        ),
    )

    running, failed = [f for f in frames if f.event == "activity.step"][:2]
    label = f"Making {len(asked)} charts"
    more = f"{asked[0]} \u00b7 +{len(asked) - 1} more"
    assert (running.label, running.status, running.detail) == (label, StepStatus.RUNNING, more)
    assert (failed.label, failed.status) == (label, StepStatus.FAILED)
    said = [
        f"{classed_sentence(code, 'do_not_retry').removesuffix('.')}: {'; '.join(titles)}"
        for code, titles in reasons
    ]
    assert failed.detail.startswith(said[0])
    assert "; ".join(said).startswith(failed.detail.removesuffix("\u2026"))
    assert is_user_sentence(failed.detail)
    assert "no such column" not in failed.detail


_LONG_TITLE = (
    "Official development assistance from every DAC member to every recipient in "
    "sub-Saharan Africa, 2000 to 2023"
)


@pytest.mark.parametrize(
    ("events", "detail"),
    [
        (lambda: [_call("c1", "make_charts", _CHARTS)], "Aid to Kenya"),
        (
            lambda: [
                _call(
                    "c1",
                    "make_charts",
                    {"charts": [{"title": "Aid to Kenya"}, {"title": "B"}, {"title": "C"}]},
                )
            ],
            "Aid to Kenya \u00b7 +2 more",
        ),
        (
            lambda: [_call("c1", "make_charts", {"charts": [{"title": 7}, {"title": "B"}]})],
            "B \u00b7 +1 more",
        ),
        (
            lambda: [_call("c1", "make_charts", {"charts": [_LONG_TITLE, {"title": _LONG_TITLE}]})],
            "Official development assistance from every DAC member to every recipient in "
            "sub-Saharan Africa\u2026 \u00b7 +1 more",
        ),
        (lambda: [_call("c1", "make_charts", {"charts": "Aid to Kenya"})], None),
        (lambda: [_call("c1", "make_charts", {"charts": 5})], None),
        (
            lambda: [
                _call("c1", "make_charts", _NAMED_CHARTS),
                _response("c1", "make_charts", _TITLE_REFUSED),
                _call("c2", "make_charts", _CORRECTED_CHARTS),
            ],
            "again: Aid to Kenya",
        ),
        (
            lambda: [
                _call("c1", "make_charts", _NAMED_CHARTS),
                _response("c1", "make_charts", _TITLE_REFUSED),
                _call("c2", "make_charts", {"charts": [{**_BAR, "type": "table", "title": "T"}]}),
            ],
            "T",
        ),
    ],
    ids=[
        "one",
        "several",
        "first-title-unstated",
        "long-title",
        "charts-a-string",
        "charts-a-number",
        "redrawn",
        "another-chart-after-a-refusal",
    ],
)
async def test_a_chart_line_names_the_first_chart_it_draws_and_the_reading_line_repeats_it(
    events, detail
):
    translator = _translator()
    frames = await _frames(translator, *events())
    call_id = "c2" if len(events()) > 1 else "c1"
    answer = _response(call_id, "make_charts", _CHARTS)

    read = await translated(translator, answer)

    running = [f for f in frames if f.tool == "make_charts" and f.status is StepStatus.RUNNING]
    assert running[-1].detail == detail
    assert _reading_lines(read) == [("Going over the charts", StepStatus.RUNNING, detail)]
    assert len(running[-1].detail or "") <= 110


@pytest.mark.parametrize(
    ("answers", "detail"),
    [
        ((("c1", "make_charts", _TITLE_REFUSED),), None),
        (
            (("c1", "make_charts", _TITLE_REFUSED), ("c2", "make_charts", _OTHER_CHARTS)),
            "Aid to Kenya by donor",
        ),
    ],
    ids=["every-call-failed", "one-call-drew"],
)
async def test_the_charts_reading_line_names_only_charts_a_call_drew(answers, detail):
    translator = _translator()
    await _frames(
        translator,
        _calls(("c1", "make_charts", _NAMED_CHARTS), ("c2", "make_charts", _OTHER_CHARTS)),
    )

    read = await translated(translator, _responses(*answers))

    assert _reading_lines(read) == [("Going over the charts", StepStatus.RUNNING, detail)]


async def test_a_failed_chart_lines_reason_survives_titles_too_long_for_the_activity_log():
    """The Activity log shows the first 139 characters of a detail, so the reason leads and a title
    is cut.
    """
    translator = _translator()
    titles = ["Official development assistance to " + "sub-Saharan Africa " * 4] * 3
    call = types.FunctionCall(
        id="call_1", name="make_charts", args={"charts": [{"title": title} for title in titles]}
    )
    answer = {"charts": [_refused_chart(title, "binding_invalid") for title in titles]}

    frames = await _frames(
        translator,
        _event(types.Part(function_call=call)),
        _event(
            types.Part(
                function_response=types.FunctionResponse(
                    id="call_1", name="make_charts", response=answer
                )
            )
        ),
    )

    failed = next(f for f in frames if f.event == "activity.step" and f.status is StepStatus.FAILED)
    reason = classed_sentence("binding_invalid", "do_not_retry").removesuffix(".")
    assert failed.detail.startswith(f"{reason}: Official development assistance")
    assert is_user_sentence(failed.detail)


def _cut_chart(title: str, *, drawn: int, holding: int, other_kinds: int, unvalued: int) -> dict:
    cut = TopMembers(
        members=[f"m{n}" for n in range(drawn)],
        period="2024",
        holding=holding,
        unvalued=[f"u{n}" for n in range(unvalued)],
        other_kinds=other_kinds,
    )
    series = [
        DrawnSeries(id=member, label=member, unit="USD", points=(("2024", 1.0),))
        for member in cut.members
    ]
    return {"title": title, "holds": card_holds(series, cut=cut), "reply_figures": []}


async def _charts_step(*charts: dict[str, Any]) -> ActivityStep:
    call = types.FunctionCall(
        id="call_1", name="make_charts", args={"charts": [{"title": c["title"]} for c in charts]}
    )
    answered = types.FunctionResponse(
        id="call_1", name="make_charts", response={"charts": list(charts)}
    )
    frames = await _frames(
        _translator(),
        _event(types.Part(function_call=call)),
        _event(types.Part(function_response=answered)),
    )
    return next(f for f in frames if f.event == "activity.step" and f.status is StepStatus.COMPLETE)


async def test_a_chart_line_states_the_counts_of_each_card_it_cut():
    whole = {"title": "Aid over time", "holds": {"series_count": 2}, "reply_figures": []}
    cut = _cut_chart("Aid by donor", drawn=24, holding=70, other_kinds=15, unvalued=3)
    plain = _cut_chart("Aid by sector", drawn=20, holding=31, other_kinds=0, unvalued=0)

    assert (await _charts_step(whole)).detail is None
    detail = (await _charts_step(whole, cut)).detail
    assert checks._numbers_in_prose(detail) == {24, 70, 2024, 15, 3}
    assert is_user_sentence(detail)
    assert checks._numbers_in_prose((await _charts_step(plain)).detail) == {20, 31, 2024}
    both = (await _charts_step(cut, plain)).detail
    assert both == f"{detail} {(await _charts_step(plain)).detail}"


class _PlanSurface:
    def __init__(self, results: Mapping[str, Mapping[str, Any]]) -> None:
        self._results = results

    async def list_tools(self) -> list[ToolSchema]:
        raise AssertionError("not called")

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        return ToolCallResult(
            text="digest", structured_content=dict(self._results[op]), is_error=False
        )


async def _plan_steps(results: Mapping[str, Mapping[str, Any]]) -> dict[str, ActivityStep]:
    current_conversation_id.set("c1")
    surface = RecordingSurface(_PlanSurface(results), provenance=ProvenanceStore())
    translator = Translator(
        conversation=ConversationState(conversation_id="c1"),
        recorder=RecordingExecutor(_no_executor, store=unconnected_store()),
        surface_recorder=surface,
    )
    answers = {}
    for name in results:
        token = current_step_id.set(f"step_{name}")
        try:
            answers[name] = await surface.call_tool(op=name, arguments={})
        finally:
            current_step_id.reset(token)
    frames = [
        frame
        for name, answer in answers.items()
        for frame in await translated(
            translator,
            StepSettled(
                step_id=f"step_{name}",
                tool=name,
                verb=name,
                complete=True,
                called=name,
                result=answer,
            ),
        )
    ]
    return {f.tool: f for f in frames if f.event == "activity.step"}


def _verb_result(rows: int, *, ranked_before_limit: int | None = None) -> dict[str, Any]:
    return VerbResult(
        spec_id="ops_1",
        content_version="v1",
        frame_content_version="cv_1",
        rows=rows,
        role_keys=(),
        stat_var_count=1,
        ranked_before_limit=ranked_before_limit,
        exclusions=(),
        time=Observation(),
    ).model_dump(mode="json")


async def test_an_analysis_steps_line_states_the_rows_its_result_holds():
    steps = await _plan_steps(
        {"rank": _verb_result(10, ranked_before_limit=70), "growth": _verb_result(1)}
    )

    assert checks._numbers_in_prose(steps["rank"].detail) == {10, 70}
    unlimited = (await _plan_steps({"rank": _verb_result(10)}))["rank"].detail
    assert checks._numbers_in_prose(unlimited) == {10}
    assert checks._numbers_in_prose(steps["growth"].detail) == {1}
    assert all(is_user_sentence(steps[tool].detail) for tool in ("rank", "growth"))


def _counted_version() -> dict[str, Any]:
    facts = version_facts(
        dataset="spec_" + "5" * 32,
        version="cv_" + "5" * 32,
        rows=170,
        coverage={"rows": 170, "from": 2023, "to": 2025},
        citation=[],
    )
    return version_result(facts)


async def test_a_reply_stating_the_facts_of_its_steps_is_grounded_by_their_frames():
    fetch = types.FunctionCall(id="call_f", name="fetch", args={"spec_id": "spec_oda"})
    fetched = types.FunctionResponse(
        id="call_f", name="fetch", response={"summary": "170 observations, 2016\u20132024"}
    )
    steps = [
        *await _frames(
            _translator(),
            _event(types.Part(function_call=fetch)),
            _event(types.Part(function_response=fetched)),
        ),
        await _charts_step(_cut_chart("Aid", drawn=24, holding=70, other_kinds=15, unvalued=31)),
        *(await _plan_steps({"rank": _verb_result(25, ranked_before_limit=64)})).values(),
    ]
    reply = {
        "event": "message.complete",
        "text": (
            "The data holds 170 observations from 2016. "
            "The chart shows the 24 largest of 70 donors, excluding 15 group totals and 31 "
            "with no value. The ranking keeps 25 of 64 ranked donors."
        ),
    }
    turn = [frame.model_dump(mode="json") for frame in steps]

    assert checks.check_grounding([[*turn, reply]]) == []
    bare = [{**frame, "detail": None} for frame in turn]
    (violation,) = checks.check_grounding([[*bare, reply]])
    assert all(number in violation for number in ("170", "2016", "70", "15", "31", "25", "64"))


def _record(tool: str, *, step_id: str | None = None, **result: object) -> ExecutorRecord:
    return ExecutorRecord(
        tool=tool, args={}, result=result, duration_ms=5, conversation="c1", step_id=step_id
    )


@pytest.mark.parametrize(
    ("record", "shown"),
    [
        (_record("get_data", outcome="ok", summary="24 observations"), False),
        (_record("describe_frame", outcome="ok"), False),
        (_record("get_skill", outcome="ok"), False),
        (_record("get_data", outcome="refusal", refusal={"code": "x", "message": "m"}), True),
        (_record("describe_frame", outcome="refusal", refusal={"code": "x", "message": "m"}), True),
        (_record("get_data", step_id="aid_received", outcome="ok"), True),
        (_record("write_component", outcome="ok", summary="table: Aid"), True),
    ],
)
def test_calls_an_agent_tool_made_on_its_own_behalf_show_only_when_they_fail(record, shown):
    assert _translator()._unshown(record) is not shown


async def test_a_hand_off_to_the_planner_is_one_line_until_the_planner_drafts():
    translator = _translator()
    call = types.FunctionCall(
        id="call_1", name="plan", args={"brief": "growth", "asks": ["growth"]}
    )

    frames = await _frames(
        translator,
        _event(types.Part(function_call=call)),
        _handed_off("plan"),
        PlannerStarted(revising=False),
    )

    lines = [f for f in frames if f.event == "activity.step" and f.tool is None]
    assert [(f.label, f.status) for f in lines] == [("Working on a plan", StepStatus.RUNNING)]
    assert "Reading the results" not in [label for label, _ in _steps(frames)]


async def test_a_hand_off_to_a_question_opens_no_line():
    translator = _translator()
    call = types.FunctionCall(id="call_1", name="ask_user", args={"question": "Which Congo?"})

    frames = await _frames(translator, _event(types.Part(function_call=call)), _handed_off("ask"))

    assert [f for f in frames if f.event == "activity.step" and f.tool is None] == []


@pytest.mark.parametrize("same_translator", [True, False], ids=["same-segment", "resumed-segment"])
async def test_the_hand_back_a_resumed_run_opens_on_shows_only_its_status_line(same_translator):
    """A resumed run first answers the call it handed off on. Its status line stands for that
    answer, so no line is added.
    """
    translator = _translator()
    call = types.FunctionCall(id="call_1", name="plan", args={"brief": "b", "asks": ["a"]})
    await _frames(translator, _event(types.Part(function_call=call)), _handed_off("plan"))
    if not same_translator:
        translator = Translator(
            conversation=translator._conversation, recorder=translator._recorder
        )
    hand_back = types.FunctionResponse(
        id="call_1", name="plan", response={"result": "The plan ran.", "frames": []}
    )

    opened = await _frames(translator, _status(ORCHESTRATOR_PLAN_RAN_STATUS))
    answered = await _frames(translator, ToolsAnswered(answers=(hand_back,), state={}))
    answering = await _frames(translator, _event(types.Part(text="Here it is."), partial=True))

    assert _steps(opened)[-1] == ("Reading the plan's results", StepStatus.RUNNING)
    assert answered == []
    assert _steps(answering) == [("Reading the plan's results", StepStatus.COMPLETE)]


async def test_plan_path_step_progress_becomes_a_running_fetch_line():
    progress = StepProgress(
        step_id="req_1",
        tool="get_data",
        verb="get_data",
        message="minting",
        position=None,
        count=None,
        description=None,
        gives_answer=None,
    )

    frames = await _frames(_translator(), progress)

    assert [(f.label, f.detail, f.status) for f in frames] == [
        ("Fetching data", "minting", StepStatus.RUNNING)
    ]


def test_tool_call_labels_come_from_the_arguments():
    assert (
        tool_call_label("search", {"parts": [{"variable": "GDP per capita in Kenya"}]})
        == "Searching for data"
    )
    assert tool_call_label("fetch", {"spec_id": "spec_x"}) == "Fetching data"
    assert tool_call_label("fetch", {"spec_id": "spec_x"}, "GDP") == "Fetching GDP"
    assert tool_call_label("make_charts", {"charts": [{}, {}]}) == "Making 2 charts"
    assert tool_call_label("make_charts", {"charts": [{}]}) == "Making 1 chart"
    assert tool_call_label("get_skill", {"skill_id": "oda-measures"}) == "Reading background notes"
    assert tool_call_label("plan", {"brief": "b"}) == "Working on a plan"
    assert tool_call_label("explain_dfo", {}) == "Reading about DFO"
    assert tool_call_label("recall", {"part": "plan"}) == "Looking back at an earlier turn"
    assert tool_call_label("recall", {"part": "canvas"}) == "Looking at your canvas"
    assert (
        tool_call_label("recall", {"part": "canvas", "component_id": "cmp_1"})
        == "Looking back at an earlier turn"
    )
    assert tool_call_label("sources", {}) == "Checking the datasets DFO holds"
    assert tool_call_label("download_data", {}) == "Working on your request"


def test_a_card_line_names_its_kind_and_title_and_repeats_neither_in_its_detail():
    card = _record("write_component", outcome="ok", summary="line_chart: Aid to Kenya, 2000-2023")
    untitled = _record("write_component", outcome="ok", summary=None)
    step = _record("filter", step_id="kept_1990", outcome="ok", summary="filter: 1/34 row(s) kept")

    assert record_label(card, {}) == "Line chart: Aid to Kenya, 2000-2023"
    assert record_detail(card) is None
    assert record_label(untitled, {}) == "Adding a chart"
    assert record_label(step, {"kept_1990": "Filter life expectancy (1)"}) == (
        "Filter life expectancy (1)"
    )
    assert record_detail(step) == "filter: 1/34 row(s) kept"
    assert record_label(step, {}) == "Filtering data"


def _reading_lines(frames: list) -> list[tuple[str, StepStatus, str | None]]:
    return [
        (f.label, f.status, f.detail)
        for f in frames
        if f.event == "activity.step" and f.tool is None
    ]


def _batch(*pairs: tuple[str, dict[str, Any], dict[str, Any]]) -> tuple[Any, Any]:
    calls = [
        types.FunctionCall(id=f"call_{index}", name=name, args=args)
        for index, (name, args, _) in enumerate(pairs)
    ]
    responses = [
        types.FunctionResponse(id=f"call_{index}", name=name, response=answer)
        for index, (name, _, answer) in enumerate(pairs)
        if not answer.get(HANDED_OFF)
    ]
    return (
        _event(*(types.Part(function_call=call) for call in calls)),
        _event(*(types.Part(function_response=response) for response in responses))
        if responses
        else None,
    )


async def test_a_search_line_carries_the_limits_its_result_states_in_words():
    found = {
        "kind": "resolution",
        "parts": [
            {
                "variable": "aid to Kenya",
                "status": "definite",
                "spec_id": "spec_aid",
                "resolved": "Health aid to Kenya",
                "window": {"start": 2000, "end": 2023, "source": "coverage"},
                "warnings": [{"code": "x", "message": "dcid/Thing was dropped"}],
            },
            {
                "variable": "debt",
                "status": "candidates",
                "spec_id": None,
                "candidates": [{"spec_id": "spec_a"}, {"spec_id": "spec_b"}],
            },
            {"variable": "maternal deaths", "status": "no_data", "reason": "no_observations"},
            {"variable": "aid per person", "status": "unsupported"},
            {
                "variable": "climate finance",
                "status": "unsupported",
                "reason": "no_observations",
                "departures": [{"code": "year_unavailable", "text": "Data ends in 2024."}],
            },
        ],
    }

    frames = await _frames(
        _translator(), *_batch(("search", {"parts": [{"variable": "q"}]}, found))
    )

    assert _reading_lines(frames) == [
        (
            "Reading what the search found",
            StepStatus.RUNNING,
            "Health aid to Kenya, 2000\u20132023; debt: 2 possible readings; "
            "no data for maternal deaths; no supported dataset for aid per person; "
            "no data for climate finance in the years asked",
        )
    ]


class _NoSurface:
    async def list_tools(self) -> list[ToolSchema]:
        raise AssertionError("not called")

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        raise AssertionError("not called")


@pytest.mark.parametrize(
    ("window", "label"),
    [
        ({"start_year": 2000, "end_year": 2023}, "Looking at life expectancy, 2000\u20132023"),
        ({"start_year": 2023, "end_year": 2023}, "Looking at life expectancy, 2023"),
        ({}, "Looking at life expectancy"),
    ],
)
async def test_one_fetch_names_its_measure_and_the_years_its_retrieval_covers(window, label):
    provenance = ProvenanceStore()
    ref = {"spec_id": "spec_le", "content_version": "v1"}
    summary = "24 observations, 2000-2023 \u00b7 World Development Indicators"

    async def get_data(*, tool: str, args: dict[str, object], on_progress=None) -> dict:
        manifest = {"frame_ref": ref, "coverage": {"rows": 24, "window": window}}
        provenance.put(
            conversation=current_conversation_id.get(),
            spec_id="spec_le",
            content_version="v1",
            manifest=manifest,
        )
        return {"outcome": "ok", "frame_refs": [ref], "summary": summary}

    conversation = ConversationState(conversation_id="c1")
    conversation.turn.readings = [
        {"text": "life expectancy", "status": "definite", "spec_id": "spec_le"}
    ]
    recorder = RecordingExecutor(get_data, store=unconnected_store())
    translator = Translator(
        conversation=conversation,
        recorder=recorder,
        surface_recorder=RecordingSurface(_NoSurface(), provenance=provenance),
    )
    called, responded = _batch(("fetch", {"spec_id": "spec_le"}, {"summary": summary}))

    frames = await translated(translator, called)
    await recorder(tool="get_data", args={"spec_id": "spec_le"})
    frames += await translated(translator, responded)

    assert _reading_lines(frames) == [(label, StepStatus.RUNNING, summary)]


@pytest.mark.parametrize(
    ("batch", "label"),
    [
        (
            [
                ("search", {"parts": [{"variable": "q"}]}, {"parts": []}),
                ("fetch", {"spec_id": "s"}, {}),
            ],
            "Looking at the data",
        ),
        (
            [("fetch", {"spec_id": "s"}, {}), ("make_charts", {"charts": [{}]}, {"charts": []})],
            "Going over the charts",
        ),
        (
            [
                ("recall", {"part": "plan"}, {}),
                ("search", {"parts": [{"variable": "q"}]}, {"parts": []}),
            ],
            "Reading what the search found",
        ),
        (
            [
                ("search", {"parts": [{"variable": "q"}]}, {"parts": []}),
                ("ask_user", {"question": "Which?"}, {HANDED_OFF: "ask"}),
            ],
            None,
        ),
        ([("explain_dfo", {}, {"explainer": "DFO is"})], "Going over the notes on DFO"),
        ([("sources", {}, {"sources": []})], "Going over the datasets DFO holds"),
        (
            [
                (
                    "ask_user",
                    {"question": "Which?"},
                    {"error": "ask_user needs at least one option to offer."},
                )
            ],
            "Working out the next step",
        ),
        (
            [("plan", {"brief": "b"}, {"error": "plan has been called 1 time(s) this turn."})],
            "Working out the next step",
        ),
    ],
)
async def test_parallel_calls_give_one_line_after_the_last_response(batch, label):
    frames = await _frames(_translator(), *_batch(*batch))

    lines = _reading_lines(frames)
    assert lines == ([(label, StepStatus.RUNNING, None)] if label else [])


@pytest.mark.parametrize(
    "next_event",
    [
        _event(types.Part(function_call=types.FunctionCall(id="n", name="fetch", args={}))),
        _event(types.Part(text="Kenya's"), partial=True),
        _event(types.Part(text="Kenya's GDP was $101 billion.")),
        _event(
            types.Part(function_call=types.FunctionCall(id="n", name="plan", args={"brief": "b"}))
        ),
    ],
    ids=["tool call", "streamed text", "whole text", "hand-off"],
)
async def test_a_reading_line_closes_when_anything_else_happens(next_event):
    translator = _translator()
    await _frames(translator, *_batch(("search", {"parts": [{"variable": "q"}]}, {"parts": []})))

    closing = await translated(translator, next_event)

    line = next(f for f in closing if f.event == "activity.step" and f.tool is None)
    assert (line.label, line.status) == ("Reading what the search found", StepStatus.COMPLETE)
    assert line.duration_ms is not None


async def test_a_reading_line_closes_when_the_segment_ends():
    translator = _translator()
    await _frames(translator, *_batch(("search", {"parts": [{"variable": "q"}]}, {"parts": []})))

    assert _steps(await translator.finish()) == [
        ("Reading what the search found", StepStatus.COMPLETE)
    ]


_GDP_FOUND = {
    "parts": [
        {
            "variable": "q",
            "status": "definite",
            "resolved": "GDP",
            "window": {"start": 2000, "end": 2023},
        }
    ]
}


@pytest.mark.parametrize(
    ("answer", "detail", "restored"),
    [(_GDP_FOUND, "GDP, 2000\u20132023", "GDP, 2000\u20132023"), ({"parts": []}, None, "")],
    ids=["with-a-detail", "with-none"],
)
async def test_a_skill_read_keeps_the_reading_line_running_and_notes_itself_on_it(
    answer, detail, restored
):
    """A line with no detail gets an empty one back, since Studio keeps a running line's detail when
    a frame has none.
    """
    translator = _translator()
    frames = await _frames(
        translator,
        *_batch(("search", {"parts": [{"variable": "q"}]}, answer)),
        *_batch(("get_skill", {"skill_id": "oda-measures"}, {"text": "notes"})),
    )

    line = "Reading what the search found"
    assert _reading_lines(frames) == [
        (line, StepStatus.RUNNING, detail),
        (line, StepStatus.RUNNING, "reading a method note"),
        (line, StepStatus.RUNNING, restored),
    ]
    assert len({f.step_id for f in frames if f.tool is None}) == 1
    assert "oda-measures" not in str([f.model_dump() for f in frames])


_SWITCHED = ModelSwitched(model="gemini-3.8-flash", waited_s=10.0)


@pytest.mark.parametrize(
    ("response", "after"),
    [
        (
            _event(types.Part(text="Kenya's"), partial=True),
            ("Reading your question", StepStatus.COMPLETE, None),
        ),
        (
            _event(types.Part(function_call=types.FunctionCall(id="n", name="get_skill", args={}))),
            ("Reading your question", StepStatus.RUNNING, "reading a method note"),
        ),
        (
            _event(types.Part(text="weighing the question", thought=True)),
            ("Reading your question", StepStatus.RUNNING, ""),
        ),
    ],
    ids=["answer text", "skill read", "thought alone"],
)
async def test_a_switch_to_the_fallback_model_notes_itself_on_the_running_line_until_it_answers(
    response, after
):
    translator = _translator()
    opened = await _frames(translator, _status("Reading your question"))

    noted = await translated(translator, _SWITCHED)
    answered = await translated(translator, response)

    assert _reading_lines(noted) == [
        ("Reading your question", StepStatus.RUNNING, MODEL_SWITCH_NOTE)
    ]
    assert _reading_lines(answered) == [after]
    assert {f.step_id for f in opened + noted + answered if f.event == "activity.step"} == {
        opened[0].step_id
    }


@pytest.mark.parametrize(
    ("before", "shown"), [((), None), ((_SWITCHED,), MODEL_SWITCH_NOTE)], ids=["bare", "noted"]
)
async def test_expected_cards_go_out_on_the_open_line_with_the_note_it_shows(before, shown):
    translator = _translator()
    opened, *_ = await _frames(translator, _status("Reading your question"), *before)

    cards = (ExpectedCard(type="table"), ExpectedCard(type="table"))
    (frame,) = await translated(translator, CardsExpected(cards))

    assert (frame.step_id, frame.label, frame.status) == (
        opened.step_id,
        "Reading your question",
        StepStatus.RUNNING,
    )
    assert (frame.expected_cards, frame.detail) == (list(cards), shown)


@pytest.mark.parametrize(
    "event",
    [
        CardsExpected((ExpectedCard(type="line_chart"),)),
        QuestionsJudged(((1, "Health aid?"),)),
        SessionTitled("Health aid to Kenya"),
    ],
    ids=["cards", "questions", "title"],
)
def test_expected_cards_and_a_title_are_marked_with_no_calls(event):
    marks = EventRecords(RecordingExecutor(_no_executor, store=unconnected_store()))

    assert marks.recorded(event) == (event, None)


async def test_a_session_title_goes_out_as_its_frame_and_is_kept_to_be_stored():
    translator = _translator()

    (frame,) = await translated(translator, SessionTitled("Health aid to Kenya"))

    assert frame.model_dump(mode="json") == {
        "event": "session.title",
        "seq": frame.seq,
        "title": "Health aid to Kenya",
    }
    stored = serialize_durable(translator._conversation)
    loaded = ConversationState(conversation_id="c")
    apply_delta(loaded, stored)
    assert loaded.title == "Health aid to Kenya"
    assert loaded.title_turn == translator._conversation.turn_index
    # A row stored before sessions had titles has no such key.
    del stored["title"], stored["title_turn"], stored["title_questions"]
    untitled = ConversationState(conversation_id="c")
    apply_delta(untitled, stored)
    assert (untitled.title, untitled.title_turn, untitled.title_questions) == (None, None, [])


async def test_a_turn_that_keeps_its_title_sends_no_frame_and_counts_as_finished():
    translator = _translator()
    conversation = translator._conversation
    conversation.title, conversation.turn_index = "Health aid to Kenya", 3

    assert await translated(translator, SessionTitled(None)) == []
    assert (conversation.title, conversation.title_turn) == ("Health aid to Kenya", 3)


@pytest.mark.parametrize(
    ("turn", "fit", "kept"),
    [
        (1, ((0, "Before"), (1, "New")), [(0, "Before"), (1, "New")]),
        (12, ((12, "New"),), [*((n, f"q{n}") for n in range(3, 12)), (12, "New")]),
        (11, (), [(n, f"q{n}") for n in range(1, 11)]),
    ],
    ids=["first turn", "judged again", "unfit"],
)
async def test_the_questions_a_turn_judged_replace_its_own_and_the_newest_ten_stay(turn, fit, kept):
    translator = _translator()
    conversation = translator._conversation
    conversation.turn_index = turn
    conversation.title_questions = [{"turn": n, "words": f"q{n}"} for n in range(1, turn + 1)]
    held = list(conversation.title_questions)
    before = conversation.title_questions

    assert await translated(translator, QuestionsJudged(fit)) == []

    assert [(entry["turn"], entry["words"]) for entry in conversation.title_questions] == kept
    assert before == held


async def test_expected_cards_with_no_line_open_sends_nothing():
    assert await translated(_translator(), CardsExpected((ExpectedCard(type="line_chart"),))) == []


async def test_a_switch_with_no_line_running_opens_one_that_the_answer_closes():
    translator = _translator()

    opened = await translated(translator, _SWITCHED)
    answered = await _frames(translator, _event(types.Part(text="Kenya's"), partial=True))

    assert _reading_lines(opened) == [(MODEL_SWITCH_LABEL, StepStatus.RUNNING, None)]
    assert _reading_lines(answered) == [(MODEL_SWITCH_LABEL, StepStatus.COMPLETE, None)]


async def test_a_switch_line_opened_with_no_line_running_ends_on_a_response_that_leaves_no_line():
    translator = _translator()

    await translated(translator, _SWITCHED)
    answered = await _frames(
        translator, _event(types.Part(text="weighing the question", thought=True))
    )

    assert _reading_lines(answered) == [(MODEL_SWITCH_LABEL, StepStatus.COMPLETE, None)]


async def test_cards_the_agent_removed_reach_the_client_as_a_composition_update():
    """The website drops a card only on a manifest without it."""
    conversation = ConversationState(conversation_id="c1")
    for cid in ("cmp_01", "cmp_02"):
        land_component(
            conversation,
            {"component_id": cid, "revision": 1, "type": "line_chart", "title": "Aid"},
        )
    translator = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_no_executor, store=unconnected_store()),
    )
    remove_cards(conversation, ["cmp_01"], all_cards=False)

    frames = await _frames(
        translator,
        *_batch(("remove_cards", {"component_ids": ["cmp_01"]}, {"removed": ["cmp_01"]})),
        *_batch(("remove_cards", {"component_ids": []}, {"error": "names no card"})),
        *_batch(("remove_cards", {"component_ids": ["cmp_01"]}, {"removed": [], "note": "n"})),
    )

    updates = [f for f in frames if f.event == "composition.updated"]
    assert len(updates) == 1
    assert [b.component_id for b in updates[0].manifest.blocks] == ["cmp_02"]
    assert ("Removing cards from the canvas", StepStatus.FAILED) in _steps(frames)


async def test_a_removal_reported_after_a_newer_canvas_edit_carries_that_edit(
    pg_engine: AsyncEngine,
):
    """`/composition` can commit a newer revision between the agent's removal and the drain that
    reports it. The client renders every update, so the update sent has the stored manifest.
    """
    store = StudioStore(pg_engine)
    await store.create("principal", "c1")
    conversation = store.current("principal", "c1")
    assert conversation is not None

    def land_two(manifest: CompositionManifest | None, _components: object) -> CompositionManifest:
        for cid in ("cmp_01", "cmp_02"):
            land_component(
                conversation,
                {"component_id": cid, "revision": 1, "type": "line_chart", "title": "Aid"},
            )
        return conversation.composition

    def remove_one(
        manifest: CompositionManifest | None, _components: object
    ) -> CompositionManifest:
        remove_cards(conversation, ["cmp_01"], all_cards=False)
        return conversation.composition

    await store.mutate_composition("principal", "c1", land_two)
    translator = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_no_executor, store=store),
    )
    await store.mutate_composition("principal", "c1", remove_one)

    def pin(manifest: CompositionManifest | None, _components: object) -> CompositionManifest:
        assert manifest is not None
        blocks = [block.model_copy(update={"pinned": True}) for block in manifest.blocks]
        return next_manifest(manifest, blocks, actor=CompositionActor.USER)

    pinned = await store.mutate_composition("principal", "c1", pin)
    assert isinstance(pinned, CompositionManifest)

    frames = await _frames(
        translator,
        *_batch(("remove_cards", {"component_ids": ["cmp_01"]}, {"removed": ["cmp_01"]})),
    )

    (update,) = [f for f in frames if f.event == "composition.updated"]
    assert update.manifest.revision >= pinned.revision
    assert [(b.component_id, b.pinned) for b in update.manifest.blocks] == [("cmp_02", True)]


async def test_a_manifest_older_than_one_the_stream_sent_is_logged_and_not_sent(caplog):
    conversation = ConversationState(conversation_id="c1")
    for cid in ("cmp_01", "cmp_02", "cmp_03"):
        land_component(
            conversation,
            {"component_id": cid, "revision": 1, "type": "line_chart", "title": "Aid"},
        )
    translator = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_no_executor, store=unconnected_store()),
    )
    removal = ("remove_cards", {"component_ids": ["cmp_01"]}, {"removed": ["cmp_01"]})
    older = conversation.composition
    remove_cards(conversation, ["cmp_01"], all_cards=False)
    sent = conversation.composition
    assert older is not None and sent is not None

    async def revisions(*events: Any) -> list[int]:
        frames = await _frames(translator, *events)
        return [f.manifest.revision for f in frames if f.event == "composition.updated"]

    assert await revisions(*_batch(removal)) == [sent.revision]
    conversation.mark_removal_unreported()
    assert await revisions(*_batch(removal)) == [sent.revision]

    conversation.composition = older
    conversation.mark_removal_unreported()
    with caplog.at_level(logging.ERROR, logger="harness.studio.translate.translator"):
        assert await revisions(*_batch(removal)) == []
    (record,) = caplog.records
    assert record.args == (older.revision, sent.revision)


async def test_a_canvas_listing_is_read_under_its_own_line():
    translator = _translator()

    frames = await _frames(translator, *_batch(("recall", {"part": "canvas"}, {"on_canvas": []})))

    assert ("Going over your canvas", StepStatus.RUNNING) in _steps(frames)
