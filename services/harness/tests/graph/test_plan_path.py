"""A plan call's path past the planner on the turn loop: `approve` pausing on
the plan card and deciding the answer, `execute` running the approved plan,
and `plan_done` handing back what it computed, plus `plan_done`'s own
rendering of a hand-back.

The turns run the real `approve`, `execute` and `plan_done` nodes over the
scripted planner (`tests.support.graph.plan_turns.plan_nodes`) and the orchestrator on
its real tools over a scripted Gemini client, on Postgres
(`testkit.harness.turn_driver.TurnDriver`).
"""

from __future__ import annotations

import dataclasses
import json
import re
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest
from analysis_mcp.digest.rank import render_rank_digest
from analysis_mcp.digest.shared import DigestLists, listing
from analysis_mcp.errors.refusal import ToolRefusal as AnalysisRefusal
from analysis_mcp.summary.checks import result_facts
from analysis_mcp.summary.models import EntityRank, RankFacts
from common.mcp.meta_keys import DIGEST_LISTS_META_KEY
from harness.agents.host import surface as surface_module
from harness.agents.host.events import StepProgress
from harness.agents.host.surface import digest_lists_meta
from harness.cards.plan_card.display import card_rows
from harness.cards.plan_card.sentence_tables import DECLINE_REASONS, decline_reason
from harness.cards.plan_card.sentences import failure_cause, failure_sentence
from harness.cards.records.plan import PlanAsk, PlanRecord
from harness.graph.nodes import plan_done as plan_done_module
from harness.graph.nodes.approve import APPROVE_MESSAGE
from harness.graph.nodes.plan_done import (
    HandBack,
    StepSummary,
    StoppedStep,
    _ask_status,
    _ending_stop,
    _partial_result,
    _retry_note,
    _stop_causes,
    _stopped_asks,
)
from harness.pipeline.execution import classify as classify_module
from harness.pipeline.execution.ledger import (
    Attempt,
    InMemoryRunLedger,
    RunChange,
    RunRecord,
    RunStatus,
    idempotency_key,
)
from harness.pipeline.execution.outcomes import StepRecord
from harness.pipeline.surface.context import current_conversation_key, ledger_conversation_id
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.plan.model.asks import AskBreakdown
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import UnsupportedOperation
from harness.plan.state.plan_slots import ASKS_SLOT
from harness.tools.texts import ASK_AGAIN
from harness.turn.conversation.state import ConversationState
from harness.turn.events import NodeDone, Paused
from harness.turn.ledger import StudioRunLedger
from harness.turn.loop import Outcome, run_segment
from harness.turn.segment import SegmentLost
from harness.turn.slots.keys import (
    ORCHESTRATOR_BRIEF_KEY,
    ORCHESTRATOR_CALLS_KEY,
    ORCHESTRATOR_FRAMES_KEY,
    ORCHESTRATOR_PLAN_RECORDS_KEY,
    ORCHESTRATOR_RETRY_NOTE_KEY,
    ORCHESTRATOR_UNAVAILABLE_KEY,
)
from harness.turn.store import TurnStatus
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.chart_limits import LIMITS, admit
from testkit.harness.scripted import ScriptedPlannerModel, ScriptedSurface
from testkit.harness.scripted_genai import reply, text_part
from testkit.harness.scripted_tools import ask_user_call, plan_call, scripted_orchestrator
from testkit.harness.turn_driver import (
    CONVERSATION,
    PRINCIPAL,
    ScriptedModels,
    TurnDriver,
    scripted_models,
)

from ..support.graph.graph_turns import agent_read, opening_graph, visited
from ..support.graph.plan_path import (
    SCRIPTED_SPEC,
    AskingPlanner,
    RefusingGetDataSurface,
    describes,
)
from ..support.graph.plan_turns import approve_answer, approve_turn, plan_nodes

_BRIEF = "Kenya's debt service since 2015"
_QUESTION = "Kenya's debt service?"


async def refuses_to_describe(*, tool: str, args: dict[str, Any], on_progress: Any = None) -> Any:
    """An executor refusing to describe any frame, for good."""
    assert tool == "describe_frame", tool
    return {
        "outcome": "refusal",
        "refusal": {"code": "capability_unavailable", "retry_mode": "do_not_retry"},
    }


class _BreakdownRefusingSurface(ScriptedSurface):
    """`ScriptedSurface` whose `get_data` refuses the breakdown it was asked for,
    as apis refuses a code system it cannot read."""

    async def call_tool(self, **kwargs: Any) -> ToolCallResult:
        if kwargs["op"] != "get_data":
            return await super().call_tool(**kwargs)
        return ToolCallResult(
            is_error=True,
            structured_content={
                "code": "capability_unavailable",
                "retry_mode": "do_not_retry",
                "message": "this source cannot be broken down by that code system",
                "fix": {"pointer": "/breakdown/code_system"},
            },
            text="refused",
        )


class _EarlyMints:
    """Records each card offered for early retrieval and each withdrawal."""

    def __init__(self) -> None:
        self.offered: list[str] = []
        self.withdrawn = 0

    def offer(self, plan: Plan) -> None:
        self.offered.append(plan.model_dump_json())

    def withdraw(self) -> None:
        self.withdrawn += 1


def _driver(
    engine: AsyncEngine,
    models: ScriptedModels,
    *,
    planner: ScriptedPlannerModel | None = None,
    tool_surface: Any = None,
    executor: Any = describes,
    run_ledger: Any = None,
    early_mints: Any = None,
) -> TurnDriver:
    """One instance running the plan path over `models`, the plan run against
    `tool_surface` (a `ScriptedSurface` by default)."""
    nodes = plan_nodes(
        scripted_orchestrator(),
        models,
        run_ledger=run_ledger if run_ledger is not None else InMemoryRunLedger(),
        tool_surface=tool_surface if tool_surface is not None else ScriptedSurface(),
        executor=executor,
        planner=planner,
        early_mints=early_mints,
    )
    return TurnDriver(engine, graph=opening_graph(nodes))


def _planned(*after_plan: str, brief: str = _BRIEF, asks: tuple[str, ...] = ()) -> ScriptedModels:
    """The agent hands `brief` and `asks` to the planner and reads the plan's
    hand-back with each of `after_plan` in turn."""
    return scripted_models(
        orchestrator=[
            reply(plan_call(brief, *asks)),
            *(reply(text_part(text)) for text in after_plan),
        ]
    )


async def _take_over(driver: TurnDriver, *, emit: Any = None) -> Any:
    """Claim the conversation's lease on `driver`'s instance and run the turn
    from where its cursor stands, as a later segment carries a running turn
    on."""
    await driver.studio.load(PRINCIPAL, CONVERSATION)
    segment_id = driver.studio.claim_segment(PRINCIPAL, CONVERSATION)
    await driver.studio.save(PRINCIPAL, CONVERSATION)
    try:
        return await run_segment(
            driver.turns,
            driver.studio,
            await driver.open_cursor(),
            principal=PRINCIPAL,
            conversation_id=CONVERSATION,
            segment_id=segment_id,
            graph=driver.graph,
            emit=emit or (lambda event: None),
        )
    finally:
        await driver.studio.drop_lease(PRINCIPAL, CONVERSATION, segment_id)


def _hand_back_body(models: ScriptedModels) -> dict[str, Any]:
    """The structured fields of the plan's hand-back in the agent's latest request."""
    read = agent_read(models.orchestrator.requests[-1])
    fields = (json.loads(line) for line in read.split("\n") if line.startswith("{"))
    return next(body for body in fields if "frames" in body)


async def test_the_plan_card_pauses_the_turn_and_another_instance_runs_the_approved_plan(
    pg_engine: AsyncEngine,
) -> None:
    """`approve` pauses on the card the planner drafted, under kind
    `approve`; the answer on another instance resumes `approve`, which
    approves the revision it names, and `execute` and `plan_done` hand the
    run's frames back to the agent."""
    models = _planned("Charted.")
    first, second = _driver(pg_engine, models), _driver(pg_engine, models)

    paused = await first.turn(_QUESTION)

    card = paused.pause
    assert (card.kind, card.message) == ("approve", APPROVE_MESSAGE)
    assert visited(paused.events) == ["seed", "orchestrate", "plan_start", "planner"]
    assert paused.cursor.node == "approve"
    drafted = Plan.model_validate_json(paused.cursor.state["plan"])
    assert drafted.status is PlanStatus.PENDING_APPROVAL
    assert card.payload["revision"] == paused.events[-2].output["revision"]

    ran = await second.answer(approve_answer(card.payload["revision"]), to=card)

    assert ran.outcome is Outcome.DONE
    assert visited(ran.events) == ["approve", "execute", "plan_done", "orchestrate"]
    approved = ran.events[0]
    assert isinstance(approved, NodeDone) and approved.label == "approved"
    progress = [event for event in ran.events if isinstance(event, StepProgress)]
    assert progress and {event.step_id for event in progress} <= {
        step.id for step in drafted.workflow.steps
    }  # type: ignore[union-attr]
    body = _hand_back_body(models)
    assert body["frames"] and set(ran.cursor.state[ORCHESTRATOR_FRAMES_KEY]) == {
        frame["frame"] for frame in body["frames"]
    }
    assert body["step_summaries"]
    assert Plan.model_validate_json(ran.cursor.state["plan"]).status is PlanStatus.COMPLETED
    answers = [record for record in await second.records(ran.cursor) if record.kind == "answer"]
    assert [record.body["interrupt_id"] for record in answers] == [card.interrupt_id]


@pytest.mark.parametrize(
    "answer",
    [
        {"approved": "another revision", "at": datetime.now(UTC).isoformat()},
        {"approved": None},
        {"approved": "<revision>", "at": "2026-11-18T10:00:00"},
    ],
    ids=["another_revision", "no_approval", "no_offset"],
)
async def test_an_answer_that_approves_nothing_amends_and_runs_nothing(
    pg_engine: AsyncEngine, answer: dict[str, Any]
) -> None:
    """An answer naming another revision, or approving with no
    timezone-aware time, routes `amend` back to the planner, which offers a
    new card, and nothing runs."""
    surface = ScriptedSurface()
    called: list[str] = []
    original = surface.call_tool

    async def counting(**kwargs: Any) -> Any:
        called.append(kwargs["op"])
        return await original(**kwargs)

    surface.call_tool = counting  # type: ignore[method-assign]
    driver = _driver(pg_engine, _planned(), tool_surface=surface)
    card = (await driver.turn(_QUESTION)).pause
    if answer.get("approved") == "<revision>":
        answer = {**answer, "approved": card.payload["revision"]}

    again = await driver.answer(answer, to=card)

    assert again.outcome is Outcome.PAUSED
    assert visited(again.events) == ["approve", "planner"]
    amended = again.events[0]
    assert isinstance(amended, NodeDone) and amended.label == "amend"
    assert amended.output["answer"] == answer
    assert Plan.model_validate(amended.output["plan"]).status is PlanStatus.PENDING_APPROVAL
    assert again.pause.kind == "approve" and again.pause.round == card.round + 1
    assert called == []


async def test_a_card_is_offered_for_early_retrieval_once_its_pause_commits(
    pg_engine: AsyncEngine,
) -> None:
    """The card is offered once its pause is stored, the answer offers
    nothing, and approving withdraws the card's calls still waiting."""
    mints = _EarlyMints()
    driver = _driver(pg_engine, _planned("Charted."), early_mints=mints)

    paused = await driver.turn(_QUESTION)

    assert mints.offered == [paused.cursor.state["plan"]]
    assert mints.withdrawn == 0

    await driver.answer(approve_answer(paused.pause.payload["revision"]), to=paused.pause)

    assert len(mints.offered) == 1
    assert mints.withdrawn == 1


async def test_a_death_before_the_card_pause_commits_offers_the_card_once_on_the_rerun(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The instance that drafted the card loses its lease at the pause's
    write, as a death there does: it offered nothing. The instance that takes
    the turn over runs `approve` again from its start and offers the card
    once, after its own pause commits."""
    dying, taking_over = _EarlyMints(), _EarlyMints()
    first = _driver(pg_engine, _planned(), early_mints=dying)
    second = _driver(pg_engine, _planned(), early_mints=taking_over)

    async def lost(*args: Any, **kwargs: Any) -> Any:
        raise SegmentLost("the lease was taken at the pause's write")

    monkeypatch.setattr(first.turns, "pause", lost)
    died = await first.turn(_QUESTION)

    assert died.outcome is Outcome.LOST
    assert dying.offered == []
    running = await first.open_cursor()
    assert (running.status, running.node) == (TurnStatus.RUNNING, "approve")

    events: list[Any] = []
    segment = await _take_over(second, emit=events.append)

    assert segment.outcome is Outcome.PAUSED
    assert isinstance(events[-1], Paused) and events[-1].kind == "approve"
    assert taking_over.offered == [segment.cursor.state["plan"]]


async def test_the_approved_plans_run_is_kept_in_the_conversations_ledger_under_the_turns_lease(
    pg_engine: AsyncEngine,
) -> None:
    """`execute` admits the run to the stored run ledger, fenced on the
    lease the turn's segment holds, under a key naming the conversation."""
    models = _planned("Charted.")
    driver = _driver(pg_engine, models)
    ledger = StudioRunLedger(driver.studio)
    driver.graph = _driver(pg_engine, models, run_ledger=ledger).graph
    token = current_conversation_key.set((PRINCIPAL, CONVERSATION))
    try:
        card = (await driver.turn(_QUESTION)).pause
        ran = await driver.answer(approve_answer(card.payload["revision"]), to=card)
        run = await ledger.get(_hand_back_body(models)["run"]["run_id"])
    finally:
        current_conversation_key.reset(token)

    assert ran.outcome is Outcome.DONE
    assert run is not None and run.status is RunStatus.COMPLETED
    assert run.idempotency_key == idempotency_key(
        caller=PRINCIPAL,
        conversation_id=ledger_conversation_id(PRINCIPAL, CONVERSATION),
        task=f"plan:{card.payload['revision']}",
    )
    assert ledger_conversation_id(PRINCIPAL, CONVERSATION) == f"{PRINCIPAL}/{CONVERSATION}"


class _ProcessDiedError(BaseException):
    """The process running the turn stopped here: nothing handles it, as
    nothing handles a process dying."""


class _DiesAtItsFirstAttempt(InMemoryRunLedger):
    """An in-memory run ledger whose process dies at the first attempt of a
    step while `dying`, losing that write and every one after it."""

    def __init__(self) -> None:
        super().__init__()
        self.dying = True
        self.dead = False

    async def record(self, run_id: str, change: RunChange) -> RunRecord:
        if self.dying and (self.dead or isinstance(change, Attempt)):
            self.dead = True
            raise _ProcessDiedError
        return await super().record(run_id, change)


async def test_a_rerun_of_execute_after_a_death_carries_the_same_run_on(
    pg_engine: AsyncEngine,
) -> None:
    """The process dies inside `execute` with the run admitted and left
    running. The turn stays at `execute`; the instance that takes it over
    runs the node again, and the run ledger's key gives it the same run,
    which it completes."""
    ledger = _DiesAtItsFirstAttempt()
    models = _planned("Charted.")
    first, second = (
        _driver(pg_engine, models, run_ledger=ledger),
        _driver(pg_engine, models, run_ledger=ledger),
    )
    card = (await first.turn(_QUESTION)).pause

    with pytest.raises(_ProcessDiedError):
        await first.answer(approve_answer(card.payload["revision"]), to=card)

    cut = await first.open_cursor()
    assert (cut.status, cut.node) == (TurnStatus.RUNNING, "execute")
    (left,) = await ledger.unfinished()
    assert left.status is RunStatus.RUNNING

    ledger.dying = False
    segment = await _take_over(second)

    assert segment.outcome is Outcome.DONE
    assert _hand_back_body(models)["run"]["run_id"] == left.run_id
    finished = await ledger.get(left.run_id)
    assert finished is not None and finished.status is RunStatus.COMPLETED
    assert await ledger.unfinished() == ()


@pytest.mark.parametrize("describes_frames", [True, False], ids=["True", "False"])
async def test_the_hand_back_reports_each_ask_with_its_output_status_or_decline(
    describes_frames: bool, pg_engine: AsyncEngine
) -> None:
    models = _planned(
        "Answered.",
        brief="Kenya's debt service since 2015, ranked against East Africa",
        asks=("Kenya's debt service each year", "a ranking of East African countries"),
    )
    driver = _driver(
        pg_engine,
        models,
        planner=AskingPlanner(),
        executor=describes if describes_frames else refuses_to_describe,
    )

    ran = await approve_turn(driver, _QUESTION)

    body = _hand_back_body(models)
    workflow = Plan.model_validate_json(ran.cursor.state["plan"]).workflow
    assert workflow is not None
    (final_step,) = workflow.terminal_steps
    output = (
        {"step": final_step, "status": "data", "frame": body["frames"][0]["frame"]}
        if describes_frames
        else {
            "step": final_step,
            "status": "not_chartable",
            "reason": body["frames_not_chartable"][0]["reason"],
        }
    )
    assert body["asks"] == [
        {"ask": "Kenya's debt service each year", "answered_by": [output]},
        {
            "ask": "a ranking of East African countries",
            "declined": DECLINE_REASONS[UnsupportedOperation.UNSUPPORTED_ASK],
        },
    ]


async def test_a_breakdown_refused_at_run_time_hands_back_a_failed_step_and_ask(
    pg_engine: AsyncEngine,
) -> None:
    models = _planned("It could not be computed.", asks=("Kenya's debt service",))
    driver = _driver(
        pg_engine, models, planner=AskingPlanner(), tool_surface=_BreakdownRefusingSurface()
    )

    ran = await approve_turn(driver, _QUESTION)

    body = _hand_back_body(models)
    assert body["failed_step"]["step_id"] == "retrieve"
    assert body["failed_step"]["code"] == "capability_unavailable"
    # The ask's output reads the refused retrieval, so it failed with it.
    failed = {"status": "failed", "failed_at": "retrieve", "code": "capability_unavailable"}
    assert body["asks"] == [
        {"ask": "Kenya's debt service", "answered_by": [{"step": "totals", **failed}]}
    ]
    # An output the failed step does not feed, and that never ran, was not run.
    stopped = _stop_causes(Plan.model_validate_json(ran.cursor.state["plan"]), "totals")
    assert stopped == {"totals": "totals"}
    upstream = PlanAsk(ask="the debt service series", outputs=("retrieve",))
    stops = {"totals": StoppedStep("totals", {"step_id": "totals"})}
    assert _ask_status(upstream, {}, stops)["answered_by"] == [
        {"step": "retrieve", "status": "not_run"}
    ]


@pytest.mark.parametrize(
    ("code", "given_back"),
    [
        ("capability_unavailable", False),
        ("member_not_resolvable", True),
        ("derived_dataset_unavailable", True),
        ("place_levels_mixed", False),
        ("internal_error", False),
    ],
)
async def test_a_stopped_plan_gives_the_plan_call_back_only_for_a_failure_a_brief_avoids(
    code: str, given_back: bool, pg_engine: AsyncEngine
) -> None:
    """A capability the platform lacks fails any brief and any fetch of the
    step's data, so the plan call is not given back and the step's spec_id
    is refused to `fetch`. A fault of the system fails any brief too. Only a
    failure another source or spec avoids gives the plan call back, and any
    other ends the turn on the user's sentence for it."""
    models = _planned("That part is unavailable.")
    driver = _driver(pg_engine, models, tool_surface=RefusingGetDataSurface(code))

    ran = await approve_turn(driver, _QUESTION)

    body = _hand_back_body(models)
    assert body["failed_step"]["code"] == code
    state = ran.cursor.state
    assert bool(state[ORCHESTRATOR_CALLS_KEY].get("plan_given_back")) is given_back
    assert bool(state.get(ORCHESTRATOR_RETRY_NOTE_KEY)) is given_back
    missing = code == "capability_unavailable"
    assert (SCRIPTED_SPEC in (state.get(ORCHESTRATOR_UNAVAILABLE_KEY) or {})) is missing
    after_plan = agent_read(models.orchestrator.requests[-1])
    assert (failure_sentence(code) in after_plan) is not given_back


async def test_a_system_fault_ends_the_turn_worded_as_the_systems_fault(
    pg_engine: AsyncEngine,
) -> None:
    """A code the compiler should have ruled out reaches the user as the
    system's fault, whatever its own class says, and offers no second plan."""
    models = _planned("It could not be computed.")
    advice = "Ask about one sector."
    surface = RefusingGetDataSurface("operation_uncovered", {"remedy": advice})
    driver = _driver(pg_engine, models, tool_surface=surface)

    ran = await approve_turn(driver, _QUESTION)

    assert ran.outcome is Outcome.DONE
    assert not ran.cursor.state[ORCHESTRATOR_CALLS_KEY].get("plan_given_back")
    after_plan = agent_read(models.orchestrator.requests[-1])
    assert failure_sentence("internal_error") in after_plan
    assert failure_sentence("operation_uncovered") not in after_plan
    # The tool's remedy is for a question at fault, and none is.
    assert advice not in after_plan


@pytest.mark.parametrize(
    ("code", "fix"),
    [
        ("member_not_resolvable", {}),
        # The user is told data-mcp's remedy only once no new plan is left.
        ("member_not_resolvable", {"remedy": "Ask about one sector."}),
        # Another facet, or an average in place of a sum of rates, is a plan the model can draft.
        ("composed_unit_sum_unsupported", {}),
        ("facet_not_available", {}),
    ],
)
async def test_an_avoidable_failure_offers_one_new_plan_whose_card_names_the_failed_step(
    code: str, fix: dict[str, Any], pg_engine: AsyncEngine
) -> None:
    """The plan given back drafts a new card that says which step the
    approved plan stopped at and what happened there, the cause the
    refusal's code and `fix` word, with the new plan as the way past it. Its
    run stopping the same way ends the turn on the user's whole sentence,
    with no third card."""
    models = scripted_models(
        orchestrator=[
            reply(plan_call(_BRIEF)),
            reply(plan_call(f"{_BRIEF}, from another source")),
            reply(text_part("It could not be computed.")),
        ]
    )
    surface = RefusingGetDataSurface(code, fix)
    driver = _driver(pg_engine, models, tool_surface=surface)
    sentence = failure_sentence(code, surface.retry_mode, fix)

    second = await approve_turn(driver, _QUESTION)

    card = second.pause
    assert card.kind == "approve"
    plan = Plan.model_validate_json(second.cursor.state["plan"])
    (failed,) = (row for row in card_rows(plan) if row["id"] == "retrieve")
    note = card.payload["refusal_note"]
    assert f"“{failed['label']}”" in note
    assert failure_cause(code, fix) in note
    assert sentence not in note
    assert second.cursor.state[ORCHESTRATOR_CALLS_KEY].get("plan_given_back")
    assert second.cursor.state.get(ORCHESTRATOR_RETRY_NOTE_KEY) is None

    ended = await driver.answer(approve_answer(card.payload["revision"]), to=card)

    assert ended.outcome is Outcome.DONE
    # The second stop leaves no note, since the turn's one new plan is spent.
    assert ended.cursor.state.get(ORCHESTRATOR_RETRY_NOTE_KEY) is None
    first, last = (agent_read(request) for request in models.orchestrator.requests[1:])
    if "remedy" in fix:
        # The plan given back is the way past it, so the hand-back states no remedy.
        assert fix["remedy"] not in first
        assert failure_cause(code, fix) in last
        assert fix["remedy"] in last
    else:
        assert sentence in last


@pytest.mark.parametrize(
    ("code", "fix"),
    [
        # Narrowing the topic is the user's call. The words name the ceiling
        # the refusal's `fix` names, and data-mcp's remedy gives the advice.
        (
            "over_ceiling",
            {"ceiling_kind": "member_cardinality", "remedy": "Ask about one sector."},
        ),
        ("place_levels_mixed", {}),
    ],
)
async def test_an_unavoidable_failure_ends_the_turn_on_its_sentence_with_no_second_card(
    code: str, fix: dict[str, Any], pg_engine: AsyncEngine
) -> None:
    """The agent's second plan call is refused for its budget, so the turn
    ends without another card, and the hand-back carries the user's
    sentence for the failure, or only its cause where a remedy gives the
    advice."""
    models = scripted_models(
        orchestrator=[
            reply(plan_call(_BRIEF)),
            reply(plan_call(f"{_BRIEF}, narrower")),
            reply(text_part("It could not be computed.")),
        ]
    )
    surface = RefusingGetDataSurface(code, fix)
    driver = _driver(pg_engine, models, tool_surface=surface)

    ran = await approve_turn(driver, _QUESTION)

    assert ran.outcome is Outcome.DONE
    assert not ran.cursor.state[ORCHESTRATOR_CALLS_KEY].get("plan_given_back")
    after_plan = agent_read(models.orchestrator.requests[-1])
    sentence = failure_sentence(code, surface.retry_mode, fix)
    if "remedy" in fix:
        assert failure_cause(code, fix) in after_plan
        assert sentence not in after_plan
    else:
        assert sentence in after_plan


# analysis-mcp's refusal of a donor pool whose party kind column mixes typed
# and untyped cells, as a deployed rank step met it: its message names the
# frame's column and the filter that keeps the parties.
_MIXED_KINDS = AnalysisRefusal.place_levels_mixed(
    column="financingProvider_party_kind", types=["party", "untyped"]
)


class _MixedKindsSurface(ScriptedSurface):
    """`ScriptedSurface` whose `get_data` refuses as `_MIXED_KINDS` does."""

    async def call_tool(self, *, op: Any, arguments: Any, on_progress: Any = None) -> Any:
        if op != "get_data":
            return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        refusal = {
            "code": _MIXED_KINDS.code.value,
            "retry_mode": _MIXED_KINDS.retry_mode.value,
            "fix": _MIXED_KINDS.fix,
            "message": _MIXED_KINDS.message,
        }
        return ToolCallResult(is_error=True, structured_content=refusal, text=_MIXED_KINDS.message)


@pytest.mark.parametrize(
    ("surface", "cause"),
    [
        pytest.param(_MixedKindsSurface(), failure_cause("internal_error"), id="system-fault"),
        pytest.param(
            RefusingGetDataSurface("member_not_resolvable"),
            failure_cause("member_not_resolvable"),
            id="given-back",
        ),
    ],
)
async def test_a_stopped_plan_hands_the_agent_the_users_words_for_the_stop(
    surface: ScriptedSurface, cause: str, pg_engine: AsyncEngine
) -> None:
    """The agent reads a stop as the user reads its cause, so a tool's own
    message, written for a caller that can retry the call, never reaches the
    plan path to be copied into a brief or an ask."""
    models = _planned("It could not be computed.")
    driver = _driver(pg_engine, models, tool_surface=surface)

    await approve_turn(driver, _QUESTION)

    body = _hand_back_body(models)
    assert body["failed_step"]["message"] == cause
    after_plan = agent_read(models.orchestrator.requests[-1])
    assert "financingProvider_party_kind" not in after_plan
    assert "this deployment cannot serve the request" not in after_plan


_ASK = "Kenya's top donor in each year"
_TOOL_WORDS = f"{_ASK}, keeping financingProvider_party_kind party alone"


async def test_a_plan_call_given_back_keeps_the_stopped_plans_asks(
    pg_engine: AsyncEngine,
) -> None:
    """The plan call given back after a stop may change its brief only: the
    new plan holds the stopped plan's asks, whatever asks the call sends, so
    the card titles the user's outputs in the words they were asked in."""
    models = scripted_models(
        orchestrator=[
            reply(plan_call(_BRIEF, _ASK)),
            reply(plan_call(f"{_BRIEF}, from another source", _TOOL_WORDS, "a second output")),
            reply(text_part("It could not be computed.")),
        ]
    )
    driver = _driver(
        pg_engine, models, tool_surface=RefusingGetDataSurface("member_not_resolvable")
    )

    second = await approve_turn(driver, _QUESTION)

    assert second.pause.kind == "approve"
    state = second.cursor.state
    assert state[ORCHESTRATOR_BRIEF_KEY] == f"{_BRIEF}, from another source"
    assert ASKS_SLOT.read(state) == (_ASK,)


@pytest.mark.parametrize(
    ("answer", "planned"),
    [
        ({"answers": {"q1": {"kind": "option", "spec_id": "o2"}}}, True),
        ({"answers": {"q1": {"kind": "text", "text": "the later years"}}}, True),
        ({"answers": {"q1": {"kind": "skipped"}}}, True),
        ({"skip": True}, False),
    ],
    ids=["option", "text", "left-to-the-agent", "dismissed"],
)
async def test_an_answer_to_the_agents_question_gives_the_plan_call_back(
    pg_engine: AsyncEngine, answer: dict[str, Any], planned: bool
) -> None:
    """A turn that has spent its plan call, and the one given back after a stop, asks
    the user to choose. What they settle on can be planned, by an option, their words or
    leaving it to the agent, and dismissing the question settles nothing."""
    models = scripted_models(
        orchestrator=[
            reply(plan_call(_BRIEF, _ASK)),
            reply(plan_call(f"{_BRIEF}, from another source", _ASK)),
            reply(ask_user_call("Which years?", "2018 to 2022", "2015 to 2022")),
            reply(plan_call(f"{_BRIEF}, 2015 to 2022", _ASK)),
            reply(text_part("Ask again for 2015 to 2022.")),
        ]
    )
    driver = _driver(
        pg_engine, models, tool_surface=RefusingGetDataSurface("member_not_resolvable")
    )
    second = await approve_turn(driver, _QUESTION)
    asked = await driver.answer(
        approve_answer((second.pause.payload or {})["revision"]), to=second.pause
    )
    assert asked.pause.kind == "ask"

    answered = await driver.answer(answer, to=asked.pause)

    if planned:
        assert answered.pause.kind == "approve"
    else:
        assert answered.outcome is Outcome.DONE
        refused = models.orchestrator.requests[-1].content_list[-1].parts[0].function_response
        assert refused is not None and refused.response is not None
        assert refused.response["code"] == "tool_budget_spent"
        assert ASK_AGAIN in refused.response["error"]


async def test_a_plan_call_after_the_user_answers_again_takes_its_own_asks(
    pg_engine: AsyncEngine,
) -> None:
    """The user's answer to a question asked after the plan call was given
    back can change what they ask for, so the next plan call's asks stand."""
    models = scripted_models(
        orchestrator=[
            reply(plan_call(_BRIEF, _ASK)),
            reply(ask_user_call("Which years?", "2018 to 2022", "2015 to 2022")),
            reply(plan_call(f"{_BRIEF}, 2015 to 2022", f"{_ASK} from 2015 to 2022")),
            reply(text_part("It could not be computed.")),
        ]
    )
    driver = _driver(
        pg_engine, models, tool_surface=RefusingGetDataSurface("member_not_resolvable")
    )

    asked = await approve_turn(driver, _QUESTION)
    assert asked.pause.kind == "ask"
    second = await driver.answer(
        {"answers": {"q1": {"kind": "option", "spec_id": "o2"}}}, to=asked.pause
    )

    assert second.pause.kind == "approve"
    assert ASKS_SLOT.read(second.cursor.state) == (f"{_ASK} from 2015 to 2022",)


def test_the_asks_kept_for_a_plan_given_back_leave_out_those_the_user_removed() -> None:
    """An ask the user's amendment removed stays removed on the plan given
    back, and each kept ask keeps its parties and years under its new number."""
    plan = cast(
        "Plan",
        SimpleNamespace(
            asks=("aid by donor", "a total", "aid by recipient"),
            dropped_asks=(1,),
            ask_breakdowns=(
                AskBreakdown(ask=0, by=("donor",)),
                AskBreakdown(ask=1, over=("donor",)),
                AskBreakdown(ask=2, by=("recipient",)),
            ),
            asks_across_years=(1, 2),
        ),
    )

    kept = _stopped_asks({}, plan)

    assert kept["asks"] == ["aid by donor", "aid by recipient"]
    assert [(entry["ask"], entry["by"]) for entry in kept["ask_breakdowns"]] == [
        (0, ["donor"]),
        (1, ["recipient"]),
    ]
    assert kept["asks_across_years"] == [1]


def test_a_retry_note_survives_a_card_it_cannot_draw_and_words_a_stop_at_no_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A note never fails the turn. A card that cannot be drawn names "a step",
    and a stop at no step says the plan could not run."""

    def undrawable(plan: Plan) -> list[dict[str, object]]:
        raise ValueError("no card")

    monkeypatch.setattr(plan_done_module.plan_display, "card_rows", undrawable)
    plan = cast("Plan", SimpleNamespace(translation=object(), workflow=object()))
    failed = {"step_id": "retrieve", "code": "facet_not_available", "wave_remedy": "replan"}
    cause = failure_cause("facet_not_available")

    assert _retry_note(plan, failed).startswith(f"The approved plan stopped at a step. {cause} ")
    assert _retry_note(plan, {**failed, "step_id": None}).startswith(
        f"The approved plan could not run. {cause} "
    )


async def test_a_plan_whose_frames_cannot_be_described_hands_back_the_reason_not_a_frame(
    pg_engine: AsyncEngine,
) -> None:
    models = _planned("Here is what the plan computed.")
    driver = _driver(pg_engine, models, executor=refuses_to_describe)

    await approve_turn(driver, _QUESTION)

    after_plan = agent_read(models.orchestrator.requests[-1])
    assert "its result cannot be drawn" in after_plan
    body = _hand_back_body(models)
    assert body["frames"] == []
    assert body["frames_not_chartable"] == [
        {"step": "aggregate", "reason": "this step's data view could not be prepared"}
    ]
    assert "capability_unavailable" not in after_plan


def test_an_ask_answered_in_part_hands_back_its_steps_and_the_part_not_computed() -> None:
    code = UnsupportedOperation.CALCULATION_OVER_COMBINED
    ask = PlanAsk(
        ask="bilateral, imputed and their total",
        outputs=("joined",),
        declined=code,
        not_computed="their total",
    )

    assert _ask_status(ask, {}, {}) == {
        "ask": "bilateral, imputed and their total",
        "answered_by": [{"step": "joined", "status": "not_run"}],
        "not_computed": {"part": "their total", "reason": DECLINE_REASONS[code]},
    }


@pytest.mark.parametrize("outputs", [(), ("joined",)], ids=["whole", "in-part"])
def test_a_decline_with_a_kept_reason_hands_that_reason_back(outputs: tuple[str, ...]) -> None:
    code = UnsupportedOperation.UNSUPPORTED_ASK
    ask = PlanAsk(ask="debt to exports", outputs=outputs, declined=code, not_computed="the ratio")

    status = _ask_status(ask, {}, {}, "timed_out")

    said = status["not_computed"]["reason"] if outputs else status["declined"]
    assert said == decline_reason(code, "timed_out") != DECLINE_REASONS[code]


def _ranking(entities: int, *, limit: int | None = None, label: str = "") -> RankFacts:
    """The facts of a rank over `entities` countries named `label` after their number,
    keeping `limit` of them when given."""
    ranks = tuple(
        EntityRank(
            entity_key=(("observationAbout", f"country/C{number:02d}{label}"),),
            value=80.0 - number,
            rank=number + 1,
            row_count=1,
            coverage_fraction=1.0,
            time_period="2023",
        )
        for number in range(entities)
    )
    full = {
        "resolved_unit": "dcid:Years",
        "warnings": [],
        "periods_in_window": ["2023"],
        "overall_coverage_fraction": 1.0,
        "entity_ranks": [rank.model_dump(mode="json") for rank in ranks],
        "per_period": False,
        "limit": limit,
    }
    result = result_facts({"verb": "rank", "parameters": {}, "result": full})
    assert isinstance(result, RankFacts)
    return result


def _studio_digest(result: RankFacts) -> str:
    """`result`'s digest as a Studio verb call asks for it (`digest_lists_meta`)."""
    with listing(DigestLists.of(digest_lists_meta()[DIGEST_LISTS_META_KEY])):
        return render_rank_digest(rank_by=("observationAbout",), result=result)


def _rows_of(digest: str) -> list[str]:
    return [line for line in digest.split("\n") if re.match(r"  \d+\. ", line)]


@pytest.mark.parametrize(
    ("entities", "limit", "label", "drawn", "whole"),
    [
        (12, None, "", 9, False),
        (70, 9, "", 9, True),
        (70, 10, "", 9, False),
        (70, 5, "", None, False),
        (70, 20, "x" * 150, 20, False),
    ],
    ids=["unlimited", "limited-a-card-draws", "past-the-card", "no-release", "past-the-chars"],
)
def test_a_studio_rank_digest_lists_its_rows_only_for_a_limited_ranking_a_card_draws(
    monkeypatch: pytest.MonkeyPatch,
    entities: int,
    limit: int | None,
    label: str,
    drawn: int | None,
    whole: bool,
) -> None:
    """Studio's verb calls ask each digest for its lists as counts. A ranking that ran
    with a limit keeps its rows when a card under the admitted release draws them all
    within the character bound; any other prints its heading as a sentence and no
    rows. With no release admitted no card is drawn, so no ranking keeps its rows."""
    if drawn is None:
        monkeypatch.setattr(surface_module, "held_limits", lambda: None)
    else:
        admit(monkeypatch, dataclasses.replace(LIMITS, series_per_component=drawn))

    digest = _studio_digest(_ranking(entities, limit=limit, label=label))

    assert len(_rows_of(digest)) == (limit if whole else 0)
    assert digest.splitlines()[0].endswith(":" if whole else ".")


# What one step summary may carry in a hand-back, and what a get_data summary may
# carry once its series lines are dropped.
_CAP = plan_done_module._HAND_BACK_CAP
_CEILING = plan_done_module._LISTED_HAND_BACK_CEILING


def _handed_back(
    digest: str,
    tool: str | None,
    ranked_before_limit: int | None = None,
    list_lines: tuple[tuple[int, int], ...] | None = None,
) -> str:
    """The text the orchestrator reads of one `tool` step's `digest` in the hand-back,
    its summary stored as JSON between the nodes, as `execute` hands it over."""
    stored = json.loads(
        json.dumps(StepSummary(digest, tool, None, ranked_before_limit, list_lines)._asdict())
    )
    summary = StepSummary.of(stored)
    return HandBack(refuses_to_describe, summaries=[summary]).listing({}, None)["step_summaries"][0]


@pytest.mark.parametrize(
    ("tool", "ranked_before_limit", "kept"),
    [
        ("rank", 70, plan_done_module._WHOLE_RANKING_CHARS),
        ("rank", None, _CAP),
        ("growth", 70, _CAP),
    ],
    ids=["limited-ranking", "unlimited-ranking", "other-step"],
)
def test_a_step_summary_is_handed_back_within_its_bound(
    tool: str, ranked_before_limit: int | None, kept: int
) -> None:
    """A limited ranking's digest, whose rows a card can draw, is handed back within the
    larger bound; every other digest within the hand-back cap."""
    digest = "x" * 5_000

    assert len(_handed_back(digest, tool, ranked_before_limit)) == kept


@pytest.mark.parametrize("blank", [False, True], ids=["rows", "rows-between-blanks"])
def test_a_digest_past_its_bound_keeps_whole_lines_and_counts_the_rest(blank: bool) -> None:
    """A digest stored with its lists whole reads as a partial list once cut, so the
    hand-back keeps whole lines and says how many lines with words it left out."""
    lines = [f"  Country {i}: US${i}.5 million" for i in range(100)]
    digest = ("\n\n" if blank else "\n").join(lines)

    handed = _handed_back(digest, "growth")

    assert len(handed) <= _CAP
    *kept, last = handed.splitlines()
    shown = [line for line in kept if line]
    assert shown == lines[: len(shown)]
    assert last == f"{100 - len(shown)} more lines are left out."


@pytest.mark.parametrize("rows", [3, 100], ids=["within-the-bound", "past-the-bound"])
@pytest.mark.parametrize("listed", [True, False], ids=["digest-lists-it", "digest-lacks-it"])
def test_a_steps_cautions_are_handed_back_whatever_its_digest_loses(
    rows: int, listed: bool
) -> None:
    """A digest gives its cautions after its list, where the bound cuts it. The hand-back
    takes them from the step's record and gives each once, before the digest."""
    cautions = [f"Caution {i}: {'some countries have no figures ' * 8}" for i in range(3)]
    first = "Growth of aid by country."
    block = ["", "warnings:", *(f"  - {each}" for each in cautions)] if listed else []
    lines = [first, "", *(f"  Country {i}: {i}.5%" for i in range(rows)), *block, "", "Cite as X"]
    record = StepRecord.model_validate(
        {
            "step_id": "s1",
            "tool": {"server": "analysis-mcp", "name": "growth"},
            "attempts": 1,
            "frame_ref": {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "1" * 32},
            "digest": "\n".join(lines),
            "warnings": [
                *({"code": "members_left_out", "severity": "warn", "message": m} for m in cautions),
                {"code": "retrieval_score_weak", "severity": "info", "message": "internal"},
            ],
        }
    )
    stored = StepSummary.of(json.loads(json.dumps(StepSummary.of_record(record)._asdict())))

    [handed] = HandBack(refuses_to_describe, summaries=[stored]).listing({}, None)["step_summaries"]

    assert [handed.count(caution) for caution in cautions] == [1, 1, 1]
    assert handed.count("warnings:") == 1
    assert "internal" not in handed
    rest = handed.replace("\n".join(["warnings:", *(f"  - {each}" for each in cautions)]), "")
    assert first in rest
    assert len(rest.strip()) <= _CAP
    assert ("left out." in rest) is (rows == 100)


def test_a_first_line_past_the_bound_is_cut_at_a_word_and_counts_the_rest() -> None:
    first = " ".join(f"word{i}" for i in range(300))

    handed = _handed_back(f"{first}\nsecond line\nthird line", "growth")

    assert len(handed) <= _CAP
    head, last = handed.splitlines()
    assert head.endswith("…")
    assert first.startswith(head.removesuffix("…"))
    assert last == "2 more lines are left out."


# A get_data digest of 1,565 characters as `data_mcp.get_data.version_path`
# renders one: lead, coverage, a run of series lines, then source, caveat and
# warnings. Its series lines are lines 4 to 13 (`_SERIES`).
_GET_DATA_LINES = [
    "The data on flows to country/KEN from 10 donors, 2015 to 2024, in US dollars, current prices.",
    "",
    "Coverage: 10 of 12 donors named report flows to Kenya in every year from 2015 to 2024.",
    "",
    *(
        f"Health grants, from donor {name}: first US${i + 10}.40 million (2015), last "
        f"US${i + 8}.80 million (2024), change -US${i}.60 million (-{i + 11}.0%)"
        for i, name in enumerate("ABCDEFGHIJ")
    ),
    "",
    "Source: OECD DAC2a (OECD DAC2a).",
    "",
    "Figures for 2024 are preliminary and may be revised.",
    "",
    "2 of 12 donors named report no flows to Kenya: Iceland and Malta.",
]
_SERIES = (4, 14)


@pytest.mark.parametrize(
    ("list_lines", "shown"),
    [
        ((_SERIES,), [*_GET_DATA_LINES[:4], "10 more lines are left out."]),
        (((4, 7), (7, 14)), [*_GET_DATA_LINES[:7], "7 more lines are left out."]),
        (((4, 8), (8, 14)), [*_GET_DATA_LINES[:4], "10 more lines are left out."]),
        (
            tuple((line, line + 1) for line in range(*_SERIES)),
            [*_GET_DATA_LINES[:7], "7 more lines are left out."],
        ),
    ],
    ids=["one-run", "last-run-dropped", "both-runs-dropped", "one-run-per-series"],
)
def test_a_get_data_digest_past_its_bound_drops_whole_series_runs_and_keeps_every_caveat(
    list_lines: tuple[tuple[int, int], ...], shown: list[str]
) -> None:
    """A get_data digest lists its series before its source, caveats and warnings, so
    keeping leading lines would drop them. The runs of series lines it declares go
    whole, the last run first, so no run is shown in part, the leading runs that fit
    stay, touching dropped runs share one count, and every other line is kept."""
    digest = "\n".join(_GET_DATA_LINES)
    assert len(digest) > _CAP

    handed = _handed_back(digest, "get_data", list_lines=list_lines)

    assert len(handed) <= _CAP
    assert handed.splitlines() == [*shown, *_GET_DATA_LINES[_SERIES[1] :]]


def test_a_get_data_digest_declaring_no_list_lines_keeps_its_leading_lines() -> None:
    """A digest stored without list lines keeps its leading lines that fit, then a count
    of the rest."""
    digest = "\n".join(_GET_DATA_LINES)

    handed = _handed_back(digest, "get_data", list_lines=None)

    assert len(handed) <= _CAP
    *kept, last = handed.splitlines()
    assert kept == _GET_DATA_LINES[: len(kept)]
    assert last.endswith("more lines are left out.")
    assert "Source: OECD DAC2a (OECD DAC2a)." not in kept


@pytest.mark.parametrize(
    ("list_lines", "counted", "warnings"),
    [((), None, 2), (((4, 9), (9, 14)), ["10 more lines are left out."], 12)],
    ids=["no-list-lines", "every-list-line-dropped"],
)
def test_a_digest_keeps_every_line_outside_its_list_lines_past_its_bound(
    list_lines: tuple[tuple[int, int], ...], counted: list[str] | None, warnings: int
) -> None:
    """Lines outside the declared list lines are kept even when the text then passes
    the bound, up to the ceiling: a digest that declares none whole, and one whose list
    lines are all dropped with one count in their place."""
    lines = [*_GET_DATA_LINES[:14], *(f"Warning {i}: " + "w" * 60 for i in range(warnings))]

    handed = _handed_back("\n".join(lines), "get_data", list_lines=list_lines)

    assert len(handed) > _CAP
    assert handed.splitlines() == (
        lines if counted is None else [*lines[:4], *counted, *lines[14:]]
    )


@pytest.mark.parametrize(
    ("series", "kept"),
    [(1, 1), (10, 4)],
    ids=["one-series-kept-whole", "leading-series-within-the-ceiling"],
)
def test_a_digest_whose_other_lines_pass_the_bound_drops_series_only_for_the_ceiling(
    series: int, kept: int
) -> None:
    """When the lines outside the list lines pass the bound alone, dropping a series
    brings the text no nearer it, so series drop, the last first, only as the ceiling
    needs."""
    listed = _GET_DATA_LINES[4 : 4 + series]
    other = [
        "",
        "Source: OECD DAC2a (OECD DAC2a).",
        *(f"Warning {i}: " + "w" * 79 for i in range(9)),
    ]
    lines = [*_GET_DATA_LINES[:4], *listed, *other]
    runs = tuple((line, line + 1) for line in range(4, 4 + series))

    handed = _handed_back("\n".join(lines), "get_data", list_lines=runs)

    assert len("\n".join([*_GET_DATA_LINES[:4], *other])) > _CAP
    assert len(handed) <= _CEILING
    left = [f"{series - kept} more lines are left out."] if kept < series else []
    assert handed.splitlines() == [*_GET_DATA_LINES[:4], *listed[:kept], *left, *other]


@pytest.mark.parametrize(
    ("list_lines", "head"),
    [
        ((_SERIES,), [*_GET_DATA_LINES[:4], "10 more lines are left out."]),
        ((), _GET_DATA_LINES[:14]),
    ],
    ids=["every-list-line-dropped", "no-list-lines"],
)
def test_a_digest_whose_other_lines_pass_the_ceiling_keeps_its_leading_lines(
    list_lines: tuple[tuple[int, int], ...], head: list[str]
) -> None:
    """Lines outside the list lines are kept only up to the ceiling. Past it, the
    leading lines that fit stay and a last line counts the rest."""
    warnings = [f"Warning {i}: " + "w" * 60 for i in range(30)]
    lines = [*_GET_DATA_LINES[:14], *warnings]

    handed = _handed_back("\n".join(lines), "get_data", list_lines=list_lines)

    assert len(handed) <= _CEILING
    *kept, last = handed.splitlines()
    assert kept[: len(head)] == head
    shown = kept[len(head) :]
    assert shown == warnings[: len(shown)]
    assert last == f"{len(warnings) - len(shown)} more lines are left out."


@pytest.mark.parametrize(
    ("status", "charted"), [({"status": "data"}, True), ({"status": "empty"}, False)]
)
def test_a_partial_result_offers_to_chart_only_frames_that_hold_series(
    status: dict[str, str], charted: bool
):
    asks = [{"ask": "the mean", "answered_by": [{"step": "totals", **status, "frame": "f1"}]}]

    text = _partial_result(asks, frames=True)

    assert ('can be charted: "the mean".' in text) is charted
    assert (
        'holds no series or cannot be drawn, as each step\'s status says: "the mean".' in text
    ) is not charted


@pytest.mark.parametrize(
    ("entry", "said"),
    [
        ({"status": "not_run"}, 'No reason is recorded for "the growth"'),
        ({"status": "failed", "failed_at": "growth"}, 'What stopped "the growth"'),
    ],
    ids=["not-published", "stopped"],
)
@pytest.mark.parametrize("in_part", [False, True])
def test_an_ask_not_computed_states_its_cause_or_that_none_is_recorded(
    entry: dict[str, str], said: str, in_part: bool
) -> None:
    held = [{"step": "debt", "status": "data", "frame": "f1"}] if in_part else []
    asks = [{"ask": "the growth", "answered_by": [*held, {"step": "growth", **entry}]}]
    stop = StoppedStep("growth", {"step_id": "growth", "code": "growth_gap_year"})

    text = _partial_result(asks, frames=in_part, stopped={"growth": stop})

    assert said in text
    assert ('Part of "the growth" was computed' in text) is in_part


@pytest.mark.parametrize(
    ("step_id", "code", "explained"),
    [
        ("growth", "surface_changed", True),
        (None, "service_unavailable", True),
        ("growth", "growth_gap_year", False),
    ],
    ids=["about-the-run", "at-no-step", "at-one-step"],
)
def test_a_stop_that_ended_the_run_explains_each_ask_it_kept_from_running(
    step_id: str | None, code: str, explained: bool
) -> None:
    asks = [
        {"ask": "the growth", "answered_by": [{"step": "growth", "status": "failed"}]},
        {"ask": "the total", "answered_by": [{"step": "total", "status": "not_run"}]},
    ]
    own = {"step_id": "growth", "code": "growth_gap_year"}
    stop = {"step_id": step_id, "code": code}

    text = _partial_result(
        asks,
        frames=False,
        stopped={"growth": StoppedStep("growth", own)},
        ended=_ending_stop([own, stop]),
    )

    assert ('No reason is recorded for "the total"' in text) is not explained


async def test_the_plan_hand_back_reaches_the_agent_with_its_fields_in_the_order_written(
    pg_engine: AsyncEngine,
) -> None:
    """The hand-back crosses the node boundary through the cursor, and the
    agent reads its fields in the order `plan_done` wrote them: the result,
    the frames, the step summaries, the totals, the run's standing, then the
    plan record. A store that reorders an object's keys would change the
    bytes of every later request."""
    models = _planned("Charted.")
    driver = _driver(pg_engine, models, run_ledger=InMemoryRunLedger())

    await approve_turn(driver, _QUESTION)

    (response,) = [
        part.function_response.response
        for content in models.orchestrator.requests[-1].content_list
        for part in content.parts or []
        if part.function_response is not None and part.function_response.name == "plan"
    ]
    assert list(response) == [
        "result",
        "frames",
        "step_summaries",
        "totals",
        "run",
        "plan_record",
    ]


async def test_an_approved_plan_runs_and_its_final_frames_come_back_to_the_agent(
    pg_engine: AsyncEngine,
) -> None:
    """The approved plan's frames come back to the agent as its `plan`
    call's result, registered under the ids it charts; the follow-up turn
    reads what the plan ran from the conversation digest the studio builds
    from the closed turn (`ConversationState.conversation_digest_state`)."""
    models = _planned("Charted.", "Uganda next.")
    driver = _driver(pg_engine, models)

    paused = await driver.turn(_QUESTION)
    card = paused.pause
    assert card.kind == "approve"
    revision = card.payload["revision"]
    ran = await driver.answer(approve_answer(revision), to=card)

    assert ran.outcome is Outcome.DONE
    (response,) = [
        part.function_response.response
        for content in models.orchestrator.requests[-1].content_list
        for part in content.parts or []
        if part.function_response is not None and part.function_response.name == "plan"
    ]
    assert response["result"] == "The approved plan ran. Chart its frames and answer."
    assert response["frames"] and all(f["frame"].startswith("f") for f in response["frames"])
    assert response["step_summaries"]
    assert response["plan_record"].startswith(f"Plan {revision[:12]} (approved)")
    assert set(ran.cursor.state[ORCHESTRATOR_FRAMES_KEY]) == {
        f["frame"] for f in response["frames"]
    }

    closed = ConversationState(conversation_id=CONVERSATION)
    closed.turn.user_message = _QUESTION
    closed.turn.plans = list(ran.cursor.state[ORCHESTRATOR_PLAN_RECORDS_KEY])
    closed.close_turn(final_text="Charted.")
    follow_up = await driver.turn(
        "And Uganda?",
        turn_index=2,
        inputs={"conversation_digest": json.dumps(closed.conversation_digest_state())},
    )

    assert follow_up.outcome is Outcome.DONE
    read = agent_read(models.orchestrator.requests[-1])
    (plan,) = closed.turn.plans
    assert PlanRecord.model_validate(plan).digest_line() in read
    assert "Charted." in read


class _UnusableGetDataSurface(ScriptedSurface):
    """`ScriptedSurface` whose `get_data` answers a result that states no frame."""

    async def call_tool(self, *, op: Any, arguments: Any, on_progress: Any = None) -> Any:
        if op != "get_data":
            return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        return ToolCallResult(is_error=False, structured_content={}, text="fetched")


class _RefusingReplanner(ScriptedPlannerModel):
    """`ScriptedPlannerModel` that drafts the first plan and refuses, not
    finally, to replan past the stop of its run."""

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("refusal") is not None:
            return {"refused": {"text": "No plan gets past that step.", "final": False}}
        return await super().__call__(**kwargs)


@pytest.mark.parametrize(
    ("surface", "told"),
    [
        # A method choice is the planner's to make, so another brief may make it.
        (RefusingGetDataSurface("entity_ambiguous", {"candidates": ["country/KEN"]}), None),
        # A result the run cannot use is the system's fault, which no brief avoids.
        (_UnusableGetDataSurface(), failure_sentence("internal_error")),
        # A service that did not answer is waited out, not planned around, and
        # told as its code tells it.
        (
            RefusingGetDataSurface("service_unavailable"),
            failure_sentence("service_unavailable", "retry_after_delay"),
        ),
    ],
    ids=["method-choice", "system-fault", "wait"],
)
async def test_a_planner_refusal_after_a_stop_gives_the_plan_back_only_when_a_new_plan_remedies_it(
    surface: ScriptedSurface,
    told: str | None,
    pg_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The run retries a service that did not answer with no backoff between.
    monkeypatch.setattr(classify_module, "BACKOFF_SECONDS", 0.0)
    models = _planned("It could not be computed.")
    driver = _driver(pg_engine, models, planner=_RefusingReplanner(), tool_surface=surface)

    ran = await approve_turn(driver, _QUESTION)

    assert ran.outcome is Outcome.DONE
    after_plan = agent_read(models.orchestrator.requests[-1])
    given_back = told is None
    assert bool(ran.cursor.state[ORCHESTRATOR_CALLS_KEY].get("plan_given_back")) is given_back
    assert bool(ran.cursor.state.get(ORCHESTRATOR_RETRY_NOTE_KEY)) is given_back
    if told is not None:
        assert told in after_plan
