"""Tests for `harness.agents.host.adapter`, the planner entry both planners share:
opening and ending an entry, asks, pauses and resumes, refusals and revisions.

Model-free. The served planner's adapter (`tests.support.agents.planner_host.served_planner`) runs
each entry, its model calls answered by a scripted google-genai client
(`testkit.harness.scripted_genai.ScriptedGenai`) in the served planner's reply shape: a `plan`
call (`tests.support.agents.planner_host.plan_call`), an ask (`ask_call`), a skill read, or words.
A plan that compiles comes from the recorded Malawi ranking task
(`evals/src/evals/planner_entry`), whose recording answers every tool the draft calls. What
admission and translation make of a model's draft is tested at the function
boundary: `propose_plan` called on the state an entry opened, as the served
planner calls it (`tests.support.agents.planner_tools`). Whether the real model plans well is the
eval sets' question (`evals/README.md`).

`PlannerAdapter` runs the planner in the `planner` node's task, over the turn's
state and transcript, so every entry runs on a `NodeCtx`.
`tests.support.agents.planner_host.PlannerHarness` runs one turn's `planner` node segment by
segment, as the turn loop would.
"""

from __future__ import annotations

import asyncio
import copy
import itertools
import json
import logging
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast, override

import pytest
from common.apis.errors import LiveApisError
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.definitions.writes import windowed_identity
from evals.planner_entry import entry as planner_entry
from evals.planner_entry import recordings, validate
from google.genai import types
from harness.agents.host import adapter as planner_adapter
from harness.agents.host import answers as answers_
from harness.agents.host import switch_outcome
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.host.decision_pick import decision_pick as card_pick
from harness.agents.planner import entry_ends as planner_run
from harness.agents.planner.call import elected_spec_ids
from harness.agents.planner.entry_ends import PlannerAdapterError
from harness.agents.planner.pydantic_run import PlannerAnswers
from harness.agents.planner.session import SessionCall
from harness.agents.planner.submit.alignment.pins import save_aligned_pin
from harness.agents.planner.submit.chain import scope_choice_decisions
from harness.agents.planner.tools import load_pending_ask
from harness.agents.planner.translate.repairs import permitted_repair
from harness.agents.planner.translate.tool import build_translate
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card.display import decision_option_id
from harness.cards.plan_card.sentence_tables import StopCode, referral_reason, refusal_sentence
from harness.cards.records.plan import RecordedIdentity
from harness.cards.records.text import SearchReading
from harness.graph.nodes import switch
from harness.graph.nodes.execute import _refusal_shape
from harness.graph.nodes.planning import plan_start
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.contracts import reading_facts
from harness.pipeline.evidence.check import check_evidence, errors
from harness.pipeline.evidence.entities import resolve_name
from harness.pipeline.execution.classify import ToolFailure
from harness.pipeline.execution.outcomes import RediscoveryNeeded, Refused
from harness.pipeline.results import ProblemCode
from harness.pipeline.surface.context import current_user_message
from harness.pipeline.surface.tool_surface import (
    FixtureSurface,
    ToolCallResult,
    ToolSurfaceUnavailableError,
)
from harness.pipeline.translation.discovery.deadline import current_cut_calls
from harness.pipeline.translation.mechanical import COMPILE_FAILURES_STATE_KEY
from harness.pipeline.translation.referral import ReferralKind
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import PlanStatus, ResolvedBy
from harness.plan.model.phrasing import CONSTANT_PRICES
from harness.plan.model.plan import DecisionPick, Plan, plan_revision
from harness.plan.model.requirements import (
    AggregateRequirement,
    AlignedInput,
    DatasetRequirement,
    Entity,
    GrowthRequirement,
    JoinRequirement,
    QuotientRequirement,
    RequirementSide,
    ShareOfRequirement,
    WholeOf,
    rolls_from_its_start,
)
from harness.plan.model.text import CUT_MARKER, MAX_QUESTION_CHARS
from harness.plan.search.alternatives import SETTLED_AXES_BLOCK_KEY, SWITCHED, DatasetWhole
from harness.plan.search.answer import spec_block_view
from harness.plan.search.scope_choices import option_axis
from harness.plan.state.held_plan import decision_pick, load_plan, save_plan
from harness.plan.state.plan_slots import (
    ALIGNED_PINS_STATE_KEY,
    ALIGNMENTS_SLOT,
    ALIGNMENTS_STATE_KEY,
    AMENDMENT_ENTRY_SLOT,
    ASKS_STATE_KEY,
    EDITED_PRICES_SLOT,
    FULL_HISTORIES_SLOT,
    MAX_PLAN_ROUNDS,
    OPTIONAL_DECLINES_STATE_KEY,
    PIN_SOURCES_SLOT,
    REFUSED_SPECS_STATE_KEY,
    TERMINAL_DECLINES_STATE_KEY,
    UNSUPPORTED_STATE_KEY,
    WINDOWED_PINS_STATE_KEY,
    AlignedPin,
    FullHistory,
    PinSource,
    RefusedSpec,
    current_discovery_time_left,
    current_earlier_blocks,
    current_recorded_identity,
    discovery_time_left,
    load_refused_specs,
    save_refused_specs,
    windowed_origins,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import held_sources
from harness.plan.terms.records import (
    GroupBy,
    Period,
    Reduction,
    RelativePeriod,
    RollingWindow,
    StatVarReading,
)
from harness.plan.terms.workflow import (
    BoundEntity,
    ResolvedEntity,
    ToolId,
)
from harness.plan.texts import ASK_USER_NAME, PLANNER_ASK
from harness.tools.search import _search_context
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.conversation.state import ConversationState
from harness.turn.node import NodeCtx
from harness.turn.price_gate import plan_prices
from harness.turn.slots.budgets import pending_action
from harness.turn.slots.keys import (
    ORCHESTRATOR_DEFINITIONS_KEY,
    ORCHESTRATOR_PENDING_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_SLOT,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPEC_WARNINGS_KEY,
    ORCHESTRATOR_SPECS_KEY,
)
from harness.turn.store import AgentRecord
from harness.wiring import handing_back_planner_failures
from testkit.harness.scripted_genai import (
    Reply,
    Request,
    ScriptedGenai,
    Step,
    call_part,
    held,
    reply,
    text_part,
)

from ...support.agents.basis_alignment import (
    HEALTH,
    TOTAL,
    TOTAL_GROSS,
    TOTAL_NET,
    US_2023,
    BasisCompiles,
    basis_block,
    derived_answer,
)
from ...support.agents.host_adapter import (
    sector_switched,
)
from ...support.agents.minimal_planner import (
    UNKNOWN_READ,
    _priced,
)
from ...support.agents.planner_entry import MALAWI, MALAWI_PROGRAM, MALAWI_SPEC
from ...support.agents.planner_host import (
    KEY,
    PlannerHarness,
    ask_call,
    in_node,
    node_ctx,
    pauses,
    plan_call,
    planner_answers,
    served_planner,
)
from ...support.agents.planner_tools import (
    GET_SKILL,
    PROPOSE_PLAN,
    call_planner_tool,
    planner_tools,
    serve_planner_tool,
)
from ...support.agents.route5_wholes import (
    WHOLE_ANSWER_META_KEY,
    compiled_answer,
    definition_of,
    described,
    held_part,
    route5_wholes,
    window_copy_id,
)
from ...support.agents.session_events import (
    model_response,
    one_answer,
    tool_answers,
    tool_call,
    user_answer,
)
from ...support.agents.translated_plan import _translated_plan
from ...support.cards.turn_records import (
    scoped_part,
    switchable_scope,
)
from ...support.pipeline.evidence_manifest import (
    _manifest,
    _series_stats,
    _stat,
    evidence_from_manifest,
)
from ...support.search_results import search_result_parts
from ...support.tools.orchestrator_tools import FRANCE_KENYA, described_block

SPEC = "spec_" + "a" * 32
SPEC_B = "spec_" + "b" * 32

# Gemini signs the first function call of a response it thought before.
SIGNED = b"scripted-signature"


def _contents(request: Request) -> list[types.Content]:
    """The contents of one request the planner's model received."""
    return request.content_list


def _answers(request: Any, tool: str) -> list[dict[str, Any]]:
    """The answers to `tool`'s calls the model was shown in `request`, in order."""
    return [
        part.function_response.response or {}
        for content in _contents(request)
        for part in content.parts or []
        if part.function_response is not None and part.function_response.name == tool
    ]


def _call_and_response_names(request: Any) -> list[str]:
    """`FC:<tool>` / `FR:<tool>` labels, in order, for every function call and
    function response part `request.contents` carries -- what tool-call
    history a generation actually saw, not just its text.
    """
    names: list[str] = []
    for content in _contents(request):
        for part in content.parts or []:
            if part.function_call is not None:
                names.append(f"FC:{part.function_call.name}")
            elif part.function_response is not None:
                names.append(f"FR:{part.function_response.name}")
    return names


# Call ids for `_calls`, unique across the module's scripts.
_CALL_IDS = itertools.count(1)


def _calls(*calls: tuple[str, Mapping[str, Any]]) -> Reply:
    """A reply of one function call per `(tool, args)` pair, each with a call id
    of its own and the first signed, as Gemini answers after thinking."""
    return reply(
        *(
            call_part(
                name,
                dict(args),
                id=f"call-{next(_CALL_IDS)}",
                signature=SIGNED if position == 0 else None,
            )
            for position, (name, args) in enumerate(calls)
        )
    )


def _says(text: str) -> Reply:
    """A reply of answer text, which ends a planner run."""
    return reply(text_part(text))


async def _run_adapter(adapter: PlannerAdapter, **kwargs: Any) -> dict[str, Any]:
    """One-shot `PlannerHarness.run`, for a test that only makes one call and
    does not need to inspect the state afterward."""
    output = await PlannerHarness().run(adapter, **kwargs)
    assert output is not None, "the adapter answered nothing: did the planner ask?"
    return output


class _ToolContext:
    """What a planner tool's function reads of the call it answers: the turn's
    `state` and transcript `records`, `run_ended`, where a call ending the run
    marks it, and the call's `function_call_id`."""

    def __init__(self, state: SessionState | Mapping[str, Any] | None = None) -> None:
        self.state: dict[str, Any] = dict(cast(Mapping[str, Any], state or {}))
        self.records: list[AgentRecord] = []
        self.run_ended = False
        self.function_call_id = "call-0"


def _entry(
    state: Mapping[str, Any] | None = None,
    *,
    prior_plan: Plan | None = None,
    amendment: str | None = None,
    refusal: dict[str, Any] | None = None,
    pick: DecisionPick | None = None,
) -> _ToolContext:
    """The context of a planner tool call in an entry the adapter opened on `state`:
    `prior_plan` on record and the entry readied as `open_entry` readies it, a first
    draft when no plan, refusal or amendment opens it."""
    ctx = _ToolContext(state)
    if prior_plan is not None:
        save_plan(ctx.state, prior_plan)
    answers_.open_entry(
        ctx.state,
        amending=bool(amendment),
        pick=pick,
        refusal=refusal,
        first_draft=prior_plan is None and refusal is None and amendment is None,
    )
    return ctx


async def _propose(
    ctx: _ToolContext,
    proposal: Mapping[str, Any],
    *,
    surface: Any = None,
    translate: Any = None,
) -> dict[str, Any]:
    """`propose_plan`'s answer to `proposal`, as the served planner sends one, on
    `ctx`, translated on `translate` (`build_translate` over `surface`, an empty
    fixture surface by default). The call and its answer join `ctx`'s records, as
    the planner host writes them."""
    surface = surface if surface is not None else FixtureSurface(schemas=[])
    tools = planner_tools(
        translate=translate if translate is not None else build_translate(surface=surface),
        surface=surface,
    )
    call_id = f"call-{next(_CALL_IDS)}"
    ctx.function_call_id = call_id
    ctx.records.append(model_response(tool_call(call_id, PROPOSE_PLAN, proposal)))
    answer = await serve_planner_tool(tools[PROPOSE_PLAN], args=dict(proposal), tool_context=ctx)
    ctx.records.append(tool_answers((call_id, PROPOSE_PLAN, answer)))
    return answer


class _LiveState(Mapping[str, Any]):
    """The state `harness`'s current run reads and writes, read at each lookup, as
    the run works on a copy of the turn's stored state (`PlannerHarness.run`)."""

    def __init__(self, harness: PlannerHarness) -> None:
        self._harness = harness

    def __getitem__(self, key: str) -> Any:
        return self._harness.live_state()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._harness.live_state())

    def __len__(self) -> int:
        return len(self._harness.live_state())


@dataclass
class _Malawi:
    """The recorded Malawi ranking task's planner entry: its turn's searches made,
    the served planner over the recording's tools, its model answering `scripted`."""

    question: str
    harness: PlannerHarness
    adapter: PlannerAdapter
    scripted: ScriptedGenai
    translation: Any

    async def run(self, **kwargs: Any) -> dict[str, Any] | None:
        """One entry, as `PlannerHarness.run` runs it, on the conversation's specs, with
        route 5 served from the recording's translation (`route5_wholes`) on the state
        the run reads and writes (`_LiveState`)."""
        state = await self.harness.state()
        conversation = ConversationState(conversation_id=KEY.conversation_id)
        conversation.turn.specs = dict(state.get(ORCHESTRATOR_SPECS_KEY) or {})
        identities = current_recorded_identity.set(conversation.recorded_identity)
        blocks = current_earlier_blocks.set(conversation.earlier_blocks)
        try:
            entry: dict[str, Any] = {"question": self.question, "readings": [], **kwargs}
            live = cast(SessionState, _LiveState(self.harness))
            async with route5_wholes(self.translation, live):
                return await self.harness.run(self.adapter, **entry)
        finally:
            current_earlier_blocks.reset(blocks)
            current_recorded_identity.reset(identities)


async def _malawi(*script: Step, translate: Any = None) -> _Malawi:
    """The Malawi task's entry, its model answering with `script`, its drafts
    translated on `translate`, the recording's own translation by default."""
    planner_entry.quiet_logs()
    task = next(task for task in recordings.load_every_task() if task.id == MALAWI)
    recording = recordings.load_recording(task.recording_id)
    state = await planner_entry.orchestrator_state(
        task, planner_entry.RecordedResolver(recording["searches"])
    )
    action = pending_action(state)
    state.pop(ORCHESTRATOR_PENDING_KEY, None)
    assert action is not None
    ctx = node_ctx(state=state, message=task.question)
    await plan_start.run(ctx, action.model_dump(mode="json"))
    surface = planner_entry.recorded_surface(recording, schemas=await validate.tool_schemas())
    translation = surface.translation
    scripted = ScriptedGenai(list(script))
    adapter = served_planner(
        scripted,
        surface=surface.tools,
        translate=translate
        or build_translate(
            surface=translation,
            resolve_entities=translation.resolve_entities,
            anchor_read=planner_entry.no_anchor_read,
            describe_nodes=translation.describe_nodes,
        ),
    )
    return _Malawi(task.question, PlannerHarness(ctx.state), adapter, scripted, translation)


async def _malawi_picked(*script: Step) -> tuple[_Malawi, Plan, DecisionPick]:
    """The Malawi task's first draft, priced as the user chose, and the user's pick of
    constant prices on its card; the model then answers with `script`."""
    malawi = await _malawi(reply(plan_call(MALAWI_PROGRAM)), *script)
    drafted = await malawi.run()
    assert drafted is not None
    plan = _priced(Plan.model_validate(drafted["plan"]))
    state = await malawi.harness.state()
    pick = card_pick(
        plan,
        choice_id=f"decision/user_prices_{MALAWI_SPEC}",
        option_id=decision_option_id(CONSTANT_PRICES),
        to_origin=windowed_origins(state),
        alignments=ALIGNMENTS_SLOT.read(state),
    )
    assert pick is not None
    return malawi, plan, pick


async def test_the_adapter_returns_a_plan_a_graph_node_can_validate() -> None:
    """A compiled draft ends the run with no further model call, on a plan the
    `planner` node validates (`harness.graph.nodes.planning`)."""
    malawi = await _malawi(reply(plan_call(MALAWI_PROGRAM)))

    drafted = await malawi.run()

    assert drafted is not None
    validated = Plan.model_validate(drafted["plan"])
    assert validated.status is PlanStatus.PENDING_APPROVAL
    assert drafted["summary"]["revision"] == plan_revision(validated)
    assert drafted["summary"]["version"] == validated.version
    assert len(malawi.scripted.requests) == 1


async def test_a_prior_plan_is_what_an_amendment_redrafts_from() -> None:
    """An amendment starts from the graph's own record, not whatever this adapter
    last left in the session: seeding `prior_plan` on every entry means the second
    entry's version-5 record, not the first entry's version-1 draft, is what the
    amendment builds on, though both entries share the session."""
    malawi = await _malawi(reply(plan_call(MALAWI_PROGRAM)), reply(plan_call(MALAWI_PROGRAM)))

    drafted = await malawi.run()
    assert drafted is not None
    left_behind = load_plan(await malawi.harness.state())
    assert left_behind is not None
    assert left_behind.version == 1

    seeded = Plan.model_validate(drafted["plan"]).model_copy(update={"version": 5})
    await malawi.run(prior_plan=seeded.model_dump(mode="json"), amendment="Rank them for 2024.")

    amended = load_plan(await malawi.harness.state())
    assert amended is not None
    assert amended.version == 6
    assert amended.previous_version == 5


async def test_a_model_that_stops_without_a_plan_ends_the_entry_on_plan_not_ready() -> None:
    """A run whose model answers in words, and again once nudged to call a tool,
    ends the entry at once, on a refusal another plan may still answer."""
    scripted = ScriptedGenai(
        [_says("Which years did you have in mind?"), _says("Which years did you have in mind?")]
    )

    output = await _run_adapter(served_planner(scripted), question="kenya debt", readings=[])

    assert output["refused"] == {
        "text": refusal_sentence({"code": StopCode.PLAN_NOT_READY}),
        "final": False,
        "code": StopCode.PLAN_NOT_READY,
    }
    assert len(scripted.requests) == 2


class _FailingSkillSurface(FixtureSurface):
    """A data-mcp surface whose every call raises an exception `get_skill`
    does not anticipate, the way a bug below a planner tool would."""

    async def call_tool(self, **kwargs: Any) -> ToolCallResult:
        del kwargs
        raise RuntimeError("http://internal.example/skills exploded")


async def test_a_planner_tool_that_raises_ends_the_entry_on_a_final_refusal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The run stops at the failed call and the orchestrator gets a final
    refusal, with the traceback logged at ERROR and nothing of the failure's
    text in the transcript."""
    scripted = ScriptedGenai([reply(call_part(GET_SKILL, {"skill_id": "aid"}))])
    adapter = served_planner(scripted, surface=_FailingSkillSurface(schemas=[]))
    harness = PlannerHarness()

    with caplog.at_level(logging.ERROR):
        output = await harness.run(
            cast(PlannerAdapter, handing_back_planner_failures(adapter)),
            question="kenya debt",
            readings=[],
        )

    assert output is not None
    assert output["refused"]["final"] is True
    assert output["refused"]["code"] == StopCode.PLANNER_TOOL_FAILED
    assert len(scripted.requests) == 1
    assert "internal.example" not in json.dumps(await harness.state(), default=str)
    assert "internal.example" not in json.dumps(planner_answers(await harness.records()))
    (record,) = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert record.exc_info is not None and record.exc_info[0] is RuntimeError


async def test_an_unknown_tool_name_is_answered_as_a_problem_the_model_can_fix(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A call of a tool the planner does not declare is answered with the problem,
    and the run goes on: no failure is logged."""
    scripted = ScriptedGenai([reply(call_part("no_such_tool", {})), _says("done"), _says("done")])

    with caplog.at_level(logging.ERROR):
        output = await _run_adapter(served_planner(scripted), question="kenya debt", readings=[])

    assert output["refused"]["final"] is False
    (response,) = _answers(scripted.requests[1], "no_such_tool")
    assert [problem["code"] for problem in response["problems"]] == ["unknown_tool"]
    assert not [r for r in caplog.records if r.levelno == logging.ERROR]


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("entry", ["first-draft", "amendment", "replan"])
async def test_an_entry_owes_nothing_an_earlier_entry_recorded(resumed: bool, entry: str) -> None:
    """Fresh entries clear old declines and failures, and the wholes tied to the release
    they were minted under; only first drafts permit an unearned terminal decline. A
    user-input resume keeps the entry's state."""
    tied, kept_whole = (
        AlignedPin(
            origin=SPEC,
            option_ids=(),
            spec_id=f"spec_{fill * 32}",
            digest={},
            whole_axis="donor",
            whole=DatasetWhole.of(
                {
                    "axis": "donor",
                    "kind": "sum_of_members",
                    "option": {"id": "donor:every", "label": "every donor"},
                }
            ),
            release=release,
        ).model_dump(mode="json")
        for fill, release in (("1", "r" * 64), ("2", None))
    )
    stale = {
        UNSUPPORTED_STATE_KEY: ["calculation_over_combined"],
        OPTIONAL_DECLINES_STATE_KEY: ["no_operation_covers"],
        TERMINAL_DECLINES_STATE_KEY: ["no_operation_covers"],
        COMPILE_FAILURES_STATE_KEY: ["fingerprint"],
        REFUSED_SPECS_STATE_KEY: [SPEC],
        ALIGNED_PINS_STATE_KEY: [tied, kept_whole],
    }
    harness = PlannerHarness(state=stale)
    adapter = served_planner(ScriptedGenai([_says("Which years did you have in mind?")] * 2))
    kwargs: dict[str, Any] = {}
    if entry == "amendment":
        kwargs["amendment"] = "show it"
    elif entry == "replan":
        kwargs["refusal"] = _unit_refusal("cross_frame_unit_mismatch")

    await harness.run(
        adapter,
        question="kenya debt",
        readings=[],
        answer=one_answer({"text": "since 2015"}) if resumed else None,
        **kwargs,
    )

    state = await harness.state()
    kept = {key: state.get(key) for key in stale}
    fresh = {
        UNSUPPORTED_STATE_KEY: [],
        OPTIONAL_DECLINES_STATE_KEY: ["no_operation_covers"] if entry == "first-draft" else [],
        TERMINAL_DECLINES_STATE_KEY: ["no_operation_covers"] if entry == "first-draft" else [],
        COMPILE_FAILURES_STATE_KEY: [],
        REFUSED_SPECS_STATE_KEY: [] if entry == "first-draft" else [SPEC],
        ALIGNED_PINS_STATE_KEY: [kept_whole],
    }
    assert kept == (stale if resumed else fresh)


async def test_a_question_with_nothing_left_after_a_decline_ends_on_the_decline(
    decision: Any, requirement: Any
) -> None:
    """`propose_plan` answers `unsupported` for a total over a join, refuses a plan
    that drops the total without a decline, then refuses the decline alone as
    leaving nothing to plan, naming the declined ask, with no plan on record."""
    made_decision = decision().model_dump(mode="json")
    bilateral = requirement(id="bilateral").model_dump(mode="json")
    multilateral = requirement(id="multilateral", measure="imputed multilateral aid")
    summed_join = [
        bilateral,
        multilateral.model_dump(mode="json"),
        {
            "kind": "join",
            "id": "joined",
            "decision_ids": ["measure"],
            "left_id": "bilateral",
            "right_id": "multilateral",
        },
        {
            "kind": "aggregate",
            "id": "total",
            "decision_ids": ["measure"],
            "input_id": "joined",
            "reduction": "sum",
            "group_by": ["period"],
        },
    ]
    first_draft = {"question": "total aid", "answer_mode": "computed", "decisions": [made_decision]}
    ctx = _entry()

    answered = [
        await _propose(ctx, {**first_draft, "evidence_requirements": summed_join}),
        await _propose(
            ctx, {**first_draft, "answer_mode": "series", "evidence_requirements": [bilateral]}
        ),
    ]
    declined = await _propose(
        ctx,
        {
            **first_draft,
            "declined": [{"ask": "the total aid", "code": "calculation_over_combined"}],
        },
    )

    assert [(r["outcome"], r["code"]) for r in answered] == [
        ("unsupported", "operation_unsupported"),
        ("invalid_input", "decline_missing"),
    ]
    assert (declined["outcome"], declined["code"]) == ("refused", "nothing_to_plan")
    assert [d["ask"] for d in declined["detail"]["declined"]] == ["the total aid"]
    assert load_plan(ctx.state) is None


async def test_propose_plan_holds_the_plan_to_the_asks(decision: Any, requirement: Any) -> None:
    """A draft that leaves an ask unaccounted for is refused naming it, a decline no
    `unsupported` answer earned is refused, and the redraft that declines it once one
    has records the mapping on the plan."""
    asks = ["bilateral aid to Guatemala", "the total of bilateral and multilateral aid"]
    first_draft = {
        "question": "total aid",
        "answer_mode": "series",
        "decisions": [decision().model_dump(mode="json")],
        "evidence_requirements": [requirement(id="bilateral").model_dump(mode="json")],
        "answered": [{"ask": 0, "outputs": ["bilateral"]}],
    }
    decline = {"ask": asks[1], "code": "calculation_over_combined", "ask_ref": 1}
    multilateral = requirement(id="multilateral", measure="imputed multilateral aid")
    joined = JoinRequirement(
        id="joined", decision_ids=["measure"], left_id="bilateral", right_id="multilateral"
    )
    summed = AggregateRequirement(
        id="total",
        decision_ids=["measure"],
        input_id="joined",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    summed_join = {
        **first_draft,
        "evidence_requirements": [
            *first_draft["evidence_requirements"],
            *(r.model_dump(mode="json") for r in (multilateral, joined, summed)),
        ],
    }
    ctx = _entry({ASKS_STATE_KEY: asks})

    answered = [
        await _propose(ctx, first_draft),
        await _propose(ctx, {**first_draft, "declined": [decline]}),
        await _propose(ctx, summed_join),
        await _propose(ctx, {**first_draft, "declined": [decline]}),
    ]

    assert [(r["outcome"], r.get("code")) for r in answered] == [
        ("invalid_input", "asks_unaccounted"),
        ("invalid_input", "decline_unearned"),
        ("unsupported", "operation_unsupported"),
        ("ok", None),
    ]
    assert answered[0]["detail"] == {"uncovered": [1], "repeated": []}
    recorded = load_plan(ctx.state)
    assert recorded is not None
    assert recorded.asks == tuple(asks)
    assert [(a.ask, a.outputs) for a in recorded.answered] == [(0, ("bilateral",))]
    assert [d.ask_ref for d in recorded.declined] == [1]


def _unit_refusal(code: str, *, tool: str = "compare") -> dict[str, Any]:
    """A `MethodChoiceNeeded` replan payload (`harness.graph.nodes.execute`'s `_replan_refusal`)
    for `tool` refusing a pair of sides on their units."""
    return {
        "kind": "method_choice_needed",
        "step_id": "per_person",
        "tool": tool,
        "code": code,
        "candidates": None,
        "refusal": {"code": code, "message": "refused", "retry_mode": "correct_and_retry"},
        "also_stopped": [],
    }


@pytest.mark.parametrize(
    ("refusal", "outcome"),
    [
        pytest.param(_unit_refusal("cross_frame_unit_unbound"), ("ok", None), id="no-operation"),
        pytest.param(
            {
                **_unit_refusal("growth_gap_year"),
                "also_stopped": [_unit_refusal("cross_frame_unit_unbound")],
            },
            ("ok", None),
            id="sibling",
        ),
        pytest.param(
            _unit_refusal("cross_frame_unit_mismatch"),
            ("invalid_input", "decline_unearned"),
            id="method-choice",
        ),
        pytest.param(
            _unit_refusal("cross_frame_unit_unbound", tool="sum_of"),
            ("ok", None),
            id="no-operation-sum",
        ),
        pytest.param(
            _unit_refusal("cross_frame_unit_unbound", tool="share_of"),
            ("invalid_input", "decline_unearned"),
            id="share-unbound",
        ),
        pytest.param(
            _unit_refusal("cross_frame_unit_mismatch", tool="share_of"),
            ("invalid_input", "decline_unearned"),
            id="share-mismatch",
        ),
        pytest.param(
            {
                **_unit_refusal("cross_frame_unit_unbound", tool="share_of"),
                "also_stopped": [_unit_refusal("cross_frame_unit_unbound")],
            },
            ("ok", None),
            id="share-with-a-compare-sibling",
        ),
        pytest.param(
            _unit_refusal("cross_frame_facet_mismatch", tool="share_of"),
            ("invalid_input", "decline_unearned"),
            id="share-facet-mismatch",
        ),
        pytest.param(
            _unit_refusal("cross_frame_facet_mismatch"),
            ("invalid_input", "decline_unearned"),
            id="compare-facet-mismatch",
        ),
    ],
)
async def test_a_replan_over_a_refusal_no_operation_covers_earns_the_decline(
    decision: Any,
    requirement: Any,
    refusal: dict[str, Any],
    outcome: tuple[str, Any],
) -> None:
    """A replan entry whose refusal means no operation computes the step may
    decline the ask it served as `no_operation_covers`. With a refusal that
    offers a choice, the decline is unearned, and the refusal steers to
    no other output. A step computing `share_of` refusing its sides on their units
    earns none either: the replan names `quotient_of` as the repair. A step reading one
    measure from two sources earns none, and the replan names one source for it."""
    asks = ["GDP", "population", "GDP divided by population"]
    draft = {
        "question": "GDP per person",
        "answer_mode": "series",
        "decisions": [decision().model_dump(mode="json")],
        "evidence_requirements": [
            requirement(id="gdp").model_dump(mode="json"),
            requirement(id="people", measure="population").model_dump(mode="json"),
        ],
        "answered": [{"ask": 0, "outputs": ["gdp"]}, {"ask": 1, "outputs": ["people"]}],
        "declined": [{"ask": asks[2], "code": "no_operation_covers", "ask_ref": 2}],
    }
    ctx = _entry({ASKS_STATE_KEY: asks}, refusal=refusal)

    answered = [await _propose(ctx, draft)]

    assert [(r["outcome"], r.get("code")) for r in answered] == [outcome]
    if outcome[0] != "ok":
        assert "action" not in answered[0]
        assert "answer the ask" not in answered[0]["message"]


def _plan_dividing(
    operation: str, decision: Any, requirement: Any, derived_requirement: Any
) -> Plan:
    """`_translated_plan` whose step `totals` runs `share_of` with `operation` over the
    retrieval `totals` reads, on both sides."""
    plan = _translated_plan(decision, requirement, derived_requirement)
    assert plan.workflow is not None
    retrieve, totals = plan.workflow.steps
    divide = totals.model_copy(
        update={
            "tool": ToolId(server="analysis-mcp", name="share_of"),
            "args": {"operation": operation},
            "bindings": dict.fromkeys(
                ("frame_ref", "denominator_frame_ref"), totals.bindings["frame_ref"]
            ),
        }
    )
    workflow = plan.workflow.model_copy(update={"steps": (retrieve, divide)})
    return plan.model_copy(update={"workflow": workflow})


@pytest.mark.parametrize(
    ("operation", "earned"),
    [("quotient", ["no_operation_covers"]), ("share", [])],
    ids=["quotient", "share"],
)
def test_a_refusal_earns_a_decline_by_the_verb_its_step_computed_on_the_plan_that_ran(
    decision: Any, requirement: Any, derived_requirement: Any, operation: str, earned: list[str]
) -> None:
    """A refusal names its step and the step's op. What the step computed is read off
    the plan on record, the one that ran: a `share_of` dividing its sides computes
    `quotient_of`, so its unit refusal earns the decline a share's does not."""
    plan = _plan_dividing(operation, decision, requirement, derived_requirement)
    refusal = {**_unit_refusal("cross_frame_unit_unbound", tool="share_of"), "step_id": "totals"}

    ctx = _entry(prior_plan=plan, refusal=refusal)

    assert ctx.state[UNSUPPORTED_STATE_KEY] == earned


@pytest.mark.parametrize("entry", ["first-draft", "amendment"])
async def test_a_first_draft_may_decline_an_ask_no_requirement_kind_states(
    decision: Any,
    requirement: Any,
    derived_requirement: Any,
    entry: str,
) -> None:
    """A first draft may decline as `no_operation_covers` an ask no requirement
    kind states, with no tool's `unsupported` answer before it, and plan what
    can still be shown beside it. An amendment entry earns no such decline."""
    asks = ["the donors whose aid rose in every one of the last five years"]
    draft = {
        "question": "donors whose aid rose every year",
        "answer_mode": "series",
        "decisions": [decision().model_dump(mode="json")],
        "evidence_requirements": [requirement(id="aid").model_dump(mode="json")],
        "answered": [{"ask": 0, "outputs": ["aid"]}],
        "declined": [{"ask": asks[0], "code": "no_operation_covers", "ask_ref": 0}],
    }
    ctx = _entry({ASKS_STATE_KEY: asks})
    if entry == "amendment":
        seeded = _translated_plan(decision, requirement, derived_requirement, version=1)
        ctx = _entry({ASKS_STATE_KEY: asks}, prior_plan=seeded, amendment="show it")
        draft = {
            **{key: value for key, value in draft.items() if key != "question"},
            "amends_version": 1,
        }

    answered = [await _propose(ctx, draft)]

    if entry == "first-draft":
        assert [(r["outcome"], r.get("code")) for r in answered] == [("ok", None)]
        recorded = load_plan(ctx.state)
        assert recorded is not None
        assert [(d.code.value, d.ask_ref) for d in recorded.declined] == [
            ("no_operation_covers", 0)
        ]
        assert [(a.ask, a.outputs) for a in recorded.answered] == [(0, ("aid",))]
    else:
        assert [(r["outcome"], r.get("code")) for r in answered] == [
            ("invalid_input", "decline_unearned")
        ]


@pytest.mark.parametrize("paused", [False, True])
async def test_a_first_draft_with_only_declines_ends_on_the_declined_asks(paused: bool) -> None:
    """A first draft declining every ask is refused as leaving nothing to plan,
    naming the declined asks, with no plan on record, including after the user
    answered an ask of the entry's."""
    asks = ["the donors whose aid rose in every one of the last five years"]
    draft = {
        "question": "donors whose aid rose every year",
        "answer_mode": "series",
        "declined": [{"ask": asks[0], "code": "no_operation_covers", "ask_ref": 0}],
    }
    ctx = _entry({ASKS_STATE_KEY: asks})
    if paused:
        ctx.function_call_id = "ask-1"
        ctx.records.append(model_response(tool_call("ask-1", PLANNER_ASK, {"message": "Which?"})))
        asked = call_planner_tool(
            planner_tools()[PLANNER_ASK], tool_context=ctx, message="Which period?"
        )
        assert asked["status"] == "asked"
        ctx.records.append(user_answer("ask-1", one_answer({"text": "last five years"})))
        ctx.run_ended = False

    answer = await _propose(ctx, draft)

    assert (answer["outcome"], answer["code"]) == ("refused", "nothing_to_plan")
    assert [d["ask"] for d in answer["detail"]["declined"]] == asks
    assert load_plan(ctx.state) is None


async def test_a_planner_ask_pauses_the_run_and_elects_nothing_until_answered() -> None:
    """The planner's ask ends the planner's run, and the adapter answers the ask,
    which the node pauses on, so the node resolves no output. An offer is not an
    election: with no answer from the user on record, nothing the ask offered
    counts as something the user chose."""
    asked = {
        "question": "Which source did you mean?",
        "options": [
            {"label": "a candidate", "spec_id": SPEC},
            {"label": "another candidate", "spec_id": SPEC_B},
        ],
    }
    scripted = ScriptedGenai([reply(call_part(ASK_USER_NAME, {"questions": [asked]}))])
    harness = PlannerHarness()

    output = await harness.run(served_planner(scripted), question="kenya debt", readings=[])

    assert output is None, "a pausing turn resolves no output -- the run is suspended, not done"
    records = await harness.records()
    assert elected_spec_ids(SessionCall(records, {}, None)) == frozenset()


class _CountingSurface(FixtureSurface):
    """A fixture surface counting the calls made through it."""

    reads = 0

    @override
    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        self.reads += 1
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


async def test_a_call_beside_an_accepted_ask_is_answered_unrun_before_the_pause() -> None:
    """The planner's run ends on its accepted ask with no model call after, and a
    call made beside the ask is answered as not run before the pause. The run the
    answer resumes does not run it either."""
    surface = _CountingSurface(
        schemas=[], responses={"get_skill": ToolCallResult(is_error=False, text=_SKILL_PAGE)}
    )
    scripted = ScriptedGenai(
        [
            reply(ask_call("Which years?"), call_part(GET_SKILL, {"skill_id": "dfo-faq"})),
            _says("stop"),
            _says("stop"),
        ]
    )
    adapter = served_planner(scripted, surface=surface)
    harness = PlannerHarness()

    assert await harness.run(adapter, question="kenya debt", readings=[]) is None
    assert len(scripted.requests) == 1
    records = await harness.records()
    answered = [
        (at, response["response"])
        for at, record in enumerate(records)
        for response in planner_answers([record])
        if response["name"] == GET_SKILL
    ]
    (paused,) = [at for at, record in enumerate(records) if pauses([record])]
    assert [response for _, response in answered] == [{"outcome": "not_run"}]
    assert answered[0][0] < paused

    await harness.run(
        adapter, question="kenya debt", readings=[], answer=one_answer({"text": "since 2015"})
    )

    assert surface.reads == 0
    assert len(scripted.requests) == 3


async def test_an_entry_that_raises_after_an_accepted_ask_leaves_no_ask_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The planner's run accepts an ask, and the entry then raises, which the
    served planner hands back as a refusal
    (`harness.wiring.handing_back_planner_failures`). The entry ends on it, so
    the state it leaves holds no ask for a resume or a reader of the state to
    find."""
    run = planner_adapter.run_minimal_planner

    async def raising(*args: Any, **kwargs: Any) -> Any:
        await run(*args, **kwargs)
        raise PlannerAdapterError("the entry failed after its run")

    monkeypatch.setattr(planner_adapter, "run_minimal_planner", raising)
    scripted = ScriptedGenai([reply(ask_call("Which years?"))])
    harness = PlannerHarness()

    result = await harness.run(
        cast(PlannerAdapter, handing_back_planner_failures(served_planner(scripted))),
        question="kenya debt",
        readings=[],
    )

    assert result is not None and "refused" in result
    assert load_pending_ask(await harness.state()) is None


async def test_a_picks_replan_run_as_a_task_still_pauses_on_an_ask_and_resumes() -> None:
    """The planner node runs a pick's replan under the switch's
    `unless_stopped`, which runs the adapter as a task so a Stop can reach it.
    A planner-side ask pauses the run, the pick survives the pause in the
    stored state, and the answer resumes the run, which reports its ending from
    inside the task."""
    malawi, plan, pick = await _malawi_picked(
        reply(ask_call("Which years should the ranking cover?")), _says("stop"), _says("stop")
    )
    entry: dict[str, Any] = {
        "prior_plan": plan.model_dump(mode="json"),
        "pick": pick,
        "stoppable": True,
    }

    paused = await malawi.run(**entry)

    assert paused is None, "the ask should pause the replan, not resolve it"
    assert decision_pick(await malawi.harness.state()) == pick
    resumed = await malawi.run(answer=one_answer({"text": "2020"}), **entry)
    assert resumed is not None and resumed["refused"]["code"] == StopCode.PLAN_NOT_READY
    assert decision_pick(await malawi.harness.state()) == pick
    assert len(malawi.scripted.requests) == 4


def _rediscovery_refusal(spec_id: str, code: str = "over_ceiling") -> dict[str, Any]:
    """A `RediscoveryNeeded` replan payload, the shape `harness.graph.nodes.execute`'s
    `_replan_refusal` builds, refusing `spec_id` for `code` with the
    `over_ceiling`/`member_cardinality` message -- the one refusal shape that
    names a `spec_id` at the top level today."""
    return {
        "kind": "rediscovery_needed",
        "step_id": "malaria_kenya",
        "tool": "data-mcp.get_data",
        "requirement_id": "malaria_kenya",
        "spec_id": spec_id,
        "refusal": {
            "code": code,
            "message": "resolved.stat_vars.member_count = 872 against a cap of 700",
            "retry_mode": "correct_and_retry",
            "fix": {"ceiling_kind": "member_cardinality"},
        },
    }


def test_a_wave_with_two_refused_specs_names_both() -> None:
    """`_replan_refusal`'s `also_stopped` carries a wave's other stops
    (`harness.pipeline.execution.run.Run.execute`'s siblings); a `RediscoveryNeeded` among
    them names a second refused spec this adapter must treat the same as the
    primary's own, after it."""
    refusal = _rediscovery_refusal(SPEC)
    refusal["also_stopped"] = [_rediscovery_refusal(SPEC_B)]

    refused = answers_._refused_specs(refusal)

    assert [(source[0], source[1]) for source in refused] == [
        (SPEC, "over_ceiling"),
        (SPEC_B, "over_ceiling"),
    ]


_WINDOWED_ID = "spec_" + "c" * 32


def _unmet_refusal(
    spec_id: str, code: str = "unit_unverified", *, found: str | None = None
) -> dict[str, Any]:
    """A `Refused` `REQUIREMENT_UNMET` payload as `harness.graph.nodes.execute._refusal_shape`
    builds it, its one error finding `code`, with `found` as the unit text the source states."""
    return {
        "kind": "refused",
        "refusal": "requirement_unmet",
        "detail": "requirement 'aid' is not met by what 'get_data' returned",
        "step_id": "aid",
        "requirement_id": "aid",
        "spec_id": spec_id,
        "issues": [
            {
                "code": "unit_unverified" if code != "unit_unverified" else "unit_mismatch",
                "severity": "warning",
                "requirement_id": "aid",
                "detail": "a warning that is not the cause",
            },
            {
                "code": code,
                "severity": "error",
                "requirement_id": "aid",
                "detail": "the source states no unit",
                "found": found,
            },
        ],
    }


def test_a_requirement_unmet_stop_names_its_spec_with_every_source_fault() -> None:
    """A plain `Refused` carries the spec the executor read. The code comes from
    its first source-fault error issue, the detail joins every one and leaves out
    an error finding that is no source fault."""
    refusal = _unmet_refusal(SPEC)
    refusal["issues"] += [
        {
            "code": "unit_unverified",
            "severity": "error",
            "requirement_id": "aid",
            "detail": "the source states no unit for a second series",
        },
        {
            "code": "unit_price_basis_unverified",
            "severity": "error",
            "requirement_id": "aid",
            "detail": "the source states no price basis",
        },
    ]

    (source,) = answers_._refused_specs(refusal)

    assert source == (SPEC, "unit_unverified")


def _as_executor_shapes_it(payload: dict[str, Any], *, origins: dict[str, str]) -> dict[str, Any]:
    """`payload` rebuilt as the outcome it describes and shaped by `_refusal_shape`,
    which maps a windowed copy's spec_id to its origin's for a `Refused` alone."""
    outcome: Refused | RediscoveryNeeded
    if payload["kind"] == "refused":
        outcome = Refused.model_validate({**payload, "revision": "rev1"})
    else:
        outcome = RediscoveryNeeded(
            revision="rev1",
            step_id=payload["step_id"],
            tool=ToolId(server="data-mcp", name="get_data"),
            requirement_id=payload["requirement_id"],
            spec_id=payload["spec_id"],
            refusal=ToolFailure.model_validate(payload["refusal"]),
            completed=(),
        )
    return _refusal_shape(outcome, origins=origins)


@pytest.mark.parametrize(
    ("refusal", "held", "code"),
    [
        pytest.param(
            _unmet_refusal(_WINDOWED_ID), SPEC, "unit_unverified", id="unit-unverified-on-copy"
        ),
        pytest.param(
            _unmet_refusal(_WINDOWED_ID, found="Percent"),
            None,
            None,
            id="unit-unverified-with-a-readable-unit",
        ),
        pytest.param(
            _unmet_refusal(_WINDOWED_ID, "unit_price_basis_unverified"),
            None,
            None,
            id="price-basis-unverified-on-copy",
        ),
        pytest.param(
            _unmet_refusal(_WINDOWED_ID, "unit_mismatch"), None, None, id="unit-mismatch-on-copy"
        ),
        pytest.param(
            _unmet_refusal(_WINDOWED_ID, "unit_price_basis_mismatch"),
            None,
            None,
            id="price-basis-mismatch-on-copy",
        ),
        pytest.param(_unmet_refusal(_WINDOWED_ID, "window_short"), None, None, id="window-short"),
        pytest.param(_unmet_refusal(_WINDOWED_ID, "coverage_gaps"), None, None, id="coverage-gaps"),
        pytest.param(
            _unmet_refusal(_WINDOWED_ID, "entity_no_series"), None, None, id="entity-no-series"
        ),
        pytest.param(
            _rediscovery_refusal(_WINDOWED_ID, "definition_not_held"),
            _WINDOWED_ID,
            "definition_not_held",
            id="rediscovery-on-copy-keeps-the-copy",
        ),
    ],
)
async def test_a_refusal_on_a_windowed_copy_holds_what_the_fault_names(
    refusal: dict[str, Any], held: str | None, code: str | None
) -> None:
    """A `Refused` stop holds a source only for an unverified unit, by the origin
    the planner was shown when the stop read a windowed copy. Any other code
    holds nothing, and a `RediscoveryNeeded` holds its spec_id as it names it.
    The payload is the one the executor's `_refusal_shape` builds."""
    scripted = ScriptedGenai([_says("still nothing")] * 2)
    harness = PlannerHarness(
        {
            WINDOWED_PINS_STATE_KEY: [
                {"spec_id": _WINDOWED_ID, "identity": {}, "windowed_from": SPEC}
            ]
        }
    )

    await harness.run(
        served_planner(scripted),
        question="aid to guatemala",
        readings=_turn_readings(),
        refusal=_as_executor_shapes_it(refusal, origins={_WINDOWED_ID: SPEC}),
    )

    state = await harness.state()
    assert [(spec.spec_id, spec.code) for spec in load_refused_specs(state)] == (
        [] if held is None else [(held, code)]
    )


@pytest.mark.parametrize(
    ("units", "rows", "held"),
    [
        pytest.param(
            [{"currency": {"role": "destination"}, "prices": "current"}],
            10,
            True,
            id="unreadable",
        ),
        pytest.param(
            [{"currency": {"role": "destination"}, "prices": "current"}],
            0,
            False,
            id="unreadable-and-rows-empty",
        ),
        pytest.param(
            [
                {"currency": "USD", "prices": "current"},
                {"currency": "EUR", "prices": "current"},
            ],
            10,
            False,
            id="readable-and-disagreeing",
        ),
    ],
)
async def test_a_refusal_built_from_a_manifests_unit_evidence_holds_only_an_unreadable_unit(
    requirement: Callable[..., Any],
    source: Callable[..., Any],
    units: list[dict[str, Any]],
    rows: int,
    held: bool,
) -> None:
    """The `unit_unverified` finding `harness.pipeline.evidence.units` raises for a manifest, not a
    hand-built one, drives the replan. A unit that could not be read leaves `found` empty
    and holds the source. Units that read but disagree are named in `found` and hold nothing.
    A retrieval with no rows reports `rows_empty`, no unit finding, and holds nothing."""
    series_stats = _series_stats(
        *(_stat("DebtServicePaid", facet={"unit": unit}) for unit in units)
    )
    issues = check_evidence(
        requirement(),
        evidence_from_manifest(
            _manifest(coverage={"rows": rows, "dimensions": []}), series_stats=series_stats
        ),
        approved=source(),
    )
    unverified = [found for found in errors(issues) if found.code.value == "unit_unverified"]
    # A retrieval with no rows says nothing about the unit, so it carries no unit finding.
    assert len(unverified) == (0 if rows == 0 else 1)
    assert all((issue.found is None) is held for issue in unverified)
    assert ("rows_empty" in [found.code.value for found in issues]) is (rows == 0)
    payload = {
        "kind": "refused",
        "refusal": "requirement_unmet",
        "detail": "requirement 'annual_debt_service' is not met by what 'get_data' returned",
        "step_id": "annual_debt_service",
        "requirement_id": "annual_debt_service",
        "spec_id": SPEC,
        "issues": [found.model_dump(mode="json") for found in issues],
    }
    refusal = _as_executor_shapes_it(payload, origins={})

    sources = answers_._refused_specs(refusal)

    assert [(spec.spec_id, spec.code) for spec in sources] == (
        [(SPEC, "unit_unverified")] if held else []
    )


SPEC_C = "spec_" + "c" * 32


def _turn_readings() -> list[dict[str, Any]]:
    """A definite, a no_data, a candidates and a fetched chosen reading, as `search` stores them."""
    readings = [
        SearchReading.model_validate(
            {
                "text": "aid",
                "status": "definite",
                "spec_id": SPEC,
                "sentence": "Gross ODA to Guatemala, 2020 to 2024",
                "window": {"start": 2020, "end": 2024, "source": "coverage"},
                "recent_years": [
                    {"year": 2024, "observations": 734},
                    {"year": 2023, "observations": 1210},
                ],
                "warnings": [{"code": "role_scope_defaulted"}],
                "asked_roles": ["donor", "recipient"],
            }
        ),
        SearchReading(text="aid to Atlantis", status="no_data", refusal_code="role_not_resolved"),
        SearchReading.model_validate(
            {
                "text": "health aid",
                "status": "candidates",
                "candidates": [{"spec_id": SPEC_B, "label": "Health ODA"}],
            }
        ),
        SearchReading(text="health aid", status="chosen", spec_id=SPEC_C).with_fetch(
            {"spec_id": SPEC_C, "summary": "14 observations, 2010-2023"}
        ),
    ]
    return [reading.model_dump(mode="json") for reading in readings]


async def _entry_state(
    searches: list[dict[str, Any]],
    *,
    plan: Plan,
    stored: Mapping[str, Any] | None = None,
    refusal: dict[str, Any] | None = None,
    amendment: str | None = None,
) -> SessionState:
    """The state one fresh entry over this turn's `searches` leaves, with `stored`
    (the blocks and warnings `search` keeps, and the earlier turns' ledger) already
    in session state, answering `refusal` or the user's `amendment`."""
    harness = PlannerHarness({**(stored or {}), ORCHESTRATOR_SEARCHES_KEY: searches})
    earlier = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(dict(stored or {})).get("readings", [])
    await harness.run(
        served_planner(ScriptedGenai([_says("stop")] * 2)),
        question=plan.question,
        prior_plan=plan.model_dump(mode="json"),
        readings=[*earlier, *searches],
        refusal=refusal,
        amendment=amendment,
    )
    return await harness.state()


async def test_an_entry_holds_a_pin_source_for_every_id_its_searches_name(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    plan = _translated_plan(decision, requirement, derived_requirement)

    state = await _entry_state(_turn_readings(), plan=plan)

    assert list(PIN_SOURCES_SLOT.read(state)) == [SPEC, SPEC_B, SPEC_C]


# When `SPEC`'s definite reading was observed, and a day before.
_SEARCHED_AT = datetime(2000, 1, 2, tzinfo=UTC)
_REFUSED_BEFORE = datetime(2000, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    ("refusal", "earlier", "kept"),
    [
        (None, None, [SPEC, SPEC_B, SPEC_C]),
        (_rediscovery_refusal(SPEC), None, [SPEC_B, SPEC_C]),
        (None, SPEC, [SPEC_B, SPEC_C]),
        (None, "open_role_unavailable", [SPEC_B, SPEC_C]),
        (None, "upstream_version_changed", [SPEC, SPEC_B, SPEC_C]),
    ],
    ids=[
        "no_refusal",
        "executor_refused_spec",
        "stored_bare",
        "refused_for_good",
        "refreshed_since",
    ],
)
async def test_every_shown_id_is_a_pin_source_settled_only_by_its_own_reading(
    decision: Any,
    requirement: Any,
    derived_requirement: Any,
    refusal: dict[str, Any] | None,
    earlier: str | None,
    kept: list[str],
) -> None:
    """The definite and the fetched chosen reading settle their own ids; an id
    only offered as a candidate is shown unsettled. Each carries the block and
    warning codes `search` stored for it, and the parties its settling reading asked
    for. A spec the executor refused is left out. `earlier` is `SPEC` refused before its definite reading was
    observed, stored bare or for a code, answered by an amendment: one refused
    for a code a refreshed definition recovers from is kept."""
    plan = _translated_plan(decision, requirement, derived_requirement)
    stored: dict[str, Any] = {
        ORCHESTRATOR_SPECS_KEY: {
            spec_id: {"spec_id": spec_id} for spec_id in (SPEC, SPEC_B, SPEC_C)
        },
        ORCHESTRATOR_SPEC_WARNINGS_KEY: {SPEC: [{"code": "role_scope_defaulted"}]},
    }
    if earlier is not None:
        save_refused_specs(
            cast(SessionState, stored),
            [
                RefusedSpec(spec_id=SPEC)
                if earlier == SPEC
                else RefusedSpec(spec_id=SPEC, code=earlier, refused_at=_REFUSED_BEFORE)
            ],
        )
    readings = _turn_readings()
    readings[0]["observed_at"] = _SEARCHED_AT.isoformat()

    state = await _entry_state(
        readings,
        plan=plan,
        stored=stored,
        refusal=refusal,
        amendment="only since 2015" if earlier is not None else None,
    )

    expected = {
        SPEC: PinSource(
            block={"spec_id": SPEC},
            warnings=("role_scope_defaulted",),
            settled=True,
            asked_roles=("donor", "recipient"),
        ),
        SPEC_B: PinSource(block={"spec_id": SPEC_B}),
        SPEC_C: PinSource(block={"spec_id": SPEC_C}, settled=True),
    }
    assert PIN_SOURCES_SLOT.read(state) == {spec_id: expected[spec_id] for spec_id in kept}


@pytest.mark.parametrize(
    ("code", "also", "observed", "between", "kept"),
    [
        ("definition_not_held", None, "after", None, True),
        ("upstream_version_changed", None, "after", None, True),
        ("definition_not_held", None, "before", None, False),
        ("over_ceiling", None, "after", None, False),
        ("open_role_unavailable", "upstream_version_changed", "after", None, False),
        ("upstream_version_changed", None, "after", "refused-again", False),
        ("upstream_version_changed", None, "after", "resumed", True),
    ],
    ids=[
        "re-registered",
        "refreshed",
        "searched-before-the-refusal",
        "refused-for-good",
        "refused-for-good-and-for-a-refresh",
        "refused-again-after-the-search",
        "resume-keeps-the-refusal-time",
    ],
)
async def test_a_refusal_payload_is_held_with_its_code_until_a_later_search_lifts_it(
    code: str,
    also: str | None,
    observed: str,
    between: str | None,
    kept: bool,
) -> None:
    """A replan answers the executor refusing `SPEC` for `code`, which is held
    as a bare spec_id with its code and the entry's time beside it. A later
    amendment's readings settle on `SPEC`, observed before or after that
    replan. A refusal a refreshed or re-registered definition recovers from is
    lifted by a reading observed after it: `SPEC` is a pin source again. One
    observed before it, or a refusal for good, keeps `SPEC` out. Refused again after the reading
    (`between`), `SPEC` is held from the second refusal; a resume of the
    replan keeps the first refusal's time. A wave that also stops on `SPEC`
    for another code (`also`) holds it for good when either code is."""
    runs = 3 if between is not None else 2
    scripted = ScriptedGenai([_says("still nothing")] * 2 * runs)
    adapter = served_planner(scripted)
    harness = PlannerHarness({ORCHESTRATOR_SEARCHES_KEY: _turn_readings()})
    refusal = _rediscovery_refusal(SPEC, code)
    if also is not None:
        refusal["also_stopped"] = [_rediscovery_refusal(SPEC, also)]
    before = datetime.now(UTC)

    await harness.run(
        adapter, question="aid to guatemala", readings=_turn_readings(), refusal=refusal
    )
    state = await harness.state()
    assert state[REFUSED_SPECS_STATE_KEY] == [SPEC]
    (held,) = load_refused_specs(state)
    assert held.code == code
    assert held.refused_at is not None and held.refused_at >= before
    after = datetime.now(UTC)
    if between is not None:
        await harness.run(
            adapter,
            question="aid to guatemala",
            readings=_turn_readings(),
            refusal=refusal,
            answer=one_answer({"text": "since 2015"}) if between == "resumed" else None,
        )
    readings = _turn_readings()
    readings[0]["observed_at"] = (before if observed == "before" else after).isoformat()
    harness.seed_state(ORCHESTRATOR_SEARCHES_KEY, readings)
    await harness.run(
        adapter, question="aid to guatemala", readings=readings, amendment="only since 2015"
    )

    state = await harness.state()
    assert (SPEC in PIN_SOURCES_SLOT.read(state)) is kept


# A spec Search offered as another count of `SPEC`'s reading.
_SIBLING = "spec_" + "d" * 32


def _offering_readings(siblings: str) -> list[dict[str, Any]]:
    """`_turn_readings` with `SPEC`'s reading offering no other count, or
    offering `_SIBLING` unfetched, or offering it and the reading a `fetch`
    of it gained."""
    readings = _turn_readings()
    if siblings == "none":
        return readings
    readings[0] |= {
        "counted_as": "gross disbursements",
        "alternatives": [{"spec_id": _SIBLING, "label": "net disbursements"}],
    }
    if siblings == "fetched":
        fetched = SearchReading.model_validate(
            {
                "text": "aid",
                "status": "chosen",
                "spec_id": _SIBLING,
                "counted_as": "net disbursements",
                "sibling_of": {"spec_id": SPEC, "axis": "what"},
            }
        ).with_fetch({"spec_id": _SIBLING, "summary": "5 observations, 2020-2024"})
        readings.append(fetched.model_dump(mode="json"))
    return readings


@pytest.mark.parametrize("siblings", ["none", "unfetched", "fetched"])
async def test_every_spec_refused_since_the_first_draft_is_unpinnable(
    siblings: str,
) -> None:
    """Two replans and an amendment after one first draft, the replans
    refusing `SPEC` and then `SPEC_C`, every entry over the same readings. From
    the first refusal on, each entry leaves every spec refused so far out of the
    pin sources, and none of the other counts they offered. The next first-draft
    entry starts clean."""
    scripted = ScriptedGenai([_says("still nothing")] * 10)
    adapter = served_planner(scripted)
    readings = _offering_readings(siblings)
    calls: list[dict[str, Any]] = [
        {},
        {"refusal": _rediscovery_refusal(SPEC)},
        {"refusal": _rediscovery_refusal(SPEC_C)},
        {"amendment": "only since 2015"},
        {},
    ]
    pinnable: list[list[str]] = []

    async def _node(ctx: NodeCtx[Any]) -> Any:
        for call in calls:
            await adapter(ctx=ctx, question="aid to guatemala", readings=readings, **call)
            pinnable.append(list(PIN_SOURCES_SLOT.read(cast(SessionState, ctx.state))))

    await in_node(_node, state={ORCHESTRATOR_SEARCHES_KEY: readings})

    shown = [SPEC, SPEC_B, SPEC_C, *([_SIBLING] if siblings == "fetched" else [])]
    refused_by_call = [(), (SPEC,), (SPEC, SPEC_C), (SPEC, SPEC_C), ()]
    assert pinnable == [
        [spec_id for spec_id in shown if spec_id not in refused] for refused in refused_by_call
    ]


@pytest.mark.parametrize("siblings", ["unfetched", "fetched"])
async def test_a_replan_admits_a_pin_of_another_count_the_refused_reading_offered(
    decision: Any, requirement: Any, siblings: str
) -> None:
    """A replan after the executor refused France's gross disbursements to
    Kenya pins the net count Search offered beside them. Admission records
    the draft with the pin as stated, whether a `fetch` of the net count gave
    it a reading of its own, which makes it a pin source, or not. The served
    planner opens each entry; the drafts are its `propose_plan` calls."""
    part, block, net = _france_kenya()
    gross = block["spec_id"]
    stored = {k: v for k, v in part.items() if k not in ("spec_block", "candidate_blocks")}
    readings = [SearchReading.from_part({**stored, **reading_facts(block)})]
    assert net in {alternative.spec_id for alternative in readings[0].alternatives}
    if siblings == "fetched":
        sibling = SearchReading.model_validate(
            {
                "text": "aid",
                "status": "chosen",
                "spec_id": net,
                "counted_as": "net disbursements",
                "sibling_of": {"spec_id": gross, "axis": "what"},
            }
        )
        readings.append(sibling.with_fetch({"spec_id": net, "summary": "5 observations"}))
    dumped = [reading.model_dump(mode="json") for reading in readings]
    dataset = requirement()
    first_draft = {
        "question": "aid",
        "answer_mode": "series",
        "decisions": [decision().model_dump(mode="json")],
        "evidence_requirements": [
            dataset.model_copy(update={"source_spec_id": gross}).model_dump(mode="json")
        ],
    }
    repinned = dataset.model_copy(update={"source_spec_id": net}).model_dump(mode="json")
    adapter = served_planner(ScriptedGenai([_says("stop")] * 4))
    harness = PlannerHarness(
        {ORCHESTRATOR_SPECS_KEY: {gross: block}, ORCHESTRATOR_SEARCHES_KEY: dumped}
    )

    await harness.run(adapter, question="aid", readings=dumped)
    drafting = _ToolContext(await harness.state())
    assert (await _propose(drafting, first_draft))["outcome"] == "ok"
    first = load_plan(drafting.state)
    assert first is not None
    harness.restore(await harness.records(), drafting.state)
    await harness.run(
        adapter,
        question="aid",
        readings=dumped,
        prior_plan=first.model_dump(mode="json"),
        refusal=_rediscovery_refusal(gross),
    )
    replanning = _ToolContext(await harness.state())
    answered = await _propose(
        replanning, {"evidence_requirements": [repinned], "amends_version": 1}
    )

    assert (answered["outcome"], answered["status"], answered["version"]) == ("ok", "draft", 2)
    assert list(PIN_SOURCES_SLOT.read(replanning.state)) == ([net] if siblings == "fetched" else [])
    plan = load_plan(replanning.state)
    assert plan is not None
    assert [r.source_spec_id for r in plan.evidence_requirements] == [net]  # type: ignore[union-attr]


def _prior_ledger(*turns: tuple[list[SearchReading], Mapping[str, Any]]) -> dict[str, Any]:
    """The prior ledger a conversation whose turns read `turns`, each its
    readings and the spec blocks its record stored, seeds the next turn with.
    The conversation's `earlier_block` becomes the current one, as
    `harness.studio` sets it for a segment."""
    conversation = ConversationState(conversation_id="conv_prior")
    conversation.turns = [
        {
            "user": "asked",
            "assistant": "answered",
            "readings": [reading.model_dump(mode="json") for reading in readings],
            "specs": dict(specs),
        }
        for readings, specs in turns
    ]
    prior = conversation.prior_ledger_state()
    assert prior is not None
    current_earlier_blocks.set(conversation.earlier_blocks)
    return prior


def _aid_reading(
    *, window_kind: str | None = None, sentence: str = "Gross ODA", origin: str = "search"
) -> SearchReading:
    return SearchReading.model_validate(
        {
            "text": "aid",
            "status": "definite",
            "spec_id": SPEC,
            "sentence": sentence,
            "requested_window_kind": window_kind,
            "origin": origin,
            "warnings": [{"code": "role_scope_defaulted"}],
        }
    )


@pytest.mark.parametrize(
    ("reading", "stored", "block"),
    [
        (_aid_reading(window_kind="range"), {SPEC: {"spec_id": SPEC}}, {"spec_id": SPEC}),
        (_aid_reading(window_kind="latest"), {SPEC: {"spec_id": SPEC}}, None),
        (_aid_reading(origin="translator"), {}, None),
    ],
    ids=[
        "range_pins_from_its_block",
        "latest_falls_through_to_a_search",
        "translator_found_has_no_block",
    ],
)
async def test_a_later_turn_renders_and_pins_an_earlier_turns_reading(
    decision: Any,
    requirement: Any,
    derived_requirement: Any,
    reading: SearchReading,
    stored: dict[str, Any],
    block: dict[str, Any] | None,
) -> None:
    """Turn 1's reading reaches turn 2's pin map as one of turn 2's own would,
    from turn 1, with the block turn 1 stored; a `latest` reading
    or a source only the translator found carries no block, so a pin of it
    is confirmed by a fresh search."""
    plan = _translated_plan(decision, requirement, derived_requirement)
    prior = _prior_ledger(([reading], {**stored, SPEC_B: {"x": 1}}))

    state = await _entry_state([], plan=plan, stored={ORCHESTRATOR_PRIOR_LEDGER_KEY: prior})

    # The session's pin map holds no earlier turn's block; a pin reads it
    # through the conversation.
    assert PIN_SOURCES_SLOT.read(state) == {
        SPEC: PinSource(warnings=("role_scope_defaulted",), settled=True, earlier_turn=True)
    }
    assert PIN_SOURCES_SLOT.read(state)[SPEC].spec_block(SPEC) == block


async def test_the_newest_reading_of_a_spec_id_wins_across_turns(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """A spec_id turn 1 and this turn both read pins from this turn's block;
    turn 2's `latest` reading of SPEC_C leaves turn 1's block of it behind."""
    plan = _translated_plan(decision, requirement, derived_requirement)
    chosen = SearchReading(text="health aid", status="chosen", spec_id=SPEC_C)
    prior = _prior_ledger(
        ([_aid_reading(sentence="turn one"), chosen], {SPEC: {"turn": 1}, SPEC_C: {"turn": 1}}),
        ([chosen.model_copy(update={"requested_window_kind": "latest"})], {SPEC_C: {"turn": 2}}),
    )
    current = [_aid_reading(sentence="turn three").model_dump(mode="json")]

    state = await _entry_state(
        current,
        plan=plan,
        stored={ORCHESTRATOR_PRIOR_LEDGER_KEY: prior, ORCHESTRATOR_SPECS_KEY: {SPEC: {"turn": 3}}},
    )

    assert list(PIN_SOURCES_SLOT.read(state)) == [SPEC_C, SPEC]
    sources = PIN_SOURCES_SLOT.read(state)
    assert (sources[SPEC].block, sources[SPEC_C].block) == ({"turn": 3}, None)
    assert not sources[SPEC].earlier_turn


# Search's answer to "Bilateral plus imputed multilateral aid from France to
# Kenya": gross disbursements elected, net disbursements offered beside it.
def _france_kenya() -> tuple[dict[str, Any], dict[str, Any], str]:
    """Search's route 4 answer to "Bilateral plus imputed multilateral aid from France to
    Kenya" (`FRANCE_KENYA`, as `described_block` describes it): its one part digest as the
    `search` tool digests it, the part's block, and the net count the part offers beside
    the gross disbursements it reads."""
    part = described_block(FRANCE_KENYA["parts"][0]["spec"])
    answer = {"status": "definite", "release": "b" * 64, "parts": [part]}
    (digest,) = answer_digest(answer, skill_descriptions={})["part_digests"]
    (net,) = [a["dataset"]["id"] for a in part["alternatives"] if a["relation"] == "measure"]
    return digest, digest["spec_block"], net


async def test_an_amendment_pinning_the_other_count_moves_the_measure_decision_with_it(
    decision: Any, requirement: Any
) -> None:
    """ "Use net disbursements" arrives on an amendment, whose draft pins the net
    count Search offered beside the gross reading, and the measure decision
    follows the pin. The served planner opens each entry; the drafts are its
    `propose_plan` calls."""
    part, block, net = _france_kenya()
    gross = block["spec_id"]
    stored = {k: v for k, v in part.items() if k not in ("spec_block", "candidate_blocks")}
    readings = [SearchReading.from_part({**stored, **reading_facts(block)}).model_dump(mode="json")]
    dataset = requirement()
    first_draft = {
        "question": "aid",
        "answer_mode": "series",
        "decisions": [decision().model_dump(mode="json")],
        "evidence_requirements": [
            dataset.model_copy(update={"source_spec_id": gross}).model_dump(mode="json")
        ],
    }

    repinned = dataset.model_copy(update={"source_spec_id": net}).model_dump(mode="json")
    adapter = served_planner(ScriptedGenai([_says("stop")] * 4))
    harness = PlannerHarness(
        {ORCHESTRATOR_SPECS_KEY: {gross: block}, ORCHESTRATOR_SEARCHES_KEY: readings}
    )

    await harness.run(adapter, question="aid", readings=readings)
    drafting = _ToolContext(await harness.state())
    assert (await _propose(drafting, first_draft))["outcome"] == "ok"
    first = load_plan(drafting.state)
    assert first is not None
    harness.restore(await harness.records(), drafting.state)
    await harness.run(
        adapter,
        question="aid",
        readings=readings,
        prior_plan=first.model_dump(mode="json"),
        amendment="use net disbursements",
    )
    amending = _ToolContext(await harness.state())
    await _propose(amending, {"evidence_requirements": [repinned], "amends_version": 1})

    plan = load_plan(amending.state)
    assert plan is not None and plan.version == 2
    (pinned,) = plan.evidence_requirements
    assert isinstance(pinned, DatasetRequirement)
    assert pinned.source_spec_id == net
    (measure,) = [d for d in plan.decisions if d.fixes and d.fixes.source_spec_id == net]
    assert measure.options == ("gross disbursements", "net disbursements")
    assert measure.chosen == "net disbursements"
    assert measure.slot in pinned.decision_ids


async def test_an_entry_records_whether_the_users_amendment_opened_it() -> None:
    """An entry carrying the user's amendment says so in state, for `propose_plan`
    to honour a decision they make in it. The next entry without one, a replan
    here, clears it, and a resume inside an entry keeps what the entry recorded."""
    harness = PlannerHarness()
    scripted = ScriptedGenai([_says("Planned.")] * 8)
    adapter = served_planner(scripted)
    recorded = []

    await harness.run(adapter, question="kenya debt", readings=[])
    recorded.append(AMENDMENT_ENTRY_SLOT.read(await harness.state()))
    await harness.run(adapter, question="kenya debt", readings=[], amendment="one total")
    recorded.append(AMENDMENT_ENTRY_SLOT.read(await harness.state()))
    await harness.run(adapter, question="kenya debt", readings=[], answer={})
    recorded.append(AMENDMENT_ENTRY_SLOT.read(await harness.state()))
    await harness.run(
        adapter, question="kenya debt", readings=[], refusal=_rediscovery_refusal(SPEC)
    )
    recorded.append(AMENDMENT_ENTRY_SLOT.read(await harness.state()))

    assert recorded == [False, True, True, False]


async def test_an_entry_records_the_pick_it_replans_for() -> None:
    """An entry a pick on the plan card opens records the pick in state for
    `propose_plan` to hold, apart from the user's amendment. Its refusal carries
    the sentence the card shows under the decision. A resume inside the entry
    keeps the pick, and the next entry without one clears it."""
    malawi, plan, pick = await _malawi_picked(*[_says("Planned.")] * 6)
    on_card: dict[str, Any] = {"prior_plan": plan.model_dump(mode="json")}
    recorded = []

    refused = await malawi.run(pick=pick, **on_card)
    state = await malawi.harness.state()
    recorded.append((decision_pick(state), AMENDMENT_ENTRY_SLOT.read(state)))
    await malawi.run(pick=pick, answer={}, **on_card)
    recorded.append(decision_pick(await malawi.harness.state()))
    amended = await malawi.run(amendment="one total", **on_card)
    recorded.append(decision_pick(await malawi.harness.state()))

    assert recorded == [(pick, False), pick, None]
    assert refused is not None and amended is not None
    assert refused["refused"]["code"] == amended["refused"]["code"] == StopCode.PLAN_NOT_READY
    assert refused["refused"]["reason"]
    assert "reason" not in amended["refused"]


def _render(*, refusal: dict[str, Any]) -> str:
    """`refusal` as the planner reads a failed run's replan payload."""
    return answers_._refusal_text(refusal)


def test_a_refusal_past_the_cap_is_cut_and_says_so() -> None:
    refusal = _rediscovery_refusal(SPEC)
    refusal["refusal"]["message"] = "m" * 1_000_000
    refusal["also_stopped"] = [_rediscovery_refusal(SPEC_B) for _ in range(1_000)]

    message = _render(refusal=refusal)

    assert message.count(CUT_MARKER) == 1
    assert len(message) < 2 * MAX_QUESTION_CHARS


def _window_short(ref: str, magnitude: float) -> dict[str, Any]:
    """A `window_short` warning for a donor series that ends a year before the requirement."""
    stat_var = "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1010_Nominal"
    return {
        "code": "window_short",
        "severity": "warning",
        "requirement_id": "donor_oda",
        "detail": (
            f"series {stat_var} for [{ref!r}] covers 2024-2024, the requirement asks for 2024-2025"
        ),
        "found": {"start": 2024, "end": 2024},
        "required": {"start": 2024, "end": 2025},
        "stat_var": stat_var,
        "entities": [{"role": "financingProvider", "ref": ref, "label": None}],
        "magnitude": magnitude,
    }


_DONORS = (
    "United States",
    "Germany",
    "EU Institutions",
    "United Kingdom",
    "Japan",
    "France",
    "Canada",
    "Netherlands",
    "Italy",
    "Turkey",
)


def _entities_unmet_refusal() -> dict[str, Any]:
    """A `requirement_unmet` refusal with four `window_short` warnings for donors outside
    the ten, listed before an `entity_missing` error for each of the ten donors the plan
    named on a source that left the donor side open."""
    return {
        "kind": "refused",
        "refusal": "requirement_unmet",
        "detail": "requirement 'donor_oda' is not met by what 'get_data' returned",
        "step_id": "donor_oda",
        "requirement_id": "donor_oda",
        "issues": [
            _window_short("country/CYP", 12894524.0),
            _window_short("country/KAZ", 50351002.0),
            _window_short("country/SAU", 5553675122.0),
            _window_short("country/THA", 21450000.0),  # codespell:ignore
            *(
                {
                    "code": "entity_missing",
                    "severity": "error",
                    "requirement_id": "donor_oda",
                    "detail": f"the source resolves no entity named {name!r}",
                    "found": [],
                    "required": name,
                }
                for name in _DONORS
            ),
        ],
        "also_stopped": [],
    }


def test_a_refusal_shows_the_planner_every_error_before_its_warnings() -> None:
    """Four `window_short` warnings listed ahead of the entity errors would fill the cap
    and cut the errors off. Every error reaches the planner, and the warnings that do
    not fit are counted by code."""
    message = _render(refusal=_entities_unmet_refusal())

    shown, listed = _refusal_shown(message)
    errors = [*shown["issues"], *listed]
    assert [issue["required"] for issue in errors] == list(_DONORS)
    assert {issue["code"] for issue in errors} == {"entity_missing"}
    assert shown["warnings_left_out"] == {"window_short": 4}
    assert CUT_MARKER not in message


def test_a_refusal_lists_its_errors_before_its_warnings_when_all_fit() -> None:
    refusal = _entities_unmet_refusal()
    refusal["issues"] = [*refusal["issues"][:2], refusal["issues"][4]]

    shown, listed = _refusal_shown(_render(refusal=refusal))

    assert [issue["code"] for issue in shown["issues"]] == [
        "entity_missing",
        "window_short",
        "window_short",
    ]
    assert listed == []


def _refusal_shown(message: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The refusal JSON a rendered refusal carries, and the errors listed after it."""
    shown, _, listed = message.partition("\nErrors: ")
    return json.loads(shown), _errors_and_left_out(listed)[0] if listed else []


def _errors_and_left_out(listed: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The errors an `Errors:` line lists, and the counts its `Errors left out:` line gives."""
    errors, _, left_out = listed.partition("\nErrors left out: ")
    return json.loads(errors), json.loads(left_out) if left_out else {}


def _grain_ambiguous(requirement_id: str, series: int) -> dict[str, Any]:
    """A `grain_ambiguous` error, which the evidence check raises once per series."""
    return {
        "code": "grain_ambiguous",
        "severity": "error",
        "requirement_id": requirement_id,
        "detail": f"series {series} of {requirement_id!r} holds more than one row per period",
        "found": None,
        "required": None,
    }


@pytest.mark.parametrize(
    ("extra", "left_out"),
    [
        pytest.param([], set(), id="every-error-fits"),
        pytest.param(
            [_grain_ambiguous(rid, n) for rid in ("donor_oda", "gdp") for n in range(300)],
            {"grain_ambiguous"},
            id="hundreds-of-series-errors",
        ),
    ],
)
def test_errors_past_the_cap_follow_the_cut_refusal(
    extra: list[dict[str, Any]], left_out: set[str]
) -> None:
    """Past the cap the errors follow the cut refusal. The first of each requirement and
    code is always listed, more while a bound allows, and the rest are counted by code."""
    refusal = _entities_unmet_refusal()
    refusal["detail"] = "d" * 1_000_000
    refusal["issues"] = [*refusal["issues"], *extra]
    errors = [issue for issue in refusal["issues"] if issue["severity"] == "error"]
    for issue in errors[: len(_DONORS)]:
        issue["found"] = ["a donor label"] * 1_000

    message = _render(refusal=refusal)

    cut, _, listed = message.partition("\nErrors: ")
    shown, counted = _errors_and_left_out(listed)
    fields = ("code", "requirement_id", "detail", "required")
    assert shown[: len(_DONORS)] == [
        {key: issue[key] for key in fields} for issue in errors[: len(_DONORS)]
    ]
    assert {(one["requirement_id"], one["code"]) for one in shown} == {
        (issue["requirement_id"], issue["code"]) for issue in errors
    }
    assert len(shown) + sum(counted.values()) == len(errors)
    assert set(counted) == left_out
    assert cut.endswith(CUT_MARKER)
    assert len(message) < 5 * MAX_QUESTION_CHARS


class _Uncomparable(dict[str, Any]):
    """An issue that fails the test when compared with another, as only a pairwise scan does."""

    @override
    def __eq__(self, other: object) -> bool:
        raise AssertionError("the refusal's issues were compared pairwise")

    __hash__ = None  # type: ignore[assignment]


def test_a_refusal_of_thousands_of_errors_renders_as_its_small_counterpart() -> None:
    """Twelve thousand series errors render as three hundred do, their counts aside, and
    the issues are split by severity in one pass, with no pairwise comparison."""

    def rendered(series: int) -> str:
        refusal = _entities_unmet_refusal()
        refusal["issues"] = [
            _Uncomparable(issue)
            for issue in [*refusal["issues"], *(_grain_ambiguous("gdp", n) for n in range(series))]
        ]
        return _render(refusal=refusal)

    small, large = rendered(300), rendered(12_000)

    listed, counted = _errors_and_left_out(small.partition("\nErrors: ")[2])
    assert len(listed) + sum(counted.values()) == len(_DONORS) + 300
    more = {**counted, "grain_ambiguous": counted["grain_ambiguous"] + 11_700}
    assert large == small.replace(
        json.dumps({"entity_missing": len(_DONORS), "grain_ambiguous": 300}),
        json.dumps({"entity_missing": len(_DONORS), "grain_ambiguous": 12_000}),
    ).replace(f"Errors left out: {json.dumps(counted)}", f"Errors left out: {json.dumps(more)}")


def test_a_short_refusal_is_rendered_whole() -> None:
    message = _render(refusal=_rediscovery_refusal(SPEC))

    assert CUT_MARKER not in message
    assert "resolved.stat_vars.member_count = 872" in message


# -- a referral that ends the entry ------------------------------------------


@pytest.mark.parametrize(
    ("referral", "named"),
    [
        (
            {
                "kind": "internal_failure",
                "outcome": "internal",
                "reason": "cycle: loop",
                "reference": "0123456789ab",
            },
            "0123456789ab",
        ),
        (
            {
                "kind": "requirement_needs_repair",
                "outcome": "invalid_input",
                "requirement_id": "cmp",
                "reason": "entity_required",
                "repeated": True,
            },
            "'cmp'",
        ),
        (
            {
                "kind": "discovery_unavailable",
                "outcome": "transient",
                "requirement_id": "gdp_gtm",
                "reason": "used 4 discovery calls",
                "budget_spent": True,
            },
            "'gdp_gtm'",
        ),
    ],
    ids=["internal", "repeated", "budget-spent"],
)
def test_a_closing_referral_ends_the_entry_on_the_proposal_carrying_it(
    referral: dict[str, Any], named: str
) -> None:
    """An internal failure, a translation that failed the way it failed
    before, or a data service that timed out until the discovery budget was
    spent ends the entry as a final refusal naming what stopped it, as soon
    as a proposal's translation answers with it."""
    refused = planner_run.closing_refusal(referral)

    assert refused is not None
    assert named in refusal_sentence(refused)
    assert PlannerAdapter._refused(refused)["refused"]["final"] is True


@pytest.mark.parametrize(
    ("reasons", "final"),
    [
        (("timed_out",), False),
        ((None, "timed_out"), False),
        (("no_data",), True),
        ((None,), True),
    ],
    ids=["timed-out", "one-of-two-timed-out", "no-data", "no-reason"],
)
def test_a_question_declined_whole_may_be_planned_again_only_after_a_search_timed_out(
    reasons: tuple[str | None, ...], final: bool
) -> None:
    declined = [{"ask": "debt", "code": "unsupported_ask", "reason": reason} for reason in reasons]
    refused = {"code": ProblemCode.NOTHING_TO_PLAN, "detail": {"declined": declined}}

    said = PlannerAdapter._refused(refused)["refused"]

    assert said["final"] is final
    assert ("asking again may work" in said["text"]) is not final


_NOT_CALLED = "'search' was not called: the planner entry has no time left for it"
_CUT_OFF = "'search' did not answer in the 54 s the planner entry had left"


@pytest.mark.parametrize(
    ("marks", "time_left", "code", "reason"),
    [
        ({"not_issued": True}, 0.0, "turn_wall_time_spent", _NOT_CALLED),
        ({}, 0.0, "discovery_unavailable", _CUT_OFF),
        ({}, 5.0, None, _CUT_OFF),
        ({}, None, None, _CUT_OFF),
        ({"budget_spent": True, "not_issued": True}, 0.0, "discovery_unavailable", _NOT_CALLED),
        ({"budget_spent": True}, 0.0, "discovery_unavailable", _CUT_OFF),
        ({"budget_spent": True}, 5.0, "discovery_unavailable", _CUT_OFF),
    ],
    ids=[
        "never-issued",
        "cut-off-no-time-left",
        "cut-off-time-left",
        "outside-an-entry",
        "budget-spent-before-never-issued",
        "budget-spent-no-time-left",
        "budget-spent-time-left",
    ],
)
def test_a_transient_referral_ends_the_entry_as_the_wall_bound_only_for_a_call_never_issued(
    marks: dict[str, bool], time_left: float | None, code: str | None, reason: str
) -> None:
    """Only a call the request's wall-clock bound left no time to make ends
    the entry as that bound spent.

    A search that was made and cut off with no time left means the data
    service did not answer, so the entry ends as the service unavailable;
    a spent budget says the same whatever the clock reads. With time left the
    planner may propose again. The referral's reason stays in the detail.
    """
    referral = {
        "kind": "discovery_unavailable",
        "outcome": "transient",
        "requirement_id": "oda_france",
        "reason": reason,
        **marks,
    }
    token = current_discovery_time_left.set(None if time_left is None else lambda: time_left)
    try:
        refused = planner_run.closing_refusal(referral)
    finally:
        current_discovery_time_left.reset(token)

    if code is None:
        assert refused is None
        return
    assert refused is not None
    assert refused["code"] == code
    assert refused["detail"]["reason"] == reason
    assert refused["detail"]["requirement_id"] == "oda_france"


# A `no_data` `search` answer, canned so every `discover_source` call inside
# translation's own mechanical loop gets the identical answer -- no nearest
# series, no judgement to pause on, so translation refers the plan back on
# its own, in Python, the same way every time.
_NO_DATA_SEARCH_RESPONSE_ENVELOPE = {
    "status": "no_data",
    "release": "b" * 64,
    "parts": [
        {
            "index": 0,
            "status": "no_data",
            "names": [],
            "refusal": {
                "code": "entity_not_resolved",
                "action": "fix",
                "detail": "an entity named is not one the graph holds",
            },
        }
    ],
}

_NO_DATA_SEARCH_RESPONSE = ToolCallResult(
    is_error=False, **search_result_parts(_NO_DATA_SEARCH_RESPONSE_ENVELOPE)
)


class _SkillPagesSurface(FixtureSurface):
    """A surface answering the planner's one `get_skill` from the `get_skill` response, or
    from the `get_skill_path` one when the call gives a `path`, so a test scripts a
    skill's first page and its files apart."""

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        if op == "get_skill" and "path" in arguments:
            op = "get_skill_path"
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


def _gdp_plan(decision: Any, requirement: Any, derived_requirement: Any) -> Plan:
    return Plan(
        question="gdp guatemala",
        decisions=[decision()],
        evidence_requirements=[
            requirement(id="gdp_gtm"),
            derived_requirement(input_id="gdp_gtm"),
        ],
    )


async def test_the_planner_runs_on_the_model_and_translation_the_adapter_is_given() -> None:
    """Every draft the model writes is translated by the translation the adapter
    was given, which here gives no verdict, so no plan is ever ready. The part of a
    draft that passes admission is tried by itself once, with no model call."""
    translated: list[Plan | None] = []

    async def translate(call: Any) -> dict[str, object]:
        translated.append(load_plan(call.state))
        return {"translated_by": "the caller"}

    malawi = await _malawi(
        *[reply(plan_call(MALAWI_PROGRAM)) for _ in range(3)], translate=translate
    )

    result = await malawi.run()

    assert result is not None
    assert result["refused"]["code"] == StopCode.PLAN_NOT_READY
    assert len(malawi.scripted.requests) == 3
    assert len(translated) == 4
    assert all(plan is not None and plan.question for plan in translated)


def _skill_surface(responses: dict[str, ToolCallResult]) -> FixtureSurface:
    """A surface that answers `get_skill` from `responses`. A call with a `path`
    gets the `get_skill_path` response instead."""
    return _SkillPagesSurface(schemas=[], responses=responses)


async def test_a_later_entry_sends_none_of_the_earlier_entrys_calls(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """Two entries of one turn, each a planner run of its own: the later entry's
    first request holds none of the earlier entry's tool calls."""
    scripted = ScriptedGenai(
        [
            reply(call_part(GET_SKILL, {"skill_id": "dfo-faq"})),
            _says("stop"),
            _says("stop"),
            _says("noted"),
            _says("noted"),
        ]
    )
    adapter = served_planner(
        scripted,
        surface=_skill_surface({"get_skill": ToolCallResult(is_error=False, text=_SKILL_PAGE)}),
    )
    plan_json = _gdp_plan(decision, requirement, derived_requirement).model_dump(mode="json")
    entries: list[dict[str, Any]] = [{}, {"amendment": "only since 2015"}]
    readings = _skill_readings("dfo-faq")

    async def _turn(ctx: NodeCtx[Any]) -> None:
        for entry in entries:
            await adapter(
                ctx=ctx,
                question="gdp guatemala",
                readings=readings,
                prior_plan=plan_json,
                **entry,
            )

    await in_node(_turn, state={ORCHESTRATOR_SEARCHES_KEY: readings})

    # `scripted.requests[0..2]` are the first entry: `get_skill`, the closing
    # text and its nudge. `[3]` is the later entry's first generation.
    earlier = _call_and_response_names(scripted.requests[2])
    assert {"FC:get_skill", "FR:get_skill"} <= set(earlier)
    assert _call_and_response_names(scripted.requests[3]) == []


_SKILL_PAGE = "# DFO FAQ"


def _skill_readings(*skills: str) -> list[dict[str, Any]]:
    """One definite reading naming `skills`, as `search` stores it."""
    reading = SearchReading(text="aid", status="definite", spec_id=SPEC, skills=skills)
    return [reading.model_dump(mode="json")]


# An `unsupported` `search` answer: translation refers the plan back as
# `unsupported_ask`, a referral only the user's answer settles.
_UNSUPPORTED_SEARCH_RESPONSE_ENVELOPE = {
    "status": "unsupported",
    "release": "b" * 64,
    "parts": [
        {
            "index": 0,
            "status": "unsupported",
            "names": [],
            "refusal": {
                "code": "out_of_scope",
                "action": "rephrase",
                "detail": "not a data question",
            },
        }
    ],
}

_UNSUPPORTED_SEARCH_RESPONSE = ToolCallResult(
    is_error=False, **search_result_parts(_UNSUPPORTED_SEARCH_RESPONSE_ENVELOPE)
)


async def test_an_answer_that_resumes_a_run_after_a_translated_proposal_is_read(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """The user's answer resumes a run whose earlier proposal was translated.

    The planner proposes the plan again, whose translation refers
    `unsupported_ask`, then asks the user through `ask_user_question` and
    pauses. On the answer, `propose_plan` reads the answer off the session and
    passes the referral guard. The `unsupported_ask` decline it owes survives
    the resume, so the amendment carries it.
    """
    draft = _gdp_plan(decision, requirement, derived_requirement)
    surface = _SkillPagesSurface(schemas=[], responses={"search": _UNSUPPORTED_SEARCH_RESPONSE})
    ctx = _entry(prior_plan=draft)

    proposals = [await _propose(ctx, {"amends_version": draft.version}, surface=surface)]
    ctx.function_call_id = "ask-1"
    ctx.records.append(model_response(tool_call("ask-1", PLANNER_ASK, {"message": "instead?"})))
    asked = call_planner_tool(
        planner_tools()[PLANNER_ASK], tool_context=ctx, message="what can be measured instead?"
    )
    assert asked["status"] == "asked"
    # The answer resumes the entry, which keeps what it opened.
    ctx.records.append(user_answer("ask-1", one_answer({"text": "use debt stock"})))
    ctx.run_ended = False
    proposals.append(
        await _propose(
            ctx,
            {
                "question": draft.question,
                "amends_version": draft.version + 1,
                "decisions": [draft.decisions[0].model_dump(mode="json")],
                "evidence_requirements": [],
                "declined": [{"ask": draft.question, "code": "unsupported_ask"}],
            },
            surface=surface,
        )
    )

    assert [p.get("outcome") for p in proposals] == ["ok", "ok"], proposals
    assert proposals[1]["version"] == draft.version + 2


_CONGO_ROWS = [{"text": "Congo", "role": "donor"}, {"text": "Congo", "role": "recipient"}]
_CONGO_NODES = {"COD": "Democratic Republic of the Congo", "COG": "Republic of the Congo"}

# "Aid from Congo to Congo": Search's two "Congo" rows share one identity, so it
# answers one group whose options pin both rows, read as a donor and a recipient
# reading.
_CONGO_SEARCH_RESPONSE = ToolCallResult(
    is_error=False,
    **search_result_parts(
        {
            "status": "no_data",
            "release": "b" * 64,
            "parts": [
                {
                    "index": 0,
                    "status": "no_data",
                    "names": [
                        {"kind": kind, "label": "Congo", "origin": "asked"}
                        for kind in ("provider", "recipient")
                    ],
                    "refusal": {
                        "code": "entity_ambiguous",
                        "action": "fix",
                        "detail": '"Congo" matches more than one entity. Be more specific.',
                        "alternatives": [
                            {
                                "relation": "edit",
                                "label": label,
                                "ask": {
                                    "parts": [
                                        {
                                            "text": "aid",
                                            "entities": [
                                                {**row, "node": f"country/{code}"}
                                                for row in _CONGO_ROWS
                                            ],
                                        }
                                    ]
                                },
                            }
                            for code, label in _CONGO_NODES.items()
                        ],
                    },
                }
            ],
        }
    ),
)


class _RecordingSearch(FixtureSurface):
    """A surface whose `search` answers from `answers` in turn, recording what each call sent."""

    def __init__(self, answers: list[ToolCallResult]) -> None:
        super().__init__(schemas=[])
        self._answers = answers
        self.sent: list[Mapping[str, object]] = []

    @override
    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: Any = None,
    ) -> ToolCallResult:
        del on_progress
        if op != "search":
            raise ToolSurfaceUnavailableError(f"no canned answer for {op!r}", retryable=True)
        self.sent.append(arguments)
        return self._answers[min(len(self.sent), len(self._answers)) - 1]


@pytest.mark.parametrize(
    ("stated", "admitted"),
    [(("COD", "COG"), True), (("COG", "COD"), False)],
    ids=["as_picked", "swapped"],
)
async def test_each_congo_is_settled_by_its_own_answer_and_reaches_search_as_picked(
    decision: Any,
    requirement: Any,
    derived_requirement: Any,
    source: Any,
    stated: tuple[str, str],
    admitted: bool,
) -> None:
    """`propose_plan` takes the draft and answers the entity referral; the planner
    asks about the donor, then the recipient, each answered on its own resume, then
    proposes the nodes.

    The user picks the Democratic Republic as donor and the Republic as
    recipient. A proposal stating them so is admitted and its translation sends
    each row pinned to its own node, which evidence resolves per role. One
    swapping them is refused, so nothing is searched again.
    """
    congos = [Entity(name="Congo", role="donor"), Entity(name="Congo", role="recipient")]
    dataset = requirement(measure="aid", entities=congos)
    draft = Plan(
        question="aid from Congo to Congo",
        decisions=[decision()],
        evidence_requirements=[dataset, derived_requirement()],
    )
    pinned = [
        {"name": "Congo", "role": role, "dcid": f"country/{code}"}
        for role, code in zip(("donor", "recipient"), stated, strict=True)
    ]
    surface = _RecordingSearch([_CONGO_SEARCH_RESPONSE, _NO_DATA_SEARCH_RESPONSE])
    ctx = _entry()
    ask = planner_tools()[PLANNER_ASK]

    proposals = [
        await _propose(
            ctx,
            {
                "question": draft.question,
                "answer_mode": "computed",
                "decisions": [d.model_dump(mode="json") for d in draft.decisions],
                "evidence_requirements": [
                    r.model_dump(mode="json") for r in draft.evidence_requirements
                ],
            },
            surface=surface,
        )
    ]
    translation = proposals[0]["translation"]
    asked = []
    for role, code in (("donor", "COD"), ("recipient", "COG")):
        (reading,) = [
            reading
            for reading in translation["ambiguous_entities"]
            if reading["entity"]["role"] == role
        ]
        candidates = [
            {"spec_id": candidate["pick"], "label": candidate["label"]}
            for candidate in reading["candidates"]
        ]
        asked.append(candidates)
        question = {"message": f"Which Congo, as {role}?", "candidates": candidates}
        ctx.function_call_id = f"ask-{role}"
        ctx.records.append(model_response(tool_call(ctx.function_call_id, PLANNER_ASK, question)))
        assert call_planner_tool(ask, tool_context=ctx, **question)["status"] == "asked"
        # Each answer resumes the entry, which keeps what it opened.
        pick = f"{dataset.id}|{role}|Congo|country/{code}"
        ctx.records.append(user_answer(ctx.function_call_id, one_answer({"spec_id": pick})))
        ctx.run_ended = False
    proposals.append(
        await _propose(
            ctx,
            {
                "amends_version": proposals[0]["version"],
                "evidence_requirements": [dataset.model_dump(mode="json") | {"entities": pinned}],
            },
            surface=surface,
        )
    )

    assert [[c["spec_id"] for c in candidates] for candidates in asked] == [
        [f"{dataset.id}|{role}|Congo|country/{code}" for code in ("COD", "COG")]
        for role in ("donor", "recipient")
    ]
    assert translation["kind"] == "entity_name_ambiguous"
    if not admitted:
        assert proposals[-1]["code"] == ProblemCode.INVALID_PLAN.value
        assert len(surface.sent) == 1
        return
    assert proposals[-1]["outcome"] == "ok"
    sent = surface.sent[-1]["parts"][0]["entities"]
    assert sent == [
        {"text": "Congo", "dcid": "country/COD", "role": "donor"},
        {"text": "Congo", "dcid": "country/COG", "role": "recipient"},
    ]

    # Search restates each row as sent and binds it its own node; the recorded
    # plan's entities resolve to them per role.
    found = source(
        entities=(
            ResolvedEntity(role="origin", ref="country/COD", label="Congo, Dem. Rep."),
            ResolvedEntity(role="destination", ref="country/COG", label="Congo"),
        ),
        bound_refs=tuple(
            BoundEntity(identity=row["dcid"], text=row["text"], refs=(row["dcid"],)) for row in sent
        ),
        identity=None,
    )
    recorded = load_plan(ctx.state)
    assert recorded is not None
    (stored,) = [r for r in recorded.evidence_requirements if isinstance(r, DatasetRequirement)]
    resolved = {entity.role: resolve_name(entity, found) for entity in stored.entities}
    assert {role: entity.ref if entity else None for role, entity in resolved.items()} == {
        "donor": "country/COD",
        "recipient": "country/COG",
    }


async def test_translation_finds_the_plan_a_bare_amendment_records(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """The plan round-trips through session state alone.

    The planner proposes with nothing but `amends_version`, and
    `run_translate` reaching the draft through `current_draft(tool_context)`
    is enough to conclude: the stub answers `no_data`, and the referral
    names `gdp_gtm`, the plan's own requirement id, which no argument
    carried, on the proposal's `translation`.
    """
    surface = _SkillPagesSurface(schemas=[], responses={"search": _NO_DATA_SEARCH_RESPONSE})
    draft = _gdp_plan(decision, requirement, derived_requirement)
    ctx = _entry(prior_plan=draft)

    answer = await _propose(ctx, {"amends_version": draft.version}, surface=surface)

    assert answer["translation"]["requirement_id"] == "gdp_gtm", answer


def _candidate(spec_id: str, sentence: str) -> dict[str, Any]:
    """One dataset a route 4 `candidates` part offers."""
    return {"dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"}, "sentence": sentence}


_TWO_CANDIDATES_SEARCH_RESPONSE_ENVELOPE = {
    "status": "candidates",
    "release": "b" * 64,
    "parts": [
        {
            "index": 0,
            "status": "candidates",
            "names": [],
            "candidates": [_candidate(SPEC, "aid from France"), _candidate(SPEC_B, "aid to Togo")],
        }
    ],
}

_TWO_CANDIDATES_SEARCH_RESPONSE = ToolCallResult(
    is_error=False, **search_result_parts(_TWO_CANDIDATES_SEARCH_RESPONSE_ENVELOPE)
)


async def test_the_planners_proposal_carries_the_referral_with_its_outcome(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """On the path the planner is served from, the `translation` of the
    proposal's function response is the referral itself: its `outcome` on top
    (`choice_required` for two candidates), its `kind`, its requirement, and
    both candidates with the `spec_id` each may be pinned by.
    """
    surface = _SkillPagesSurface(schemas=[], responses={"search": _TWO_CANDIDATES_SEARCH_RESPONSE})
    draft = Plan(
        question="aid to guatemala",
        decisions=[decision()],
        evidence_requirements=[
            requirement(id="gdp_gtm", measure="aid disbursed"),
            derived_requirement(input_id="gdp_gtm"),
        ],
    )
    ctx = _entry(prior_plan=draft)

    proposal = await _propose(ctx, {"amends_version": draft.version}, surface=surface)

    assert proposal["outcome"] == "ok", proposal
    answer = proposal["translation"]
    assert answer["outcome"] == "choice_required", answer
    assert answer["kind"] == "source_ambiguous"
    assert answer["requirement_id"] == "gdp_gtm"
    assert {candidate["spec_id"] for candidate in answer["candidates"]} == {SPEC, SPEC_B}


async def test_two_conversations_on_one_planner_each_report_into_their_own_stream(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """One `PlannerAdapter` serves every conversation, and each run reports to
    the node it runs in. Conversation A pauses on its first planner generation,
    conversation B runs its whole turn, and only then does A call `get_skill`:
    A's answer has to land in A's own events, and B's events must not grow
    once A resumes.

    One script answers both conversations in the order their calls arrive:
    A's held first generation, B's two, then A's two after its skill read.
    """
    started_a = asyncio.Event()
    release_a = asyncio.Event()
    scripted = ScriptedGenai(
        [
            held(
                reply(call_part(GET_SKILL, {"skill_id": "dfo-faq"})),
                paused=started_a,
                release=release_a,
            ),
            *[_says("nothing at all")] * 2,
            *[_says("nothing yet")] * 2,
        ]
    )
    adapter = served_planner(
        scripted,
        surface=_skill_surface({"get_skill": ToolCallResult(is_error=False, text=_SKILL_PAGE)}),
    )
    draft = _gdp_plan(decision, requirement, derived_requirement)
    harness_a = PlannerHarness()
    harness_b = PlannerHarness()

    async def _run_a() -> None:
        await harness_a.run(
            adapter,
            question="gdp guatemala",
            readings=[],
            prior_plan=draft.model_dump(mode="json"),
        )

    task_a = asyncio.create_task(_run_a())
    await started_a.wait()

    # Conversation B's whole turn, in this coroutine's own task, while A
    # sits suspended above, before its `get_skill` call.
    await harness_b.run(adapter, question="unrelated question", readings=[])
    reports_b_after_b = list(harness_b.emitted)

    release_a.set()
    await task_a

    assert harness_b.emitted == reports_b_after_b, (
        "conversation B's events grew after B's own turn had already finished -- "
        f"conversation A's own get_skill call reported into them: {harness_b.emitted}"
    )
    answered_a = [
        answer.name
        for item in harness_a.emitted
        if isinstance(item, PlannerAnswers)
        for answer in item.answers
    ]
    assert GET_SKILL in answered_a, (
        "conversation A's own get_skill call never reported into A's own events"
    )


def test_planner_adapter_error_carries_a_do_not_retry_refusal_by_default() -> None:
    exc = PlannerAdapterError("the pair did not converge")

    assert exc.refusal["retry_mode"] == "do_not_retry"
    assert exc.refusal["fix"]["detail"] == "the pair did not converge"


# -- the plan-round budget resets per entry, not on a resume ---------------


def _amendment_proposal(
    decision: Any, requirement: Any, derived_requirement: Any
) -> dict[str, Any]:
    made_decision = decision()
    requirements = [requirement(), derived_requirement()]
    return {
        "question": "kenya debt",
        "answer_mode": "computed",
        "decisions": [made_decision.model_dump(mode="json")],
        "evidence_requirements": [r.model_dump(mode="json") for r in requirements],
    }


async def test_a_second_turn_on_one_session_clears_the_first_drafts_plan(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """The orchestrator can call `plan` again in one session after an earlier
    entry handed back, and the planner node passes no `prior_plan` on that later
    first-draft entry even though the state still holds the earlier entry's plan.
    The entry clears it (`open_entry`), so the second entry's first draft records
    a plan of its own. It is not refused for restating no `amends_version`
    against a plan still on record from the first entry."""
    second_proposal = {
        "question": "kenya oda 2023",
        "answer_mode": "computed",
        "decisions": [decision().model_dump(mode="json")],
        "evidence_requirements": [
            requirement().model_dump(mode="json"),
            derived_requirement().model_dump(mode="json"),
        ],
    }
    harness = PlannerHarness()
    adapter = served_planner(ScriptedGenai([_says("stop")] * 4))
    first_plan = _translated_plan(decision, requirement, derived_requirement, version=1)
    await harness.run(
        adapter, question="kenya debt", readings=[], prior_plan=first_plan.model_dump(mode="json")
    )
    assert load_plan(await harness.state()) == first_plan

    await harness.run(adapter, question="kenya oda 2023", readings=[])
    drafting = _ToolContext(await harness.state())
    assert load_plan(drafting.state) is None
    await _propose(drafting, second_proposal)

    second_plan = load_plan(drafting.state)
    assert second_plan is not None
    assert second_plan.question == "kenya oda 2023"
    assert second_plan.version == 1
    assert second_plan.previous_version is None


async def test_a_later_first_draft_reads_none_of_the_earlier_plans_alignments() -> None:
    """The earlier entry's plan moved its `second` onto a compile. A later
    first-draft entry of the turn clears that plan, and its alignments go with
    it, so they are gone even when the entry records no plan of its own."""
    malawi = await _malawi(reply(plan_call(MALAWI_PROGRAM)), _says("stop"), _says("stop"))
    first = await malawi.run()
    assert first is not None and "plan" in first
    moved = AlignedInput(
        requirement_id="second",
        spec_id=f"spec_{'3' * 32}",
        origin=f"spec_{'4' * 32}",
        option_ids=("measure_basis:gross",),
        stated_pin=f"spec_{'4' * 32}",
    )
    malawi.harness.seed_state(ALIGNMENTS_STATE_KEY, [moved.model_dump(mode="json")])

    await malawi.run(question="kenya oda 2023")

    state = await malawi.harness.state()
    assert load_plan(state) is None
    assert ALIGNMENTS_SLOT.read(state) == {}


# What a key the stored session lacks reads as.
_ABSENT = object()


async def _assert_stored_as_live(harness: PlannerHarness) -> None:
    """Every key the last run left in the live state is in the state as the
    turn stores it with the same value. A key the live state holds as `None`
    may be absent from the store."""
    stored = await harness.state()
    lost: dict[str, tuple[Any, Any]] = {}
    for key, value in harness.live_state().items():
        held = stored.get(key, _ABSENT)
        if held == value:
            continue
        if value is None and held is _ABSENT:
            continue
        lost[key] = (value, held)
    assert lost == {}


_ASK = ask_call("Which source did you mean?")


async def _first_draft_proposes() -> None:
    malawi = await _malawi(reply(plan_call(MALAWI_PROGRAM)))
    assert await malawi.run() is not None
    await _assert_stored_as_live(malawi.harness)


async def _first_draft_asks() -> None:
    harness = PlannerHarness()
    adapter = served_planner(ScriptedGenai([reply(_ASK)]))
    assert await harness.run(adapter, question="kenya debt", readings=[]) is None
    await _assert_stored_as_live(harness)


async def _asks_after_a_referral() -> None:
    async def referring(call: Any) -> dict[str, object]:
        del call
        return {
            "outcome": "invalid_input",
            "kind": "requirement_needs_repair",
            "requirement_id": "oda",
            "constraint": "requirement_unmeetable",
            "reason": "no source states it",
        }

    malawi = await _malawi(reply(plan_call(MALAWI_PROGRAM)), reply(_ASK), translate=referring)
    assert await malawi.run() is None
    await _assert_stored_as_live(malawi.harness)


async def _resumed_after_an_answer() -> None:
    malawi = await _malawi(reply(_ASK), reply(plan_call(MALAWI_PROGRAM)))
    assert await malawi.run() is None
    assert await malawi.run(answer=one_answer({"text": "the first"})) is not None
    await _assert_stored_as_live(malawi.harness)


async def _resumed_proposes_and_asks_again() -> None:
    malawi = await _malawi(reply(_ASK), reply(plan_call(UNKNOWN_READ)), reply(_ASK))
    assert await malawi.run() is None
    assert await malawi.run(answer=one_answer({"text": "the first"})) is None
    await _assert_stored_as_live(malawi.harness)


async def _opened_by_a_card_pick() -> None:
    malawi, plan, pick = await _malawi_picked(reply(_ASK))
    assert await malawi.run(prior_plan=plan.model_dump(mode="json"), pick=pick) is None
    await _assert_stored_as_live(malawi.harness)


async def _amended() -> None:
    malawi = await _malawi(reply(plan_call(MALAWI_PROGRAM)), _says("stop"), _says("stop"))
    drafted = await malawi.run()
    assert drafted is not None
    await malawi.run(prior_plan=drafted["plan"], amendment="one total")
    await _assert_stored_as_live(malawi.harness)


async def _replanned_on_a_refusal() -> None:
    malawi = await _malawi(reply(plan_call(MALAWI_PROGRAM)), _says("stop"), _says("stop"))
    drafted = await malawi.run()
    assert drafted is not None
    await malawi.run(prior_plan=drafted["plan"], refusal=_rediscovery_refusal(MALAWI_SPEC))
    await _assert_stored_as_live(malawi.harness)


async def _replanned_on_a_refusal_earning_a_decline() -> None:
    malawi = await _malawi(reply(plan_call(MALAWI_PROGRAM)), _says("stop"), _says("stop"))
    drafted = await malawi.run()
    assert drafted is not None
    await malawi.run(prior_plan=drafted["plan"], refusal=_unit_refusal("cross_frame_unit_unbound"))
    await _assert_stored_as_live(malawi.harness)


async def _a_second_first_draft() -> None:
    malawi = await _malawi(reply(plan_call(MALAWI_PROGRAM)), reply(plan_call(MALAWI_PROGRAM)))
    assert await malawi.run() is not None
    assert await malawi.run() is not None
    await _assert_stored_as_live(malawi.harness)


@pytest.mark.parametrize(
    "scenario",
    [
        pytest.param(_first_draft_proposes),
        _first_draft_asks,
        _asks_after_a_referral,
        pytest.param(_resumed_after_an_answer),
        _resumed_proposes_and_asks_again,
        pytest.param(_opened_by_a_card_pick),
        pytest.param(_amended),
        pytest.param(_replanned_on_a_refusal),
        pytest.param(_replanned_on_a_refusal_earning_a_decline),
        pytest.param(_a_second_first_draft),
    ],
)
async def test_an_entry_leaves_no_session_write_out_of_the_stored_session(
    scenario: Callable[[], Awaitable[None]],
) -> None:
    """Every key a planner entry leaves in the live state, when it pauses on
    an ask or finishes, holds the same value in the state the turn stores.
    Nothing the adapter or the planner's tools write is lost at the node's
    boundary."""
    await scenario()


async def test_a_sixth_amendment_turn_still_records_its_own_version(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """Six amendment entries on the same question, each with one draft. Every
    fresh entry resets the round counter (`open_entry`), so a sixth amendment
    still lands as its own new version, where one budget across the entries
    would refuse the fifth draft."""
    harness = PlannerHarness()
    proposal = _amendment_proposal(decision, requirement, derived_requirement)
    adapter = served_planner(ScriptedGenai([_says("stop")] * 12))
    version = 0

    for turn in range(1, 7):
        await harness.run(adapter, question="kenya debt", readings=[], amendment=f"turn {turn}")
        amending = _ToolContext(await harness.state())
        await _propose(amending, {**proposal, **({"amends_version": version} if version else {})})
        plan = load_plan(amending.state)
        assert plan is not None
        version = plan.version
        harness.restore(await harness.records(), amending.state)

    assert version == 6


async def test_a_draft_past_the_round_cap_is_refused_and_the_last_version_stays_on_record(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """`MAX_PLAN_ROUNDS` bounds the drafts one entry records. Each draft after
    the first amends the one before it, so the fifth, amending version 4, goes
    past the cap. Its refusal writes nothing, so the fourth draft stays on
    record: version 4, still a draft."""
    proposal = _amendment_proposal(decision, requirement, derived_requirement)
    ctx = _entry()

    answers = [await _propose(ctx, proposal)]
    answers += [
        await _propose(ctx, {**proposal, "amends_version": version})
        for version in range(1, MAX_PLAN_ROUNDS + 1)
    ]

    assert [answer["outcome"] for answer in answers[:MAX_PLAN_ROUNDS]] == ["ok"] * MAX_PLAN_ROUNDS
    assert answers[-1]["code"] == ProblemCode.BUDGET_EXHAUSTED
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.version == MAX_PLAN_ROUNDS
    assert plan.status is PlanStatus.DRAFT


async def test_the_round_budget_is_not_reset_on_a_resume_of_the_same_entry(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """A mid-entry resume re-enters `__call__` with the user's answer to the
    pause. Three drafts are recorded in the entry before it pauses, and two after
    the answer resumes it: the fifth is refused only if the three survived the
    resume. A reset on the resume would land the fifth within a fresh budget."""
    proposal = _amendment_proposal(decision, requirement, derived_requirement)
    harness = PlannerHarness()
    adapter = served_planner(ScriptedGenai([reply(_ASK), _says("stop"), _says("stop")]))

    assert await harness.run(adapter, question="kenya debt", readings=[]) is None
    # The drafts the paused run recorded before its ask.
    paused = _ToolContext(await harness.state())
    await _propose(paused, proposal)
    for version in (1, 2):
        await _propose(paused, {**proposal, "amends_version": version})
    harness.restore(await harness.records(), paused.state)
    await harness.run(
        adapter, question="kenya debt", readings=[], answer=one_answer({"text": "the first"})
    )
    resumed = _ToolContext(await harness.state())
    answers = [await _propose(resumed, {**proposal, "amends_version": v}) for v in (3, 4)]

    assert answers[0]["outcome"] == "ok"
    assert answers[1]["code"] == ProblemCode.BUDGET_EXHAUSTED


# -- the request's budget ---------------------------------------------------


def _request_budget(**overrides: Any) -> TurnBudget:
    bounds: dict[str, Any] = {
        "model_time_s": 90.0,
        "model_calls_max": 30,
        "wall_s": 600.0,
        "first_chunk_s": 12.0,
    }
    return TurnBudget(**{**bounds, **overrides})


async def test_discovery_inside_an_entry_reads_the_request_s_wall_bound() -> None:
    """Inside the run a discovery call reads what is left of the request's
    wall-clock bound; outside a request, and outside the run, none is set."""
    seen: list[float | None] = []

    def _read_time_left(_request: Request) -> Reply:
        seen.append(discovery_time_left())
        return _says("done")

    scripted = ScriptedGenai([_read_time_left] * 4)
    adapter = served_planner(scripted)
    budget = _request_budget(wall_s=600.0, clock=lambda: 5.0)

    token = current_turn_budget.set(budget)
    try:
        await _run_adapter(adapter, question="kenya debt", readings=[])
    finally:
        current_turn_budget.reset(token)
    await _run_adapter(adapter, question="kenya debt", readings=[])

    assert seen == [600.0, 600.0, None, None]
    assert discovery_time_left() is None


async def test_a_call_cut_inside_an_entry_and_still_running_is_cancelled_when_the_entry_ends() -> (
    None
):
    kept: list[asyncio.Task[Any]] = []

    def _keep_a_cut_call(_request: Request) -> Reply:
        cut_calls = current_cut_calls.get()
        assert cut_calls is not None
        task = asyncio.ensure_future(asyncio.sleep(3600))
        cut_calls.keep(f"call {len(kept)}".encode(), task)
        kept.append(task)
        return _says("done")

    scripted = ScriptedGenai([_keep_a_cut_call, _says("done")])
    adapter = served_planner(scripted)

    await _run_adapter(adapter, question="kenya debt", readings=[])

    assert kept
    assert all(task.cancelled() for task in kept)
    assert current_cut_calls.get() is None


@pytest.mark.parametrize(
    ("spent", "code"),
    [
        ({"model_time_spent": 90.0}, StopCode.TURN_MODEL_TIME_SPENT),
        ({"model_calls": 30}, StopCode.TURN_MODEL_CALLS_SPENT),
        ({"wall_s": 0.0}, StopCode.TURN_WALL_TIME_SPENT),
    ],
)
async def test_a_run_whose_model_call_the_budget_closed_ends_the_entry_on_that_bound(
    spent: dict[str, float], code: StopCode
) -> None:
    """The model answers a closed call with the bound's sentence
    (`harness.turn.budget.bounded_by`) and makes no request. With no referral to
    ask about, that ends the planner's run, and the entry refuses on the
    bound, final for the request, in place of `StopCode.PLAN_NOT_READY`."""
    budget = _request_budget()
    for name, value in spent.items():
        setattr(budget, name, value)
    scripted = ScriptedGenai([_says("never sent")])
    adapter = served_planner(scripted)

    token = current_turn_budget.set(budget)
    try:
        result = await _run_adapter(adapter, question="kenya debt", readings=[])
    finally:
        current_turn_budget.reset(token)

    assert scripted.requests == []
    assert result["refused"] == {
        "text": refusal_sentence({"code": code}),
        "final": True,
        "code": code,
    }


# The dataset Search found for "the last five years": answered over 2020-2024.
_AID_2020_2024 = {
    "identity_version": "spec1",
    "measure": "education aid",
    "requested_window": {"kind": "range", "start_year": 2020, "end_year": 2024},
}
_AID_SPEC = spec_id_for(canonicalize(_AID_2020_2024))
_LAST_FIVE_YEARS = "How has education aid to Kenya grown over the last five years?"
_AID_EVERY_YEAR_SPEC, _AID_EVERY_YEAR = windowed_identity(_AID_2020_2024, {"kind": "all"})


class _DefinitionReads:
    """A tool surface whose `resolve_definition` answers `answer()`, recording each call it takes.

    Every other tool is unreachable, so the translation each recorded plan
    gets stops on a transient referral. Translation still resolves a pinned
    copy over the plan's period through `resolve_definition`, so a test
    about the first year reads `first_year_reads`.
    """

    def __init__(self, answer: Callable[[], ToolCallResult]) -> None:
        self._answer = answer
        self.calls: list[Mapping[str, object]] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        if op != "resolve_definition":
            raise ToolSurfaceUnavailableError(f"{op} is not served here", retryable=True)
        self.calls.append(arguments)
        return self._answer()

    @property
    def first_year_reads(self) -> list[Mapping[str, object]]:
        """The calls setting a dataset's window to every year, the read `propose_plan` takes."""
        return [
            call
            for call in self.calls
            if cast(dict[str, Any], call.get("set") or {}).get("window") == {"kind": "all"}
        ]


def _held_since_1995() -> ToolCallResult:
    """data-mcp's answer for the dataset over every year: held from 1995, 870 rows."""
    block = {
        "spec_id": _AID_EVERY_YEAR_SPEC,
        "definition": {"identity": _AID_EVERY_YEAR},
        "resolved": {
            "coverage": {
                "kind": "exact",
                "observation_count": 870,
                "window": {"start_year": 1995, "end_year": 2030},
            }
        },
    }
    return compiled_answer(block, {})


def _unreachable() -> ToolCallResult:
    raise ToolSurfaceUnavailableError("data-mcp did not answer", retryable=True)


def _unreachable_for_good() -> ToolCallResult:
    raise ToolSurfaceUnavailableError("data-mcp cannot be reached from here", retryable=False)


def _last_five_years_plan() -> dict[str, Any]:
    """What a model proposes for "the last five years" and "the latest year" of the shown dataset.

    The growth and the filter both read from a start that follows the newest data.
    """
    latest = {"anchor": "latest", "offset": 0}
    return {
        "question": _LAST_FIVE_YEARS,
        "answer_mode": "series",
        "evidence_requirements": [
            {
                "kind": "dataset",
                "id": "aid",
                "measure": "education aid",
                "entities": [{"name": "Kenya"}],
                "period": {"start": 2020, "end": 2024},
                "period_end_open": True,
                "source_spec_id": _AID_SPEC,
            },
            {
                "kind": "growth",
                "id": "growth",
                "input_id": "aid",
                "window_start": 2020,
                "window_end": 2024,
                "rolling": {
                    "window_start": {"anchor": "latest", "offset": -4},
                    "window_end": latest,
                },
            },
            {
                "kind": "filter",
                "id": "newest",
                "input_id": "aid",
                "predicates": [
                    {"kind": "period_threshold", "op": "eq", "year": 2024, "rolling": latest}
                ],
            },
        ],
    }


_AID_BLOCK = {"spec_id": _AID_SPEC, "definition": {"identity": _AID_2020_2024}, "resolved": {}}


async def _opened_on_the_reading() -> _ToolContext:
    """The context of a `propose_plan` call in a first-turn entry the served planner
    opened, showing the dataset Search answered over 2020-2024 as a search reading
    whose block the turn's state holds."""
    reading = SearchReading.model_validate(
        {
            "text": "education aid over the last five years",
            "status": "definite",
            "spec_id": _AID_SPEC,
            "sentence": "Education aid to Kenya, 2020 to 2024",
            "window": {"start": 2020, "end": 2024, "source": "requested"},
        }
    ).model_dump(mode="json")
    # Search kept the `/v2` part route 4 describes the dataset with, and its definition.
    part = described(_AID_BLOCK)
    harness = PlannerHarness(
        {
            ORCHESTRATOR_SPECS_KEY: {_AID_SPEC: spec_block_view(part)},
            ORCHESTRATOR_DEFINITIONS_KEY: {_AID_SPEC: definition_of(_AID_BLOCK)},
            ORCHESTRATOR_SEARCHES_KEY: [reading],
        }
    )
    adapter = served_planner(ScriptedGenai([_says("stop")] * 2))
    await harness.run(adapter, question=_LAST_FIVE_YEARS, readings=[reading])
    return _ToolContext(await harness.state())


def _the_last_three_years(version: int) -> dict[str, Any]:
    """A second proposal of the turn: the growth amended to the last three years."""
    growth = copy.deepcopy(_last_five_years_plan()["evidence_requirements"][1])
    growth["window_start"] = 2021
    growth["rolling"]["window_start"]["offset"] = -3
    return {"evidence_requirements": [growth], "amends_version": version}


async def test_a_last_five_years_plan_reads_the_first_year_once_and_pins_from_it() -> None:
    """Search answered over 2020-2024, which states no earlier year. The model's
    `propose_plan` call is recorded all the same: the dataset is resolved once
    over every year for its first year, 1995, and the pin moves to the dataset
    route 5 stores for the window from 1995 with no end year. The growth and the latest-year filter both
    roll from their start on that one source, and one read serves both, as it
    does the second proposal of the turn."""
    reads = _DefinitionReads(_held_since_1995)
    ctx = await _opened_on_the_reading()

    async with route5_wholes(reads, cast(SessionState, ctx.state)):
        first = await _propose(ctx, _last_five_years_plan(), surface=reads)
        await _propose(ctx, _the_last_three_years(first["version"]), surface=reads)
    state = ctx.state

    assert reads.first_year_reads == [{"spec_id": _AID_SPEC, "set": {"window": {"kind": "all"}}}]
    assert FULL_HISTORIES_SLOT.read(state) == {_AID_SPEC: FullHistory(first_year=1995, rows=870)}
    plan = load_plan(state)
    assert plan is not None
    assert plan.version == 2
    opened = window_copy_id(_AID_BLOCK, {"kind": "range", "from": 1995})
    dataset, growth, newest = plan.evidence_requirements
    assert isinstance(dataset, DatasetRequirement)
    assert (dataset.source_spec_id, dataset.period_end_open) == (opened, True)
    assert dataset.period == Period(start=2020, end=2024)
    assert isinstance(growth, GrowthRequirement)
    assert growth.rolling is not None
    assert growth.rolling.window_start == RelativePeriod(offset=-3)
    assert rolls_from_its_start(newest)


async def test_a_plan_of_fixed_years_over_a_windowed_reading_reads_nothing() -> None:
    """The reading is over 2020-2024 and the plan states those years as fixed,
    so no first year is needed and none is read."""
    reads = _DefinitionReads(_held_since_1995)
    fixed = _last_five_years_plan()
    dataset, growth, _ = fixed["evidence_requirements"]
    del dataset["period_end_open"], growth["rolling"]
    fixed["evidence_requirements"] = [dataset, growth]

    ctx = await _opened_on_the_reading()

    await _propose(ctx, fixed, surface=reads)
    state = ctx.state

    assert reads.first_year_reads == []
    assert FULL_HISTORIES_SLOT.read(state) == {}
    plan = load_plan(state)
    assert plan is not None
    assert plan.evidence_requirements[0].source_spec_id == _AID_SPEC  # type: ignore[union-attr]


def _no_first_year() -> ToolCallResult:
    """data-mcp's answer for the dataset over every year, stating no coverage."""
    block = {
        "spec_id": _AID_EVERY_YEAR_SPEC,
        "definition": {"identity": _AID_EVERY_YEAR},
        "resolved": {},
    }
    return compiled_answer(block, {})


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (_unreachable, "surface_unavailable"),
        (_unreachable_for_good, "invalid_plan"),
        (_no_first_year, "invalid_plan"),
    ],
    ids=["read-did-not-complete", "read-cannot-complete-on-a-retry", "answer-states-no-first-year"],
)
async def test_a_first_year_that_cannot_be_read_refuses_saying_the_read_failed(
    answer: Callable[[], ToolCallResult], code: str
) -> None:
    reads = _DefinitionReads(answer)
    ctx = await _opened_on_the_reading()

    refusal = await _propose(ctx, _last_five_years_plan(), surface=reads)

    assert len(reads.calls) == 1
    assert load_plan(ctx.state) is None
    assert refusal["code"] == code
    assert refusal["detail"] == {
        "issue": "rolling_needs_open_period",
        "fault": "first_year_read_failed",
        "requirement_ids": ["aid"],
        "spec_id": _AID_SPEC,
    }


def _shown_part(block: Mapping[str, Any], *, switched: Sequence[str] = ()) -> PinSource:
    """The settled pin source the planner is shown for `block`'s dataset, held as the
    `/v2` part route 4 describes it with and its stored definition (`held_part`), its
    block recording the axes in `switched` as moved by a switch on the plan card
    (`SETTLED_AXES_BLOCK_KEY`)."""
    held = held_part(block)
    if not switched:
        return held
    marked = {**(held.block or {}), SETTLED_AXES_BLOCK_KEY: dict.fromkeys(switched, SWITCHED)}
    return held.model_copy(update={"block": marked})


async def test_a_revision_repins_the_plan_and_its_scope_decisions_follow_with_no_model_call(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """The US health aid plan, its sector switched: the re-pinned requirement
    runs through `propose_plan`'s chain and the translation, the old pin's
    scope decisions go, the new pin's are written and cited, the switched
    one the user's, and the planner's model is never asked."""
    old, new = "spec_" + "c" * 32, "spec_" + "d" * 32
    scope = switchable_scope()
    blocks = {
        old: {"spec_id": old, "resolved": {"scope_choices": scope}},
        new: {"spec_id": new, "resolved": {"scope_choices": sector_switched(scope)}},
    }
    shown = {old: _shown_part(blocks[old]), new: _shown_part(blocks[new], switched=["sector"])}
    scoped = scope_choice_decisions({old: shown[old]})[old]
    translated = _translated_plan(decision, requirement, derived_requirement)
    dataset = next(r for r in translated.evidence_requirements if isinstance(r, DatasetRequirement))
    pinned = dataset.model_copy(
        update={
            "source_spec_id": old,
            "decision_ids": (*dataset.decision_ids, *(d.slot for d in scoped)),
        }
    )
    plan = Plan.model_validate(
        {
            **translated.model_dump(),
            "decisions": [*translated.decisions, *scoped],
            "evidence_requirements": [
                pinned if r.id == dataset.id else r for r in translated.evidence_requirements
            ],
        }
    )
    drafted: list[Plan] = []

    async def translate(call: Any) -> dict[str, object]:
        draft = load_plan(call.state)
        assert draft is not None
        drafted.append(draft)
        assert translated.translation is not None and translated.workflow is not None
        save_plan(
            call.state,
            draft.with_translation(
                translation=translated.translation, workflow=translated.workflow
            ),
        )
        return {"outcome": "ok"}

    scripted = ScriptedGenai([])
    adapter = served_planner(scripted, translate=translate)
    revised_pin = pinned.model_copy(update={"source_spec_id": new})

    async def _node(ctx: NodeCtx[Any]) -> Any:
        PIN_SOURCES_SLOT.write(cast(SessionState, ctx.state), shown)
        return await adapter.revise(
            ctx=ctx,
            prior_plan=plan.model_dump(mode="json"),
            evidence_requirements=[revised_pin.model_dump(mode="json")],
            inherits={new: old},
        )

    ctx = node_ctx(message="switch")
    async with route5_wholes(None, cast(SessionState, ctx.state)):
        result = await _node(ctx)
    assert scripted.requests == []
    revised = Plan.model_validate(result["plan"])
    assert (revised.version, revised.status) == (2, PlanStatus.PENDING_APPROVAL)
    assert [d.version for d in drafted] == [2]
    (dataset_after,) = [
        r for r in revised.evidence_requirements if isinstance(r, DatasetRequirement)
    ]
    # The pin reads route 5's copy of `new` over the requirement's years, and the
    # scope decisions are the copy's.
    pinned = dataset_after.source_spec_id
    assert pinned is not None
    assert windowed_origins(cast(SessionState, ctx.state))[pinned] == new
    by_slot = {d.slot: d for d in revised.decisions}
    assert not [slot for slot in by_slot if slot.endswith(old)]
    sector = by_slot[f"scope_sector_{pinned}"]
    assert (sector.chosen, sector.resolved_by, sector.rationale) == (
        "health (CRS 120) and population and reproductive health (CRS 130)",
        ResolvedBy.USER,
        "The user chose health (CRS 120) and population and reproductive health (CRS 130) "
        "on the plan.",
    )
    assert {f"scope_{axis}_{pinned}" for axis in ("sector", "region", "measure_basis")} <= set(
        dataset_after.decision_ids
    )
    assert result["summary"]["revision"] == plan_revision(revised)


def _region_switched(scope: dict[str, Any]) -> dict[str, Any]:
    """`scope` with its region switched on the plan card to Africa including
    its regional buckets."""
    switched = copy.deepcopy(scope)
    region = next(choice for choice in switched["choices"] if choice["axis"] == "region")
    region["active"] = "region:members_and_residuals"
    region["provenance"] = "explicit"
    switched["entries"] = [
        switched["entries"][0],
        {
            "axis": "region",
            "option_id": "region:members_and_residuals",
            "provenance": "explicit",
            "origin": {"kind": "choice", "choice_id": region["id"]},
        },
    ]
    return switched


async def test_a_region_switch_and_its_users_decision_carry_through_an_amendment(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """The US health aid plan, its region switched to Africa including its
    regional buckets, then amended with a new retrieval: the
    amended plan keeps the switched pin and the region decision the user
    made on it."""
    old, new, added = ("spec_" + c * 32 for c in "cde")
    scope = switchable_scope()
    blocks = {
        old: {"spec_id": old, "resolved": {"scope_choices": scope}},
        new: {"spec_id": new, "resolved": {"scope_choices": _region_switched(scope)}},
    }
    shown = {old: _shown_part(blocks[old]), new: _shown_part(blocks[new], switched=["region"])}
    scoped = scope_choice_decisions({old: shown[old]})[old]
    translated = _translated_plan(decision, requirement, derived_requirement)
    dataset = next(r for r in translated.evidence_requirements if isinstance(r, DatasetRequirement))
    pinned = dataset.model_copy(
        update={
            "source_spec_id": old,
            "decision_ids": (*dataset.decision_ids, *(d.slot for d in scoped)),
        }
    )
    plan = Plan.model_validate(
        {
            **translated.model_dump(),
            "decisions": [*translated.decisions, *scoped],
            "evidence_requirements": [
                pinned if r.id == dataset.id else r for r in translated.evidence_requirements
            ],
        }
    )
    drafted: list[Plan] = []

    async def translate(call: Any) -> dict[str, object]:
        draft = load_plan(call.state)
        assert draft is not None
        drafted.append(draft)
        assert translated.translation is not None and translated.workflow is not None
        if {r.id for r in draft.evidence_requirements} == {
            r.id for r in translated.evidence_requirements
        }:
            save_plan(
                call.state,
                draft.with_translation(
                    translation=translated.translation, workflow=translated.workflow
                ),
            )
        return {"outcome": "ok"}

    def _amendment() -> dict[str, Any]:
        (switched,) = [
            r for r in drafted[-1].evidence_requirements if isinstance(r, DatasetRequirement)
        ]
        restated = [
            r.model_dump(mode="json")
            for r in drafted[-1].evidence_requirements
            if r is not switched
        ]
        more = dataset.model_copy(
            update={"id": "more", "source_spec_id": added, "decision_ids": dataset.decision_ids}
        )
        return {
            "evidence_requirements": [
                switched.model_dump(mode="json"),
                *restated,
                more.model_dump(mode="json"),
            ],
            "amends_version": 2,
        }

    adapter = served_planner(ScriptedGenai([_says("stop")] * 2), translate=translate)
    revised_pin = pinned.model_copy(update={"source_spec_id": new})

    async def _node(ctx: NodeCtx[Any]) -> Any:
        state = cast(SessionState, ctx.state)
        PIN_SOURCES_SLOT.write(state, shown)
        switched = await adapter.revise(
            ctx=ctx,
            prior_plan=plan.model_dump(mode="json"),
            evidence_requirements=[revised_pin.model_dump(mode="json")],
            inherits={new: old},
        )
        await adapter(
            ctx=ctx,
            question="kenya debt",
            readings=[],
            prior_plan=switched["plan"],
            amendment="add the total for the same years",
        )
        # The model's amendment, on the entry the adapter opened.
        amending = _ToolContext(ctx.state)
        await _propose(amending, _amendment(), translate=translate)
        return {"done": True}

    ctx = node_ctx(message="switch")
    async with route5_wholes(None, cast(SessionState, ctx.state)):
        await _node(ctx)

    switched_plan, amended = drafted[0], drafted[-1]
    assert (switched_plan.version, amended.version) == (2, 3)
    # Each pin reads route 5's copy of its dataset over the requirement's years.
    origins = windowed_origins(cast(SessionState, ctx.state))
    pins = {
        r.id: origins.get(str(r.source_spec_id), r.source_spec_id)
        for r in amended.evidence_requirements
        if isinstance(r, DatasetRequirement)
    }
    assert pins == {dataset.id: new, "more": added}

    def region_of(plan: Plan) -> Any:
        """`plan`'s region decision on the dataset `dataset`'s requirement pins."""
        (pin,) = [
            r.source_spec_id
            for r in plan.evidence_requirements
            if isinstance(r, DatasetRequirement) and r.id == dataset.id
        ]
        return next(d for d in plan.decisions if d.slot == f"scope_region_{pin}")

    region = region_of(amended)
    assert (region.chosen, region.resolved_by, region.rationale) == (
        "Africa incl. regional buckets",
        ResolvedBy.USER,
        "The user chose Africa incl. regional buckets on the plan.",
    )
    switched_region = region_of(switched_plan)
    assert (switched_region.chosen, switched_region.resolved_by, switched_region.rationale) == (
        region.chosen,
        region.resolved_by,
        region.rationale,
    )


async def test_a_revision_whose_words_search_cannot_read_refuses_at_the_scope_stage(
    decision: Any, requirement: Any, derived_requirement: Any
) -> None:
    """With a stated-scope reader, a revision reads the turn's words before admission,
    and words Search cannot read end it there, at the `scope` stage, untranslated. It holds
    the prices the plan it edits reads its money in for pricing."""
    plan = _translated_plan(decision, requirement, derived_requirement)
    read: list[Sequence[str]] = []
    translated: list[Any] = []

    async def reader(texts: Sequence[str]) -> Any:
        read.append(texts)
        raise LiveApisError(status=400, code="text_too_long", retryable=False)

    async def translate(call: Any) -> dict[str, object]:
        translated.append(call)
        return {"outcome": "ok"}

    adapter = served_planner(ScriptedGenai([]), translate=translate, stated_scope=reader)
    ctx = node_ctx(message="switch")
    token = current_user_message.set("health aid to Kenya")
    try:
        result = await adapter.revise(
            ctx=ctx,
            prior_plan=plan.model_dump(mode="json"),
            evidence_requirements=[],
            inherits={},
        )
    finally:
        current_user_message.reset(token)

    assert read == [["health aid to Kenya"]]
    assert (result["refused"]["stage"], result["refused"]["code"]) == (
        "scope",
        ProblemCode.STATED_SCOPE_UNREADABLE,
    )
    assert translated == []
    state = cast(SessionState, ctx.state)
    prices = EDITED_PRICES_SLOT.read(state)
    assert prices and prices == plan_prices(state, plan)


@pytest.mark.parametrize(
    ("kind", "outcome", "code", "final", "reason", "retryable"),
    [
        (
            ReferralKind.PINNED_SOURCE_NOT_FOUND,
            "choice_required",
            StopCode.PLAN_NOT_READY,
            False,
            "For health (CRS 120) and population and reproductive health (CRS 130), "
            f"{referral_reason(ReferralKind.PINNED_SOURCE_NOT_FOUND)}.",
            False,
        ),
        (
            ReferralKind.DISCOVERY_UNAVAILABLE,
            "transient",
            StopCode.DISCOVERY_UNAVAILABLE,
            True,
            "The data service did not answer while finding data for health (CRS 120) "
            "and population and reproductive health (CRS 130).",
            True,
        ),
        (
            ReferralKind.SURFACE_UNAVAILABLE,
            "transient",
            ProblemCode.SURFACE_UNAVAILABLE,
            False,
            "A service the plan needs could not be reached.",
            True,
        ),
        (
            ReferralKind.REQUIREMENT_NEEDS_REPAIR,
            "invalid_input",
            StopCode.PLAN_NOT_READY,
            False,
            "For health (CRS 120) and population and reproductive health (CRS 130), a "
            "calculation was asked of data in a shape it cannot read.",
            False,
        ),
    ],
    ids=["not_ready", "search_unanswered", "service_unanswered", "needs_repair"],
)
async def test_a_revision_the_translation_refers_back_refuses_with_its_code_and_reason(
    decision: Any,
    requirement: Any,
    derived_requirement: Any,
    caplog: pytest.LogCaptureFixture,
    kind: ReferralKind,
    outcome: str,
    code: str,
    final: bool,
    reason: str,
    retryable: bool,
) -> None:
    """A translation that refers the revised plan back ends the revision as a
    planner entry ending on that referral would. A pin the revision moved to
    that was not found again ends on `plan_not_ready` and the referral's
    reason, since no model is there to settle it, and a switch to the same
    option repeats it. A transient referral, with time left, ends on the
    service that did not answer, which a later switch can escape. A compile
    issue the requirement needs repaired ends on `plan_not_ready` too. Each
    refusal is logged with its code and the referral's own reason and
    constraint, before the user's sentence replaces them."""
    old, new = "spec_" + "c" * 32, "spec_" + "d" * 32
    scope = switchable_scope()
    shown = {
        spec_id: _shown_part({"spec_id": spec_id, "resolved": {"scope_choices": s}})
        for spec_id, s in ((old, scope), (new, sector_switched(scope)))
    }
    translated = _translated_plan(decision, requirement, derived_requirement)
    dataset = next(r for r in translated.evidence_requirements if isinstance(r, DatasetRequirement))
    plan = Plan.model_validate(
        {
            **translated.model_dump(),
            "evidence_requirements": [
                dataset.model_copy(update={"source_spec_id": old}) if r.id == dataset.id else r
                for r in translated.evidence_requirements
            ],
        }
    )

    referred = {
        "kind": kind.value,
        "outcome": outcome,
        "requirement_id": dataset.id,
        "reason": f"{dataset.id!r} pins {new!r}, which discovery did not find.",
    }
    if kind is ReferralKind.REQUIREMENT_NEEDS_REPAIR:
        referred |= {
            "reason": "operation 'ranked' (rank) refused: rank reads a single measure; got 2",
            "constraint": "input_shape_unsupported",
            "repair": (
                "change the calculation, or the requirement it reads, so its input has a "
                "shape the calculation takes"
            ),
        }

    async def translate(call: Any) -> dict[str, object]:
        del call
        return referred

    adapter = served_planner(ScriptedGenai([]), translate=translate)

    reading = SearchReading.from_part(
        {"variable": "health aid", "status": "definite", "spec_id": new, "scope": scope}
    )

    async def _node(ctx: NodeCtx[Any]) -> Any:
        PIN_SOURCES_SLOT.write(cast(SessionState, ctx.state), shown)
        ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [reading.model_dump(mode="json")]
        return await adapter.revise(
            ctx=ctx,
            prior_plan=plan.model_dump(mode="json"),
            evidence_requirements=[
                dataset.model_copy(update={"source_spec_id": new}).model_dump(mode="json")
            ],
            inherits={new: old},
        )

    ctx = node_ctx(message="switch")
    with caplog.at_level(logging.INFO, logger=planner_adapter.__name__):
        async with route5_wholes(None, cast(SessionState, ctx.state)):
            result = await _node(ctx)

    refused = result["refused"]
    assert (refused["code"], refused["final"], refused["reason"]) == (code, final, reason)
    assert refused["stage"] == "translation"
    assert (refused["code"] in switch.RETRYABLE_REVISION_CODES) is retryable
    assert f"for requirement {dataset.id!r}" in refused["text"]
    (logged,) = [
        record.args
        for record in caplog.records
        if record.msg == "plan revision refused: code=%s constraint=%s reason=%.500s"
    ]
    assert logged == (code, referred.get("constraint"), referred["reason"])


def test_a_declared_wholes_compile_leaves_the_readings_unchanged() -> None:
    """US health aid and the whole of it over every donor, compiled from the part:
    the compile is no reading of the conversation, so storing the turn's readings
    leaves them and their blocks as the search stored them. A later turn names the
    whole by its own requirement (`tests.test_aligned_turns`)."""
    origin = SearchReading.from_part(
        {
            "variable": "US health aid",
            "status": "definite",
            "spec_id": HEALTH,
            "scope_options": scoped_part()["scope_options"],
        }
    ).model_dump(mode="json")
    block = {"spec_id": TOTAL, "resolved": {"scope_choices": None}}
    whole = AlignedPin(
        origin=HEALTH,
        option_ids=(),
        spec_id=TOTAL,
        digest={
            "spec_block": block,
            "part_digests": [
                {"variable": TOTAL, "status": "definite", "spec_id": TOTAL, "spec_block": block}
            ],
        },
        whole_axis="donor",
    )
    state: dict[str, Any] = {ORCHESTRATOR_SEARCHES_KEY: [origin]}
    save_aligned_pin(cast(SessionState, state), whole, warnings=())

    answers_.store_searched_pin_readings(cast(SessionState, state))

    assert state[ORCHESTRATOR_SEARCHES_KEY] == [origin]


_WINDOWED_HEALTH = "spec_" + "e" * 32


def _settled_for(spec_id: str, concept: str) -> dict[str, Any]:
    """The `/v2` part route 4 describes `spec_id` with, its active sector option settled
    for `concept`, the one place a part states a concept."""
    return {
        "status": "definite",
        "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
        "sentence": f"{concept} aid",
        "coverage": {"kind": "exact", "from": 2015, "to": 2022, "rows": 8},
        "names": [],
        "alternatives": [
            {
                "relation": "scope",
                "axis": "sector",
                "id": "sector:chosen",
                "label": concept,
                "active": True,
                "available": True,
                "concept": concept,
            }
        ],
    }


@pytest.mark.parametrize(
    "held", ["earlier_turn", "this_turn", "windowed_copy", "shown_and_compiled"]
)
def test_a_revision_names_a_pin_by_the_block_it_is_held_in(
    decision: Any, requirement: Any, derived_requirement: Any, held: str
) -> None:
    """A revision that did not compile names a retrieval by the concept of the
    block its pin reads: one an earlier turn stored, held through
    `earlier_block` alone; one this turn's search stored; for a pin
    copied over its window, its origin's block; or, for a user's own pin of a
    dataset the planner was shown that alignment also compiled another input
    onto, an average say, the block it was shown with, not the compile's."""
    part = _settled_for(HEALTH, "health")
    block = spec_block_view(part)
    state: dict[str, Any] = {}
    pinned = HEALTH
    if held == "earlier_turn":
        PIN_SOURCES_SLOT.write(
            cast(SessionState, state), {HEALTH: PinSource(settled=True, earlier_turn=True)}
        )
    elif held == "this_turn":
        state[ORCHESTRATOR_SPECS_KEY] = {HEALTH: block}
    elif held == "windowed_copy":
        PIN_SOURCES_SLOT.write(
            cast(SessionState, state),
            {HEALTH: PinSource(block=block, answer=part, settled=True)},
        )
        state[WINDOWED_PINS_STATE_KEY] = [
            {"spec_id": _WINDOWED_HEALTH, "identity": {}, "windowed_from": HEALTH}
        ]
        pinned = _WINDOWED_HEALTH
    else:
        PIN_SOURCES_SLOT.write(
            cast(SessionState, state),
            {HEALTH: PinSource(block=block, answer=part, settled=True)},
        )
        averaged = _settled_for(HEALTH, "average health aid")
        compiled = spec_block_view(averaged)
        save_aligned_pin(
            cast(SessionState, state),
            AlignedPin(
                origin=TOTAL,
                option_ids=("measure_basis:gross",),
                spec_id=HEALTH,
                digest={"spec_block": compiled},
            ),
            warnings=(),
        )
    plan = Plan(
        question="health aid",
        decisions=[decision()],
        evidence_requirements=[
            requirement(id="health", source_spec_id=pinned),
            derived_requirement(input_id="health"),
        ],
    )
    token = current_earlier_blocks.set(lambda: {HEALTH: block}.get)
    try:
        sources = answers_._sources_by_spec_id(cast(SessionState, state), plan)
    finally:
        current_earlier_blocks.reset(token)

    assert plan_display.plan_words(plan, pinned=sources).names["health"] == "health"


async def test_a_pin_compiled_onto_a_shared_basis_is_no_reading_and_its_row_switches_from_it(
    decision: Any,
) -> None:
    """A revision of US health aid as a share of the US total compiles the total on
    gross disbursements. The compile joins no reading: the turn's readings are the
    search's alone. The total's basis row is its own (`scope_measure_basis_of_total`),
    and the `switch` node resolves its target from the compile, under the words
    and asked roles of the total's own reading, and names the compile as the dataset
    to describe and edit from, so the switch moves the total alone; a later search carries no basis from it."""
    blocks = (
        basis_block(HEALTH, narrow=True, active="measure_basis:gross"),
        basis_block(TOTAL, narrow=False, active="measure_basis:grant_equivalent"),
    )
    shown = {block["spec_id"]: _shown_part(block) for block in blocks}
    origin = SearchReading.model_validate(
        {"text": "US total ODA", "status": "definite", "spec_id": TOTAL, "asked_roles": ["donor"]}
    )

    def dataset(requirement_id: str, pin: str) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure=requirement_id,
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2015, end=2024),
            source_spec_id=pin,
        )

    health = dataset("health", HEALTH)
    plan = Plan(
        question="What share of US aid goes to health?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[decision()],
        evidence_requirements=[
            health,
            dataset("total", TOTAL),
            ShareOfRequirement(
                id="share",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="health"),
                denominator=RequirementSide(input_id="total"),
            ),
        ],
    )

    async def translate(call: Any) -> dict[str, object]:
        del call
        return {"outcome": "ok"}

    surface = BasisCompiles()
    adapter = served_planner(ScriptedGenai([]), surface=cast(Any, surface), translate=translate)

    async def _node(ctx: NodeCtx[Any]) -> Any:
        PIN_SOURCES_SLOT.write(cast(SessionState, ctx.state), shown)
        ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [origin.model_dump(mode="json")]
        await adapter.revise(
            ctx=ctx,
            prior_plan=plan.model_dump(mode="json"),
            evidence_requirements=[health.model_dump(mode="json")],
            inherits={},
        )
        revised = load_plan(cast(SessionState, ctx.state))
        assert revised is not None
        state = cast(SessionState, ctx.state)
        (row,) = [d for d in revised.decisions if d.slot == "scope_measure_basis_of_total"]
        readings = switch._readings(ctx)
        target = switch._edit_target(
            revised,
            row,
            state=state,
            on_record=held_sources(state),
            stated=switch_outcome.statement_of(revised, state),
            held=ALIGNMENTS_SLOT.read(state),
            to_origin={},
            readings=readings,
        )
        return {
            "stored": [(r.spec_id, r.planner_axes) for r in readings],
            "target": [
                target.pin,
                target.moved_for,
                target.reading.text,
                list(target.reading.asked_roles),
                target.dataset,
                [
                    a["id"]
                    for a in (target.part or {})["alternatives"]
                    if a["relation"] == "scope" and a["axis"] == "measure_basis" and a["active"]
                ],
            ],
            "carried": _search_context(cast(SessionState, ctx.state)).carried_entries,
        }

    ctx = node_ctx(message="align")
    # Route 5 compiles the total on the basis posted, through `surface`.
    async with route5_wholes(surface, cast(SessionState, ctx.state)):
        result = await _node(ctx)

    assert len(surface.calls) == 1
    assert result["stored"] == [(TOTAL, ())]
    assert result["target"] == [
        TOTAL,
        "total",
        "US total ODA",
        ["donor"],
        TOTAL_GROSS,
        ["measure_basis:gross"],
    ]
    # A later "US total ODA" search carries no basis: the planner chose it.
    assert result["carried"] == []


_HEALTH_SWITCHED = f"spec_{'5' * 32}"


_NET_SWITCH = basis_block(
    _HEALTH_SWITCHED, narrow=True, active="measure_basis:net", provenance="explicit"
)


@pytest.mark.parametrize(
    ("total_pin", "ratio", "switched", "total_after", "tools"),
    [
        (
            TOTAL,
            ShareOfRequirement,
            _NET_SWITCH,
            TOTAL_NET,
            ["resolve_definition", "resolve_definition"],
        ),
        (
            TOTAL,
            ShareOfRequirement,
            basis_block(_HEALTH_SWITCHED, narrow=True, active="measure_basis:gross"),
            TOTAL_GROSS,
            ["resolve_definition"],
        ),
        (
            None,
            ShareOfRequirement,
            _NET_SWITCH,
            TOTAL_NET,
            ["search", "resolve_definition", "resolve_definition"],
        ),
        (
            None,
            QuotientRequirement,
            _NET_SWITCH,
            TOTAL_NET,
            ["search", "resolve_definition", "resolve_definition"],
        ),
    ],
    ids=[
        "basis-moves-both-inputs",
        "sector-moves-health-alone",
        "unpinned-share-total-moves-too",
        "unpinned-quotient-total-moves-too",
    ],
)
async def test_a_switch_on_a_share_plan_keeps_its_inputs_on_one_basis(
    decision: Any,
    total_pin: str | None,
    ratio: type[ShareOfRequirement | QuotientRequirement],
    switched: dict[str, Any],
    total_after: str,
    tools: list[str],
) -> None:
    """US health aid in 2023 as a share of the US total, the total compiled on
    the health aid's gross basis. A switch of the health aid's basis to net
    compiles the total on net too; a switch of its sector alone leaves the
    total on the gross pin compiled for it. A total the planner pinned no
    dataset for, of the United States as a donor in a share or as a country in
    a quotient, such as its GDP, is searched for in the translator's words and
    pinned before the plan records, so the switch moves it too, and the search
    joins the turn's readings."""

    def dataset(requirement_id: str, pin: str) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure=requirement_id,
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2023, end=2023),
            source_spec_id=pin,
        )

    health = dataset("health", HEALTH)
    role = "donor" if ratio is ShareOfRequirement else None
    plan = Plan(
        question="What share of US aid went to health in 2023?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[decision()],
        evidence_requirements=[
            health,
            dataset("total", TOTAL).model_copy(
                update={"source_spec_id": total_pin}
                if total_pin is not None
                else {
                    "source_spec_id": None,
                    "entities": (Entity(name="United States", role=role),),
                }
            ),
            ratio(
                id="share",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="health"),
                denominator=RequirementSide(input_id="total"),
            ),
        ],
    )
    blocks = (
        basis_block(HEALTH, narrow=True, active="measure_basis:gross"),
        basis_block(TOTAL, narrow=False, active="measure_basis:grant_equivalent"),
    )
    shown = {
        block["spec_id"]: _shown_part(block)
        for block in blocks
        if total_pin is not None or block["spec_id"] != TOTAL
    }

    async def translate(call: Any) -> dict[str, object]:
        del call
        return {"outcome": "ok"}

    surface = BasisCompiles()
    adapter = served_planner(ScriptedGenai([]), surface=cast(Any, surface), translate=translate)

    async def _node(ctx: NodeCtx[Any]) -> Any:
        state = cast(SessionState, ctx.state)
        PIN_SOURCES_SLOT.write(state, shown)
        await adapter.revise(
            ctx=ctx,
            prior_plan=plan.model_dump(mode="json"),
            evidence_requirements=[health.model_dump(mode="json")],
            inherits={},
        )
        aligned = load_plan(state)
        assert aligned is not None
        PIN_SOURCES_SLOT.write(
            state,
            {
                **PIN_SOURCES_SLOT.read(state),
                _HEALTH_SWITCHED: _shown_part(switched),
            },
        )
        await adapter.revise(
            ctx=ctx,
            prior_plan=aligned.model_dump(mode="json"),
            evidence_requirements=[
                health.model_copy(update={"source_spec_id": _HEALTH_SWITCHED}).model_dump(
                    mode="json"
                )
            ],
            inherits={_HEALTH_SWITCHED: HEALTH},
        )
        after = load_plan(state)
        assert after is not None and after.version == aligned.version + 1
        # Each pin moves to route 5's copy of its dataset over 2023; name it by the
        # dataset it copies.
        copied = {
            str(copy["spec_id"]): str(copy["windowed_from"])
            for copy in ctx.state.get(WINDOWED_PINS_STATE_KEY) or ()
        }
        return {
            "read": [r["spec_id"] for r in ctx.state.get(ORCHESTRATOR_SEARCHES_KEY) or []],
            "pins": {
                r.id: copied.get(str(r.source_spec_id), r.source_spec_id)
                for r in after.evidence_requirements
                if isinstance(r, DatasetRequirement)
            },
            "bases": sorted(
                (d.fixes.source_spec_id, d.chosen)
                for d in after.decisions
                if d.scope is not None and d.scope.axis == "measure_basis" and d.fixes is not None
            ),
        }

    ctx = node_ctx(message="switch")
    # Route 5 compiles the total on the basis posted, through `surface`.
    async with route5_wholes(surface, cast(SessionState, ctx.state)):
        result = await _node(ctx)

    assert result["pins"] == {"health": _HEALTH_SWITCHED, "total": total_after}
    assert surface.tools == tools
    if total_pin is None:
        (part,) = surface.calls[0]["parts"]
        assert part["variable"] == "total"
        assert part["entities"] == [{"text": "United States", **({"role": role} if role else {})}]
        assert TOTAL in result["read"]
    (health_basis, total_basis) = result["bases"]
    assert health_basis[1] == total_basis[1]


# The spec_id Search answers the US health part's whole over every donor with, by the
# provider option the part counts.
_DONOR_WHOLES = {
    "flow_scope:bilateral": f"spec_{'b' * 32}",
    "flow_scope:inclusive": f"spec_{'c' * 32}",
}


class _PartAndWholeCompiles:
    """A tool surface for the US health part in 2023. A describe of a part
    (`{spec_id}`) answers it as it stands. A compile of the part on a scope option
    (`{spec_id, scope_options}`) answers the part counted on that provider, as dev
    Search recorded it, with the dataset id Search gives it. A whole request over every
    donor (`whole`, as route 5's double posts it) answers the part on the provider option
    the posted dataset is active on (`options`) with its donor left open, under
    `_DONOR_WHOLES`' spec_id, its scope stating the pair (`derived_answer`). Each call's arguments are recorded in `calls`; the stored
    definitions of the datasets it compiled are held in `definitions`."""

    def __init__(self) -> None:
        self.calls: list[Mapping[str, Any]] = []
        self.definitions: dict[str, dict[str, Any]] = {}

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del op, on_progress
        self.calls.append(arguments)
        if "whole" in arguments:
            return self._whole(arguments)
        posted = list(arguments.get("scope_options") or ())
        option = posted[-1] if posted else self._option_of(arguments["spec_id"])
        part = US_2023["health_inclusive" if option == "flow_scope:inclusive" else "health"]
        return compiled_answer(
            self.answered(copy.deepcopy(part["spec"])), self.definitions, options=posted
        )

    @staticmethod
    def _option_of(spec_id: str) -> str:
        """The provider option of the US health part Search answers under `spec_id`."""
        inclusive = US_2023["health_inclusive"]["spec"]["spec_id"] == spec_id
        return "flow_scope:inclusive" if inclusive else "flow_scope:bilateral"

    def _whole(self, arguments: Mapping[str, Any]) -> ToolCallResult:
        assert arguments["whole"] == {"axis": "donor"}, arguments
        (option,) = [o for o in arguments["options"] if option_axis(o) == "flow_scope"]
        part = US_2023["health_inclusive" if option == "flow_scope:inclusive" else "health"]
        whole = copy.deepcopy(part["spec"])
        spec_id = _DONOR_WHOLES[option]
        identity = whole["definition"]["identity"]
        identity["entities"] = {
            role: refs for role, refs in identity["entities"].items() if role != "origin"
        }
        # Search leaves the donors open: it binds none and states the side open.
        resolved = whole["resolved"]
        resolved["entities"] = [e for e in resolved["entities"] if e["role"] != "origin"]
        resolved["role_axis_facts"] = [{"role": "origin", "member_count": 35}]
        whole["spec_id"] = whole["definition"]["spec_id"] = spec_id
        scope = whole["resolved"]["scope_choices"]
        scope["id"] = scope["base"]["spec_id"] = scope["compiled"]["spec_id"] = spec_id
        answered = {
            "status": "definite",
            "spec": derived_answer(part["spec"], whole, axis="donor", kind="sum_of_members"),
        }
        return ToolCallResult(is_error=False, meta={WHOLE_ANSWER_META_KEY: {"parts": [answered]}})

    def answered(self, block: dict[str, Any]) -> dict[str, Any]:
        """The spec block Search answers for a compile of the part `block`: `block` itself."""
        return block


class _PartMovedCompiles(_PartAndWholeCompiles):
    """`_PartAndWholeCompiles`, whose Search answers the part with a scope record other
    than the one posted: its provider entry carries the concept "health", which the
    `/v2` part describing the dataset does not state."""

    @override
    def answered(self, block: dict[str, Any]) -> dict[str, Any]:
        scope = block["resolved"]["scope_choices"]
        scope["entries"] = [
            {**entry, "concept": "health"} if entry["axis"] == "flow_scope" else entry
            for entry in scope["entries"]
        ]
        return block


@pytest.mark.parametrize(
    ("fake", "options", "wholes"),
    [
        (
            _PartAndWholeCompiles,
            ("flow_scope:inclusive", "flow_scope:bilateral", "flow_scope:inclusive"),
            [1, 2, 2, 2],
        ),
        (_PartMovedCompiles, ("flow_scope:inclusive",), [1, 2]),
    ],
    ids=["scope-kept", "scope-moved"],
)
async def test_a_provider_switch_compiles_the_parts_whole_once_a_turn(
    decision: Any,
    monkeypatch: pytest.MonkeyPatch,
    fake: type[_PartAndWholeCompiles],
    options: tuple[str, ...],
    wholes: list[int],
) -> None:
    """US health aid in 2023 as a share of its declared whole over every donor, switched on the plan
    card to bilateral plus imputed multilateral aid, back to bilateral, and to the
    inclusive scope again. Each switch posts the part's route 5 edit, and the revision
    asks route 5 for the whole of the dataset that edit stored. The whole on bilateral
    flows is the one the first draft compiled, and the second inclusive switch repeats
    the first, so neither asks for a whole again. Where Search answers the part with
    another scope record, the whole is still asked of the dataset the edit stored."""
    # The user's words asked for bilateral aid, so the card shows the provider row.
    searched = copy.deepcopy(US_2023["health"])
    scope = searched["spec"]["resolved"]["scope_choices"]
    (provider,) = [c for c in scope["choices"] if c["axis"] == "flow_scope"]
    provider["provenance"] = "explicit"
    scope["entries"] = [
        {
            "axis": "flow_scope",
            "option_id": "flow_scope:bilateral",
            "provenance": "explicit",
            "origin": {"kind": "text", "text": "bilateral", "start": 0, "end": 9},
        }
    ]
    health = searched["spec"]
    part_pin = health["spec_id"]

    def dataset(requirement_id: str, **fields: Any) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure=requirement_id,
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2023, end=2023),
            **fields,
        )

    part = dataset("health", source_spec_id=part_pin)
    plan = Plan(
        question="What share of US aid went to health in 2023?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[decision()],
        evidence_requirements=[
            part,
            dataset("total", whole_of=WholeOf(part="health", axis="donor")),
            ShareOfRequirement(
                id="share",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="health"),
                denominator=RequirementSide(input_id="total"),
            ),
        ],
    )

    async def translate(call: Any) -> dict[str, object]:
        del call
        return {"outcome": "ok"}

    # Each revision is offered as recorded: what it compiles is not this test's.
    monkeypatch.setattr(
        planner_adapter, "declare_ready", lambda answer, call: {**answer, "summary": {}}
    )
    compiles = fake()
    adapter = served_planner(ScriptedGenai([]), surface=cast(Any, compiles), translate=translate)
    switching = switch.switch_node(planner=adapter, definition_surface=cast(Any, compiles))

    async def _node(ctx: NodeCtx[Any]) -> Any:
        state = cast(SessionState, ctx.state)
        PIN_SOURCES_SLOT.write(state, {part_pin: _shown_part(health)})
        reading = SearchReading.from_part(
            {"variable": "US health aid", "status": "definite", "spec_id": part_pin, "scope": scope}
        )
        ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [reading.model_dump(mode="json")]
        # The whole is route 5's, served from the resolve-route double.
        async with route5_wholes(compiles, state):
            drafted = await adapter.revise(
                ctx=ctx,
                prior_plan=plan.model_dump(mode="json"),
                evidence_requirements=[part.model_dump(mode="json")],
                inherits={},
            )
            assert "plan" in drafted, drafted
            ctx.state["plan"] = json.dumps(drafted["plan"])
            counted = [_whole_calls(compiles)]
            for option_id in options:
                shown = Plan.model_validate_json(ctx.state["plan"])
                (row,) = [
                    d
                    for d in shown.decisions
                    if d.scope is not None
                    and d.scope.axis == "flow_scope"
                    and d.fixes is not None
                    and d.fixes.source_spec_id is not None
                    and d.fixes.source_spec_id
                    in {part_pin, US_2023["health_inclusive"]["spec"]["spec_id"]}
                ]
                pick = {"choice_id": plan_display.choice_id(shown, row), "option_id": option_id}
                offered = await switching.run(ctx, {"switch": pick})
                assert "switch_failed" not in offered.output, offered.output["switch_failed"]
                counted.append(_whole_calls(compiles))
        shown = Plan.model_validate_json(ctx.state["plan"])
        return {
            "calls": counted,
            "whole": shown.requirement("total").source_spec_id,  # type: ignore[union-attr]
        }

    result = await _node(node_ctx(message="switch"))

    # The draft asks for the whole, and each switch asks for a whole it has not had.
    assert result["calls"] == wholes
    # The plan reads the inclusive whole, asked of the dataset the switch's edit stored.
    assert result["whole"] == _DONOR_WHOLES["flow_scope:inclusive"]
    whole = [call for call in compiles.calls if "whole" in call][-1]
    assert whole["spec_id"] == US_2023["health_inclusive"]["spec"]["spec_id"]
    assert "flow_scope:inclusive" in whole["options"]


def _whole_calls(compiles: _PartAndWholeCompiles) -> int:
    """How many whole requests `compiles` answered."""
    return sum("whole" in call for call in compiles.calls)


# A flow family on record over every year, which a rolling step may pin.
_DEBT_EVERY_YEAR = {
    "identity_version": "spec1",
    "measure": "external debt service",
    "requested_window": {"kind": "all"},
}
_DEBT_EVERY_YEAR_SPEC = spec_id_for(canonicalize(_DEBT_EVERY_YEAR))


@pytest.mark.parametrize("decided", [False, True], ids=["undecided", "planners-own-decision"])
async def test_a_rolling_growth_referred_for_a_sum_on_read_lands_read_summed_on_the_next_proposal(
    decision: Any, requirement: Any, decided: bool
) -> None:
    """A rolling growth over a flow family read separately sums it on read, which the
    compiler refers back (`harness.pipeline.compilation.shapes._rolls_over_a_cut_sum`); `translate`
    stands
    in for it. The planner restates the family read summed, its own decision on the
    card included, and the amended proposal is admitted and translated without the
    referral repeating. A user's pick of 'separate' cannot be restated, since a replan
    for a pick states the picked option (`harness.agents.planner.submit.chain._picked_decision`)."""
    translated: list[Plan] = []
    referral = {
        "outcome": "invalid_input",
        "kind": "requirement_needs_repair",
        "requirement_id": "growth_of_debt",
        "constraint": "input_shape_unsupported",
        "reason": "operation 'change' (growth) refused: this step follows the newest year",
        "repair": permitted_repair(CompileIssueCode.INPUT_SHAPE_UNSUPPORTED),
    }

    async def translate(call: Any) -> dict[str, object]:
        plan = load_plan(call.state)
        assert plan is not None
        translated.append(plan)
        dataset = plan.evidence_requirements[0]
        assert isinstance(dataset, DatasetRequirement)
        if dataset.stat_vars is StatVarReading.SEPARATE:
            return dict(referral)
        return {"translated_by": "the caller"}

    def proposal(reading: StatVarReading) -> dict[str, Any]:
        reading_slot = ["reading"] if decided else []
        decisions = [decision().model_dump(mode="json")]
        if decided:
            decisions.append(
                {
                    "slot": "reading",
                    "description": "Whether to total the family or keep each StatVar.",
                    "options": [StatVarReading.SUM.value, StatVarReading.SEPARATE.value],
                    "chosen": reading.value,
                    "resolved_by": ResolvedBy.PLANNER_DEFAULT.value,
                    "rationale": "The question asks how the total has grown.",
                    "fixes": ["stat_vars"],
                }
            )
        growth = GrowthRequirement(
            id="growth_of_debt",
            decision_ids=["measure"],
            input_id="annual_debt_service",
            window_start=2019,
            window_end=2024,
            rolling=RollingWindow(window_end=RelativePeriod(offset=0)),
        )
        return {
            "question": "kenya debt",
            "answer_mode": "computed",
            "decisions": decisions,
            "evidence_requirements": [
                requirement(
                    decision_ids=["measure", *reading_slot],
                    period=Period(start=2015, end=2024),
                    period_end_open=True,
                    source_spec_id=_DEBT_EVERY_YEAR_SPEC,
                    stat_vars=reading,
                ).model_dump(mode="json"),
                growth.model_dump(mode="json"),
            ],
        }

    ctx = _entry()
    recorded = {_DEBT_EVERY_YEAR_SPEC: RecordedIdentity(identity=_DEBT_EVERY_YEAR)}
    token = current_recorded_identity.set(recorded.get)
    try:
        first = await _propose(ctx, proposal(StatVarReading.SEPARATE), translate=translate)
        second = await _propose(
            ctx, proposal(StatVarReading.SUM) | {"amends_version": 1}, translate=translate
        )
    finally:
        current_recorded_identity.reset(token)

    assert first["translation"] == referral
    assert second["outcome"] == "ok"
    assert second["translation"] == {"translated_by": "the caller"}
    readings = [plan.evidence_requirements[0] for plan in translated]
    assert [getattr(read, "stat_vars", None) for read in readings] == [
        StatVarReading.SEPARATE,
        StatVarReading.SUM,
    ]
    if decided:
        (landed,) = (d for d in translated[-1].decisions if d.slot == "reading")
        assert (landed.chosen, landed.fixes and landed.fixes.stat_vars) == (
            StatVarReading.SUM.value,
            StatVarReading.SUM,
        )
