"""Tool functions are called directly against a fake tool context. `_translate` stands in for the
translator, through the real `Plan.with_translation`.

`_FakeToolContext` has no `tool_confirmation`, so a body that read it would raise `AttributeError`.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import functools
import gc
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast, override

import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.definitions.edits import MAX_IDENTITY_BYTES, windowed_identity
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.server import mcp as data_mcp
from harness.agents.host.answers import RevisionSession
from harness.agents.host.surface import child_executor
from harness.agents.host.switch_outcome import as_authored
from harness.agents.planner import tools as planner_tool_functions
from harness.agents.planner.authored import authored_answer
from harness.agents.planner.call import CallSession, elected_spec_ids, prices_chosen
from harness.agents.planner.reads import source_reads as planner_source_reads
from harness.agents.planner.reads.reading_pins import _pin_sources
from harness.agents.planner.reads.source_reads import read_full_history, with_source_reads
from harness.agents.planner.submit import chain as submission_service
from harness.agents.planner.submit.alignment import bases as bases_
from harness.agents.planner.submit.alignment import derivations
from harness.agents.planner.submit.alignment import pins as pins_
from harness.agents.planner.submit.alignment.bases import SourceReadings, held_origin
from harness.agents.planner.submit.alignment.pins import (
    SEARCHED_PINS_STATE_KEY,
    Realignment,
    WindowWanted,
    save_aligned_pin,
    searched_pins,
    windows_wanted,
)
from harness.agents.planner.submit.chain import (
    _window_pins,
    first_year_reads,
    scope_choice_decisions,
)
from harness.agents.planner.submit.held import resolve_intent
from harness.agents.planner.submit.pins import (
    COMBINATION_OPTIONS,
    COMBINE_OPTION,
    _answer_pin_holding,
    _choice_not_offered,
    _combination_unasked,
    _entity_dcid_unoffered,
    _entity_dcid_unpicked,
    _source_ref_unpicked,
    repinned_decisions,
)
from harness.agents.planner.tools import (
    ASK_ACCEPTED,
    PENDING_ASK_STATE_KEY,
    ask_refusal,
    load_pending_ask,
    ready_and_end,
)
from harness.cards.plan_card import populations as populations_
from harness.cards.plan_card.display import (
    card_questions,
    plan_words,
    shown_decisions,
    switchable_decision,
)
from harness.cards.plan_card.sentence_tables import PlanWords, refusal_reason, refusal_sentence
from harness.cards.records.plan import RecordedIdentity
from harness.cards.records.text import SearchReading, periods
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.compilation.state import sources_named_by_parts, wholes_on_their_sources
from harness.pipeline.evidence.check import check_evidence, errors
from harness.pipeline.evidence.entities import (
    RetrievalEvidence,
    named_members,
    resolve_group,
    resolve_name,
)
from harness.pipeline.evidence.series import evidence_from_source
from harness.pipeline.prices import (
    PRICES_OPTIONS,
    AnsweredPart,
    Parts,
    PricesChoice,
    plan_held_choices,
    prices_decisions,
    row_members_left,
    whole_unit_slots,
)
from harness.pipeline.results import Outcome, ProblemCode, problem
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import (
    ToolCallResult,
    ToolSurface,
    ToolSurfaceUnavailableError,
)
from harness.pipeline.translation.discovery.deadline import DefinitionNotResolvedError
from harness.pipeline.translation.discovery.discover_source import build_discover_source
from harness.pipeline.translation.discovery.log import (
    DiscoveryLog,
    DiscoveryRecord,
    load_log,
    save_log,
)
from harness.pipeline.translation.discovery.resolution import resolving_once
from harness.pipeline.translation.mechanical import build_translation
from harness.pipeline.translation.referral import (
    ENTITY_CHOICE_REPAIR,
    REPAIR_OF,
    Referral,
    ReferralKind,
    StalePin,
    load_referral,
    save_referral,
)
from harness.plan.checks.references import AnswerMode, WholeSum
from harness.plan.model.asks import AskBreakdown
from harness.plan.model.decisions import (
    MAX_DECISION_DESCRIPTION_CHARS,
    MAX_DECISION_RATIONALE_CHARS,
    Decision,
    DecisionFixes,
    PlanStatus,
    ResolvedBy,
    fix_disagreements,
    is_scope_choice,
    is_search_pin,
    pin_slot_moves,
    scope_choice_slot,
    search_pin_slot,
)
from harness.plan.model.plan import (
    Plan,
    authored,
    compiled_source,
    covered,
    plan_revision,
    split_of,
    stored_plan,
    with_authored_requirements,
)
from harness.plan.model.requirements import (
    MAX_PLAN_DECISIONS,
    MAX_PLAN_REQUIREMENTS,
    AggregateRequirement,
    AskAnswer,
    ComparisonRequirement,
    DatasetRequirement,
    Decline,
    Entity,
    EvidenceRequirement,
    FilterRequirement,
    FirstYear,
    GrowthRequirement,
    JoinRequirement,
    QuotientRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
    Unit,
    UnsupportedOperation,
    WholeOf,
    inputs_of,
    is_dataset,
    open_window,
    whole_on_source,
    whole_side,
)
from harness.plan.model.text import MAX_PLAN_RECORD_CHARS, MAX_QUESTION_CHARS
from harness.plan.search.alternatives import (
    DatasetWhole,
    answered_part,
    part_alternatives,
)
from harness.plan.search.answer import block_source, entry_block, outcome_from_answer
from harness.plan.search.envelope import (
    ANSWER_ENTRY_KEY,
    PROVIDER_ACCOUNT,
    DiscoveryStatus,
)
from harness.plan.search.groups import named_by_part
from harness.plan.search.scope_choices import PLANNER_AXES_BLOCK_KEY, option_axis
from harness.plan.state.held_plan import load_plan, save_plan
from harness.plan.state.plan_slots import (
    ALIGNED_PINS_STATE_KEY,
    AMENDMENT_ENTRY_STATE_KEY,
    ASK_BREAKDOWNS_STATE_KEY,
    ASKS_ACROSS_YEARS_STATE_KEY,
    ASKS_STATE_KEY,
    MAX_PLAN_ROUNDS,
    MINTED_WINDOWS_SLOT,
    MINTED_WINDOWS_STATE_KEY,
    OPTIONAL_DECLINES_SLOT,
    OWED_ASKS_SLOT,
    PIN_SOURCES_SLOT,
    PIN_SOURCES_STATE_KEY,
    PIN_VERDICTS_SLOT,
    PLAN_ROUNDS_SLOT,
    PLAN_ROUNDS_STATE_KEY,
    PLAN_STATE_KEY,
    REFUSED_SPECS_STATE_KEY,
    SPEC_SEARCHED_STATE_KEY,
    UNSUPPORTED_SLOT,
    WINDOWED_PINS_SLOT,
    WINDOWED_PINS_STATE_KEY,
    AlignedPin,
    FullHistory,
    MintedWindow,
    OwedAsk,
    PinSource,
    RefusedSpec,
    WindowedPin,
    aligned_pins,
    clear_plan,
    clear_unsupported,
    current_discovery_time_left,
    current_recorded_identity,
    dataset_window,
    identity_on_record,
    identity_or_refusal,
    period_window,
    record_optional_decline,
    record_unsupported,
    save_full_history,
    save_refused_specs,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import compile_warnings, held_sources
from harness.plan.terms.operations import (
    AggregateOperation,
    RetrieveOperation,
    Translation,
)
from harness.plan.terms.parties import (
    PARTY_ROLES,
    BreakdownWord,
    PartyRole,
    flow_side,
    party_role,
)
from harness.plan.terms.records import (
    MAX_ENTITIES,
    AmbiguousEntityReading,
    AmbiguousSourceReading,
    Breakdown,
    BreakdownDimension,
    DenominatorScope,
    EntityCandidate,
    EntityIn,
    EntityKey,
    EvidenceIssue,
    EvidenceIssueCode,
    GroupBy,
    LeftOut,
    MemberIn,
    Period,
    PeriodThreshold,
    RankAmong,
    RankDirection,
    Reduction,
    RelativePeriod,
    RollingWindow,
    Severity,
    SourceNameCandidate,
    StatVarReading,
)
from harness.plan.terms.workflow import (
    EvidenceBinding,
    SelectedSource,
    ToolId,
    Workflow,
    WorkflowStep,
)
from harness.plan.texts import PLANNER_ASK
from harness.studio.translate.recording import RecordingExecutor
from harness.studio.translate.translator import Translator
from harness.tools.search import _search_context
from harness.turn import transcript
from harness.turn.conversation.state import ConversationState
from harness.turn.events import Paused
from harness.turn.segment import wire_id
from harness.turn.slots.keys import ORCHESTRATOR_SEARCHES_KEY, ORCHESTRATOR_UNIT_READ_KEY
from harness.turn.slots.searches import store_search
from harness.turn.slots.units import (
    compiled_counts,
    definitions_on_record,
    record_unit_read,
    record_unit_served,
    record_units_reread,
)
from harness.turn.store import AgentRecord
from harness.wire.units import UnitChoice
from pydantic import ValidationError
from pydantic_core import to_jsonable_python
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import DataMcpDefinitions, described_part
from testkit.harness.turn_driver import unconnected_store

from ...support.agents.basis_alignment import (
    HEALTH,
    HEALTH_GROSS,
    TOTAL,
    TOTAL_BILATERAL,
    TOTAL_GROSS,
    TOTAL_GROSS_BILATERAL,
    TOTAL_NET,
    BasisCompiles,
    Overlapping,
    ProviderCompiles,
    WholeCompiles,
    basis_block,
    dac1_with_contributions,
    derived_answer,
    provider_block,
    total_without_bilateral,
    us_2023_block,
)
from ...support.agents.context_probe import plan_record
from ...support.agents.decision_drafts import drafts
from ...support.agents.planner_agent import (
    _AID_AND_DEBT,
    _ASK_PAUSE_ID,
    _COMPARE,
    _CONSTANT_GROSS,
    _EUR,
    _EUR_READ,
    _FRANCE_KENYA,
    _GROSS,
    _GROSS_2020,
    _PART,
    _SHARE,
    _SUM,
    _SUM_BLOCKS,
    _TOTAL,
    _UNIT_OTHER,
    _UNIT_QUESTION,
    _US_MULTILATERAL,
    _US_TOTAL,
    _WHOLE,
    CRS,
    DAC2A,
    IDS,
    IMPUTED,
    NEW_FLOWS,
    SPEC_GHANA_AID,
    SPEC_GHANA_DEBT,
    DecisionFactory,
    RequirementFactory,
    _another_part,
    _ask_response,
    _clarify_answer_event,
    _clarify_ask_event,
    _combination_asked,
    _constant_block,
    _dac_countries,
    _difference,
    _FakeToolContext,
    _french_dac1,
    _keeping_its_own,
    _malaria_block,
    _named,
    _offering_constant,
    _option,
    _over_period,
    _pins,
    _prices_ask_events,
    _read_in,
    _reduced,
    _referred_event,
    _searched_in_words,
    _SearchRefused,
    _share,
    _sum_of_two_sources,
    _unit_answered,
    _us_2023,
    _us_block,
    block_part,
    compile_edit,
    compiles_among,
    held_copy_id,
    held_definition,
    held_part,
    held_source,
    held_window,
    hold_described,
    import_dataset,
    import_described,
    show_dataset,
    show_described,
    show_edit,
    show_part,
    show_parts,
    shown_as_parts,
)
from ...support.agents.planner_tools import (
    PlannerTool,
    call_planner_tool,
    end_run_on,
    planner_tools,
    serve_planner_tool,
    session_call,
    with_window_copies,
)
from ...support.agents.route5_wholes import (
    RELEASE,
    SETTLED_BY,
    WHOLE_ANSWER_META_KEY,
    CompilesAmong,
    Route5Edits,
    compiled_answer,
    definition_of,
    edited_id,
    minted_id,
    route5_whole,
    route5_wholes,
    through_route5,
    window_copy_id,
)
from ...support.agents.session_events import (
    merged,
    model_response,
    one_answer,
    response_event,
    tool_answers,
    tool_call,
    turn_pause,
    user_answer,
)
from ...support.cards.turn_records import (
    switchable_scope,
)
from ...support.pipeline.unreachable_surface import unreachable_surface
from ...support.plan.split_plan import split_draft

DerivedRequirementFactory = Callable[..., AggregateRequirement]
RequirementPair = tuple[EvidenceRequirement, ...]

SIMPLE_TOOLS = (PLANNER_ASK, "propose_plan")

SPEC = "spec_" + "a" * 32
POPULATION_SPEC = "spec_" + "c" * 32

DEFAULT_STEPS = [
    {
        "id": "debt",
        "tool": "data-mcp.get_data",
        "args": {"spec_id": SPEC},
        "bindings": {},
    },
    {
        "id": "totals",
        "tool": "analysis-mcp.aggregate",
        "args": {"aggregation": "sum", "group_by": ["time_period"]},
        "bindings": {"frame_ref": {"from_step": "debt", "output": "frame_ref"}},
    },
]
DEFAULT_SOURCES = [{"spec_id": SPEC, "sentence": "external debt service"}]

# The referral kinds the user decides (`harness.pipeline.translation.referral.USER_DECIDES`).
HANDED_BACK_KINDS = (
    ReferralKind.REQUIREMENT_UNMEETABLE,
    ReferralKind.UNSUPPORTED_ASK,
    ReferralKind.SOURCE_NAME_AMBIGUOUS,
)


def _ask_event(candidates: list[dict[str, str]], *, call_id: str = "call-1") -> AgentRecord:
    """The shape `harness.agents.planner.call.elected_spec_ids` pairs with a matching
    `_answer_event`.
    """
    return model_response(tool_call(call_id, PLANNER_ASK, {"candidates": candidates}))


def _answer_event(spec_id: str, *, call_id: str = "call-1") -> AgentRecord:
    return user_answer(call_id, one_answer({"spec_id": spec_id}))


def _event_of(*records: AgentRecord) -> AgentRecord:
    """As the planner host writes the calls of one model response, or the answers of its tools,
    together.
    """
    return merged(*records)


def _ask_answered_events(
    result: Any = "use current prices", *, call_id: str = "ask-1"
) -> list[AgentRecord]:
    """A user's free-text answer leaves these two records in the transcript."""
    return [_ask_event([], call_id=call_id), _ask_response(call_id, {"result": result})]


def _legacy_clarify_ask_event(candidates: list[dict[str, str]]) -> AgentRecord:
    return turn_pause("ask", _ASK_PAUSE_ID, {"candidates": candidates})


_SKIPPED = {"kind": "skipped"}


def _legacy_clarify_answer_event(spec_id: str) -> AgentRecord:
    return user_answer(_ASK_PAUSE_ID, one_answer({"spec_id": spec_id}))


async def _no_executor(*, tool: str, args: dict[str, object]) -> dict[str, object]:
    raise AssertionError(f"no executor call expected: {tool}({args})")


def _studio_translator() -> Translator:
    """It runs no plan step."""
    return Translator(
        conversation=ConversationState(conversation_id="c1"),
        recorder=RecordingExecutor(_no_executor, store=unconnected_store()),
    )


def _show(
    ctx: _FakeToolContext, spec_id: str, *, settled: bool = True, earlier_turn: bool = False
) -> None:
    sources = PIN_SOURCES_SLOT.read(ctx.state)
    sources[spec_id] = PinSource(settled=settled, earlier_turn=earlier_turn)
    PIN_SOURCES_SLOT.write(ctx.state, sources)


async def _propose_translated(
    tools: dict[str, PlannerTool],
    ctx: object,
    decision: Decision,
    requirements: Sequence[EvidenceRequirement],
    **intent: Any,
) -> dict[str, object]:
    return await cast(
        "Awaitable[dict[str, object]]", _propose(tools, ctx, decision, requirements, **intent)
    )


def _propose(
    tools: dict[str, PlannerTool],
    ctx: object,
    decision: Decision,
    requirements: Sequence[EvidenceRequirement],
    *,
    question: str = "q",
    answer_mode: AnswerMode | None = AnswerMode.COMPUTED,
    amends_version: int | None = None,
) -> dict[str, object]:
    """Where `ctx` has a plan, `amends_version` defaults to its version, since the tool requires a
    patch to state it. A test about a wrong or missing intent calls `propose_plan` through
    `call_planner_tool`.
    """
    recorded = load_plan(ctx.state)  # type: ignore[attr-defined]
    if amends_version is None and recorded is not None:
        amends_version = recorded.version
    return call_planner_tool(
        tools["propose_plan"],
        question=question,
        answer_mode=answer_mode,
        decisions=drafts([decision]),
        evidence_requirements=list(requirements),
        amends_version=amends_version,
        tool_context=ctx,
    )


def _translate(
    ctx: object,
    *,
    searched_as: str | None = None,
    warnings: Sequence[EvidenceIssue] = (),
    reduction: Reduction = Reduction.SUM,
) -> Plan:
    """`searched_as` and `warnings` land on the workflow as discovery and the compiler would leave
    them. `reduction` has to match the derived requirement's, or `with_translation` refuses it.
    """
    state = ctx.state  # type: ignore[attr-defined]
    draft = load_plan(state)
    assert draft is not None
    dataset = next(r for r in draft.evidence_requirements if is_dataset(r))
    (derived,) = [r for r in draft.evidence_requirements if not is_dataset(r)]
    translation = Translation(
        operations=[
            RetrieveOperation(id="debt", requirement_id=dataset.id, spec_id=SPEC),
            AggregateOperation(
                id="totals",
                requirement_id=derived.id,
                input="debt",
                reduction=reduction,
                group_by=(GroupBy.PERIOD,),
            ),
        ],
        terminal=["totals"],
    )
    workflow = Workflow(
        steps=[
            WorkflowStep(
                id="debt",
                operation_id="debt",
                tool=ToolId(server="data-mcp", name="get_data"),
                args={"spec_id": SPEC},
                input_schema_hash="hash",
            ),
            WorkflowStep(
                id="totals",
                operation_id="totals",
                tool=ToolId(server="analysis-mcp", name="aggregate"),
                args={"aggregation": "sum", "group_by": ["time_period"]},
                bindings={"frame_ref": {"from_step": "debt", "output": "frame_ref"}},
                input_schema_hash="hash",
            ),
        ],
        sources=[
            SelectedSource(
                spec_id=SPEC,
                sentence="external debt service",
                searched_as=searched_as,
                has_data=True,
            )
        ],
        evidence_bindings=[
            EvidenceBinding(requirement_id=dataset.id, step_id="debt", spec_id=SPEC)
        ],
        terminal_steps=["totals"],
        warnings=tuple(warnings),
    )
    translated = draft.with_translation(translation=translation, workflow=workflow)
    save_plan(state, translated)
    return translated


def _declare(ctx: _FakeToolContext) -> dict[str, object]:
    return ready_and_end(
        {"outcome": Outcome.OK.value, "translation": {"outcome": "ok"}},
        session_call(ctx),
        end_run_on(ctx),
    )


def _tool_args(
    tool_name: str, decision: Decision, requirements: RequirementPair
) -> dict[str, object]:
    by_tool: dict[str, dict[str, object]] = {
        PLANNER_ASK: {
            "message": "Which source did you mean?",
            "candidates": [{"spec_id": SPEC, "label": "a candidate"}],
        },
        "propose_plan": {
            "question": "q",
            "decisions": drafts([decision]),
            "evidence_requirements": list(requirements),
            "amends_version": 1,
        },
    }
    return by_tool[tool_name]


async def test_a_proposal_that_compiles_declares_the_plan_ready(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # It asks for no confirmation and ends the planner's run, so no model call follows.
    async def compiling(call: Any) -> dict[str, object]:
        _translate(call)
        return {"outcome": Outcome.OK.value}

    tools = planner_tools(translate=compiling)
    ctx = _FakeToolContext()

    result = await _propose_translated(tools, ctx, decision(), requirements)

    translated = load_plan(ctx.state)
    assert translated is not None
    assert result["outcome"] == Outcome.OK.value
    assert result["translation"] == {"outcome": Outcome.OK.value}
    assert "submission" not in result
    assert result["summary"] == {
        "version": 1,
        "revision": plan_revision(translated),
        "warnings": [],
    }
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.status == PlanStatus.PENDING_APPROVAL
    assert stored.approved_revision is None
    assert ctx.run_ended is True


def test_two_plans_differing_only_in_a_reduction_carry_different_revisions(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
) -> None:
    # Plans differing only in a `reduction` need different revisions, or one approval key would
    # cover both.
    summed_ctx = _FakeToolContext()
    averaged_ctx = _FakeToolContext()
    tools = planner_tools()
    _propose(
        tools, summed_ctx, decision(), (requirement(), derived_requirement(reduction=Reduction.SUM))
    )
    _translate(summed_ctx, reduction=Reduction.SUM)
    _propose(
        tools,
        averaged_ctx,
        decision(),
        (requirement(), derived_requirement(reduction=Reduction.MEAN)),
    )
    _translate(averaged_ctx, reduction=Reduction.MEAN)

    summed = _declare(summed_ctx)
    averaged = _declare(averaged_ctx)

    assert summed["summary"]["version"] == averaged["summary"]["version"] == 1
    assert summed["summary"]["revision"] != averaged["summary"]["revision"]


def test_a_blocked_plan_is_refused_before_it_reaches_the_summary(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)

    result = _declare(ctx)

    assert result["submission"]["code"] == ProblemCode.WORKFLOW_MISSING.value  # type: ignore[index]
    assert "summary" not in result
    assert not ctx.run_ended


def test_the_summary_carries_every_warning_the_compiler_let_through(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    warning = EvidenceIssue(
        code=EvidenceIssueCode.WINDOW_SHORT,
        severity=Severity.WARNING,
        requirement_id="annual_debt_service",
        detail="the source covers 2015-2022, the requirement asks for 2015-2024",
    )
    _translate(ctx, warnings=[warning])

    result = _declare(ctx)

    assert result["summary"]["warnings"] == [warning.model_dump(mode="json")]


def _reject(ctx: Any) -> None:
    """Store the plan on record as rejected, a status a stored conversation may hold."""
    plan = load_plan(ctx.state)
    assert plan is not None
    save_plan(ctx.state, plan.model_copy(update={"status": PlanStatus.REJECTED}))


def test_a_rejected_plan_is_never_declared_ready(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    _translate(ctx)
    _reject(ctx)

    result = _declare(ctx)

    blocked = cast("dict[str, Any]", result["submission"])
    assert blocked["code"] == ProblemCode.PLAN_REJECTED.value
    assert blocked["action"]["call"] == "propose_plan"
    assert "summary" not in result
    assert not ctx.run_ended


@pytest.mark.parametrize(
    "reach",
    [
        lambda plan: plan.approve(at=datetime.now(UTC)),
        lambda plan: plan.approve(at=datetime.now(UTC)).start_execution(),
        lambda plan: plan.approve(at=datetime.now(UTC)).start_execution().complete(),
        lambda plan: plan.approve(at=datetime.now(UTC)).start_execution().fail(),
    ],
    ids=["approved", "executing", "completed", "failed"],
)
def test_a_plan_not_awaiting_approval_is_never_declared_ready(
    reach: Callable[[Plan], Plan], decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # `harness.graph.nodes.execute` hands a `FAILED` plan back with its workflow. Approving it
    # unchanged would raise inside `Plan.approve`, which requires `PENDING_APPROVAL`.
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    translated = _translate(ctx)
    advanced = reach(translated)
    save_plan(ctx.state, advanced)

    result = _declare(ctx)

    blocked = cast("dict[str, Any]", result["submission"])
    assert blocked["outcome"] == Outcome.REFUSED.value
    assert blocked["code"] == ProblemCode.TRANSITION_REFUSED.value
    assert blocked["action"]["call"] == "propose_plan"
    assert "summary" not in result
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.status == advanced.status


async def test_a_translation_that_did_not_compile_declares_nothing(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # Nothing has been compiled to run, so declaring the draft ready would put nothing real in front
    # of the user.
    async def unavailable(call: Any) -> dict[str, object]:
        del call
        return {"outcome": "refused", "code": "surface_unavailable", "message": "m"}

    tools = planner_tools(translate=unavailable)
    ctx = _FakeToolContext()

    result = await _propose_translated(tools, ctx, decision(), requirements)

    assert result["translation"] == {
        "outcome": "refused",
        "code": "surface_unavailable",
        "message": "m",
    }
    assert "summary" not in result
    assert "submission" not in result
    assert not ctx.run_ended
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.status == PlanStatus.DRAFT


def test_a_plan_with_a_pending_referral_is_never_declared_ready(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    _translate(ctx)
    dataset, _derived = requirements
    referral = Referral(
        kind=ReferralKind.NO_DATA, reason="no data found", requirement_id=dataset.id
    )
    save_referral(ctx.state, referral)

    result = _declare(ctx)

    blocked = cast("dict[str, Any]", result["submission"])
    assert blocked["code"] == ProblemCode.REFERRAL_PENDING.value
    assert blocked["action"]["call"] == "propose_plan"
    assert blocked["detail"]["referral"]["kind"] == ReferralKind.NO_DATA.value
    assert "summary" not in result


def _declare_over_a_handed_back_plan(
    decision: DecisionFactory,
    requirements: RequirementPair,
    kind: ReferralKind,
    *,
    answered: bool = False,
) -> dict[str, Any]:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    _translate(ctx)
    dataset, _derived = requirements
    _hand_back(ctx, kind, dataset.id)
    if answered:
        ctx.records.extend(_ask_answered_events())
    return cast("dict[str, Any]", _declare(ctx)["submission"])


@pytest.mark.parametrize("kind", HANDED_BACK_KINDS)
def test_the_gate_sends_the_planner_to_the_user_over_an_unanswered_referral(
    decision: DecisionFactory, requirements: RequirementPair, kind: ReferralKind
) -> None:
    result = _declare_over_a_handed_back_plan(decision, requirements, kind)

    assert result["code"] == ProblemCode.REFERRAL_PENDING.value
    assert result["action"]["call"] == PLANNER_ASK


@pytest.mark.parametrize("kind", HANDED_BACK_KINDS)
def test_the_gate_sends_the_planner_to_propose_once_the_user_has_answered(
    decision: DecisionFactory, requirements: RequirementPair, kind: ReferralKind
) -> None:
    result = _declare_over_a_handed_back_plan(decision, requirements, kind, answered=True)

    assert result["code"] == ProblemCode.REFERRAL_PENDING.value
    assert result["action"]["call"] == "propose_plan"


@pytest.mark.parametrize("kind", [kind for kind in ReferralKind if kind not in HANDED_BACK_KINDS])
def test_the_gate_sends_the_planner_to_propose_over_a_referral_it_settles_itself(
    decision: DecisionFactory, requirements: RequirementPair, kind: ReferralKind
) -> None:
    result = _declare_over_a_handed_back_plan(decision, requirements, kind)

    assert result["code"] == ProblemCode.REFERRAL_PENDING.value
    assert result["action"]["call"] == "propose_plan"


@pytest.mark.parametrize(
    ("tool_name", "body_result_key"),
    [
        ("propose_plan", "version"),
    ],
)
async def test_the_other_planner_tools_run_through_serve_tool(
    tool_name: str,
    body_result_key: str,
    decision: DecisionFactory,
    requirements: RequirementPair,
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)

    result = await serve_planner_tool(
        tools[tool_name], args=_tool_args(tool_name, decision(), requirements), tool_context=ctx
    )

    assert body_result_key in result


async def test_no_planner_tool_writes_pending_approval(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # Session state has no owner for a key, so this test keeps the invariant that only the
    # translator writes `PENDING_APPROVAL`.
    tools = planner_tools()

    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    proposed = load_plan(ctx.state)
    _translate(ctx)
    _declare(ctx)
    submitted = load_plan(ctx.state)

    assert proposed is not None and proposed.status == PlanStatus.DRAFT
    assert submitted is not None and submitted.status == PlanStatus.PENDING_APPROVAL


def test_no_planner_code_names_the_transition_that_mints_pending_approval() -> None:
    # `Plan.with_translation` is the only transition to `PENDING_APPROVAL`. The check walks the AST,
    # since a comment or docstring may mention it.
    #
    # `_execution_blocked` compares with the status, so only a mention outside a `Compare` counts.
    tree = ast.parse(
        "\n".join(
            inspect.getsource(module) for module in (planner_tool_functions, planner_source_reads)
        )
    )
    parents: dict[ast.AST, ast.AST] = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }

    def _names_pending_approval(node: ast.AST) -> bool:
        return (isinstance(node, ast.Attribute) and node.attr == "PENDING_APPROVAL") or (
            isinstance(node, ast.Name) and node.id == "PENDING_APPROVAL"
        )

    called = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    minted = [
        node
        for node in ast.walk(tree)
        if _names_pending_approval(node) and not isinstance(parents.get(node), ast.Compare)
    ]

    assert "with_translation" not in called
    assert minted == []


@pytest.mark.parametrize("tool_name", SIMPLE_TOOLS)
async def test_no_planner_tool_moves_a_draft_to_pending_approval(
    tool_name: str, decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    await serve_planner_tool(
        tools[tool_name], args=_tool_args(tool_name, decision(), requirements), tool_context=ctx
    )

    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.status is not PlanStatus.PENDING_APPROVAL


def test_propose_plan_records_a_draft(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    result = _propose(
        tools, ctx, decision(), requirements, question="How dependent is Kenya on Chinese lending?"
    )

    assert result["outcome"] == Outcome.OK.value
    assert result["status"] == PlanStatus.DRAFT.value
    assert (result["version"], result["previous_version"]) == (1, None)
    assert PLAN_STATE_KEY in ctx.state
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.evidence_requirements[0].id == "annual_debt_service"
    assert stored.workflow is None


def test_propose_plan_answers_with_no_echo_of_the_plan(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The model's call arguments are the record translation reads, and a second copy could disagree
    with them. `status` crosses into a genai `FunctionResponse`, so it is a plain string.
    """
    tools = planner_tools()

    result = _propose(tools, _FakeToolContext(), decision(), requirements)

    assert type(result["status"]) is str
    assert set(result) == {"outcome", "status", "version", "previous_version", "question"}
    assert "decisions" not in json.dumps(result)
    assert "evidence_requirements" not in json.dumps(result)


def test_propose_plan_called_again_amends_rather_than_resets(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)

    second = _propose(
        tools, ctx, decision(chosen="total debt stock", resolved_by=ResolvedBy.USER), requirements
    )

    assert second["version"] == 2
    assert second["status"] == PlanStatus.DRAFT.value
    assert second["previous_version"] == 1


def test_propose_plan_after_translation_returns_to_a_draft(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # The operations came from the previous version's decisions, so the amended plan is translated
    # again before approval.
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    _translate(ctx)

    second = _propose(
        tools, ctx, decision(chosen="total debt stock", resolved_by=ResolvedBy.USER), requirements
    )

    assert second["status"] == PlanStatus.DRAFT.value
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.workflow is None
    assert stored.translation is None


def test_a_defaulted_time_window_needs_no_period_decision(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
) -> None:
    # A question with no time text resolves across every period with data. The planner copies that
    # window into `period` and cites no decision, since nothing was chosen between ranges.
    tools = planner_tools()
    ctx = _FakeToolContext()
    dataset = requirement(period=Period(start=1960, end=2023))

    result = _propose(tools, ctx, decision(), (dataset, derived_requirement()))

    assert result["outcome"] == Outcome.OK.value
    stored = load_plan(ctx.state)
    assert stored is not None
    (stored_dataset,) = [r for r in stored.evidence_requirements if is_dataset(r)]
    assert stored_dataset.period == Period(start=1960, end=2023)
    assert all(d.fixes is None or d.fixes.period is None for d in stored.decisions)


def test_an_amendment_that_states_no_question_keeps_the_recorded_one(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements, question="Kenya's debt service since 1990")

    amended = call_planner_tool(
        tools["propose_plan"],
        decisions=drafts([decision(rationale="Reconsidered.")]),
        amends_version=1,
        tool_context=ctx,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    assert (amended["version"], amended["previous_version"]) == (2, 1)
    assert amended["question"] == "Kenya's debt service since 1990"
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.question == "Kenya's debt service since 1990"


def test_an_amendment_that_states_no_answer_mode_keeps_the_recorded_one(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements, answer_mode=AnswerMode.SERIES)

    amended = call_planner_tool(
        tools["propose_plan"],
        decisions=drafts([decision(rationale="Reconsidered.")]),
        amends_version=1,
        tool_context=ctx,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.answer_mode == AnswerMode.SERIES


def test_a_first_draft_without_a_question_is_refused_and_records_nothing(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    refused = call_planner_tool(
        tools["propose_plan"],
        decisions=drafts([decision()]),
        evidence_requirements=list(requirements),
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.INVALID_PLAN.value
    assert refused["outcome"] == Outcome.INVALID_INPUT.value
    assert "first draft" in str(refused["message"])
    assert PLAN_STATE_KEY not in ctx.state


@pytest.mark.parametrize(
    ("role", "meant"), [("origin", "donor"), ("Lenders", "creditor"), ("country", None)]
)
def test_an_entity_role_outside_the_party_words_is_refused_and_records_nothing(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    role: str,
    meant: str | None,
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    refused = _propose_one(
        tools,
        ctx,
        decision(),
        [
            requirement(entities=[Entity(name="Kenya", role=role)]),
            derived_requirement(),
        ],
        answer_mode=AnswerMode.SERIES,
    )

    assert refused["code"] == ProblemCode.INVALID_PLAN.value
    assert (f"write {meant!r}" in str(refused["message"])) is (meant is not None)
    assert PLAN_STATE_KEY not in ctx.state


@pytest.mark.parametrize(
    ("lone", "mode"),
    [
        pytest.param(False, AnswerMode.COMPUTED, id="computed"),
        pytest.param(True, AnswerMode.SERIES, id="series"),
    ],
)
def test_a_first_draft_stating_no_answer_mode_takes_the_one_its_requirements_define(
    decision: DecisionFactory, requirements: RequirementPair, lone: bool, mode: AnswerMode
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts([decision()]),
        evidence_requirements=list(requirements[:1] if lone else requirements),
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    recorded = load_plan(ctx.state)
    assert recorded is not None and recorded.answer_mode is mode


def test_propose_plan_counts_the_rounds_a_question_has_been_through(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    _propose(tools, ctx, decision(), requirements)
    first = PLAN_ROUNDS_SLOT.read(ctx.state)
    _propose(tools, ctx, decision(), requirements)
    second = PLAN_ROUNDS_SLOT.read(ctx.state)

    assert (first, second) == (1, 2)
    assert PLAN_ROUNDS_STATE_KEY in ctx.state


def _propose_up_to_the_cap(
    tools: dict[str, PlannerTool],
    ctx: object,
    decision: Decision,
    requirements: RequirementPair,
) -> dict[str, object]:
    for _ in range(MAX_PLAN_ROUNDS):
        result = _propose(tools, ctx, decision, requirements)
    return result


def test_propose_plan_refuses_a_round_past_the_cap_and_touches_nothing(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # Every version opens a fresh discovery budget, so a refer-and-repropose loop has to end. No
    # `action` is named, since any tool named restarts the loop.
    tools = planner_tools()
    ctx = _FakeToolContext()
    last = _propose_up_to_the_cap(tools, ctx, decision(), requirements)
    dataset, _derived = requirements
    save_referral(
        ctx.state,
        Referral(kind=ReferralKind.NO_DATA, reason="no data found", requirement_id=dataset.id),
    )

    result = _propose(tools, ctx, decision(), requirements)

    assert last["version"] == MAX_PLAN_ROUNDS
    assert result["outcome"] == Outcome.REFUSED.value
    assert result["code"] == ProblemCode.BUDGET_EXHAUSTED.value
    assert result["detail"] == {
        "scope": "plan_rounds",
        "rounds": MAX_PLAN_ROUNDS,
        "version": MAX_PLAN_ROUNDS,
    }
    assert "action" not in result
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.version == MAX_PLAN_ROUNDS
    assert PLAN_ROUNDS_SLOT.read(ctx.state) == MAX_PLAN_ROUNDS
    assert load_referral(ctx.state) is not None


def test_the_last_version_that_compiled_stays_declarable_past_the_cap(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose_up_to_the_cap(tools, ctx, decision(), requirements)
    _translate(ctx)
    refused = _propose(tools, ctx, decision(), requirements)

    result = _declare(ctx)

    assert refused["code"] == ProblemCode.BUDGET_EXHAUSTED.value
    assert cast("dict[str, Any]", result["summary"])["version"] == MAX_PLAN_ROUNDS


def test_a_fresh_entry_into_the_planner_starts_its_rounds_afresh(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # `PlannerAdapter.__call__` zeroes the count on each entry, which `PLAN_ROUNDS_SLOT` stands in
    # for here, so a spent allowance does not stop the user's next message amending the plan.
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose_up_to_the_cap(tools, ctx, decision(), requirements)
    PLAN_ROUNDS_SLOT.write(ctx.state, 0)

    first = _propose(tools, ctx, decision(rationale="Reconsidered."), requirements)
    second = _propose(tools, ctx, decision(), requirements)

    assert (first["version"], second["version"]) == (MAX_PLAN_ROUNDS + 1, MAX_PLAN_ROUNDS + 2)
    assert PLAN_ROUNDS_SLOT.read(ctx.state) == 2


def test_the_refusal_at_the_cap_offers_an_approval_only_where_a_plan_compiled(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose_up_to_the_cap(tools, ctx, decision(), requirements)

    uncompiled = _propose(tools, ctx, decision(), requirements)
    _translate(ctx)
    compiled = _propose(tools, ctx, decision(), requirements)

    assert uncompiled["code"] == ProblemCode.BUDGET_EXHAUSTED.value
    assert "approved" not in str(uncompiled["message"])
    assert "fresh budget" in str(uncompiled["message"])
    assert compiled["code"] == ProblemCode.BUDGET_EXHAUSTED.value
    assert "last version that compiled can still be approved" in str(compiled["message"])
    assert "fresh budget" in str(compiled["message"])


def test_the_refusal_at_the_cap_counts_proposals_in_this_run_not_versions_of_the_question(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # The count is fresh on each entry while the version climbs, so the text names the cap as per
    # planner run.
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose_up_to_the_cap(tools, ctx, decision(), requirements)

    refused = _propose(tools, ctx, decision(), requirements)

    message = str(refused["message"])
    assert "planner run" in message
    assert "This question has been through" not in message
    assert "new question" not in message
    assert "fresh budget" in message


def test_a_first_draft_is_never_refused_by_the_round_count() -> None:
    resolved = resolve_intent(None, amends_version=None, rounds_so_far=MAX_PLAN_ROUNDS)

    assert resolved == (None, 1)


def _shown_readings(ctx: _FakeToolContext) -> SourceReadings:
    return SourceReadings.of_shown(PIN_SOURCES_SLOT.read(ctx.state))


@pytest.mark.parametrize(
    ("datasets", "resolved_by", "refused"),
    [
        ((DAC2A, IDS), ResolvedBy.PLANNER_DEFAULT, True),
        ((DAC2A, IDS), ResolvedBy.USER, False),
        ((CRS, IMPUTED), ResolvedBy.PLANNER_DEFAULT, False),
        ((CRS, NEW_FLOWS), ResolvedBy.PLANNER_DEFAULT, False),
        ((IDS, IDS), ResolvedBy.PLANNER_DEFAULT, False),
    ],
    ids=[
        "aid-and-debt-by-default",
        "aid-and-debt-by-the-user",
        "two-aid-tables",
        "two-provider-flow-tables",
        "one-dataset",
    ],
)
def test_a_sum_of_two_datasets_needs_the_users_decision(
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    datasets: tuple[str, str],
    resolved_by: ResolvedBy,
    refused: bool,
) -> None:
    # Tables Search serves with the provider account add up as their skill says, so the planner may
    # record their sum. Any other pair is the user's to decide.
    ctx = _FakeToolContext()
    ctx.records.extend(_combination_asked({"spec_id": COMBINE_OPTION}))
    plan = _sum_of_two_sources(
        ctx,
        datasets=datasets,
        resolved_by=resolved_by,
        decision=decision,
        pinning_decision=pinning_decision,
        requirement=requirement,
    )
    shown_as_parts(ctx)

    result = _combination_unasked(
        plan, CallSession(session_call(ctx)), previous=None, sources=_shown_readings(ctx)
    )

    if refused:
        assert result is not None
        assert result["code"] == ProblemCode.COMBINATION_UNASKED.value
        assert result["action"]["call"] == PLANNER_ASK
        assert result["action"]["arguments"] == {
            "options": [dict(option) for option in COMBINATION_OPTIONS]
        }
    else:
        assert result is None


@pytest.mark.parametrize("held_as", ["shown", "found"])
@pytest.mark.parametrize(
    ("datasets", "refused"),
    [((CRS, IMPUTED), False), ((DAC2A, IDS), True)],
    ids=["two-aid-tables", "aid-and-debt"],
)
def test_propose_plan_reads_the_dataset_of_every_pin_it_sums(
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    datasets: tuple[str, str],
    refused: bool,
    held_as: str,
) -> None:
    # The gate reads each pin's dataset even where the planner was shown no such source.
    tools = planner_tools()
    ctx = _FakeToolContext()
    plan = _sum_of_two_sources(
        ctx,
        datasets=datasets,
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        decision=decision,
        pinning_decision=pinning_decision,
        requirement=requirement,
        held_as=held_as,
    )
    shown_as_parts(ctx)

    result = call_planner_tool(
        tools["propose_plan"],
        question=plan.question,
        answer_mode=plan.answer_mode,
        decisions=drafts(plan.decisions),
        evidence_requirements=list(plan.evidence_requirements),
        tool_context=ctx,
    )

    if refused:
        assert result["code"] == ProblemCode.COMBINATION_UNASKED.value, result
    else:
        assert result["outcome"] == Outcome.OK.value, result
        stored = load_plan(ctx.state)
        assert stored is not None
        aid = stored.requirement("aid")
        assert isinstance(aid, DatasetRequirement) and aid.source_spec_id is not None
        # The source's definition is on record, so the pin moves to its copy over the requirement's
        # years.
        copy = WINDOWED_PINS_SLOT.read(ctx.state).get(aid.source_spec_id)
        assert copy is not None and copy.windowed_from == SPEC_GHANA_AID


@pytest.mark.parametrize(
    ("asks", "traced"),
    [
        ([], False),
        (_ask_answered_events("add them"), False),
        (_combination_asked({"text": "separately, please"}), False),
        (_combination_asked({"text": "add them"}), False),
        (_combination_asked({"spec_id": "add them"}), True),
        (_combination_asked({"spec_id": "show them separately"}), False),
        (_combination_asked({"spec_id": "add them"}, {"spec_id": "show them separately"}), False),
        (
            _combination_asked(
                {"spec_id": "add them"},
                options=[{"id": "add them", "label": "x"}, {"id": "no", "label": "y"}],
            ),
            False,
        ),
        (_combination_asked({"spec_id": "add them"}, about=None), False),
        (_combination_asked({"spec_id": "add them"}, about=("other_sum", _AID_AND_DEBT)), False),
        (_combination_asked({"spec_id": "add them"}, about=("net_flows", [DAC2A, CRS])), False),
        (
            [
                *_combination_asked({"spec_id": "show them separately"}),
                *_combination_asked({"spec_id": "add them"}, about=None, call_id="ask-2"),
            ],
            False,
        ),
    ],
    ids=[
        "unasked",
        "free-text-ask-answered-with-its-choice",
        "paraphrase-picking-the-other-option",
        "typed-in-place-of-a-pick",
        "picked-its-choice",
        "picked-the-other-option",
        "picked-then-changed-their-mind",
        "asked-with-other-options",
        "asked-with-no-refusal-before-it",
        "picked-for-another-sum",
        "picked-for-the-sum-over-other-datasets",
        "second-ask-after-one-refusal",
    ],
)
def test_a_users_decision_to_combine_two_datasets_needs_their_pick(
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    asks: list[Any],
    traced: bool,
) -> None:
    # A `user` decision is the model's claim, so the one a `sum_of` cites counts only once the user
    # has picked adding the two.
    ctx = _FakeToolContext()
    ctx.records.extend(asks)
    plan = _sum_of_two_sources(
        ctx,
        datasets=(DAC2A, IDS),
        resolved_by=ResolvedBy.USER,
        decision=decision,
        pinning_decision=pinning_decision,
        requirement=requirement,
    )
    shown_as_parts(ctx)

    result = _combination_unasked(
        plan, CallSession(session_call(ctx)), previous=None, sources=_shown_readings(ctx)
    )

    if traced:
        assert result is None
    else:
        assert result is not None
        assert result["code"] == ProblemCode.COMBINATION_UNASKED.value
        assert result["detail"] == {"requirement_id": "net_flows", "datasets": _AID_AND_DEBT}


def test_a_pick_to_add_two_datasets_settles_nothing_for_a_sum_over_others(
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
) -> None:
    # The user agreed to add aid and debt, and nobody declared this other dataset.
    other = "provenance/IMFWorldEconomicOutlook"
    ctx = _FakeToolContext()
    ctx.records.extend(_combination_asked({"spec_id": COMBINE_OPTION}))
    plan = _sum_of_two_sources(
        ctx,
        datasets=(DAC2A, other),
        resolved_by=ResolvedBy.USER,
        decision=decision,
        pinning_decision=pinning_decision,
        requirement=requirement,
    )
    shown_as_parts(ctx)

    result = _combination_unasked(
        plan, CallSession(session_call(ctx)), previous=None, sources=_shown_readings(ctx)
    )

    assert result is not None
    assert result["code"] == ProblemCode.COMBINATION_UNASKED.value
    assert result["detail"] == {"requirement_id": "net_flows", "datasets": sorted([DAC2A, other])}


def test_a_refused_combination_ask_leaves_the_refusal_for_the_next_ask() -> None:
    """The refused ask reached nobody, so the refusal binds the second ask, and the refused ask's
    body is no decline.
    """
    refused_body = {
        "outcome": Outcome.INVALID_INPUT.value,
        "code": ProblemCode.INVALID_ARGUMENTS.value,
        "message": "m",
    }
    ctx = _FakeToolContext()
    ctx.records.extend(
        [
            *_combination_asked(call_id="ask-1"),
            _ask_response("ask-1", refused_body),
            *_combination_asked({"spec_id": COMBINE_OPTION}, about=None, call_id="ask-2")[:1],
            _ask_response("ask-2", dict(ASK_ACCEPTED)),
            _ask_response("ask-2", {"result": {"spec_id": COMBINE_OPTION}}),
        ]
    )

    picks, declined = CallSession(session_call(ctx)).combination_picks()

    assert picks == {("net_flows", frozenset(_AID_AND_DEBT)): COMBINE_OPTION}
    assert declined is False


def test_a_response_of_refused_asks_leaves_the_combination_refusal_for_the_next_ask() -> None:
    """Neither ask reached the user, so the refusal binds the ask of the next response."""
    refused_body = {
        "outcome": Outcome.INVALID_INPUT.value,
        "code": ProblemCode.INVALID_ARGUMENTS.value,
        "message": "m",
    }
    (refusal, first) = _combination_asked(call_id="ask-1")
    (second,) = _combination_asked(about=None, call_id="ask-2")
    third, answer = _combination_asked({"spec_id": COMBINE_OPTION}, about=None, call_id="ask-3")
    ctx = _FakeToolContext()
    ctx.records = [
        refusal,
        _event_of(first, second),
        _event_of(_ask_response("ask-1", refused_body), _ask_response("ask-2", refused_body)),
        third,
        _ask_response("ask-3", dict(ASK_ACCEPTED)),
        answer,
    ]

    picks, declined = CallSession(session_call(ctx)).combination_picks()

    assert picks == {("net_flows", frozenset(_AID_AND_DEBT)): COMBINE_OPTION}
    assert declined is False


def _with_debt_side(
    plan: Plan, *, requirement_id: str, spec_id: str | None, measure: str | None = None
) -> Plan:
    def moved(r: EvidenceRequirement) -> EvidenceRequirement:
        if r.id == "debt":
            update = {"id": requirement_id, "source_spec_id": spec_id}
            if measure is not None:
                update["measure"] = measure
            return r.model_copy(update=update)
        if isinstance(r, SumOfRequirement):
            return r.model_copy(update={"right": RequirementSide(input_id=requirement_id)})
        return r

    return plan.model_copy(
        update={"evidence_requirements": tuple(moved(r) for r in plan.evidence_requirements)}
    )


@pytest.mark.parametrize(
    ("asked", "stated", "measure", "route", "refused"),
    [
        (("debt", None), ("debt", None), None, "pick", False),
        (("debt", None), ("other_debt", None), None, "pick", True),
        (("debt", None), ("debt", None), "debt service paid", "pick", True),
        (("debt", "spec-unread-a"), ("debt", "spec-unread-a"), None, "pick", False),
        (("debt", "spec-unread-a"), ("debt", "spec-unread-b"), None, "pick", True),
        (("debt", "spec-unread-a"), ("debt", "spec-unread-a"), None, "carry", False),
        (("debt", "spec-unread-a"), ("debt", "spec-unread-b"), None, "carry", True),
    ],
    ids=[
        "picked-for-this-unpinned-side",
        "picked-for-another-unpinned-side",
        "picked-for-this-unpinned-side-asking-for-another-measure",
        "picked-for-this-unreadable-pin",
        "picked-for-another-unreadable-pin",
        "carried-over-this-unreadable-pin",
        "carried-over-another-unreadable-pin",
    ],
)
def test_a_side_no_pin_names_a_dataset_for_is_a_dataset_of_its_own(
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    asked: tuple[str, str | None],
    stated: tuple[str, str | None],
    measure: str | None,
    route: str,
    refused: bool,
) -> None:
    # The user agreed to add aid to one side whose dataset nobody can name. A sum over any other
    # unknown side is a combination they were never asked about.
    ctx = _FakeToolContext()
    base = _sum_of_two_sources(
        ctx,
        datasets=(DAC2A, IDS),
        resolved_by=ResolvedBy.USER,
        decision=decision,
        pinning_decision=pinning_decision,
        requirement=requirement,
    )
    shown_as_parts(ctx)
    first = _with_debt_side(base, requirement_id=asked[0], spec_id=asked[1])
    plan = _with_debt_side(base, requirement_id=stated[0], spec_id=stated[1], measure=measure)
    previous = None
    if route == "pick":
        refusal = _combination_unasked(
            first, CallSession(session_call(ctx)), previous=None, sources=_shown_readings(ctx)
        )
        assert refusal is not None
        detail = refusal["detail"]
        ctx.records.extend(
            _combination_asked(
                {"spec_id": COMBINE_OPTION}, about=(detail["requirement_id"], detail["datasets"])
            )
        )
    else:
        previous = first

    result = _combination_unasked(
        plan, CallSession(session_call(ctx)), previous=previous, sources=_shown_readings(ctx)
    )

    assert (result is not None) is refused
    if result is not None:
        assert result["code"] == ProblemCode.COMBINATION_UNASKED.value


_SEPARATELY = "show them separately"


@pytest.mark.parametrize(
    ("previous_of", "asks", "chosen", "refused"),
    [
        (lambda plan: plan, [], COMBINE_OPTION, False),
        (
            lambda plan: plan.model_copy(
                update={
                    "evidence_requirements": tuple(
                        r for r in plan.evidence_requirements if r.id != "net_flows"
                    )
                }
            ),
            [],
            COMBINE_OPTION,
            True,
        ),
        (
            lambda plan: plan.model_copy(
                update={
                    "evidence_requirements": tuple(
                        r.model_copy(update={"source_spec_id": SPEC_GHANA_AID})
                        if r.id == "debt"
                        else r
                        for r in plan.evidence_requirements
                    )
                }
            ),
            [],
            COMBINE_OPTION,
            True,
        ),
        (lambda plan: plan, _combination_asked({"spec_id": COMBINE_OPTION}), COMBINE_OPTION, False),
        (lambda plan: plan, _combination_asked({"spec_id": _SEPARATELY}), COMBINE_OPTION, True),
        (lambda plan: plan, _combination_asked({"spec_id": _SEPARATELY}), _SEPARATELY, True),
        (lambda plan: plan, [], _SEPARATELY, True),
        (
            lambda plan: plan,
            _combination_asked({"spec_id": _SEPARATELY}, about=None),
            COMBINE_OPTION,
            True,
        ),
    ],
    ids=[
        "carried-unchanged",
        "added-by-this-call",
        "carried-over-other-datasets",
        "carried-with-its-pick-intact",
        "carried-after-the-user-picked-showing-them-separately",
        "patch-recording-showing-them-separately",
        "patch-changing-its-decision",
        "carried-after-an-unbound-ask-answered-separately",
    ],
)
def test_a_sum_carried_from_an_earlier_plan_keeps_its_sum_without_a_new_pick(
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
    previous_of: Callable[[Plan], Plan],
    asks: list[Any],
    chosen: str,
    refused: bool,
) -> None:
    # A later turn's session has no pick. A sum stated before over the same datasets and citing the
    # same decision was checked when recorded. Any other needs removing or the pick again.
    ctx = _FakeToolContext()
    ctx.records.extend(asks)
    recorded = _sum_of_two_sources(
        ctx,
        datasets=(DAC2A, IDS),
        resolved_by=ResolvedBy.USER,
        decision=decision,
        pinning_decision=pinning_decision,
        requirement=requirement,
    )
    shown_as_parts(ctx)
    plan = recorded.model_copy(
        update={
            "decisions": tuple(
                d.model_copy(update={"chosen": chosen}) if d.slot == "combine_aid_debt" else d
                for d in recorded.decisions
            )
        }
    )

    result = _combination_unasked(
        plan,
        CallSession(session_call(ctx)),
        previous=previous_of(recorded),
        sources=_shown_readings(ctx),
    )

    assert (result is not None) is refused
    if result is not None:
        assert result["code"] == ProblemCode.COMBINATION_UNASKED.value


def test_propose_plan_refuses_a_patch_summing_two_datasets_on_a_users_source_pick(
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: RequirementFactory,
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    summed = _sum_of_two_sources(
        ctx,
        datasets=(DAC2A, IDS),
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        decision=decision,
        pinning_decision=pinning_decision,
        requirement=requirement,
    )
    shown_as_parts(ctx)
    ctx.records = [
        _ask_event([{"spec_id": SPEC_GHANA_AID, "label": "aid"}]),
        _answer_event(SPEC_GHANA_AID),
    ]
    elected = pinning_decision(SPEC_GHANA_AID, slot="aid_source")
    debt_source = next(d for d in summed.decisions if d.slot == "debt_source")
    first = call_planner_tool(
        tools["propose_plan"],
        question=summed.question,
        answer_mode=AnswerMode.SERIES,
        decisions=drafts([elected, debt_source]),
        evidence_requirements=[r for r in summed.evidence_requirements if r.id != "net_flows"],
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value, first
    summing = summed.requirement("net_flows").model_copy(update={"decision_ids": ("aid_source",)})

    result = call_planner_tool(
        tools["propose_plan"],
        answer_mode=AnswerMode.COMPUTED,
        decisions=[],
        evidence_requirements=[summing],
        amends_version=1,
        tool_context=ctx,
    )

    assert result.get("code") == ProblemCode.COMBINATION_UNASKED.value, result
    assert result["detail"] == {"requirement_id": "net_flows", "datasets": _AID_AND_DEBT}
    recorded = load_plan(ctx.state)
    assert recorded is not None
    assert recorded.version == 1


def test_the_fixed_question_refuses_an_amendment_that_changes_the_question(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements, question="Kenya's debt service since 1990")

    refused = _propose(
        tools, ctx, decision(), requirements, question="What was Kenya's ODA in 2023?"
    )

    assert refused["outcome"] == Outcome.INVALID_INPUT.value
    assert refused["code"] == ProblemCode.INVALID_PLAN.value
    assert "fixed for this turn" in str(refused["message"])
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.version == 1
    assert stored.question == "Kenya's debt service since 1990"


def test_the_fixed_question_accepts_an_amendment_restating_the_same_question(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements, question="Kenya's debt service since 1990")

    patched = _propose(
        tools, ctx, decision(), requirements, question="Kenya's debt service since 1990"
    )

    assert patched["outcome"] == Outcome.OK.value, patched
    assert patched["version"] == 2


def test_the_fixed_question_amendment_question_check_still_yields_to_budget_exhausted(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # The amendment is well formed and only came after the last round, which the cap exists to stop.
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose_up_to_the_cap(tools, ctx, decision(), requirements)

    refused = _propose(tools, ctx, decision(), requirements, question="A different question")

    assert refused["code"] == ProblemCode.BUDGET_EXHAUSTED.value


def test_a_proposal_that_fails_validation_spends_no_round(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # Only recorded proposals count as rounds.
    tools = planner_tools()
    ctx = _FakeToolContext()
    for _ in range(MAX_PLAN_ROUNDS - 1):
        _propose(tools, ctx, decision(), requirements)

    invalid = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts([decision()]),
        removed_evidence_requirements=[r.id for r in requirements],
        amends_version=load_plan(ctx.state).version,
        tool_context=ctx,
    )
    last = _propose(tools, ctx, decision(), requirements)

    assert invalid["code"] == ProblemCode.INVALID_PLAN.value
    assert PLAN_ROUNDS_SLOT.read(ctx.state) == MAX_PLAN_ROUNDS
    assert last["version"] == MAX_PLAN_ROUNDS


def _ratio(ratio_id: str, numerator: str, denominator: str) -> QuotientRequirement:
    return QuotientRequirement(
        id=ratio_id,
        decision_ids=["measure"],
        numerator=RequirementSide(input_id=numerator),
        denominator=RequirementSide(input_id=denominator),
    )


@pytest.mark.parametrize(
    "ratios",
    [
        pytest.param([_ratio("ratio", "ratio", "annual_debt_service")], id="reads-itself"),
        pytest.param(
            [
                _ratio("first", "second", "annual_debt_service"),
                _ratio("second", "first", "annual_debt_service"),
            ],
            id="two-step-cycle",
        ),
    ],
)
def test_a_proposal_whose_requirements_read_in_a_cycle_is_refused_and_records_nothing(
    decision: DecisionFactory,
    requirement: Callable[..., DatasetRequirement],
    ratios: list[QuotientRequirement],
) -> None:
    """The refusal comes before the chain walks what each side derives from."""
    tools = planner_tools()
    ctx = _FakeToolContext()

    result = _propose(tools, ctx, decision(), [requirement(), *ratios])

    assert result["code"] == ProblemCode.INVALID_PLAN.value, result
    assert "do not form a DAG" in str(result["message"])
    assert load_plan(ctx.state) is None


def test_propose_plan_after_rejection_revives_the_plan(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # Rejection blocks submission but lets the user ask for a change, which gets a new version of
    # the same plan.
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    _reject(ctx)

    revived = _propose(
        tools, ctx, decision(chosen="total debt stock", resolved_by=ResolvedBy.USER), requirements
    )
    _translate(ctx)

    assert revived["status"] == PlanStatus.DRAFT.value
    assert revived["version"] == 2
    assert cast("dict[str, Any]", _declare(ctx)["summary"])["version"] == 2


def test_propose_plan_clears_a_pending_referral(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    dataset, _derived = requirements
    save_referral(
        ctx.state,
        Referral(kind=ReferralKind.NO_DATA, reason="no data found", requirement_id=dataset.id),
    )
    assert load_referral(ctx.state) is not None

    _propose(
        tools, ctx, decision(chosen="total debt stock", resolved_by=ResolvedBy.USER), requirements
    )

    assert load_referral(ctx.state) is None


# The choices each of these referrals has to have.
_CHOICES_OF: dict[ReferralKind, dict[str, Any]] = {
    ReferralKind.SOURCE_NAME_AMBIGUOUS: {
        "ambiguous_sources": (
            AmbiguousSourceReading(
                text="shared",
                candidates=tuple(
                    SourceNameCandidate(ref=f"provenance/{name}", label=name, kind="provenance")
                    for name in ("a", "b")
                ),
            ),
        )
    },
    ReferralKind.ENTITY_NAME_AMBIGUOUS: {
        "ambiguous_entities": (
            AmbiguousEntityReading(
                text="Congo",
                candidates=tuple(
                    EntityCandidate(ref=f"country/{code}", label=code) for code in ("COD", "COG")
                ),
                entity=EntityKey(name="Congo", role="donor"),
            ),
        ),
        "repair": ENTITY_CHOICE_REPAIR,
    },
}


def _referral_of(kind: ReferralKind, requirement_id: str) -> Referral:
    if kind in _CHOICES_OF:
        return Referral(kind=kind, reason="r", requirement_id=requirement_id, **_CHOICES_OF[kind])
    if kind is ReferralKind.SOURCE_AMBIGUOUS:
        candidates = tuple(
            SelectedSource(
                spec_id="spec_" + letter * 32, sentence=f"source {letter}", has_data=True
            )
            for letter in "ab"
        )
        return Referral(kind=kind, reason="r", requirement_id=requirement_id, candidates=candidates)
    if kind is ReferralKind.REQUIREMENT_NEEDS_REPAIR:
        return Referral(
            kind=kind,
            reason="r",
            requirement_id=requirement_id,
            constraint=CompileIssueCode.ENTITY_REQUIRED,
            repair="name the entity",
        )
    if kind is ReferralKind.INTERNAL_FAILURE:
        return Referral(kind=kind, reason="r", reference="0123456789ab")
    if kind in (ReferralKind.DISCOVERY_BUDGET_EXHAUSTED, ReferralKind.SURFACE_UNAVAILABLE):
        return Referral(kind=kind, reason="r")
    return Referral(kind=kind, reason="r", requirement_id=requirement_id)


def _hand_back(ctx: _FakeToolContext, kind: ReferralKind, requirement_id: str) -> None:
    save_referral(ctx.state, _referral_of(kind, requirement_id))
    ctx.records.append(_referred_event(kind, requirement_id))


def _recorded_after_a_handed_back_plan(
    decision: DecisionFactory, requirements: RequirementPair, kind: ReferralKind
) -> tuple[dict[str, PlannerTool], _FakeToolContext, str]:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    dataset, _derived = requirements
    _hand_back(ctx, kind, dataset.id)
    return tools, ctx, dataset.id


@pytest.mark.parametrize("kind", HANDED_BACK_KINDS)
def test_propose_plan_refuses_an_amendment_while_the_user_has_not_answered_the_referral(
    decision: DecisionFactory, requirements: RequirementPair, kind: ReferralKind
) -> None:
    """A by-key amendment replaces a requirement whole, so a plan proposed over the referral can
    drop the constraint it names and still validate.
    """
    tools, ctx, requirement_id = _recorded_after_a_handed_back_plan(decision, requirements, kind)
    rounds_before = PLAN_ROUNDS_SLOT.read(ctx.state)

    refused = _propose(tools, ctx, decision(rationale="Reconsidered."), ())

    assert refused["outcome"] == Outcome.REFUSED.value
    assert refused["code"] == ProblemCode.REFERRAL_PENDING.value
    assert refused["action"]["call"] == PLANNER_ASK
    assert requirement_id in str(refused["message"])
    assert kind.value in str(refused["message"])
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.version == 1
    assert PLAN_ROUNDS_SLOT.read(ctx.state) == rounds_before
    assert load_referral(ctx.state) is not None


@pytest.mark.parametrize("kind", HANDED_BACK_KINDS)
def test_propose_plan_is_allowed_once_the_user_has_answered(
    decision: DecisionFactory, requirements: RequirementPair, kind: ReferralKind
) -> None:
    tools, ctx, _requirement_id = _recorded_after_a_handed_back_plan(decision, requirements, kind)
    ctx.records.extend(_ask_answered_events())

    amended = _propose(tools, ctx, decision(rationale="Reconsidered."), ())

    assert amended["outcome"] == Outcome.OK.value, amended
    assert amended["version"] == 2
    assert load_referral(ctx.state) is None


def test_a_pending_referral_on_a_copy_names_its_origin_to_the_model(
    decision: DecisionFactory,
) -> None:
    """The model wrote `debt`, and `debt_history` is the split's copy of it. The referral in session
    state keeps the copy's id.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    draft = split_draft(decision)
    save_plan(ctx.state, draft)
    _hand_back(ctx, ReferralKind.REQUIREMENT_UNMEETABLE, "debt_history")

    refused = _propose(tools, ctx, decision(rationale="Reconsidered."), (), question=draft.question)
    gated = cast("dict[str, Any]", _declare(ctx)["submission"])

    assert refused["code"] == ProblemCode.REFERRAL_PENDING.value
    assert "`debt`" in str(refused["message"])
    assert gated["code"] == ProblemCode.REFERRAL_PENDING.value
    assert gated["detail"]["referral"]["requirement_id"] == "debt"
    assert "debt_history" not in json.dumps([refused, gated])
    stored = load_referral(ctx.state)
    assert stored is not None
    assert stored.requirement_id == "debt_history"


def test_a_first_draft_is_not_held_by_a_referral(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    dataset, _derived = requirements
    _hand_back(ctx, ReferralKind.REQUIREMENT_UNMEETABLE, dataset.id)

    first = _propose(tools, ctx, decision(), requirements)

    assert first["outcome"] == Outcome.OK.value, first
    assert first["version"] == 1


@pytest.mark.parametrize(
    "kind",
    [kind for kind in ReferralKind if kind not in HANDED_BACK_KINDS],
)
def test_every_other_referral_kind_still_lets_the_planner_propose_unasked(
    decision: DecisionFactory, requirements: RequirementPair, kind: ReferralKind
) -> None:
    tools, ctx, _requirement_id = _recorded_after_a_handed_back_plan(decision, requirements, kind)

    amended = _propose(tools, ctx, decision(rationale="Reconsidered."), ())

    assert amended["outcome"] == Outcome.OK.value, amended


@pytest.mark.parametrize(
    ("kind", "pin", "refused"),
    [
        (ReferralKind.SOURCE_AMBIGUOUS, SPEC, False),
        (ReferralKind.SOURCE_AMBIGUOUS, POPULATION_SPEC, True),
        (ReferralKind.SOURCE_AMBIGUOUS, None, False),
        (ReferralKind.PINNED_SOURCE_NOT_FOUND, POPULATION_SPEC, True),
        (ReferralKind.NO_DATA, POPULATION_SPEC, False),
    ],
    ids=["offered", "not_offered", "unpinned", "none_offered", "not_a_choice"],
)
def test_a_pending_source_choice_admits_only_a_pin_it_offered(
    decision: DecisionFactory,
    requirements: RequirementPair,
    kind: ReferralKind,
    pin: str | None,
    refused: bool,
) -> None:
    """`_referral_of` offers `SPEC` and another candidate for `source_ambiguous`, and nothing for
    `pinned_source_not_found`. A referral that is no choice restricts no pin.
    """
    tools, ctx, _requirement_id = _recorded_after_a_handed_back_plan(decision, requirements, kind)
    dataset, derived = requirements
    choice = decision(fixes=DecisionFixes(source_spec_id=pin)) if pin else decision()

    result = _propose(
        tools, ctx, choice, [dataset.model_copy(update={"source_spec_id": pin}), derived]
    )

    if refused:
        assert (result["outcome"], result["code"]) == (
            Outcome.REFUSED.value,
            ProblemCode.SOURCE_NOT_OFFERED.value,
        )
        stored = load_plan(ctx.state)
        assert stored is not None
        assert stored.version == 1
        assert load_referral(ctx.state) is not None
    else:
        assert result["outcome"] == Outcome.OK.value, result


def test_an_answer_given_before_the_referral_does_not_settle_it(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    ctx.records.extend(_ask_answered_events())
    dataset, _derived = requirements
    _hand_back(ctx, ReferralKind.REQUIREMENT_UNMEETABLE, dataset.id)

    refused = _propose(tools, ctx, decision(rationale="Reconsidered."), ())

    assert refused["code"] == ProblemCode.REFERRAL_PENDING.value


def _unsupported_ask_handed_back(
    decision: DecisionFactory, requirements: RequirementPair
) -> tuple[dict[str, PlannerTool], _FakeToolContext]:
    tools, ctx, _requirement_id = _recorded_after_a_handed_back_plan(
        decision, requirements, ReferralKind.UNSUPPORTED_ASK
    )
    return tools, ctx


@pytest.mark.parametrize(
    "body",
    [
        {
            "error": "Invoking `ask_user_question()` failed as the following mandatory "
            "input parameters are not present:\ncandidates"
        },
        {
            "outcome": Outcome.INVALID_INPUT.value,
            "code": ProblemCode.INVALID_ARGUMENTS.value,
            "message": "recommended_spec_id 'spec_x' names no candidate in []",
        },
    ],
    ids=["adk_missing_argument", "ask_user_invalid_arguments"],
)
def test_an_ask_the_tool_rejected_does_not_settle_the_referral(
    decision: DecisionFactory, requirements: RequirementPair, body: dict[str, Any]
) -> None:
    """The rejection comes back as a `FunctionResponse` with no user involved and no `result`."""
    tools, ctx = _unsupported_ask_handed_back(decision, requirements)
    ctx.records.extend([_ask_event([], call_id="ask-1"), _ask_response("ask-1", body)])

    refused = _propose(tools, ctx, decision(rationale="Reconsidered."), ())

    assert refused["code"] == ProblemCode.REFERRAL_PENDING.value


def test_an_answer_to_an_ask_raised_before_the_referral_does_not_settle_it(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The model asks and calls the translator in one turn, so the user has not seen the referral."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    dataset, _derived = requirements
    ctx.records.append(_ask_event([], call_id="ask-1"))
    _hand_back(ctx, ReferralKind.UNSUPPORTED_ASK, dataset.id)
    ctx.records.append(_ask_response("ask-1", {"result": "the second measure"}))

    refused = _propose(tools, ctx, decision(rationale="Reconsidered."), ())

    assert refused["code"] == ProblemCode.REFERRAL_PENDING.value


def test_an_answer_with_no_call_on_record_does_not_settle_the_referral(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools, ctx = _unsupported_ask_handed_back(decision, requirements)
    ctx.records.append(_ask_response("ask-1", {"result": "use current prices"}))

    refused = _propose(tools, ctx, decision(rationale="Reconsidered."), ())

    assert refused["code"] == ProblemCode.REFERRAL_PENDING.value


@pytest.mark.parametrize(
    "result",
    [{"skip": True}, "", "   ", {"text": ""}, {"text": "  "}, {}, None, {"approved": None}],
    ids=[
        "skip",
        "empty",
        "blank",
        "empty_text",
        "blank_text",
        "empty_dict",
        "null",
        "no_answer_key",
    ],
)
def test_a_result_that_carries_no_answer_does_not_settle_the_referral(
    decision: DecisionFactory, requirements: RequirementPair, result: Any
) -> None:
    tools, ctx = _unsupported_ask_handed_back(decision, requirements)
    ctx.records.extend(_ask_answered_events(result))

    refused = _propose(tools, ctx, decision(rationale="Reconsidered."), ())

    assert refused["code"] == ProblemCode.REFERRAL_PENDING.value


@pytest.mark.parametrize(
    "result",
    ["use current prices", {"text": "use current prices"}, {"spec_id": SPEC}],
    ids=["text_string", "text", "spec_id"],
)
def test_a_real_answer_to_an_ask_raised_after_the_referral_settles_it(
    decision: DecisionFactory, requirements: RequirementPair, result: Any
) -> None:
    tools, ctx = _unsupported_ask_handed_back(decision, requirements)
    ctx.records.extend(_ask_answered_events(result))

    amended = _propose(tools, ctx, decision(rationale="Reconsidered."), ())

    assert amended["outcome"] == Outcome.OK.value, amended


def test_an_answer_after_a_referral_counts() -> None:
    """The referral is read off the recording answer's `translation`."""
    ctx = _FakeToolContext()
    ctx.records.append(_referred_event(ReferralKind.UNSUPPORTED_ASK, "gdp"))
    ctx.records.extend(_ask_answered_events())

    assert CallSession(session_call(ctx)).answers_since_referral().answered


def test_a_refused_proposal_after_the_answer_does_not_take_the_answer_back(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The retry is not sent back to ask the same question twice."""
    tools, ctx, _requirement_id = _recorded_after_a_handed_back_plan(
        decision, requirements, ReferralKind.REQUIREMENT_UNMEETABLE
    )
    ctx.records.extend(_ask_answered_events())
    ctx.records.append(
        response_event("propose_plan", {"outcome": "invalid_input", "code": "invalid_plan"})
    )

    amended = _propose(tools, ctx, decision(rationale="Reconsidered."), ())

    assert amended["outcome"] == Outcome.OK.value, amended


def test_a_second_referral_after_a_recorded_proposal_needs_its_own_answer(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools, ctx, requirement_id = _recorded_after_a_handed_back_plan(
        decision, requirements, ReferralKind.REQUIREMENT_UNMEETABLE
    )
    ctx.records.extend(_ask_answered_events())
    settled = _propose(tools, ctx, decision(rationale="Reconsidered."), ())
    ctx.records.append(response_event("propose_plan", settled))
    _hand_back(ctx, ReferralKind.REQUIREMENT_UNMEETABLE, requirement_id)

    refused = _propose(tools, ctx, decision(rationale="Reconsidered again."), ())

    assert settled["outcome"] == Outcome.OK.value, settled
    assert refused["code"] == ProblemCode.REFERRAL_PENDING.value


def test_propose_plan_rejects_a_decision_whose_chosen_is_not_in_options(
    requirement: RequirementFactory,
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    # `convert_arguments` passes raw dicts for the whole list, and does not raise, when one item
    # fails validation. `decisions` fails first, so the lone requirement is never reached.
    bad_decision = {
        "slot": "measure",
        "description": "What to measure Kenya's dependence by.",
        "options": ["annual debt service", "total debt stock"],
        "chosen": "total debt service",  # typo: not one of the two options
        "resolved_by": ResolvedBy.PLANNER_DEFAULT,
        "rationale": "Standard measure for near-term dependence.",
    }

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts([bad_decision]),
        evidence_requirements=[requirement()],
        tool_context=ctx,
    )

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert result["outcome"] == Outcome.INVALID_INPUT.value
    assert "not one of the stated options" in result["message"]
    assert "errors" in result["detail"]
    assert PLAN_STATE_KEY not in ctx.state


def test_propose_plan_accepts_a_mixed_list_of_dataset_and_derived_dicts(
    decision: DecisionFactory,
) -> None:
    # `convert_arguments` passes plain dicts for a union-typed list, so `propose_plan` rebuilds the
    # models itself.
    tools = planner_tools()
    ctx = _FakeToolContext()
    dataset_dict = {
        "kind": "dataset",
        "id": "annual_debt_service",
        "decision_ids": ["measure"],
        "measure": "external debt service paid",
        "entities": [{"name": "Kenya", "role": "debtor"}],
        "period": {"start": 2015, "end": 2024},
        "unit": {"currency": "USD", "prices": "current"},
    }
    derived_dict = {
        "kind": "aggregate",
        "id": "annual_totals",
        "decision_ids": ["measure"],
        "input_id": "annual_debt_service",
        "reduction": "sum",
        "group_by": ["period"],
    }

    result = _propose_one(tools, ctx, decision(), [dataset_dict, derived_dict])

    assert result["outcome"] == Outcome.OK.value
    assert result["status"] == PlanStatus.DRAFT.value
    stored = load_plan(ctx.state)
    assert stored is not None
    assert [r.kind for r in stored.evidence_requirements] == ["dataset", "aggregate"]


def test_propose_plan_rejects_a_requirement_citing_no_decision_the_plan_makes(
    decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    result = _propose(tools, ctx, decision(), (requirement(decision_ids=["time_grain"]),))

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert "does not make" in result["message"]
    assert PLAN_STATE_KEY not in ctx.state


def test_propose_plan_rejects_an_uncited_decision(
    decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    uncited = decision(
        slot="time_grain", options=["annual totals", "quarterly totals"], chosen="annual totals"
    )

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision(), uncited]),
        evidence_requirements=[requirement()],
        tool_context=ctx,
    )

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert "no evidence requirement cites" in result["message"]
    assert PLAN_STATE_KEY not in ctx.state


def test_propose_plan_accepts_a_dataset_requirement_that_is_the_answer(
    decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    result = _propose(tools, ctx, decision(), (requirement(),), answer_mode=AnswerMode.SERIES)

    assert "code" not in result, result
    assert PLAN_STATE_KEY in ctx.state


def test_propose_plan_accepts_a_set_larger_than_the_entity_limit_named_once(
    decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    # Africa has more members than a requirement may list, so the set is named once.
    fixture = Path(__file__).parents[2] / "fixtures" / "turn" / "search_spec_region_members.json"
    africa = json.loads(fixture.read_text())["spec"]["resolved"]["entities"]
    assert len(africa) > MAX_ENTITIES
    tools = planner_tools()
    ctx = _FakeToolContext()
    countries = requirement(
        measure="government health expenditure",
        entities=[Entity(name="Africa", members=True)],
        unit=None,
    )

    result = _propose(tools, ctx, decision(), (countries,), answer_mode=AnswerMode.SERIES)

    assert "code" not in result, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.evidence_requirements[0].entities == (Entity(name="Africa", members=True),)  # type: ignore[union-attr]


def test_propose_plan_needs_at_least_one_requirement(decision: DecisionFactory) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    result = _propose_one(tools, ctx, decision(), [])

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert "at least one evidence requirement" in result["message"]
    assert PLAN_STATE_KEY not in ctx.state


def test_a_call_with_a_plan_recorded_must_state_which_it_is(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """A reworded question meant as an amendment would otherwise read as a fresh draft and drop
    everything the call did not restate.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)

    result = call_planner_tool(
        tools["propose_plan"],
        question="Kenya's dependence on lending from China",
        decisions=drafts([decision(chosen="total debt stock")]),
        evidence_requirements=list(requirements),
        tool_context=ctx,
    )

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert "A plan is already recorded (version 1)" in result["message"]
    assert "amends_version=1" in result["message"]
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.version == 1
    assert stored.decisions[0].chosen == "annual debt service"


def test_an_amendment_naming_the_wrong_version_is_refused(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    _propose(tools, ctx, decision(chosen="total debt stock"), requirements)

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts([decision(rationale="Reconsidered.")]),
        amends_version=1,
        tool_context=ctx,
    )

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert "amends version 1, but version 2 is the one recorded" in result["message"]
    assert "amends_version=2" in result["message"]
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.version == 2


def test_propose_plan_patched_by_slot_carries_the_rest_forward(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """A model retypes only what changed, so what it leaves out has to survive."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)

    patched = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts([decision(chosen="total debt stock", resolved_by=ResolvedBy.USER)]),
        amends_version=1,
        tool_context=ctx,
    )

    assert patched["version"] == 2
    stored = load_plan(ctx.state)
    assert stored is not None
    assert [d.slot for d in stored.decisions] == ["measure"]
    assert stored.decisions[0].chosen == "total debt stock"
    assert [r.id for r in stored.evidence_requirements] == [r.id for r in requirements]


def test_propose_plan_patched_adds_a_decision_the_plan_does_not_state(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), (requirement(), derived_requirement()))
    added = decision(
        slot="time_grain",
        options=["annual totals", "quarterly totals"],
        chosen="annual totals",
    )

    patched = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts([added]),
        evidence_requirements=[
            requirement(decision_ids=["measure", "time_grain"]),
            derived_requirement(decision_ids=["time_grain"]),
        ],
        amends_version=1,
        tool_context=ctx,
    )

    assert patched["outcome"] == Outcome.OK.value
    stored = load_plan(ctx.state)
    assert stored is not None
    assert [d.slot for d in stored.decisions] == ["measure", "time_grain"]


def test_propose_plan_patched_removes_only_what_it_names(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
) -> None:
    """Absence from a patch means unchanged. The plan has two independent chains, and the patch
    restates one and names the other's requirements for removal.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    second = decision(
        slot="aid_measure",
        options=["gross ODA", "net ODA"],
        chosen="gross ODA",
    )
    _propose(
        tools,
        ctx,
        decision(),
        (requirement(), derived_requirement()),
    )
    call_planner_tool(
        tools["propose_plan"],  # version 1 -> 2: adds the second chain
        question="q",
        decisions=drafts([second]),
        evidence_requirements=[
            requirement(id="aid", decision_ids=["aid_measure"], measure="aid disbursements"),
            derived_requirement(id="aid_total", decision_ids=["aid_measure"], input_id="aid"),
        ],
        amends_version=1,
        tool_context=ctx,
    )

    patched = call_planner_tool(
        tools["propose_plan"],
        question="q",
        removed_evidence_requirements=["aid", "aid_total"],
        removed_decisions=["aid_measure"],
        amends_version=2,
        tool_context=ctx,
    )

    assert patched["outcome"] == Outcome.OK.value, patched
    stored = load_plan(ctx.state)
    assert stored is not None
    assert [r.id for r in stored.evidence_requirements] == ["annual_debt_service", "annual_totals"]
    assert [d.slot for d in stored.decisions] == ["measure"]


def test_propose_plan_refuses_a_removal_naming_no_requirement(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        removed_evidence_requirements=["no_such_requirement"],
        amends_version=1,
        tool_context=ctx,
    )

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert "every removed id must name one the plan states" in result["message"]
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.version == 1


def test_a_patch_that_leaves_a_decision_uncited_is_an_invalid_plan(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts([decision(slot="window")]),
        amends_version=1,
        tool_context=ctx,
    )

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert "no evidence requirement cites" in result["message"]
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.version == 1


def test_a_patch_removing_a_requirement_another_still_reads_is_an_invalid_plan(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The derived requirement still reads the dataset one the patch removed."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    dataset, _derived = requirements

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        removed_evidence_requirements=[dataset.id],
        amends_version=1,
        tool_context=ctx,
    )

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert "read requirements this plan does not state" in result["message"]
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.version == 1


def _plan_at_the_cap(decisions: int) -> tuple[list[Decision], list[EvidenceRequirement]]:
    """Every decision is cited and every dataset requirement feeds a calculation, with as many
    requirements as decisions, which the requirement cap allows.
    """
    made = [
        Decision(
            slot=f"slot_{index}",
            description=f"Choice {index}.",
            options=["a", "b"],
            chosen="a",
            resolved_by=ResolvedBy.PLANNER_DEFAULT,
            rationale=f"Choice {index} is the standard reading.",
        )
        for index in range(decisions)
    ]
    half = decisions // 2
    requirements: list[EvidenceRequirement] = [
        DatasetRequirement(
            id=f"req_{index}",
            decision_ids=[f"slot_{index}", f"slot_{half + index}"],
            measure=f"measure {index}",
            entities=[Entity(name="Kenya")],
            period=Period(start=2015, end=2024),
        )
        for index in range(half)
    ]
    requirements += [
        AggregateRequirement(
            id=f"agg_{index}",
            decision_ids=[f"slot_{index}", f"slot_{half + index}"],
            input_id=f"req_{index}",
            reduction=Reduction.SUM,
            group_by=(GroupBy.PERIOD,),
        )
        for index in range(half)
    ]
    return made, requirements


def test_a_plan_at_the_decision_cap_records() -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    decisions, requirements = _plan_at_the_cap(MAX_PLAN_DECISIONS)

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts(decisions),
        evidence_requirements=requirements,
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    stored = load_plan(ctx.state)
    assert stored is not None
    assert len(stored.decisions) == MAX_PLAN_DECISIONS
    assert len(stored.evidence_requirements) == MAX_PLAN_DECISIONS


def test_a_plan_one_requirement_past_the_cap_records_nothing() -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    decisions, requirements = _plan_at_the_cap(MAX_PLAN_DECISIONS)
    over = [*requirements, requirements[-1].model_copy(update={"id": "one_too_many"})]

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts(decisions),
        evidence_requirements=over,
        tool_context=ctx,
    )

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert "evidence_requirements" in result["message"]
    assert PLAN_STATE_KEY not in ctx.state


def test_an_oversized_plan_is_refused_naming_the_field() -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    decisions, requirements = _plan_at_the_cap(MAX_PLAN_DECISIONS)
    decisions = [*decisions, decisions[-1].model_copy(update={"slot": "one_too_many"})]

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts(decisions),
        evidence_requirements=requirements,
        tool_context=ctx,
    )

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert f"at most {MAX_PLAN_DECISIONS} items" in result["message"]
    locations = [error["loc"] for error in result["detail"]["errors"]]
    assert ["decisions"] in locations
    assert PLAN_STATE_KEY not in ctx.state


def test_a_field_name_the_model_supplies_reaches_the_refusal_cut_short(
    decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    """An unknown key on a requirement appears in the error location."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    long_key = "K" * 20_000
    dataset = requirement().model_dump(mode="json") | {long_key: 1}

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts([decision()]),
        evidence_requirements=[dataset],
        tool_context=ctx,
    )

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    rendered = json.dumps(result)
    assert long_key[:200] not in rendered
    assert len(rendered) < 3_000
    assert PLAN_STATE_KEY not in ctx.state


@pytest.mark.parametrize(
    "missing", ["decisions", "evidence_requirements"], ids=["decisions", "requirements"]
)
def test_propose_plan_rejects_a_null_list(
    missing: str, decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # `convert_arguments` leaves a JSON `null` untouched, since the key is present, so `None`
    # reaches the body.
    tools = planner_tools()
    ctx = _FakeToolContext()
    args: dict[str, object] = {
        "decisions": [decision()],
        "evidence_requirements": list(requirements),
    }
    args[missing] = None

    result = call_planner_tool(tools["propose_plan"], question="q", tool_context=ctx, **args)

    assert result["code"] == ProblemCode.INVALID_PLAN.value
    assert PLAN_STATE_KEY not in ctx.state


def test_an_accepted_ask_records_lists_its_call_does_not_share() -> None:
    """A later write to the record must change neither the tool's defaults nor the next ask's
    record.
    """
    first = _FakeToolContext()
    call_planner_tool(planner_tools()[PLANNER_ASK], tool_context=first, message="Which years?")
    first.state[PENDING_ASK_STATE_KEY]["args"]["candidates"].append({"spec_id": "s", "label": "l"})

    second = _FakeToolContext()
    call_planner_tool(planner_tools()[PLANNER_ASK], tool_context=second, message="Which years?")

    assert second.state[PENDING_ASK_STATE_KEY]["args"]["candidates"] == []


def test_asking_the_user_needs_no_candidates() -> None:
    """Some referrals (`unsupported_ask`, `requirement_unmeetable`) have no candidates."""
    assert ask_refusal({"message": "What should change?"}) is None


def test_asking_the_user_with_valid_candidates_is_accepted() -> None:
    result = ask_refusal(
        {
            "message": "Which source did you mean?",
            "candidates": [{"spec_id": SPEC, "label": "a candidate"}],
            "recommended_spec_id": SPEC,
            "rationale": "the only one with full coverage",
        }
    )

    assert result is None


def test_asking_the_user_rejects_a_recommendation_naming_no_candidate() -> None:
    result = ask_refusal(
        {
            "message": "Which source did you mean?",
            "candidates": [{"spec_id": SPEC, "label": "a candidate"}],
            "recommended_spec_id": POPULATION_SPEC,
            "rationale": "not one of the candidates",
        }
    )

    assert result is not None
    assert result["code"] == ProblemCode.INVALID_ARGUMENTS.value


@pytest.mark.parametrize(
    ("candidates", "options", "refused"),
    [
        ([], [dict(option) for option in COMBINATION_OPTIONS], False),
        ([], [{"id": "add them", "label": "Add them"}, {"id": "no", "label": "No"}], True),
        (
            [{"spec_id": SPEC, "label": "a candidate"}],
            [dict(option) for option in COMBINATION_OPTIONS],
            True,
        ),
    ],
    ids=["refusals-options", "other-options", "options-with-candidates"],
)
def test_asking_the_user_takes_only_the_options_a_refusal_carries(
    candidates: list[dict[str, str]], options: list[dict[str, str]], refused: bool
) -> None:
    result = ask_refusal({"message": "Add them?", "candidates": candidates, "options": options})

    if refused:
        assert result is not None
        assert result["code"] == ProblemCode.INVALID_ARGUMENTS.value
    else:
        assert result is None


def test_propose_plan_accepts_a_user_election_ask_user_actually_chose(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    ctx.records = [
        _ask_event([{"spec_id": SPEC, "label": "a"}, {"spec_id": POPULATION_SPEC, "label": "b"}]),
        _answer_event(SPEC),
    ]
    dataset, derived = requirements
    elected = decision(
        chosen="total debt stock",
        resolved_by=ResolvedBy.USER,
        fixes=DecisionFixes(source_spec_id=SPEC),
    )

    result = _propose_one(
        tools, ctx, elected, [dataset.model_copy(update={"source_spec_id": SPEC}), derived]
    )

    assert result["outcome"] == Outcome.OK.value
    assert PLAN_STATE_KEY in ctx.state


@pytest.mark.parametrize(
    ("source_mismatch", "picked_before", "answer", "pin", "resolved_by", "stated_after"),
    [
        (True, False, SPEC, SPEC, ResolvedBy.USER, None),
        (
            True,
            False,
            SPEC,
            POPULATION_SPEC,
            ResolvedBy.PLANNER_DEFAULT,
            "World Development Indicators",
        ),
        (True, False, None, SPEC, ResolvedBy.PLANNER_DEFAULT, "World Development Indicators"),
        (True, True, None, SPEC, ResolvedBy.PLANNER_DEFAULT, "World Development Indicators"),
        (False, False, SPEC, SPEC, ResolvedBy.USER, "World Development Indicators"),
    ],
    ids=[
        "user-picks-the-pin",
        "user-picks-another",
        "free-text-answer",
        "picked-before-the-referral",
        "other-unmeetable-cause",
    ],
)
def test_a_pin_the_user_elects_over_a_stated_source_not_found_replaces_it(
    decision: DecisionFactory,
    requirement: Callable[..., DatasetRequirement],
    derived_requirement: Callable[..., EvidenceRequirement],
    source_mismatch: bool,
    picked_before: bool,
    answer: str | None,
    pin: str,
    resolved_by: ResolvedBy,
    stated_after: str | None,
) -> None:
    """The stated source left in place would refuse the user's pick on the next translate. A pin the
    user did not pick, or picked before the referral, keeps the stated source. A referral for any
    other cause offers nothing, so nothing gives way.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    stated = requirement(source="World Development Indicators")
    _propose(tools, ctx, decision(), (stated, derived_requirement()))
    if picked_before:
        ctx.records[:0] = [
            _ask_event([{"spec_id": SPEC, "label": "earlier"}], call_id="earlier"),
            _answer_event(SPEC, call_id="earlier"),
        ]
    found = tuple(
        SelectedSource(spec_id=spec_id, sentence=f"debt service {spec_id}", has_data=True)
        for spec_id in (SPEC, POPULATION_SPEC)
    )
    save_referral(
        ctx.state,
        Referral(
            kind=ReferralKind.REQUIREMENT_UNMEETABLE,
            reason="r",
            requirement_id=stated.id,
            candidates=found if source_mismatch else (),
            source_mismatch=source_mismatch,
        ),
    )
    ctx.records.append(_referred_event(ReferralKind.REQUIREMENT_UNMEETABLE, stated.id))
    ctx.records.extend(
        [
            _ask_event([{"spec_id": s.spec_id, "label": s.sentence} for s in found]),
            _answer_event(answer),
        ]
        if answer is not None
        else _ask_answered_events("why can't you use WDI?")
    )
    elected = decision(
        chosen="total debt stock",
        resolved_by=resolved_by,
        fixes=DecisionFixes(source_spec_id=pin),
    )

    result = _propose(tools, ctx, elected, (stated.model_copy(update={"source_spec_id": pin}),))

    assert result["outcome"] == Outcome.OK.value, result
    stored = load_plan(ctx.state)
    assert stored is not None
    pinned = stored.requirement(stated.id)
    assert isinstance(pinned, DatasetRequirement)
    assert (pinned.source_spec_id, pinned.source) == (pin, stated_after)


# Education aid over every year with data, and the same dataset over a closed range, as Search found
# it for "the last five years".
_AID_IDENTITY: dict[str, Any] = identity_v2.made(
    shape={"measure": "education aid"}, roles={}, window={"kind": "all"}
)
_AID_SPEC = "spec_" + "a1" * 16
_AID_2020_2024_WINDOW = {"kind": "range", "from": 2020, "to": 2024}
_AID_2020_2024 = {**_AID_IDENTITY, "window": _AID_2020_2024_WINDOW}
_AID_2020_2024_SPEC = "spec_" + "a2" * 16
# Route 5's copy of `_AID_SPEC`'s dataset over 2020-2024, and the definition it stores for it.
_AID_BLOCK = {"spec_id": _AID_SPEC, "definition": {"identity": _AID_IDENTITY}}
_AID_COPY_SPEC = window_copy_id(_AID_BLOCK, _AID_2020_2024_WINDOW)
_AID_COPY = {**definition_of(_AID_BLOCK), "window": _AID_2020_2024_WINDOW}


@pytest.fixture
def aid_on_record() -> Iterator[None]:
    recorded = {
        spec_id: RecordedIdentity(identity=identity)
        for spec_id, identity in ((_AID_SPEC, _AID_IDENTITY), (_AID_2020_2024_SPEC, _AID_2020_2024))
    }
    token = current_recorded_identity.set(recorded.get)
    yield
    current_recorded_identity.reset(token)


def _propose_pinned(
    tools: dict[str, PlannerTool],
    ctx: object,
    decision: Decision,
    requirements: Sequence[EvidenceRequirement],
    *,
    amends_version: int | None = None,
) -> dict[str, object]:
    return _propose_one(
        tools,
        ctx,
        decision,
        list(requirements),
        answer_mode=AnswerMode.SERIES,
        amends_version=amends_version,
    )


_AID_V2_IDENTITY: dict[str, Any] = identity_v2.made(window={"kind": "all"})
_AID_V2_SPEC = "spec_" + "ab" * 16


@pytest.fixture
def aid_v2_on_record() -> Iterator[None]:
    """Only Search can window a version 2 identity."""
    recorded = {_AID_V2_SPEC: RecordedIdentity(identity=_AID_V2_IDENTITY)}
    token = current_recorded_identity.set(recorded.get)
    yield
    current_recorded_identity.reset(token)


def _windows_wanted(result: Mapping[str, object]) -> list[WindowWanted]:
    assert result["code"] == ProblemCode.WINDOW_UNMINTED.value, result
    return windows_wanted(result)


def _hold_window(ctx: _FakeToolContext, wanted: WindowWanted, copy: WindowedPin | None) -> None:
    minted = MintedWindow(
        origin=wanted.spec_id,
        window=wanted.window,
        party_totals=wanted.party_totals,
        open_roles=wanted.open_roles,
        windowed=copy,
        reason=None if copy is not None else "route 5 refused the window",
    )
    MINTED_WINDOWS_SLOT.write(ctx.state, [*MINTED_WINDOWS_SLOT.read(ctx.state).values(), minted])


_AID_V2_COPY = "spec_" + "cd" * 16


@pytest.mark.parametrize("copied", [True, False], ids=["copied", "refused"])
@pytest.mark.usefixtures("aid_v2_on_record")
def test_a_version_2_pin_is_copied_over_the_plans_period_by_route_5(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    copied: bool,
) -> None:
    """Where route 5 refuses the copy, the proposal is taken with the pin as stated, as for a pin
    with no identity on record.
    """
    tools = planner_tools(mints_windows=False)
    ctx = _FakeToolContext()
    decision = pinning_decision(_AID_V2_SPEC, resolved_by=ResolvedBy.PLANNER_DEFAULT)
    dataset = requirement(source_spec_id=_AID_V2_SPEC, period=Period(start=2024, end=2024))

    (wanted,) = _windows_wanted(_propose_pinned(tools, ctx, decision, [dataset]))
    assert wanted == WindowWanted(
        spec_id=_AID_V2_SPEC,
        requirement_id=dataset.id,
        window={"kind": "range", "from": 2024, "to": 2024},
    )
    copy = WindowedPin(
        spec_id=_AID_V2_COPY,
        identity={**_AID_V2_IDENTITY, "window": wanted.window},
        windowed_from=_AID_V2_SPEC,
        block={"spec_id": _AID_V2_COPY},
    )
    _hold_window(ctx, wanted, copy if copied else None)
    result = _propose_pinned(tools, ctx, decision, [dataset])

    assert result["outcome"] == Outcome.OK.value, result
    if copied:
        assert _source_pin(load_plan(ctx.state)) == _AID_V2_COPY
        assert WINDOWED_PINS_SLOT.read(ctx.state) == {_AID_V2_COPY: copy}
    else:
        assert _source_pin(load_plan(ctx.state)) == _AID_V2_SPEC
        assert WINDOWED_PINS_SLOT.read(ctx.state) == {}


_FLOWS_V2_SPEC = "spec_" + "ef" * 16
_FLOWS_V2_COPY = "spec_" + "fe" * 16
# Over the `requirement` fixture's years, so no copy is wanted for its window.
_FLOWS_V2_WINDOW = {"kind": "range", "from": 2015, "to": 2024}


def _party_divider(reader: str, input_id: str) -> ShareOfRequirement | QuotientRequirement:
    """The open party role is the donor. `reader` names which sides read the whole frame and which
    read one party of it.
    """
    whole = RequirementSide(input_id=input_id)
    united_states = RequirementSide(input_id=input_id, entity="United States")
    if reader == "pooled share":
        return ShareOfRequirement(
            id="shares",
            decision_ids=["measure", "scope"],
            numerator=whole,
            denominator=whole,
            axis="donor",
            denominator_scope=DenominatorScope.POOLED,
            over=("donor",),
        )
    if reader == "share of the whole":
        return ShareOfRequirement(
            id="share",
            decision_ids=["measure"],
            numerator=united_states,
            denominator=whole,
            over=("donor",),
        )
    if reader == "quotient by the whole":
        return QuotientRequirement(
            id="quotient",
            decision_ids=["measure"],
            numerator=united_states,
            denominator=whole,
        )
    if reader == "group total's share of the whole":
        return ShareOfRequirement(
            id="share",
            decision_ids=["measure"],
            numerator=RequirementSide(input_id=input_id, entity="DAC countries"),
            denominator=whole,
            over=("donor",),
        )
    return ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=united_states,
        denominator=RequirementSide(input_id=input_id, entity="DAC countries"),
        over=(),
    )


@pytest.mark.parametrize(
    ("party_totals", "reader", "cut"),
    [
        (None, "aggregate", False),
        ("left_out", "aggregate", False),
        ("kept", "aggregate", True),
        ("kept", "rank", True),
        ("kept", "series", False),
        ("kept", "pooled share", True),
        ("kept", "share of the whole", True),
        ("kept", "quotient by the whole", True),
        ("kept", "share of one party", False),
        ("kept", "group total's share of the whole", True),
    ],
    ids=[
        "stated-none",
        "left-out",
        "kept-summed",
        "kept-ranked",
        "kept-series",
        "kept-pooled-share",
        "kept-share-of-whole",
        "kept-quotient-by-whole",
        "kept-share-of-one-party",
        "kept-group-total-share-of-whole",
    ],
)
def test_a_version_2_pin_keeping_party_totals_is_copied_without_them_where_a_step_collapses_it(
    decision: DecisionFactory,
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    derived_requirement: DerivedRequirementFactory,
    party_totals: str | None,
    reader: str,
    cut: bool,
) -> None:
    """The copy leaves the group totals out (`party_totals`), even over the requirement's window. A
    side naming one entity keeps the pin, which has the row it names even where that is the
    group's total.
    """
    identity: dict[str, Any] = identity_v2.made(open_roles=["donor"], window=_FLOWS_V2_WINDOW)
    if party_totals is not None:
        identity["party_totals"] = party_totals
    recorded = {_FLOWS_V2_SPEC: RecordedIdentity(identity=identity)}
    token = current_recorded_identity.set(recorded.get)
    try:
        tools = planner_tools(mints_windows=False)
        ctx = _FakeToolContext()
        decisions = [pinning_decision(_FLOWS_V2_SPEC, resolved_by=ResolvedBy.PLANNER_DEFAULT)]
        dataset = requirement(source_spec_id=_FLOWS_V2_SPEC)
        if reader == "pooled share":
            decisions.append(
                decision(
                    slot="scope",
                    options=["pooled", "per_axis"],
                    chosen="pooled",
                    fixes=DecisionFixes(denominator_scope=DenominatorScope.POOLED),
                )
            )
            dataset = requirement(
                source_spec_id=_FLOWS_V2_SPEC,
                measure="ODA",
                entities=[Entity(name="Kenya", role="recipient")],
                across=("donor",),
            )
        elif reader not in {"aggregate", "rank", "series"}:
            dataset = requirement(
                source_spec_id=_FLOWS_V2_SPEC,
                measure="ODA",
                entities=[
                    Entity(name="Kenya", role="recipient"),
                    Entity(name="United States", role="donor"),
                    Entity(name="DAC countries", role="donor"),
                ],
            )
        steps: list[EvidenceRequirement] = [dataset]
        mode = AnswerMode.COMPUTED
        if reader == "aggregate":
            steps.append(derived_requirement(reduction=Reduction.SUM))
        elif reader == "rank":
            steps.append(
                RankRequirement(
                    id="ranked",
                    decision_ids=["measure"],
                    input_id=dataset.id,
                    direction=RankDirection.HIGHEST_FIRST,
                    among=RankAmong.POPULATION,
                    window_start=2024,
                    window_end=2024,
                )
            )
        elif reader == "series":
            mode = AnswerMode.SERIES
        else:
            steps.append(_party_divider(reader, dataset.id))

        def propose() -> dict[str, object]:
            return call_planner_tool(
                tools["propose_plan"],
                question="q",
                answer_mode=mode,
                decisions=drafts(decisions),
                evidence_requirements=list(steps),
                tool_context=ctx,
            )

        first = propose()
        if not cut:
            assert first["outcome"] == Outcome.OK.value, first
            assert _source_pin(load_plan(ctx.state)) == _FLOWS_V2_SPEC
            return
        (wanted,) = _windows_wanted(first)
        assert wanted == WindowWanted(
            spec_id=_FLOWS_V2_SPEC,
            requirement_id=dataset.id,
            window=_FLOWS_V2_WINDOW,
            party_totals="left_out",
        )
        copy = WindowedPin(
            spec_id=_FLOWS_V2_COPY,
            identity={**identity, "party_totals": "left_out"},
            windowed_from=_FLOWS_V2_SPEC,
            block={"spec_id": _FLOWS_V2_COPY},
        )
        _hold_window(ctx, wanted, copy)
        result = propose()
        assert result["outcome"] == Outcome.OK.value, result
        plan = load_plan(ctx.state)
        assert plan is not None
        divider = next(
            (
                r
                for r in plan.evidence_requirements
                if isinstance(r, ShareOfRequirement | QuotientRequirement)
            ),
            None,
        )
        if divider is None or divider.numerator.entity is None:
            assert _source_pin(plan) == _FLOWS_V2_COPY
            return
        pins = {
            r.id: r.source_spec_id
            for r in plan.evidence_requirements
            if isinstance(r, DatasetRequirement)
        }
        assert pins[divider.numerator.input_id] == _FLOWS_V2_SPEC
        assert pins[divider.denominator.input_id] == _FLOWS_V2_COPY
        # Translation rebuilds the plan from the requirements the model wrote.
        rebuilt = with_authored_requirements(plan, authored(plan).evidence_requirements)
        assert rebuilt.party_copies == plan.party_copies
        assert rebuilt.evidence_requirements == plan.evidence_requirements
    finally:
        current_recorded_identity.reset(token)


@pytest.mark.parametrize(
    ("reader", "refused"),
    [("aggregate", True), ("rank", True), ("series", False)],
    ids=["summed", "ranked", "series"],
)
def test_a_refused_copy_without_party_totals_refuses_the_plan_where_a_step_collapses_it(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    derived_requirement: DerivedRequirementFactory,
    reader: str,
    refused: bool,
) -> None:
    """The pin's versions would count each group total as a party. A refused copy over the window
    alone leaves the pin as stated.
    """
    identity: dict[str, Any] = identity_v2.made(
        open_roles=["donor"], party_totals="kept", window={"kind": "all"}
    )
    recorded = {_FLOWS_V2_SPEC: RecordedIdentity(identity=identity)}
    token = current_recorded_identity.set(recorded.get)
    try:
        tools = planner_tools(mints_windows=False)
        ctx = _FakeToolContext()
        decision = pinning_decision(_FLOWS_V2_SPEC, resolved_by=ResolvedBy.PLANNER_DEFAULT)
        dataset = requirement(source_spec_id=_FLOWS_V2_SPEC)
        steps: list[EvidenceRequirement] = [dataset]
        mode = AnswerMode.COMPUTED
        if reader == "aggregate":
            steps.append(derived_requirement(reduction=Reduction.SUM))
        elif reader == "rank":
            steps.append(
                RankRequirement(
                    id="ranked",
                    decision_ids=["measure"],
                    input_id=dataset.id,
                    direction=RankDirection.HIGHEST_FIRST,
                    among=RankAmong.POPULATION,
                    window_start=2024,
                    window_end=2024,
                )
            )
        else:
            mode = AnswerMode.SERIES

        def propose() -> dict[str, object]:
            return _propose_one(tools, ctx, decision, steps, answer_mode=mode)

        (wanted,) = _windows_wanted(propose())
        assert wanted.party_totals == ("left_out" if refused else None)
        _hold_window(ctx, wanted, None)
        result = propose()
        if not refused:
            assert result["outcome"] == Outcome.OK.value, result
            assert _source_pin(load_plan(ctx.state)) == _FLOWS_V2_SPEC
            return
        assert result["outcome"] == Outcome.REFUSED.value, result
        assert result["code"] == ProblemCode.PARTY_TOTALS_KEPT.value, result
        assert result["detail"]["kept"] == [
            {
                "requirement_id": dataset.id,
                "spec_id": _FLOWS_V2_SPEC,
                "reason": "route 5 refused the window",
            }
        ]
    finally:
        current_recorded_identity.reset(token)


_USA = LeftOut(name="United States", role="donor")


def _reads_each_donor(reader: str, read: DatasetRequirement) -> EvidenceRequirement:
    """It ranks donors, takes each one's share of the total `all`, computes each one's change, or
    matches them to another read's.
    """
    cited: dict[str, Any] = {"id": "each", "decision_ids": ["measure"]}
    start, end = read.period.start, read.period.end
    match reader:
        case "ranks":
            return RankRequirement(
                **cited,
                input_id=read.id,
                direction=RankDirection.HIGHEST_FIRST,
                among=RankAmong.POPULATION,
                axis="donor",
                reduction=Reduction.MEAN,
                window_start=end,
                window_end=end,
            )
        case "shares":
            return ShareOfRequirement(
                id="each",
                decision_ids=["measure", "scope"],
                numerator=RequirementSide(input_id=read.id),
                denominator=RequirementSide(input_id="all"),
                axis="donor",
                denominator_scope=DenominatorScope.POOLED,
            )
        case "changes":
            return GrowthRequirement(**cited, input_id=read.id, window_start=start, window_end=end)
        case _:
            return JoinRequirement(**cited, left_id=read.id, right_id="everyone")


@pytest.mark.parametrize(
    ("reader", "stated", "answer"),
    [
        ("leaves out", {}, "opened"),
        ("keeps", {}, "opened"),
        ("leaves out", {}, "closed"),
        ("leaves out", {}, "refused"),
        ("leaves out", {"open_roles": ["provider"]}, None),
        ("totals", {}, None),
        ("ranks", {}, "opened"),
        ("ranks", {}, "refused"),
        ("groups", {}, "opened"),
        ("shares", {}, "asked"),
        ("changes", {}, "asked"),
        ("joins", {}, "asked"),
        ("lists", {}, "opened"),
        ("lists", {}, "refused"),
        ("lists", {"open_roles": ["provider"]}, None),
        ("leaves out unsummed", {}, None),
        ("lists unsummed", {}, None),
    ],
    ids=[
        "left-out",
        "kept",
        "copy-not-open",
        "copy-refused",
        "open-already",
        "nobody-left-out",
        "ranked",
        "ranked-copy-refused",
        "grouped",
        "shared",
        "changed",
        "joined",
        "listed",
        "listed-copy-refused",
        "listed-open-already",
        "rows-as-listed",
        "listed-as-rows",
    ],
)
def test_a_pin_opens_the_side_a_step_reads_member_by_member(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    derived_requirement: DerivedRequirementFactory,
    reader: str,
    stated: dict[str, Any],
    answer: str | None,
) -> None:
    """A definition that states no provider sums its providers away, so a step needing a row per
    donor reads route 5's copy with that side open. With no such copy the plan is refused. A read
    whose variables are not summed lists every donor already, so it keeps its pin.
    """
    identity: dict[str, Any] = identity_v2.made(
        roles={"recipient": ["country/KEN"]}, window=_FLOWS_V2_WINDOW, **stated
    )
    recorded = {_FLOWS_V2_SPEC: RecordedIdentity(identity=identity)}
    token = current_recorded_identity.set(recorded.get)
    try:
        tools = planner_tools(mints_windows=False)
        ctx = _FakeToolContext()
        decisions = [pinning_decision(_FLOWS_V2_SPEC, resolved_by=ResolvedBy.PLANNER_DEFAULT)]
        if reader == "shares":
            decisions.append(
                pinning_decision(
                    _FLOWS_V2_SPEC,
                    slot="scope",
                    options=["pooled", "per_axis"],
                    chosen="pooled",
                    fixes=DecisionFixes(denominator_scope=DenominatorScope.POOLED),
                )
            )
        read = requirement(
            source_spec_id=_FLOWS_V2_SPEC,
            measure="ODA",
            entities=[Entity(name="Kenya", role="recipient")],
            across=("donor",),
            stat_vars=(
                StatVarReading.SEPARATE if reader.endswith("unsummed") else StatVarReading.SUM
            ),
        )
        everyone = read.model_copy(update={"id": "everyone"})
        steps: list[EvidenceRequirement] = [read, everyone]
        steps.append(derived_requirement(id="all", input_id="everyone"))
        if reader == "keeps":
            steps.append(
                FilterRequirement(
                    id="kept",
                    decision_ids=["measure"],
                    input_id=read.id,
                    predicates=(MemberIn(members=(_USA,)),),
                )
            )
        elif reader in ("ranks", "shares", "changes", "joins"):
            steps.append(_reads_each_donor(reader, read))
        elif reader == "groups":
            by_donor = (GroupBy.ENTITY, GroupBy.PERIOD)
            steps.append(derived_requirement(group_by=by_donor, by="donor"))
        elif not reader.startswith("lists"):
            without = (_USA,) if reader.startswith("leaves out") else ()
            steps.append(derived_requirement(without=without))

        def propose() -> dict[str, object]:
            return call_planner_tool(
                tools["propose_plan"],
                question="q",
                answer_mode=(
                    AnswerMode.SERIES if reader.startswith("lists") else AnswerMode.COMPUTED
                ),
                decisions=drafts(decisions),
                evidence_requirements=list(steps),
                tool_context=ctx,
            )

        def pins() -> set[str | None]:
            plan = load_plan(ctx.state)
            assert plan is not None
            return {
                r.source_spec_id
                for r in plan.evidence_requirements
                if isinstance(r, DatasetRequirement)
            }

        first = propose()
        if answer is None:
            assert first["outcome"] == Outcome.OK.value, first
            assert pins() == {_FLOWS_V2_SPEC}
            return
        (wanted,) = _windows_wanted(first)
        assert (wanted.window, wanted.open_roles) == (_FLOWS_V2_WINDOW, ("provider",))
        if answer == "asked":
            return
        opened = {"open_roles": ["provider"]} if answer == "opened" else {}
        copy = WindowedPin(
            spec_id=_FLOWS_V2_COPY,
            identity={**identity, **opened},
            windowed_from=_FLOWS_V2_SPEC,
            block={"spec_id": _FLOWS_V2_COPY},
        )
        _hold_window(ctx, wanted, None if answer == "refused" else copy)
        result = propose()
        if answer == "opened":
            assert result["outcome"] == Outcome.OK.value, result
            assert pins() == {_FLOWS_V2_COPY}
            return
        assert result["code"] == ProblemCode.SIDE_NOT_OPENED.value, result
        assert {one["spec_id"] for one in result["detail"]["closed"]} == {_FLOWS_V2_SPEC}
    finally:
        current_recorded_identity.reset(token)


@pytest.mark.usefixtures("aid_v2_on_record")
def test_a_version_2_pin_of_a_period_with_no_end_year_route_5_refuses_has_no_identity(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
) -> None:
    """Route 5 is asked over a range stating no `to`. Where it refuses, the requirement names no
    dataset whose years can be read.
    """
    tools = planner_tools(mints_windows=False)
    ctx = _FakeToolContext()
    dataset = requirement(source_spec_id=_AID_V2_SPEC, period_end_open=True)
    decision = pinning_decision(_AID_V2_SPEC, resolved_by=ResolvedBy.PLANNER_DEFAULT)
    stated = [
        dataset.model_dump(mode="json"),
        _growth_as_written(dataset, start=2015, rolling=_ROLLS_AT_ITS_END),
    ]

    (wanted,) = _windows_wanted(_propose_pinned(tools, ctx, decision, stated))
    assert wanted.window["kind"] == "range"
    assert "to" not in wanted.window
    _hold_window(ctx, wanted, None)
    result = _propose_pinned(tools, ctx, decision, stated)

    assert _rolling_issue(result) == (
        "rolling_needs_open_period",
        "no_source_on_record",
        [dataset.id],
    )


@pytest.mark.usefixtures("aid_on_record")
def test_a_recorded_pin_over_two_periods_is_copied_over_each(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    result = _propose_pinned(
        tools,
        ctx,
        pinning_decision(_AID_SPEC, resolved_by=ResolvedBy.PLANNER_DEFAULT),
        [
            requirement(source_spec_id=_AID_SPEC, period=Period(start=2024, end=2024)),
            requirement(
                id="earlier", source_spec_id=_AID_SPEC, period=Period(start=2015, end=2015)
            ),
        ],
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    pins = [
        item.source_spec_id
        for item in plan.evidence_requirements
        if isinstance(item, DatasetRequirement)
    ]
    copies = WINDOWED_PINS_SLOT.read(ctx.state)
    assert len(set(pins)) == 2
    assert {copies[pin].windowed_from for pin in pins if pin is not None} == {_AID_SPEC}


@pytest.mark.usefixtures("aid_on_record")
@pytest.mark.parametrize(
    ("pin", "copies"),
    [(_AID_2020_2024_SPEC, {}), (_AID_SPEC, {_AID_COPY_SPEC: _AID_SPEC})],
    ids=["recorded-over-the-period", "recorded-over-every-year"],
)
def test_a_recorded_pin_is_copied_over_the_requirements_period_only_when_its_window_differs(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    pin: str,
    copies: dict[str, str],
) -> None:
    """A pin over the requirement's period is retrieved as it stands."""
    tools = planner_tools()
    ctx = _FakeToolContext()

    result = _propose_pinned(
        tools,
        ctx,
        pinning_decision(pin, resolved_by=ResolvedBy.PLANNER_DEFAULT),
        [requirement(source_spec_id=pin, period=Period(start=2020, end=2024))],
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    (pinned,) = plan.evidence_requirements
    assert isinstance(pinned, DatasetRequirement)
    assert pinned.source_spec_id == next(iter(copies), _AID_2020_2024_SPEC)
    assert {
        spec_id: copy.windowed_from for spec_id, copy in WINDOWED_PINS_SLOT.read(ctx.state).items()
    } == copies


@pytest.mark.usefixtures("aid_on_record")
@pytest.mark.parametrize(
    ("pin", "also_shown", "held"),
    [
        (_AID_2020_2024_SPEC, False, _AID_2020_2024_SPEC),
        (_AID_SPEC, False, _AID_COPY_SPEC),
        (_AID_SPEC, True, _AID_COPY_SPEC),
    ],
    ids=["not-moved", "moved-to-a-copy", "moved-to-a-dataset-on-record"],
)
def test_the_verdict_on_a_pin_names_the_pin_its_requirement_holds_after_windowing(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    pin: str,
    also_shown: bool,
    held: str,
) -> None:
    """The translator compares the verdict with the pin it reads. Where route 5's copy is a dataset
    the planner was shown, it is no copy, and the verdict names that dataset.
    """
    ctx = _FakeToolContext()
    shown = {pin: PinSource(settled=True)}
    if also_shown:
        block = {"spec_id": _AID_COPY_SPEC, "definition": {"identity": _AID_COPY}}
        shown[_AID_COPY_SPEC] = PinSource(block=block, settled=True)
    PIN_SOURCES_SLOT.write(ctx.state, shown)

    result = _propose_pinned(
        planner_tools(),
        ctx,
        pinning_decision(pin, resolved_by=ResolvedBy.PLANNER_DEFAULT),
        [requirement(source_spec_id=pin, period=Period(start=2020, end=2024))],
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    (pinned,) = plan.evidence_requirements
    assert isinstance(pinned, DatasetRequirement)
    assert pinned.source_spec_id == held
    assert {
        verdict.requirement_id: (verdict.spec_id, verdict.narrowed)
        for verdict in PIN_VERDICTS_SLOT.read(ctx.state).values()
    } == {pinned.id: (held, False)}
    assert (held in WINDOWED_PINS_SLOT.read(ctx.state)) is (not also_shown and pin == _AID_SPEC)


@pytest.mark.parametrize(
    "earlier_turn", [False, True], ids=["this_turns_block", "an_earlier_turns_block"]
)
def test_a_verbatim_pin_of_a_settled_source_records_as_written(
    decision: DecisionFactory, requirements: RequirementPair, earlier_turn: bool
) -> None:
    """The pin offers no other measure, so it needs no decision."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    _show(ctx, SPEC, earlier_turn=earlier_turn)
    dataset, derived = requirements
    pinned = dataset.model_copy(update={"source_spec_id": SPEC})

    result = _propose_one(tools, ctx, decision(), [pinned, derived])

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.decisions == (decision(),)
    assert plan.requirement(dataset.id) == pinned


_NET = _FRANCE_KENYA["resolved"]["alternative_measures"][0]["definition"]["spec_id"]


def _measure_ask_events(picked: str, *, offered: tuple[str, str] = (_GROSS, _NET)) -> list[Any]:
    """Each option is offered under `offered`, and the user picks `picked`."""
    return [
        _clarify_ask_event(
            [
                {"spec_id": offered[0], "label": "Gross disbursements"},
                {"spec_id": offered[1], "label": "Net disbursements"},
            ]
        ),
        _clarify_answer_event(_option(picked)),
    ]


def _count_and_prices_events(count: dict[str, str], prices: dict[str, str]) -> list[Any]:
    """The prices options have no `spec_id`, so their ids are the positional `o1` and `o2`."""
    return [
        _clarify_ask_event(
            [
                {"spec_id": _GROSS, "label": "Gross disbursements"},
                {"spec_id": _NET, "label": "Net disbursements"},
            ],
            [
                {"spec_id": "o1", "label": "Current prices"},
                {"spec_id": "o2", "label": "Constant prices"},
            ],
        ),
        _clarify_answer_event(count, prices),
    ]


def _legacy_measure_ask_events(picked: str) -> list[Any]:
    return [
        _legacy_clarify_ask_event(
            [
                {"spec_id": _GROSS, "label": "Gross disbursements"},
                {"spec_id": _NET, "label": "Net disbursements"},
            ]
        ),
        _legacy_clarify_answer_event(picked),
    ]


@pytest.mark.parametrize(
    ("pin", "events", "chosen", "resolved_by"),
    [
        (_GROSS, [], "gross disbursements", ResolvedBy.PLANNER_DEFAULT),
        (_GROSS, _measure_ask_events(_GROSS), "gross disbursements", ResolvedBy.USER),
        (_GROSS, _measure_ask_events(_NET), "gross disbursements", ResolvedBy.PLANNER_DEFAULT),
        (_NET, [], "net disbursements", ResolvedBy.PLANNER_DEFAULT),
        (_NET, _measure_ask_events(_NET), "net disbursements", ResolvedBy.USER),
        (
            _NET,
            _measure_ask_events("o2", offered=("o1", "o2")),
            "net disbursements",
            ResolvedBy.PLANNER_DEFAULT,
        ),
        (
            _GROSS,
            _count_and_prices_events(_option(_GROSS), _SKIPPED),
            "gross disbursements",
            ResolvedBy.USER,
        ),
        (
            _GROSS,
            _count_and_prices_events(_SKIPPED, _option("o1")),
            "gross disbursements",
            ResolvedBy.PLANNER_DEFAULT,
        ),
        (
            _GROSS,
            _count_and_prices_events(_SKIPPED, _option(_GROSS)),
            "gross disbursements",
            ResolvedBy.PLANNER_DEFAULT,
        ),
        (
            _GROSS,
            _legacy_measure_ask_events(_GROSS),
            "gross disbursements",
            ResolvedBy.USER,
        ),
    ],
    ids=[
        "elected",
        "elected-asked",
        "elected-other-picked",
        "sibling",
        "sibling-asked",
        "same-label-other-ask",
        "two-questions-count-answered",
        "two-questions-count-skipped",
        "two-questions-id-from-other-question",
        "legacy-single-candidate-pick",
    ],
)
def test_a_pin_of_an_aid_measure_states_how_the_flow_is_counted(
    decision: DecisionFactory,
    requirements: RequirementPair,
    pin: str,
    events: list[Any],
    chosen: str,
    resolved_by: ResolvedBy,
) -> None:
    """The user settles the decision when they picked that measure's `spec_id`. A pick under any
    other id, the same label included, settles nothing here.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    ctx.records = list(events)
    dataset, derived = requirements

    result = _propose_one(
        tools, ctx, decision(), [dataset.model_copy(update={"source_spec_id": pin}), derived]
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    # Only the shown block's pin has an identity on record, so only it moves to a copy.
    pinned = _over_period(_FRANCE_KENYA, dataset.period) if pin == _GROSS else pin
    (measure,) = [d for d in plan.decisions if d.fixes and d.fixes.source_spec_id == pinned]
    assert measure.options == ("gross disbursements", "net disbursements")
    assert (measure.chosen, measure.resolved_by) == (chosen, resolved_by)
    assert measure in shown_decisions(plan)


def test_a_pick_after_the_plan_pinned_the_measure_makes_its_decision_the_users(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    dataset, derived = requirements
    pinned = [dataset.model_copy(update={"source_spec_id": _GROSS}), derived]
    first = _propose_one(tools, ctx, decision(), pinned)
    assert first["outcome"] == Outcome.OK.value, first
    ctx.records = _measure_ask_events(_GROSS)

    second = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=pinned,
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    copied = _over_period(_FRANCE_KENYA, dataset.period)
    (measure,) = [d for d in plan.decisions if d.fixes and d.fixes.source_spec_id == copied]
    assert (measure.chosen, measure.resolved_by) == ("gross disbursements", ResolvedBy.USER)


def _amendment_events(text: str) -> list[Any]:
    return [
        turn_pause("approve", "int_approve", {}),
        user_answer("int_approve", {"approved": None, "amendment": text}),
    ]


@pytest.mark.parametrize("amended", [True, False], ids=["amended", "not-amended"])
def test_a_re_pin_to_another_measure_is_the_planners_even_after_an_amendment(
    decision: DecisionFactory, requirements: RequirementPair, amended: bool
) -> None:
    """An amendment at approval names no `spec_id`, so the re-pin made while answering one is the
    planner's.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    dataset, derived = requirements
    first = _propose_one(
        tools, ctx, decision(), [dataset.model_copy(update={"source_spec_id": _GROSS}), derived]
    )
    assert first["outcome"] == Outcome.OK.value, first
    if amended:
        ctx.records = _amendment_events("make it a bar chart")
    re_pinned = dataset.model_copy(update={"source_spec_id": _NET})

    second = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[re_pinned, derived],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    (pinned,) = [r for r in plan.evidence_requirements if r.id == dataset.id]
    assert isinstance(pinned, DatasetRequirement)
    assert pinned.source_spec_id == _NET
    (measure,) = [d for d in plan.decisions if d.fixes and d.fixes.source_spec_id == _NET]
    assert (measure.chosen, measure.resolved_by, measure.rationale) == (
        "net disbursements",
        ResolvedBy.PLANNER_DEFAULT,
        "Chosen in place of gross disbursements, the measure search elected.",
    )


class _ResolveOnly:
    """It records any other call."""

    def __init__(self, resolving: DataMcpDefinitions) -> None:
        self.resolving = resolving
        self.other_calls: list[str] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(self, *, op: str, arguments: Any, on_progress: Any = None) -> Any:
        if op != "resolve_definition":
            self.other_calls.append(op)
            raise AssertionError(f"{op} called")
        return await self.resolving.call_tool(op=op, arguments=arguments, on_progress=on_progress)


@pytest.mark.parametrize("from_translator", [False, True], ids=["search", "translator-session"])
async def test_an_amendment_re_pins_an_aid_requirement_to_the_measure_offered_beside_it(
    decision: DecisionFactory, requirement: Callable[..., DatasetRequirement], from_translator: bool
) -> None:
    """ "Use net disbursements": a search recorded the definition of the net dataset the `/v2`
    measure alternative names, so the pin is windowed as the elected one was. The translator
    reads the copy with no call and no search by measure words.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    dataset = requirement(
        id="aid",
        measure="official development assistance",
        entities=[Entity(name="France", role="donor"), Entity(name="Kenya", role="recipient")],
        period=Period(start=2015, end=2024),
    )
    net = {
        "spec_id": _NET,
        "definition": _FRANCE_KENYA["resolved"]["alternative_measures"][0]["definition"],
    }
    identities = {_NET: RecordedIdentity(identity=held_definition(net))}
    if from_translator:
        dataset = dataset.model_copy(update={"unit": Unit(currency="USD", prices="current")})
        save_log(
            ctx.state,
            DiscoveryLog(sources={"aid": {_GROSS: held_source(_FRANCE_KENYA)}}),
        )
    token = current_recorded_identity.set(identities.get)
    try:
        first = _propose_one(
            tools,
            ctx,
            decision(),
            [dataset.model_copy(update={"source_spec_id": _GROSS})],
            answer_mode=AnswerMode.SERIES,
        )
        assert first["outcome"] == Outcome.OK.value, first
        second = call_planner_tool(
            tools["propose_plan"],
            evidence_requirements=[dataset.model_copy(update={"source_spec_id": _NET})],
            amends_version=first["version"],
            tool_context=ctx,
        )
    finally:
        current_recorded_identity.reset(token)

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    (copy,) = WINDOWED_PINS_SLOT.read(ctx.state).values()
    assert copy.windowed_from == _NET
    (pinned,) = plan.evidence_requirements
    assert isinstance(pinned, DatasetRequirement)
    assert pinned.source_spec_id == copy.spec_id
    (measure,) = [d for d in plan.decisions if d.fixes and d.fixes.source_spec_id]
    assert (measure.slot, measure.chosen) == (
        search_pin_slot(copy.spec_id),
        "net disbursements",
    )

    assert copy.block is not None
    surface = _ResolveOnly(DataMcpDefinitions())
    discover_source = build_discover_source(surface=cast(ToolSurface, surface))
    result = await discover_source(requirement_id="aid", state=ctx.state)

    assert result["status"] == "definite", result
    assert surface.other_calls == []
    assert surface.resolving.calls == []
    assert [record.tool for record in load_log(ctx.state).records] == ["pin"]


def test_a_measure_decision_moved_to_a_copy_over_another_period_keeps_its_measures(
    decision: DecisionFactory,
) -> None:
    measure = decision(
        slot=search_pin_slot(_GROSS),
        options=("gross disbursements", "net disbursements"),
        chosen="gross disbursements",
        fixes=DecisionFixes(source_spec_id=_GROSS),
    )

    (moved,), _ = repinned_decisions(
        [measure],
        [],
        decision_pins={measure.slot: SPEC},
        requirement_pins={},
        slots={measure.slot: search_pin_slot(SPEC)},
    )

    assert (moved.slot, moved.fixes) == (search_pin_slot(SPEC), DecisionFixes(source_spec_id=SPEC))
    assert (moved.options, moved.chosen) == (measure.options, measure.chosen)


def test_propose_plan_patches_the_citation_on_a_round_that_already_knows_the_measure_decision(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """Resubmitting a requirement by id replaces it whole and drops its citation, and no result told
    the model the measure decision's slot. The citation has to be added back though the decision
    is already known.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    dataset, derived = requirements

    first = _propose_one(
        tools, ctx, decision(), [dataset.model_copy(update={"source_spec_id": _GROSS}), derived]
    )
    assert first["outcome"] == Outcome.OK.value
    plan = load_plan(ctx.state)
    assert plan is not None
    copied = _over_period(_FRANCE_KENYA, dataset.period)
    synthesized = next(d for d in plan.decisions if d.fixes and d.fixes.source_spec_id == copied)

    second = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": _GROSS}), derived],
        amends_version=plan.version,
    )

    assert second["outcome"] == Outcome.OK.value
    amended = load_plan(ctx.state)
    assert amended is not None
    assert [d.slot for d in amended.decisions if d.fixes and d.fixes.source_spec_id == copied] == [
        synthesized.slot
    ]
    assert synthesized.slot in amended.requirement(dataset.id).decision_ids


def _scoped_gross(*, basis_alternative: str = "available") -> dict[str, Any]:
    """With `basis_alternative` as "unpublished", that basis and net, otherwise blocked by the
    sector, are both unpublished for the part.
    """
    scope = switchable_scope()
    basis = next(choice for choice in scope["choices"] if choice["axis"] == "measure_basis")
    grant = next(o for o in basis["options"] if o["option_id"] == "measure_basis:grant_equivalent")
    unpublished = {"status": "unavailable", "code": "basis_not_published", "detail": {}}
    grant["availability"] = {"status": basis_alternative, "detail": {}}
    if basis_alternative == "unavailable":
        grant["availability"] = unpublished
    if basis_alternative == "unpublished":
        for option in basis["options"]:
            if option["option_id"] != basis["active"]:
                option["availability"] = unpublished
    return {**_FRANCE_KENYA, "resolved": {**_FRANCE_KENYA["resolved"], "scope_choices": scope}}


@pytest.mark.parametrize(
    ("basis_alternative", "axes"),
    [
        ("available", ["sector", "region", "measure_basis"]),
        ("partial", ["sector", "region", "measure_basis"]),
        ("unavailable", ["sector", "region", "measure_basis"]),
        ("unpublished", ["sector", "region"]),
    ],
)
def test_a_pin_states_each_scope_choice_with_another_option_to_switch_to(
    decision: DecisionFactory,
    requirements: RequirementPair,
    basis_alternative: str,
    axes: list[str],
) -> None:
    """The decision is the user's where their words or an earlier choice settled it, and the
    planner's where Search's default did. An option blocked only by another choice still counts,
    since the user reaches it by changing that choice.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _scoped_gross(basis_alternative=basis_alternative))
    dataset, derived = requirements

    result = _propose_one(
        tools, ctx, decision(), [dataset.model_copy(update={"source_spec_id": _GROSS}), derived]
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    copied = held_copy_id(_scoped_gross(), dataset.period)
    scoped = [d for d in plan.decisions if is_scope_choice(d)]
    assert [d.slot for d in plan.decisions] == [
        "measure",
        search_pin_slot(copied),
        *(scope_choice_slot(copied, axis) for axis in axes),
    ]
    assert [(d.chosen, d.resolved_by) for d in scoped] == [
        ("health (CRS 120)", ResolvedBy.USER),
        ("Africa's countries only", ResolvedBy.USER),
        ("gross disbursements, current USD", ResolvedBy.PLANNER_DEFAULT),
    ][: len(axes)]
    assert [d.scope.choice_id for d in scoped if d.scope] == [f"{_GROSS}:{axis}" for axis in axes]
    assert [d.active_option_id for d in scoped] == [
        "sector:120",
        "region:members_only",
        "measure_basis:gross",
    ][: len(axes)]
    assert plan.requirement(dataset.id).decision_ids == (
        "measure",
        search_pin_slot(copied),
        *(d.slot for d in scoped),
    )
    assert set(scoped) <= set(shown_decisions(plan))


def test_a_restated_requirement_citing_only_its_scope_decisions_still_cites_the_measure(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """A scope decision states no measure, so the measure citation is added back."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _scoped_gross())
    dataset, derived = requirements
    pinned = dataset.model_copy(update={"source_spec_id": _GROSS})
    first = _propose_one(tools, ctx, decision(), [pinned, derived])
    assert first["outcome"] == Outcome.OK.value, first
    copied = held_copy_id(_scoped_gross(), dataset.period)
    scope_slots = tuple(scope_choice_slot(copied, axis) for axis in ("sector", "region"))

    second = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[
            pinned.model_copy(update={"decision_ids": ("measure", *scope_slots)}),
        ],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    assert search_pin_slot(copied) in plan.requirement(dataset.id).decision_ids


def test_scope_decisions_past_the_decision_cap_are_left_out_with_no_refusal(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The model's decisions and the measure decision are one short of `MAX_PLAN_DECISIONS`, so only
    the first scope choice is written.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _scoped_gross())
    dataset, derived = requirements
    own = [decision(slot=f"d{index}") for index in range(MAX_PLAN_DECISIONS - 2)]
    cited = tuple(d.slot for d in own)

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts(own),
        evidence_requirements=[
            dataset.model_copy(update={"source_spec_id": _GROSS, "decision_ids": cited}),
            derived.model_copy(update={"decision_ids": cited[:1]}),
        ],
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert len(plan.decisions) == MAX_PLAN_DECISIONS
    copied = held_copy_id(_scoped_gross(), dataset.period)
    assert [d.slot for d in plan.decisions if is_scope_choice(d)] == [
        scope_choice_slot(copied, "sector")
    ]
    assert plan.requirement(dataset.id).decision_ids[-2:] == (
        search_pin_slot(copied),
        scope_choice_slot(copied, "sector"),
    )


def test_a_repin_at_the_decision_cap_states_the_new_pins_scope_decision(
    decision: DecisionFactory, requirement: Callable[..., DatasetRequirement]
) -> None:
    """The old pin's decisions lose their last citation and go, which leaves room for the new pin's."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(
        ctx,
        basis_block(TOTAL, narrow=False, active="measure_basis:grant_equivalent"),
        basis_block(TOTAL_GROSS, narrow=False, active="measure_basis:gross"),
    )
    own = [decision(slot=f"d{index}") for index in range(MAX_PLAN_DECISIONS - 2)]
    total = requirement(
        id="total",
        decision_ids=tuple(d.slot for d in own),
        measure="US total ODA",
        entities=[Entity(name="United States", role="donor")],
        source_spec_id=TOTAL,
    )
    first = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        decisions=drafts(own),
        evidence_requirements=[total],
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value, first
    plan = load_plan(ctx.state)
    assert plan is not None
    assert len(plan.decisions) == MAX_PLAN_DECISIONS

    second = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[total.model_copy(update={"source_spec_id": TOTAL_GROSS})],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    copied = held_copy_id(
        basis_block(TOTAL_GROSS, narrow=False, active="measure_basis:gross"), total.period
    )
    basis = scope_choice_slot(copied, "measure_basis")
    assert [d.slot for d in plan.decisions if is_scope_choice(d)] == [basis]
    assert basis in plan.requirement("total").decision_ids


def test_a_windowed_pin_takes_its_scope_decisions_to_the_copy(
    decision: DecisionFactory, requirement: Callable[..., DatasetRequirement]
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    block = _scoped_gross()
    show_parts(ctx, block)
    dataset = requirement(
        id="aid",
        measure="official development assistance",
        entities=[Entity(name="France", role="donor"), Entity(name="Kenya", role="recipient")],
        period=Period(start=2015, end=2024),
        source_spec_id=_GROSS,
    )
    result = _propose_one(tools, ctx, decision(), [dataset], answer_mode=AnswerMode.SERIES)

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    (copy,) = WINDOWED_PINS_SLOT.read(ctx.state).values()
    scoped = [d for d in plan.decisions if is_scope_choice(d)]
    assert [d.slot for d in scoped] == [
        scope_choice_slot(copy.spec_id, axis) for axis in ("sector", "region", "measure_basis")
    ]
    assert {d.slot for d in scoped} <= set(plan.requirement("aid").decision_ids)


def test_a_scope_decision_moved_to_a_copy_over_another_period_keeps_its_choice() -> None:
    sector = scope_choice_decisions({_GROSS: held_part(_scoped_gross())})[_GROSS][0]
    citing = DatasetRequirement(
        id="aid",
        decision_ids=(sector.slot,),
        measure="aid",
        entities=[Entity(name="Africa", role="recipient")],
        period=Period(start=2015, end=2024),
        source_spec_id=_GROSS,
    )

    (moved,), (moved_requirement,) = repinned_decisions(
        [sector],
        [citing],
        decision_pins={sector.slot: SPEC},
        requirement_pins={citing.id: SPEC},
        slots=pin_slot_moves(_GROSS, SPEC),
    )

    assert is_scope_choice(moved)
    assert (moved.slot, moved.fixes) == (
        scope_choice_slot(SPEC, "sector"),
        DecisionFixes(source_spec_id=SPEC),
    )
    assert (moved.scope, moved.options, moved.chosen) == (
        sector.scope,
        sector.options,
        sector.chosen,
    )
    assert moved_requirement.decision_ids == (moved.slot,)
    assert not is_search_pin(moved)


# The time each refusal `_refuse_then_search` holds was recorded, a day before the search reading it
# stores, and a day after.
_SEARCHED_AT = datetime(2026, 1, 2, tzinfo=UTC)
_REFUSED_BEFORE = datetime(2026, 1, 1, tzinfo=UTC)
_REFUSED_AFTER = datetime(2026, 1, 3, tzinfo=UTC)


def _refuse(
    ctx: _FakeToolContext, refused: Sequence[str], code: str | None, refused_at: datetime
) -> None:
    """As a bare `spec_id` when `code` is `None`."""
    save_refused_specs(
        ctx.state,
        (
            RefusedSpec(spec_id=spec_id)
            if code is None
            else RefusedSpec(spec_id=spec_id, code=code, refused_at=refused_at)
            for spec_id in refused
        ),
    )


def _refuse_then_search(
    ctx: _FakeToolContext,
    refused: Sequence[str],
    code: str | None,
    refused_at: datetime = _REFUSED_BEFORE,
) -> None:
    _refuse(ctx, refused, code, refused_at)
    ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [
        SearchReading(
            text="aid", status="definite", spec_id=spec_id, observed_at=_SEARCHED_AT
        ).model_dump(mode="json")
        for spec_id in refused
    ]


def _read_from(ctx: _FakeToolContext, pin: str | None) -> str | None:
    """The pin a copy over a requirement's period copies, else `pin` itself."""
    copy = WINDOWED_PINS_SLOT.read(ctx.state).get(pin or "")
    return copy.windowed_from if copy is not None else pin


def _share_of_health(
    propose: Callable[..., Any],
    ctx: _FakeToolContext,
    decision: Decision,
    *,
    total: str | None = TOTAL,
    source: str | None = None,
    **intent: Any,
) -> Any:
    def dataset(
        requirement_id: str, measure: str, pin: str | None, named: str | None = None
    ) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure=measure,
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2015, end=2024),
            source=named,
            source_spec_id=pin,
        )

    return propose(
        question="What share of US aid goes to health?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision]),
        evidence_requirements=[
            dataset("health", "US aid to health", HEALTH),
            dataset("total", "US total net ODA", total, source),
            ShareOfRequirement(
                id="share",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="health"),
                denominator=RequirementSide(input_id="total"),
            ),
        ],
        tool_context=ctx,
        **intent,
    )


@pytest.mark.parametrize(
    ("beside", "both", "read"),
    [
        ("measure_basis:grant_equivalent", False, (HEALTH_GROSS, TOTAL)),
        ("measure_basis:gross", False, (HEALTH, TOTAL_NET)),
        ("measure_basis:grant_equivalent", True, (HEALTH, TOTAL)),
    ],
    ids=["a-basis-picked", "a-source-picked", "two-bases-picked"],
)
async def test_a_pick_among_bases_keeps_its_basis_and_the_other_input_moves_to_it(
    decision: DecisionFactory, beside: str, both: bool, read: tuple[str, str]
) -> None:
    """Where the total picked and the one offered `beside` it differ in basis, the pick is of a
    basis and health aid moves to it. Otherwise the pick settles no basis and the total moves to
    the narrower part's. With both inputs picked, each stays and the card says the bases differ.
    """
    surface = BasisCompiles()
    ctx = _FakeToolContext()
    other, other_health = f"spec_{'7' * 32}", f"spec_{'8' * 32}"
    show_parts(
        ctx,
        basis_block(HEALTH, narrow=True, active="measure_basis:net"),
        basis_block(TOTAL, narrow=False, active="measure_basis:gross"),
        basis_block(other, narrow=False, active=beside),
        *([basis_block(other_health, narrow=True, active="measure_basis:gross")] if both else []),
    )
    ctx.records = _measure_ask_events(TOTAL, offered=(other, TOTAL))
    if both:
        ctx.records += _measure_ask_events(HEALTH, offered=(other_health, HEALTH))

    result = await _share_of_health(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [
        (r.id, _read_from(ctx, r.source_spec_id))
        for r in plan.evidence_requirements
        if isinstance(r, DatasetRequirement)
    ] == [("health", read[0]), ("total", read[1])]
    assert any(d.slot.startswith("bases_differ_") for d in plan.decisions) is both


async def test_a_share_of_a_donor_total_counts_the_total_on_the_narrower_parts_basis(
    decision: DecisionFactory,
) -> None:
    """The compiled total drops the source the planner wrote, which discovery would otherwise search
    back to the grant-equivalent total.
    """
    surface = BasisCompiles()
    ctx = _FakeToolContext()
    total_block = basis_block(TOTAL, narrow=False, active="measure_basis:grant_equivalent")
    show_parts(ctx, basis_block(HEALTH, narrow=True, active="measure_basis:gross"), total_block)

    result = await _share_of_health(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        source="OECD DAC1",
    )

    assert result["outcome"] == Outcome.OK.value, result
    assert surface.calls == [{"spec_id": TOTAL, "scope_options": ["measure_basis:gross"]}]
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [
        (r.id, _read_from(ctx, r.source_spec_id))
        for r in plan.evidence_requirements
        if isinstance(r, DatasetRequirement)
    ] == [("health", HEALTH), ("total", TOTAL_GROSS)]
    bases = {
        d.slot: d
        for d in plan.decisions
        if d.scope is not None and d.scope.axis == "measure_basis" and d.fixes is not None
    }
    moved_row = "scope_measure_basis_of_total"
    assert {slot: d.active_option_id for slot, d in bases.items()} == {
        scope_choice_slot(_copy_of(ctx, HEALTH), "measure_basis"): "measure_basis:gross",
        moved_row: "measure_basis:gross",
    }
    aligned = bases[moved_row]
    assert aligned.resolved_by is ResolvedBy.PLANNER_DEFAULT
    assert "one basis" in aligned.rationale
    assert aligned.slot in plan.requirement("total").decision_ids
    assert plan.requirement("total").source is None  # type: ignore[union-attr]
    # The total's grant-equivalent basis row went with the move.
    assert not {
        scope_choice_slot(TOTAL, "measure_basis"),
        scope_choice_slot(_copy_of(ctx, TOTAL), "measure_basis"),
    } & {d.slot for d in plan.decisions}

    again = await _share_of_health(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        amends_version=plan.version,
    )
    assert again["outcome"] == Outcome.OK.value, again
    amended = load_plan(ctx.state)
    assert amended is not None
    assert _read_from(ctx, amended.requirement("total").source_spec_id) == TOTAL_GROSS  # type: ignore[union-attr]
    assert len(surface.calls) == 1


@pytest.mark.parametrize("compiled", [True, False], ids=["compiled-pin", "user-stated"])
def test_a_basis_the_planner_compiled_in_an_earlier_turn_is_not_read_as_the_users(
    decision: DecisionFactory, compiled: bool
) -> None:
    """The compiled block's explicit basis entry is the planner's, so the user's net is the one
    basis stated. The same entry as the user's would contrast the two.
    """
    ctx = _FakeToolContext()
    total = basis_block(TOTAL, narrow=False, active="measure_basis:gross", provenance="explicit")
    if compiled:
        total[PLANNER_AXES_BLOCK_KEY] = ["measure_basis"]
    show_parts(
        ctx,
        basis_block(HEALTH, narrow=True, active="measure_basis:net", provenance="explicit"),
        total,
    )

    result = _share_of_health(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]), ctx, decision()
    )

    if compiled:
        assert result["code"] == ProblemCode.BASES_UNALIGNED.value, result
        assert [(r["spec_id"], r["option_ids"]) for r in result["detail"]["realign"]] == [
            (TOTAL, ["measure_basis:net"])
        ]
    else:
        assert result["outcome"] == Outcome.OK.value, result


@pytest.mark.parametrize("provenance", ["explicit", "carried"], ids=["asked-now", "chose-earlier"])
def test_a_basis_the_user_stated_on_one_input_is_the_one_every_input_takes(
    decision: DecisionFactory, provenance: str
) -> None:
    """The user stated net on the total alone, so the health part, though narrower, is the input to
    compile. With no tool surface to compile through, the proposal is refused naming it.
    """
    ctx = _FakeToolContext()
    show_parts(
        ctx,
        basis_block(HEALTH, narrow=True, active="measure_basis:gross"),
        basis_block(TOTAL, narrow=False, active="measure_basis:net", provenance=provenance),
    )

    refused = _share_of_health(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]), ctx, decision()
    )

    assert refused["code"] == ProblemCode.BASES_UNALIGNED.value, refused
    assert refused["detail"] == {
        "requirement_id": "health",
        "realign": [
            {
                "spec_id": HEALTH,
                "option_ids": ["measure_basis:net"],
                "requirement_id": "health",
                "step_id": "share",
            }
        ],
    }
    assert load_plan(ctx.state) is None


def test_a_share_whose_inputs_the_user_stated_on_different_bases_keeps_both(
    decision: DecisionFactory,
) -> None:
    """The user stated both bases, so the calculation contrasts them."""
    ctx = _FakeToolContext()
    show_parts(
        ctx,
        basis_block(HEALTH, narrow=True, active="measure_basis:gross", provenance="explicit"),
        basis_block(TOTAL, narrow=False, active="measure_basis:net", provenance="explicit"),
    )

    result = _share_of_health(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]), ctx, decision()
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert (
        plan.requirement("health").source_spec_id,  # type: ignore[union-attr]
        plan.requirement("total").source_spec_id,  # type: ignore[union-attr]
    ) == (_copy_of(ctx, HEALTH), _copy_of(ctx, TOTAL))


def _realign(spec_id: str, option_id: str, requirement_id: str) -> dict[str, Any]:
    return {
        "spec_id": spec_id,
        "option_ids": [option_id],
        "requirement_id": requirement_id,
        "step_id": "share",
    }


@pytest.mark.parametrize(
    ("option_id", "answered", "calls"),
    [
        ("measure_basis:gross", {"outcome": Outcome.OK.value}, ["resolve_definition"]),
        ("flow_scope:bilateral", {"requirement_id": "total"}, []),
    ],
    ids=["compiled-once", "refusal-names-the-first"],
)
async def test_two_requirements_on_one_pin_and_basis_compile_it_once(
    option_id: str, answered: dict[str, Any], calls: list[str]
) -> None:
    """A provider scope the total offers no choice on is refused naming the first requirement, as
    compiling it alone would.
    """
    surface = BasisCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, basis_block(TOTAL, narrow=False, active="measure_basis:grant_equivalent"))
    refusal = {
        "code": ProblemCode.BASES_UNALIGNED.value,
        "detail": {
            "realign": [
                _realign(TOTAL, option_id, requirement_id)
                for requirement_id in ("total", "total_again")
            ]
        },
    }
    answers = iter([refusal, {"outcome": Outcome.OK.value}])

    result = await through_route5(
        surface,
        ctx.state,
        with_source_reads(lambda: next(answers), state=ctx.state, surface=surface),
    )

    if "outcome" in answered:
        assert result == answered
    else:
        assert result["code"] == ProblemCode.OPERATION_UNSUPPORTED.value, result
        assert result["detail"]["basis"]["requirement_id"] == answered["requirement_id"]
    assert surface.tools == calls


class _ResolveUnavailable(BasisCompiles):
    @override
    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        self.tools.append(op)
        return ToolCallResult(
            is_error=True,
            structured_content={"code": "upstream_unavailable", "retry_mode": "retry_after_delay"},
        )


async def test_a_compile_after_a_refused_one_records_nothing() -> None:
    """Both compiles run at once, and the proposal is answered the first refusal alone. The decline
    the second would record is not recorded, as when the reads run one after another.
    """
    surface = _ResolveUnavailable()
    ctx = _FakeToolContext()
    show_parts(ctx, basis_block(TOTAL, narrow=False, active="measure_basis:grant_equivalent"))
    refusal = {
        "code": ProblemCode.BASES_UNALIGNED.value,
        "detail": {
            "realign": [
                _realign(TOTAL, "measure_basis:gross", "total"),
                _realign(TOTAL, "flow_scope:bilateral", "total_bilateral"),
            ]
        },
    }

    result = await through_route5(
        surface, ctx.state, with_source_reads(lambda: refusal, state=ctx.state, surface=surface)
    )

    assert result["code"] == ProblemCode.SURFACE_UNAVAILABLE.value, result
    assert surface.tools == ["resolve_definition"]
    assert UNSUPPORTED_SLOT.read(ctx.state) == frozenset()


async def test_a_refused_read_is_answered_before_a_later_one_that_crashed() -> None:
    """The reads run at once. The crash is retrieved, so none is reported unretrieved."""
    crashed = asyncio.Event()
    refusal = {"code": ProblemCode.SURFACE_UNAVAILABLE.value}

    async def refused() -> Callable[[Any], dict[str, object] | None]:
        await crashed.wait()
        return lambda _: refusal

    async def crashing() -> Callable[[Any], dict[str, object] | None]:
        crashed.set()
        raise RuntimeError("the second read crashed")

    loop = asyncio.get_running_loop()
    unretrieved: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _, context: unretrieved.append(context))
    try:
        result = await planner_source_reads._held_in_order(
            [refused(), crashing()], state=_FakeToolContext().state
        )
        gc.collect()
    finally:
        loop.set_exception_handler(None)

    assert result == refusal
    assert unretrieved == []


class _FirstResolveUnavailable(BasisCompiles):
    @override
    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        if op == "resolve_definition" and "resolve_definition" not in self.tools:
            self.tools.append(op)
            return ToolCallResult(
                is_error=True,
                structured_content={
                    "code": "upstream_unavailable",
                    "retry_mode": "retry_after_delay",
                },
            )
        return await super().call_tool(op=op, arguments=arguments)


async def test_a_compile_search_could_not_answer_is_made_again_when_proposed_again() -> None:
    """A temporary refusal is not held, so the same planner entry may compile again."""
    surface = _FirstResolveUnavailable()
    ctx = _FakeToolContext()
    show_parts(ctx, basis_block(TOTAL, narrow=False, active="measure_basis:grant_equivalent"))
    refusal = {
        "code": ProblemCode.BASES_UNALIGNED.value,
        "detail": {"realign": [_realign(TOTAL, "measure_basis:gross", "total")]},
    }
    answers = iter([refusal, refusal, {"outcome": Outcome.OK.value}])

    with resolving_once(ctx.state):
        refused = await through_route5(
            surface,
            ctx.state,
            with_source_reads(lambda: next(answers), state=ctx.state, surface=surface),
        )
        result = await through_route5(
            surface,
            ctx.state,
            with_source_reads(lambda: next(answers), state=ctx.state, surface=surface),
        )

    assert refused["code"] == ProblemCode.SURFACE_UNAVAILABLE.value, refused
    assert result == {"outcome": Outcome.OK.value}
    assert surface.tools == ["resolve_definition", "resolve_definition"]


async def test_a_share_whose_total_is_not_published_on_the_shared_basis_is_refused(
    decision: DecisionFactory,
) -> None:
    surface = BasisCompiles()
    ctx = _FakeToolContext()
    show_parts(
        ctx,
        basis_block(HEALTH, narrow=True, active="measure_basis:gross"),
        basis_block(
            TOTAL, narrow=False, active="measure_basis:grant_equivalent", gross="unavailable"
        ),
    )

    refused = await _share_of_health(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
    )

    assert refused["code"] == ProblemCode.OPERATION_UNSUPPORTED.value, refused
    reason = refused["detail"].pop("reason")
    assert "'total'" in reason and "'share' would mix figures" in reason
    assert refused["detail"] == {
        "requirement_ids": ["share"],
        "operation": UnsupportedOperation.UNSUPPORTED_ASK.value,
        "basis": {
            "spec_id": TOTAL,
            "option_ids": ["measure_basis:gross"],
            "requirement_id": "total",
            "step_id": "share",
        },
    }
    assert surface.calls == []
    assert load_plan(ctx.state) is None


_SUM_PERIOD = Period(start=2015, end=2024)


def _copy_of(ctx: _FakeToolContext, spec_id: str, period: Period = _SUM_PERIOD) -> str:
    """Shown in `ctx` with its definition. A requirement over `period` pins it in place of
    `spec_id`.
    """
    definition = PIN_SOURCES_SLOT.read(ctx.state)[spec_id].definition
    assert definition is not None
    return edited_id(spec_id, definition, window=dataset_window(period_window(period)))


def _sum_of_health(
    propose: Callable[..., Any],
    ctx: _FakeToolContext,
    decision: Decision,
    *,
    declares: tuple[str, str] | None = None,
) -> Any:
    """With `declares`, each declares the provider option given, in that order."""

    def dataset(
        requirement_id: str, measure: str, pin: str, option: str | None = None
    ) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure=measure,
            entities=[Entity(name="United States", role="donor")],
            period=_SUM_PERIOD,
            source_spec_id=pin,
            scope_options=(option,) if option is not None else (),
        )

    return propose(
        question="US health aid plus US total aid?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision]),
        evidence_requirements=[
            dataset("health", "US aid to health", HEALTH, declares and declares[0]),
            dataset("total", "US total ODA", TOTAL, declares and declares[1]),
            SumOfRequirement(
                id="sum",
                decision_ids=["measure"],
                left=RequirementSide(input_id="health"),
                right=RequirementSide(input_id="total"),
            ),
        ],
        tool_context=ctx,
    )


def _difference_of_health(
    propose: Callable[..., Any], ctx: _FakeToolContext, decision: Decision
) -> Any:
    def dataset(requirement_id: str, measure: str, pin: str) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure=measure,
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2015, end=2024),
            source_spec_id=pin,
        )

    return propose(
        question="US total aid minus US health aid?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision]),
        evidence_requirements=[
            dataset("health", "US aid to health", HEALTH),
            dataset("total", "US total ODA", TOTAL),
            ComparisonRequirement(
                id="difference",
                decision_ids=["measure"],
                minuend=RequirementSide(input_id="total"),
                subtrahend=RequirementSide(input_id="health"),
            ),
        ],
        tool_context=ctx,
    )


@pytest.mark.parametrize(
    ("health", "total", "realign"),
    [
        pytest.param(
            ("flow_scope:bilateral", "default"),
            ("flow_scope:inclusive", "default"),
            [(TOTAL, ["flow_scope:bilateral"], "total")],
            id="narrowest-wins",
        ),
        pytest.param(
            ("flow_scope:bilateral", "default"),
            ("flow_scope:inclusive", "explicit"),
            [(HEALTH, ["flow_scope:inclusive"], "health")],
            id="stated-wins",
        ),
    ],
)
@pytest.mark.parametrize(
    "calculation",
    [_share_of_health, _sum_of_health, _difference_of_health],
    ids=["share", "sum", "difference"],
)
def test_a_calculation_counts_its_inputs_on_one_provider_scope(
    decision: DecisionFactory,
    health: tuple[str, str],
    total: tuple[str, str],
    realign: list[tuple[str, list[str], str]],
    calculation: Callable[..., Any],
) -> None:
    """Adding a bilateral part to an inclusive total counts the bilateral flows twice, and dividing
    or subtracting them mixes providers' spending. The scope is the one the user stated, else the
    narrower part's.
    """
    ctx = _FakeToolContext()
    show_parts(
        ctx,
        _from_donors(
            provider_block(HEALTH, narrow=True, active=health[0], provenance=health[1]),
            ["country/USA"],
        ),
        _from_donors(
            provider_block(TOTAL, narrow=False, active=total[0], provenance=total[1]),
            ["country/USA"],
        ),
    )

    refused = calculation(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]), ctx, decision()
    )

    assert refused["code"] == ProblemCode.BASES_UNALIGNED.value, refused
    assert [
        (r["spec_id"], r["option_ids"], r["requirement_id"]) for r in refused["detail"]["realign"]
    ] == realign
    _names_the_requirement(refused, realign[0][2])
    assert load_plan(ctx.state) is None


def _names_the_requirement(refused: Mapping[str, object], requirement_id: str) -> None:
    assert f"for requirement {requirement_id!r}" in refusal_sentence(refused)
    named = PlanWords(names={requirement_id: "the named figure"})
    assert "the named figure" in refusal_reason(refused, words=named)


@pytest.mark.parametrize(
    ("calculation", "code"),
    [
        (_share_of_health, Outcome.OK.value),
        (_sum_of_health, ProblemCode.OPERATION_UNSUPPORTED.value),
    ],
    ids=["share", "sum"],
)
def test_inputs_the_user_stated_on_different_provider_scopes_are_shared_and_never_summed(
    decision: DecisionFactory, calculation: Callable[..., Any], code: str
) -> None:
    """The share contrasts the scopes as stated, with a planner's decision saying so. A sum would
    count the bilateral flows twice.
    """
    ctx = _FakeToolContext()
    show_parts(
        ctx,
        provider_block(HEALTH, narrow=True, active="flow_scope:bilateral", provenance="explicit"),
        provider_block(TOTAL, narrow=False, active="flow_scope:inclusive", provenance="explicit"),
    )

    result = calculation(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]), ctx, decision()
    )

    assert result.get("outcome") == code or result.get("code") == code, result
    if code == Outcome.OK.value:
        plan = load_plan(ctx.state)
        assert plan is not None
        (stated,) = [d for d in plan.decisions if d.caveat == "providers_differ"]
        assert stated.slot in plan.requirement("share").decision_ids
    if code == ProblemCode.OPERATION_UNSUPPORTED.value:
        assert result["detail"]["basis"] == {
            "spec_id": TOTAL,
            "option_ids": ["flow_scope:bilateral"],
            "requirement_id": "total",
            "step_id": "sum",
        }
        assert load_plan(ctx.state) is None


@pytest.mark.parametrize(
    ("scopes", "donors", "code"),
    [
        pytest.param(
            ("bilateral", "inclusive"),
            (["country/USA"], ["country/USA"]),
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="one-donor",
        ),
        pytest.param(
            ("bilateral", "inclusive"),
            (["country/FRA"], ["country/DEU"]),
            Outcome.OK.value,
            id="disjoint-donors",
        ),
        pytest.param(
            ("bilateral", "multilateral"),
            (["country/USA"], ["country/USA"]),
            Outcome.OK.value,
            id="bilateral-and-core-contributions",
        ),
        pytest.param(
            ("contributions", "multilateral"),
            (["country/USA"], ["country/USA"]),
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="contributions-and-core-contributions",
        ),
        pytest.param(
            ("inclusive", "multilateral"),
            (["country/USA"], ["country/USA"]),
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="imputed-share-and-core-contributions",
        ),
    ],
)
def test_a_sum_whose_inputs_declare_their_own_options_is_still_refused_where_it_counts_twice(
    decision: DecisionFactory,
    scopes: tuple[str, str],
    donors: tuple[list[str], list[str]],
    code: str,
) -> None:
    """Each input keeps its declared scope, so the sum refuses where one donor's money is counted
    twice: bilateral flows in both, or its aid through multilaterals as core contributions in
    both, or as core contributions in one and an imputed share in the other.
    """
    ctx = _FakeToolContext()
    show_parts(
        ctx,
        _from_donors(
            provider_block(HEALTH, narrow=True, active=f"flow_scope:{scopes[0]}"), donors[0]
        ),
        _from_donors(
            provider_block(TOTAL, narrow=False, active=f"flow_scope:{scopes[1]}"), donors[1]
        ),
    )

    result = _sum_of_health(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]),
        ctx,
        decision(),
        declares=(f"flow_scope:{scopes[0]}", f"flow_scope:{scopes[1]}"),
    )

    assert result.get("outcome") == code or result.get("code") == code, result
    if code == ProblemCode.OPERATION_UNSUPPORTED.value:
        assert result["detail"]["basis"]["step_id"] == "sum"
        assert load_plan(ctx.state) is None
    else:
        assert _pins(ctx) == [("health", _copy_of(ctx, HEALTH)), ("total", _copy_of(ctx, TOTAL))]


@pytest.mark.parametrize("accept", [False, True], ids=["aligned", "declared"])
@pytest.mark.parametrize(
    ("scope", "health_donor", "total_donor", "code"),
    [
        pytest.param(
            "inclusive",
            "country/USA",
            "InternationalDevelopmentAssociation",
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="unmarked-organisation",
        ),
        # With no marker on either, each may be a multilateral whose outflows spend the money the
        # other's imputed share counts.
        pytest.param(
            "inclusive",
            "AsianDevelopmentBank",
            "InternationalDevelopmentAssociation",
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="two-unmarked-organisations",
        ),
        pytest.param(
            "inclusive",
            "country/USA",
            "country/USA",
            Outcome.OK.value,
            id="one-reporter-kind",
        ),
        # No multilateral money of one input can be the other's outflows.
        pytest.param(
            "bilateral",
            "country/USA",
            "InternationalDevelopmentAssociation",
            Outcome.OK.value,
            id="bilateral-beside-an-unmarked-organisation",
        ),
    ],
)
def test_a_sum_on_one_provider_scope_is_refused_where_its_reporters_count_one_money(
    decision: DecisionFactory,
    accept: bool,
    scope: str,
    health_donor: str,
    total_donor: str,
    code: str,
) -> None:
    """IDA's outflows may spend the core contributions its funders paid, which the other input
    counts as an imputed share. Two countries, or a scope of the reporters' flows alone, count
    each money by the same streams.
    """
    ctx = _FakeToolContext()
    health = _from_donors(
        provider_block(HEALTH, narrow=True, active=f"flow_scope:{scope}"), [health_donor]
    )
    total = _from_donors(
        provider_block(TOTAL, narrow=False, active=f"flow_scope:{scope}"), [total_donor]
    )
    for block in (health, total):
        (donor,) = block["resolved"]["entities"]
        if not donor["ref"].startswith("country/"):
            donor.update(entity_type="Organization")
    show_parts(ctx, health, total)

    result = _sum_of_health(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]),
        ctx,
        decision(),
        declares=(f"flow_scope:{scope}", f"flow_scope:{scope}") if accept else None,
    )

    assert result.get("outcome") == code or result.get("code") == code, result
    if code == Outcome.OK.value:
        assert _pins(ctx) == [("health", _copy_of(ctx, HEALTH)), ("total", _copy_of(ctx, TOTAL))]
        return
    assert result["detail"]["basis"] == {
        "spec_id": TOTAL,
        "option_ids": [f"flow_scope:{scope}"],
        "requirement_id": "total",
        "step_id": "sum",
    }
    assert load_plan(ctx.state) is None


@pytest.mark.parametrize(
    ("health_donors", "total_donors", "code"),
    [
        pytest.param(
            ["country/FRA", "country/USA"], ["country/USA"], Outcome.OK.value, id="countries"
        ),
        pytest.param(
            ["country/USA"],
            ["InternationalDevelopmentAssociation"],
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="a-country-beside-ida",
        ),
    ],
)
def test_a_donor_search_states_no_graph_type_for_reads_as_a_country_by_its_ref(
    decision: DecisionFactory, health_donors: list[str], total_donors: list[str], code: str
) -> None:
    """Search states no `entity_type` where the graph types no node. The US beside IDA is refused
    for IDA's outflows alone.
    """
    ctx = _FakeToolContext()
    blocks = [
        _from_donors(provider_block(spec_id, narrow=narrow, active="flow_scope:inclusive"), donors)
        for spec_id, narrow, donors in ((HEALTH, True, health_donors), (TOTAL, False, total_donors))
    ]
    for block in blocks:
        for donor in block["resolved"]["entities"]:
            donor.pop("entity_type")
    show_parts(ctx, *blocks)

    result = _sum_of_health(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]),
        ctx,
        decision(),
        declares=("flow_scope:inclusive", "flow_scope:inclusive"),
    )

    assert result.get("outcome") == code or result.get("code") == code, result
    if code == Outcome.OK.value:
        assert _pins(ctx) == [("health", _copy_of(ctx, HEALTH)), ("total", _copy_of(ctx, TOTAL))]
        return
    assert "the donors of 'total' may include multilateral organisations" in json.dumps(result)
    assert "the donors of 'health'" not in json.dumps(result)


def _from_donors(block: dict[str, Any], donors: list[str]) -> dict[str, Any]:
    """As their origin, each stated as Search states a bound country, or all providers when empty."""
    resolved = block["resolved"]
    scope = resolved["scope_choices"]
    for identity in (scope["base"]["identity"], scope["compiled"]["identity"]):
        identity["entities"] = {"origin": donors} if donors else {}
    resolved["entities"] = [
        {"ref": donor, "label": donor, "entity_type": "Country", "role": "origin"}
        for donor in donors
    ]
    return block


@pytest.mark.parametrize("accept", [False, True], ids=["aligned", "declared"])
@pytest.mark.parametrize(
    "donors",
    [
        pytest.param(None, id="all-donors"),
        pytest.param(
            ("AsianDevelopmentBank", "InternationalDevelopmentAssociation"),
            id="two-unmarked-organisations",
        ),
    ],
)
def test_a_sum_on_one_provider_scope_counts_twice_only_where_its_donors_may_differ(
    decision: DecisionFactory,
    accept: bool,
    donors: tuple[str, str] | None,
) -> None:
    """All donors on both sides are one population, counted by the same streams. Of two
    organisations Search states nothing of, one's outflows may be what the other's imputed share
    counts, and a `/v2` part states no slot that keeps a grant apart from a loan.
    """
    ctx = _FakeToolContext()
    grants, other = (
        _to_recipients(
            _from_donors(
                provider_block(spec_id, narrow=False, active="flow_scope:inclusive"),
                [donor] if donor is not None else [],
            ),
            ["country/KEN"],
        )
        for spec_id, donor in zip((HEALTH, TOTAL), donors or (None, None), strict=True)
    )
    for block in (grants, other):
        for entity in block["resolved"]["entities"]:
            entity.update(entity_type="Organization")
    show_parts(ctx, grants, other)

    result = _sum_of_health(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]),
        ctx,
        decision(),
        declares=("flow_scope:inclusive", "flow_scope:inclusive") if accept else None,
    )

    if donors is None:
        assert result.get("outcome") == Outcome.OK.value, result
        assert _pins(ctx) == [("health", _copy_of(ctx, HEALTH)), ("total", _copy_of(ctx, TOTAL))]
    else:
        assert result.get("code") == ProblemCode.OPERATION_UNSUPPORTED.value, result
        assert result["detail"]["basis"]["step_id"] == "sum"
        assert load_plan(ctx.state) is None


@pytest.mark.parametrize("accept", [False, True], ids=["aligned", "declared"])
@pytest.mark.parametrize(
    ("donors", "dataset", "code"),
    [
        pytest.param(([], []), None, Outcome.OK.value, id="all-donors"),
        pytest.param(
            ([], []),
            "provenance/OECDCRS",
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="all-donors-of-two-datasets",
        ),
        pytest.param(
            ([], ["DACMultilaterals"]),
            None,
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="all-donors-and-an-unmarked-organisation",
        ),
        # Search marks nothing of this multilaterals' total, whose outflows may spend the money the
        # DAC countries' imputed share counts.
        pytest.param(
            (["country/FRA", "country/DEU"], ["DACMultilaterals"]),
            None,
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="dac-countries-and-a-multilaterals-total",
        ),
    ],
)
def test_a_sum_on_one_provider_scope_counts_one_donor_population_by_the_same_streams(
    decision: DecisionFactory,
    accept: bool,
    donors: tuple[list[str], list[str]],
    dataset: str | None,
    code: str,
) -> None:
    """Donors left open may include multilaterals, but both inputs count one population's money by
    the same streams. Where the donors differ, one's outflows may be what the other's imputed
    share counts.
    """
    ctx = _FakeToolContext()
    kenya, africa = (
        _to_recipients(
            _from_donors(
                provider_block(spec_id, narrow=False, active="flow_scope:inclusive"), bound
            ),
            [recipient],
        )
        for spec_id, bound, recipient in zip(
            (HEALTH, TOTAL), donors, ("country/KEN", "AfricaRegional"), strict=True
        )
    )
    for donor in africa["resolved"]["entities"]:
        if not donor["ref"].startswith("country/"):
            donor.update(entity_type="Organization")
    if dataset is not None:
        africa["resolved"]["facets"] = {
            **africa["resolved"]["facets"],
            "provenance": {"ref": dataset, "label": dataset},
        }
    show_parts(ctx, kenya, africa)

    result = _sum_of_health(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]),
        ctx,
        decision(),
        declares=("flow_scope:inclusive", "flow_scope:inclusive") if accept else None,
    )

    assert result.get("outcome") == code or result.get("code") == code, result
    if code == Outcome.OK.value:
        assert _pins(ctx) == [("health", _copy_of(ctx, HEALTH)), ("total", _copy_of(ctx, TOTAL))]
    else:
        assert result["detail"]["basis"]["step_id"] == "sum"
        assert load_plan(ctx.state) is None


@pytest.mark.parametrize(
    ("left", "right", "code"),
    [
        pytest.param(
            (["country/FRA"], "explicit"),
            (["country/DEU"], "explicit"),
            Outcome.OK.value,
            id="disjoint-donors",
        ),
        pytest.param(
            (["country/FRA"], "explicit"),
            (["country/DEU"], "carried"),
            Outcome.OK.value,
            id="disjoint-donors-one-carried",
        ),
        pytest.param(
            (["country/FRA"], "explicit"),
            (["country/FRA", "country/DEU"], "explicit"),
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="a-shared-donor",
        ),
        pytest.param(
            (["country/FRA"], "explicit"),
            ([], "carried"),
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="all-providers-carried",
        ),
    ],
)
def test_a_sum_over_different_stated_provider_scopes_is_refused_only_where_donors_overlap(
    decision: DecisionFactory,
    left: tuple[list[str], str],
    right: tuple[list[str], str],
    code: str,
) -> None:
    """A donor in both, or an all-providers total beside a named donor, would count the bilateral
    flows twice. A scope the user chose in an earlier turn counts as stated.
    """
    ctx = _FakeToolContext()
    show_parts(
        ctx,
        _from_donors(
            provider_block(HEALTH, narrow=False, active="flow_scope:bilateral", provenance=left[1]),
            left[0],
        ),
        _from_donors(
            provider_block(TOTAL, narrow=False, active="flow_scope:inclusive", provenance=right[1]),
            right[0],
        ),
    )

    result = _sum_of_health(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]), ctx, decision()
    )

    assert result.get("outcome") == code or result.get("code") == code, result


class _CompilesInTurn:
    """The US total counted gross is `TOTAL_GROSS`, still with imputed multilateral flows, and that
    total on bilateral flows alone `TOTAL_GROSS_BILATERAL`.
    """

    def __init__(self) -> None:
        self.calls: list[Mapping[str, Any]] = []
        self.definitions: dict[str, dict[str, Any]] = {}

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        assert op == "resolve_definition", op
        self.calls.append(arguments)
        edit = (arguments["spec_id"], tuple(arguments["scope_options"]))
        if edit == (TOTAL, ("measure_basis:gross",)):
            block = provider_block(TOTAL_GROSS, narrow=False, active="flow_scope:inclusive")
        else:
            assert edit == (TOTAL_GROSS, ("flow_scope:bilateral",)), edit
            block = provider_block(
                TOTAL_GROSS_BILATERAL, narrow=False, active="flow_scope:bilateral"
            )
        for choice in block["resolved"]["scope_choices"]["choices"]:
            choice["provenance"] = "explicit"
        return compiled_answer(block, self.definitions, options=arguments["scope_options"])


async def test_an_input_moving_on_basis_and_provider_scope_is_compiled_once_on_both(
    decision: DecisionFactory,
) -> None:
    """The second edit is posted on the dataset the first stored, and the second requirement on the
    same pin and options takes the same compiled pin.
    """
    surface = _CompilesInTurn()
    ctx = _FakeToolContext()
    show_parts(
        ctx,
        provider_block(HEALTH, narrow=True, active="flow_scope:bilateral"),
        provider_block(
            TOTAL,
            narrow=False,
            active="flow_scope:inclusive",
            basis="measure_basis:grant_equivalent",
        ),
    )

    def dataset(requirement_id: str, measure: str, pin: str) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure=measure,
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2015, end=2024),
            source_spec_id=pin,
        )

    def share(step_id: str, total_id: str) -> ShareOfRequirement:
        return ShareOfRequirement(
            id=step_id,
            decision_ids=["measure"],
            numerator=RequirementSide(input_id="health"),
            denominator=RequirementSide(input_id=total_id),
        )

    result = await call_planner_tool(
        planner_tools(surface=surface)["propose_plan"],
        question="What share of US aid, and of US ODA, goes to health?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            dataset("health", "US aid to health", HEALTH),
            dataset("total", "US total net ODA", TOTAL),
            dataset("total_again", "US total ODA", TOTAL),
            share("share", "total"),
            share("share_again", "total_again"),
        ],
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    assert surface.calls == [
        {"spec_id": TOTAL, "scope_options": ["measure_basis:gross"]},
        {"spec_id": TOTAL_GROSS, "scope_options": ["flow_scope:bilateral"]},
    ]
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [
        (r.id, _read_from(ctx, r.source_spec_id))
        for r in plan.evidence_requirements
        if isinstance(r, DatasetRequirement)
    ] == [
        ("health", HEALTH),
        ("total", TOTAL_GROSS_BILATERAL),
        ("total_again", TOTAL_GROSS_BILATERAL),
    ]


async def test_a_total_compiled_on_the_bilateral_scope_is_pinned_with_the_planners_decision(
    decision: DecisionFactory,
) -> None:
    """The compile uses the resubmit a switch posts."""
    surface = ProviderCompiles()
    ctx = _FakeToolContext()
    show_parts(
        ctx,
        provider_block(HEALTH, narrow=True, active="flow_scope:bilateral"),
        provider_block(TOTAL, narrow=False, active="flow_scope:inclusive"),
    )

    result = await _sum_of_health(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
    )

    assert result["outcome"] == Outcome.OK.value, result
    (call,) = surface.calls
    assert call["scope_options"][-1] == "flow_scope:bilateral"
    plan = load_plan(ctx.state)
    assert plan is not None
    assert _read_from(ctx, plan.requirement("total").source_spec_id) == TOTAL_BILATERAL  # type: ignore[union-attr]
    (aligned,) = [d for d in plan.decisions if d.slot == "scope_flow_scope_of_total"]
    assert aligned.resolved_by is ResolvedBy.PLANNER_DEFAULT
    assert aligned.active_option_id == "flow_scope:bilateral"
    assert aligned.slot in plan.requirement("total").decision_ids


async def test_a_basis_search_read_in_the_planners_words_is_never_the_users(
    decision: DecisionFactory,
) -> None:
    surface = BasisCompiles(
        searched={
            "status": "definite",
            "spec": basis_block(
                TOTAL, narrow=False, active="measure_basis:net", provenance="explicit"
            ),
        }
    )
    ctx = _FakeToolContext()
    show_parts(ctx, basis_block(HEALTH, narrow=True, active="measure_basis:gross"))

    result = await _share_of_health(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        total=None,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [
        (r.id, _read_from(ctx, r.source_spec_id))
        for r in plan.evidence_requirements
        if isinstance(r, DatasetRequirement)
    ] == [("health", HEALTH), ("total", TOTAL_GROSS)]
    (searched,) = searched_pins(ctx.state)
    assert searched.digest is not None
    store_search(ctx.state, searched.digest, asked=[()], held_open=[()])
    assert _search_context(ctx.state).carried_entries == []


async def test_no_pin_check_runs_on_a_pin_a_pending_read_will_move(
    decision: DecisionFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checks reading the pins run once, before the compile moves the total."""
    checked: list[str | None] = []
    check = submission_service._measure_fixed_by_pin

    def spy(drafts: Any, requirements: Any, *args: Any) -> Any:
        checked.extend(
            r.source_spec_id
            for r in requirements
            if isinstance(r, DatasetRequirement) and r.id == "total"
        )
        return check(drafts, requirements, *args)

    monkeypatch.setattr(submission_service, "_measure_fixed_by_pin", spy)
    surface = BasisCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, basis_block(HEALTH, narrow=True, active="measure_basis:gross"))

    result = await _share_of_health(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        total=None,
    )

    assert result["outcome"] == Outcome.OK.value, result
    assert surface.tools == ["search", "resolve_definition"]
    assert checked == [TOTAL]


async def test_an_unanswered_referral_is_refused_before_a_search_for_an_unpinned_input(
    decision: DecisionFactory,
) -> None:
    surface = BasisCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, basis_block(HEALTH, narrow=True, active="measure_basis:gross"))
    propose = functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"])
    recorded = await _share_of_health(propose, ctx, decision(), total=None)
    assert recorded["outcome"] == Outcome.OK.value, recorded
    _hand_back(ctx, ReferralKind.REQUIREMENT_UNMEETABLE, "total")
    searched = list(surface.tools)

    refused = await propose(
        amends_version=1,
        decisions=[],
        evidence_requirements=[
            DatasetRequirement(
                id="total",
                decision_ids=["measure"],
                measure="US total gross ODA",
                entities=[Entity(name="United States", role="donor")],
                period=Period(start=2015, end=2024),
            )
        ],
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.REFERRAL_PENDING.value, refused
    assert surface.tools == searched


async def test_a_share_whose_unpinned_input_search_does_not_settle_is_refused(
    decision: DecisionFactory,
) -> None:
    surface = BasisCompiles(searched={"status": "candidates"})
    ctx = _FakeToolContext()
    show_parts(ctx, basis_block(HEALTH, narrow=True, active="measure_basis:gross"))

    refused = await _share_of_health(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        total=None,
    )

    assert refused["code"] == ProblemCode.OPERATION_UNSUPPORTED.value, refused
    reason = refused["detail"].pop("reason")
    assert "'total'" in reason and "'share' would mix figures" in reason
    assert refused["detail"] == {
        "requirement_ids": ["share"],
        "operation": UnsupportedOperation.UNSUPPORTED_ASK.value,
        "basis": {
            "spec_id": None,
            "option_ids": [],
            "requirement_id": "total",
            "step_id": "share",
        },
    }
    assert surface.tools == ["search"]
    assert load_plan(ctx.state) is None
    # Another plan may find the total, so the decline is permitted, not required.
    assert UNSUPPORTED_SLOT.read(ctx.state) == frozenset()
    assert OPTIONAL_DECLINES_SLOT.read(ctx.state) == {UnsupportedOperation.UNSUPPORTED_ASK}


class _WarnedCompiles(BasisCompiles):
    @override
    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        answer = await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        warnings = self.searched.get("warnings")
        if op == "search" and warnings:
            (part,) = cast(dict[str, Any], answer.meta)[SEARCH_ANSWER_META_KEY]["parts"]
            part["warnings"] = list(warnings)
        return answer


# The fields a build reading only these can load: its models forbid any other.
_BASE_SEARCHED_PIN_FIELDS = frozenset(
    {"requirement_key", "status", "spec_id", "digest", "answer", "asked_roles", "open_roles"}
)
# A compile is a dataset dfo-apis stores, so its pin also has the definition route 6 stores for it.
_BASE_ALIGNED_PIN_FIELDS = frozenset(
    {"origin", "option_ids", "spec_id", "digest", "whole_axis", "definition"}
)


@pytest.mark.parametrize(
    ("code", "compiled", "searched_first", "admitted", "warned"),
    [
        (None, False, False, False, False),
        ("open_role_unavailable", False, False, False, False),
        ("open_role_unavailable", False, True, False, False),
        ("upstream_version_changed", False, True, False, False),
        ("upstream_version_changed", False, False, True, False),
        ("upstream_version_changed", True, True, False, False),
        ("upstream_version_changed", True, False, True, False),
        ("upstream_version_changed", True, False, True, True),
    ],
    ids=[
        "stored-bare",
        "permanent",
        "permanent-searched-first",
        "served-from-before-refusal",
        "searched-after-refusal",
        "compile-served-from-before-refusal",
        "compiled-after-refusal",
        "compiled-from-a-warned-part-after-refusal",
    ],
)
async def test_a_share_whose_unpinned_input_search_settles_on_a_refused_spec_is_refused(
    decision: DecisionFactory,
    code: str | None,
    compiled: bool,
    searched_first: bool,
    admitted: bool,
    warned: bool,
) -> None:
    """The executor refused the `spec_id` Search settles on, or the one the compile moves it to
    (`compiled`). A code a refreshed definition recovers from is admitted only when Search is
    asked after the refusal (`searched_first`).

    Every pin and refusal is stored in the shape a build reading only the base fields loads.
    """

    def compiles() -> BasisCompiles:
        return (
            _WarnedCompiles(
                searched={
                    "status": "definite",
                    "spec": basis_block(
                        TOTAL, narrow=False, active="measure_basis:grant_equivalent"
                    ),
                    "warnings": [{"code": "role_text_not_recognised"}] if warned else [],
                }
            )
            if compiled
            else BasisCompiles(
                searched={
                    "status": "definite",
                    "spec": basis_block(TOTAL, narrow=False, active="measure_basis:gross"),
                }
            )
        )

    surface = compiles()
    # The executor refuses the dataset the plan retrieves. That is the copy over the total's period,
    # or the compile itself where the part the search answered dropped the roles asked, which keeps
    # its window.
    probe = _FakeToolContext()
    show_parts(probe, basis_block(HEALTH, narrow=True, active="measure_basis:gross"))
    propose_once = planner_tools(surface=compiles())["propose_plan"]
    probed = await _share_of_health(
        functools.partial(call_planner_tool, propose_once), probe, decision(), total=None
    )
    assert probed["outcome"] == Outcome.OK.value, probed
    assert [pin.spec_id for pin in aligned_pins(probe.state)] == ([TOTAL_GROSS] if compiled else [])
    total = load_plan(probe.state).requirement("total")  # type: ignore[union-attr]
    assert isinstance(total, DatasetRequirement) and total.source_spec_id is not None
    refused = total.source_spec_id
    propose = functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"])
    ctx = _FakeToolContext()
    show_parts(ctx, basis_block(HEALTH, narrow=True, active="measure_basis:gross"))
    if searched_first:
        earlier = _FakeToolContext()
        show_parts(earlier, basis_block(HEALTH, narrow=True, active="measure_basis:gross"))
        first = await _share_of_health(propose, earlier, decision(), total=None)
        assert first["outcome"] == Outcome.OK.value, first
        for key in (
            PIN_SOURCES_STATE_KEY,
            SEARCHED_PINS_STATE_KEY,
            ALIGNED_PINS_STATE_KEY,
            MINTED_WINDOWS_STATE_KEY,
            SPEC_SEARCHED_STATE_KEY,
        ):
            if key in earlier.state:
                ctx.state[key] = earlier.state[key]
        surface.tools.clear()
        _refuse(ctx, [refused], code, datetime.now(UTC))
    else:
        _refuse(ctx, [refused], code, datetime.now(UTC) - timedelta(seconds=1))

    result = await _share_of_health(propose, ctx, decision(), total=None)

    assert (surface.tools == []) is searched_first
    assert all(isinstance(spec_id, str) for spec_id in ctx.state[REFUSED_SPECS_STATE_KEY])
    for raw in ctx.state.get(SEARCHED_PINS_STATE_KEY) or ():
        assert set(raw) <= _BASE_SEARCHED_PIN_FIELDS
    for raw in ctx.state.get(ALIGNED_PINS_STATE_KEY) or ():
        assert set(raw) <= _BASE_ALIGNED_PIN_FIELDS
    if warned:
        (held,) = aligned_pins(ctx.state)
        assert compile_warnings(ctx.state)[held.key] == ("role_text_not_recognised",)
    if admitted:
        assert result["outcome"] == Outcome.OK.value, result
        return
    assert result["code"] == ProblemCode.SOURCE_REFUSED.value, result
    assert result["detail"] == {"requirement_id": "total", "retrieved": refused}
    assert "'total' states no pin" in str(result["message"])
    assert load_plan(ctx.state) is None


@pytest.mark.parametrize(
    ("retry_mode", "code", "held"),
    [
        ("retry_after_delay", ProblemCode.SURFACE_UNAVAILABLE, ()),
        ("do_not_retry", ProblemCode.OPERATION_UNSUPPORTED, ("refused",)),
    ],
    ids=["retryable", "settled"],
)
async def test_a_refused_search_for_an_unpinned_input_is_held_only_when_it_settles(
    decision: DecisionFactory, retry_mode: str, code: ProblemCode, held: tuple[str, ...]
) -> None:
    """A refusal that can succeed later is not stored, so the next proposal searches again. One that
    cannot is held as a search that settled on nothing.
    """
    surface = BasisCompiles(
        search_refusal={"code": "upstream_unavailable", "retry_mode": retry_mode}
    )
    ctx = _FakeToolContext()
    show_parts(ctx, basis_block(HEALTH, narrow=True, active="measure_basis:gross"))

    refused = await _share_of_health(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        total=None,
    )

    assert refused["code"] == code.value, refused
    assert tuple(pin.status for pin in searched_pins(ctx.state)) == held
    assert load_plan(ctx.state) is None


class _FirstSearchUnavailable(BasisCompiles):
    def __init__(self, *, unavailable: str) -> None:
        super().__init__()
        self.unavailable = unavailable
        self.parts_searched: list[str] = []

    @override
    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        if op != "search":
            return await super().call_tool(op=op, arguments=arguments)
        (part,) = arguments["parts"]
        self.parts_searched.append(part["text"])
        if part["text"] == self.unavailable and self.parts_searched.count(part["text"]) == 1:
            return ToolCallResult(
                is_error=True,
                structured_content={
                    "code": "upstream_unavailable",
                    "retry_mode": "retry_after_delay",
                },
            )
        return await super().call_tool(op=op, arguments=arguments)


async def test_a_reproposal_searches_again_only_for_the_input_search_could_not_answer() -> None:
    """Nothing is held in the plan, but the two answers Search gave are served again in the same
    invocation.
    """
    surface = _FirstSearchUnavailable(unavailable="a")
    ctx = _FakeToolContext()
    refusal = {
        "code": ProblemCode.BASIS_UNKNOWN.value,
        "detail": {
            "search": [
                {
                    "requirement_id": text,
                    "step_id": "share",
                    "requirement_key": f"key_{text}",
                    "part": {"text": text},
                    "asked_roles": [],
                    "open_roles": [],
                }
                for text in ("a", "b", "c")
            ]
        },
    }
    answers = iter([refusal, refusal, {"outcome": Outcome.OK.value}])

    with resolving_once(ctx.state):
        refused = await with_source_reads(lambda: next(answers), state=ctx.state, surface=surface)
        first = list(surface.parts_searched)
        result = await with_source_reads(lambda: next(answers), state=ctx.state, surface=surface)

    assert refused["code"] == ProblemCode.SURFACE_UNAVAILABLE.value, refused
    assert sorted(first) == ["a", "b", "c"]
    assert surface.parts_searched[len(first) :] == ["a"]
    assert result == {"outcome": Outcome.OK.value}
    assert sorted(pin.requirement_key for pin in searched_pins(ctx.state)) == [
        "key_a",
        "key_b",
        "key_c",
    ]


class _FirstSearchUnavailableOthersSilent(_FirstSearchUnavailable):
    @override
    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        if op == "search" and arguments["parts"][0]["text"] != self.unavailable:
            await asyncio.Event().wait()
        return await super().call_tool(op=op, arguments=arguments)


async def test_the_first_search_refused_is_answered_without_waiting_for_later_ones() -> None:
    surface = _FirstSearchUnavailableOthersSilent(unavailable="a")
    ctx = _FakeToolContext()
    refusal = {
        "code": ProblemCode.BASIS_UNKNOWN.value,
        "detail": {
            "search": [
                {
                    "requirement_id": text,
                    "step_id": "share",
                    "requirement_key": f"key_{text}",
                    "part": {"text": text},
                    "asked_roles": [],
                    "open_roles": [],
                }
                for text in ("a", "b")
            ]
        },
    }

    with resolving_once(ctx.state):
        async with asyncio.timeout(1.0):
            refused = await with_source_reads(lambda: refusal, state=ctx.state, surface=surface)

    assert refused["code"] == ProblemCode.SURFACE_UNAVAILABLE.value, refused
    assert searched_pins(ctx.state) == ()


async def test_a_search_for_an_unpinned_input_takes_only_the_time_the_entry_has_left(
    decision: DecisionFactory,
) -> None:
    """The search is cut off when the entry's time runs out, and nothing is held."""
    ctx = _FakeToolContext()
    show_parts(ctx, basis_block(HEALTH, narrow=True, active="measure_basis:gross"))
    token = current_discovery_time_left.set(lambda: 0.05)
    try:
        async with asyncio.timeout(2.0):
            refused = await _share_of_health(
                functools.partial(
                    call_planner_tool, planner_tools(surface=_SilentSurface())["propose_plan"]
                ),
                ctx,
                decision(),
                total=None,
            )
    finally:
        current_discovery_time_left.reset(token)

    assert refused["code"] == ProblemCode.SURFACE_UNAVAILABLE.value, refused
    assert "the planner entry had left" in refused["message"], refused
    assert searched_pins(ctx.state) == ()


@pytest.mark.parametrize(
    ("two_axes", "option_ids"),
    [
        (False, ["measure_basis:gross"]),
        (True, ["measure_basis:gross", "flow_scope:bilateral"]),
    ],
    ids=["basis", "basis-and-provider"],
)
def test_nested_calculations_put_every_input_they_reach_on_one_basis(
    decision: DecisionFactory, two_axes: bool, option_ids: list[str]
) -> None:
    """The sum and the share read connected inputs, so all three take one option on each axis, the
    narrowest part's. Each total is asked for once.
    """
    other_total = f"spec_{'5' * 32}"

    def block(spec_id: str, *, narrow: bool, basis: str, provider: str) -> dict[str, Any]:
        if two_axes:
            return provider_block(spec_id, narrow=narrow, active=provider, basis=basis)
        return basis_block(spec_id, narrow=narrow, active=basis)

    ctx = _FakeToolContext()
    show_parts(
        ctx,
        block(HEALTH, narrow=True, basis="measure_basis:gross", provider="flow_scope:bilateral"),
        block(
            TOTAL,
            narrow=False,
            basis="measure_basis:grant_equivalent",
            provider="flow_scope:inclusive",
        ),
        block(
            other_total,
            narrow=False,
            basis="measure_basis:grant_equivalent",
            provider="flow_scope:inclusive",
        ),
    )

    def dataset(requirement_id: str, measure: str, pin: str) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure=measure,
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2015, end=2024),
            source_spec_id=pin,
        )

    refused = call_planner_tool(
        planner_tools()["propose_plan"],
        question="What share of US aid goes to health?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            dataset("health", "US aid to health", HEALTH),
            dataset("total", "US total net ODA", TOTAL),
            dataset("other", "US other official flows", other_total),
            SumOfRequirement(
                id="both",
                decision_ids=["measure"],
                left=RequirementSide(input_id="total"),
                right=RequirementSide(input_id="other"),
            ),
            ShareOfRequirement(
                id="share",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="health"),
                denominator=RequirementSide(input_id="both"),
            ),
        ],
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.BASES_UNALIGNED.value, refused
    assert sorted((r["spec_id"], r["option_ids"]) for r in refused["detail"]["realign"]) == [
        (TOTAL, option_ids),
        (other_total, option_ids),
    ]


_MEASURE_FIXED = DecisionFixes(measure="external debt service paid")


def _measure_fixes(plan: Plan) -> DecisionFixes | None:
    return next(d for d in plan.decisions if d.slot == "measure").fixes


def test_a_decision_over_a_pins_flow_count_is_refused(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """`propose_plan` records the flow for the pin, so the decision would restate it. The detail
    names the pin's counts to re-pin to.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    dataset, derived = requirements

    refused = _propose_one(
        tools,
        ctx,
        decision(fixes=_MEASURE_FIXED),
        [dataset.model_copy(update={"source_spec_id": _GROSS}), derived],
    )

    assert refused["code"] == ProblemCode.MEASURE_FIXED_BY_PIN.value, refused
    assert refused["detail"] == {
        "slot": "measure",
        "requirement_id": dataset.id,
        "spec_id": _GROSS,
        "measure_decision": search_pin_slot(_GROSS),
        "chosen": "gross disbursements",
        "counts": {"gross disbursements": _GROSS, "net disbursements": _NET},
    }
    assert load_plan(ctx.state) is None


@pytest.mark.parametrize(
    ("fixes", "pin", "shown"),
    [
        (_MEASURE_FIXED, None, True),
        (DecisionFixes(period=Period(start=2015, end=2024)), _GROSS, True),
        (_MEASURE_FIXED, _GROSS, False),
    ],
    ids=["unpinned", "fixes-period", "pin-offers-no-measure"],
)
def test_a_decision_on_a_measure_no_pin_decides_is_recorded(
    decision: DecisionFactory,
    requirements: RequirementPair,
    fixes: DecisionFixes,
    pin: str | None,
    shown: bool,
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    if shown:
        show_parts(ctx, _FRANCE_KENYA)
    else:
        _show(ctx, _GROSS)
    dataset, derived = requirements

    result = _propose_one(
        tools,
        ctx,
        decision(fixes=fixes),
        [dataset.model_copy(update={"source_spec_id": pin}), derived],
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert _measure_fixes(plan) == fixes


@pytest.mark.parametrize(
    "route",
    ["code_slot_restated", "pin_settled_after", "pin_settled_after_user_silent"],
)
def test_an_amendment_restating_a_measure_beside_no_second_flow_decision_is_recorded(
    decision: DecisionFactory, requirements: RequirementPair, route: str
) -> None:
    """With a silent user the restated decision is theirs, and `user_decision_contradicted` would
    refuse it without its `measure` fix, so it is recorded as it stands.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    dataset, derived = requirements
    pinned = dataset.model_copy(update={"source_spec_id": _GROSS})
    code_slot = route == "code_slot_restated"
    user = route == "pin_settled_after_user_silent"
    if code_slot:
        show_parts(ctx, _FRANCE_KENYA)
        first_decision = decision()
    else:
        _show(ctx, _GROSS, settled=False)
        first_decision = decision(
            fixes=_MEASURE_FIXED,
            resolved_by=ResolvedBy.USER if user else ResolvedBy.PLANNER_DEFAULT,
        )
    first = _propose_one(tools, ctx, first_decision, [pinned, derived])
    assert first["outcome"] == Outcome.OK.value, first
    if user:
        _recorded(ctx, first)
    recorded = load_plan(ctx.state)
    assert recorded is not None
    if code_slot:
        # The planner reads the windowed copy's slot (`shown_plan`).
        slot = search_pin_slot(_over_period(_FRANCE_KENYA, dataset.period))
        restated = next(d for d in recorded.decisions if d.slot == slot)
    else:
        show_parts(ctx, _FRANCE_KENYA)
        restated = first_decision

    amended = call_planner_tool(
        tools["propose_plan"],
        decisions=drafts([restated.model_copy(update={"fixes": _MEASURE_FIXED})]),
        amends_version=recorded.version,
        tool_context=ctx,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [d.slot for d in plan.decisions] == [
        "measure",
        *([search_pin_slot(_GROSS)] if code_slot else []),
    ]


@pytest.mark.parametrize("named_by", ["copy", "original_pin"])
def test_an_amendment_removing_a_windowed_pins_decision_by_its_recorded_slot_is_recorded(
    decision: DecisionFactory, requirements: RequirementPair, named_by: str
) -> None:
    """The planner is shown the copy's slot, and may state the slot of the pin it wrote."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    dataset, derived = requirements
    pinned = dataset.model_copy(update={"source_spec_id": _GROSS})
    first = _propose_one(tools, ctx, decision(), [pinned, derived])
    assert first["outcome"] == Outcome.OK.value, first
    recorded = load_plan(ctx.state)
    assert recorded is not None
    copy_slot = search_pin_slot(_over_period(_FRANCE_KENYA, dataset.period))
    assert copy_slot != search_pin_slot(_GROSS)
    assert copy_slot in {d.slot for d in recorded.decisions}

    amended = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[dataset],
        removed_decisions=[copy_slot if named_by == "copy" else search_pin_slot(_GROSS)],
        amends_version=recorded.version,
        tool_context=ctx,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [d.slot for d in plan.decisions] == ["measure"]


def test_a_stored_decision_over_a_pins_flow_count_loads_and_stands_through_an_amendment(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    dataset, derived = requirements
    pinned = dataset.model_copy(update={"source_spec_id": _GROSS})
    first = _propose_one(tools, ctx, decision(), [pinned, derived])
    assert first["outcome"] == Outcome.OK.value, first
    recorded = load_plan(ctx.state)
    assert recorded is not None
    stored = Plan.model_validate(
        recorded.model_copy(
            update={
                "decisions": tuple(
                    d.model_copy(update={"fixes": _MEASURE_FIXED}) if d.slot == "measure" else d
                    for d in recorded.decisions
                )
            }
        ).model_dump()
    )
    save_plan(ctx.state, stored)
    loaded = load_plan(ctx.state)
    assert loaded is not None
    assert _measure_fixes(loaded) == _MEASURE_FIXED

    amended = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[derived.model_copy(update={"reduction": Reduction.MEAN})],
        amends_version=loaded.version,
        tool_context=ctx,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    plan = load_plan(ctx.state)
    assert plan is not None
    assert _measure_fixes(plan) == _MEASURE_FIXED


@pytest.mark.parametrize(
    "offered",
    [(POPULATION_SPEC,), (POPULATION_SPEC, SPEC)],
    ids=["one-offered", "several-offered"],
)
def test_a_re_pin_to_a_source_found_in_place_of_a_stale_pin_needs_no_decision(
    decision: DecisionFactory, requirements: RequirementPair, offered: tuple[str, ...]
) -> None:
    """The re-pin answers a `pinned_source_not_found` referral."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    _show(ctx, SPEC)
    dataset, derived = requirements
    _propose(tools, ctx, decision(), [dataset.model_copy(update={"source_spec_id": SPEC}), derived])
    first = load_plan(ctx.state)
    assert first is not None
    save_referral(
        ctx.state,
        Referral(
            kind=ReferralKind.PINNED_SOURCE_NOT_FOUND,
            reason="r",
            requirement_id=dataset.id,
            candidates=tuple(
                SelectedSource(spec_id=spec_id, sentence="found instead", has_data=True)
                for spec_id in offered
            ),
        ),
    )
    re_pinned = dataset.model_copy(update={"source_spec_id": POPULATION_SPEC})

    result = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[re_pinned, derived],
        amends_version=first.version,
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    amended = load_plan(ctx.state)
    assert amended is not None
    assert amended.decisions == (decision(),)
    assert amended.requirement(dataset.id) == re_pinned


@pytest.mark.parametrize(
    ("events", "resolved_by"),
    [([], ResolvedBy.PLANNER_DEFAULT), (_measure_ask_events(_GROSS), ResolvedBy.USER)],
    ids=["planner-re-pins", "user-picks"],
)
def test_a_re_pin_to_a_source_a_referral_offered_states_how_the_flow_is_counted(
    decision: DecisionFactory,
    requirements: RequirementPair,
    events: list[Any],
    resolved_by: ResolvedBy,
) -> None:
    """No search the planner was shown settled the source, and its block elects a measure among
    several.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    _show(ctx, SPEC)
    dataset, derived = requirements
    _propose(tools, ctx, decision(), [dataset.model_copy(update={"source_spec_id": SPEC}), derived])
    first = load_plan(ctx.state)
    assert first is not None
    save_referral(
        ctx.state,
        Referral(
            kind=ReferralKind.PINNED_SOURCE_NOT_FOUND,
            reason="r",
            requirement_id=dataset.id,
            candidates=(
                held_source(_FRANCE_KENYA),
                SelectedSource(spec_id=POPULATION_SPEC, sentence="found instead", has_data=True),
            ),
        ),
    )
    ctx.records.extend(events)

    result = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[dataset.model_copy(update={"source_spec_id": _GROSS}), derived],
        amends_version=first.version,
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    amended = load_plan(ctx.state)
    assert amended is not None
    (measure,) = [d for d in amended.decisions if d.fixes and d.fixes.source_spec_id == _GROSS]
    assert measure.options == ("gross disbursements", "net disbursements")
    assert (measure.chosen, measure.resolved_by) == ("gross disbursements", resolved_by)
    assert measure.slot in amended.requirement(dataset.id).decision_ids
    assert measure in shown_decisions(amended)


# The measure the `/v2` part of `US_2023`'s CRS health serves, as Search labels it, which the plan
# card names it by.
_HEALTH_NAME = "Health incl. population and reproductive health (CRS 120 + 130)"
_HEALTH_CARD_NAME = f"{_HEALTH_NAME[:1].lower()}{_HEALTH_NAME[1:]}"


def _stated_provider(block: dict[str, Any]) -> dict[str, Any]:
    """As an explicit entry. A copy, since `block` is often `US_2023`'s, which later tests read."""
    block = json.loads(json.dumps(block))
    scope = block["resolved"]["scope_choices"]
    choice = next(c for c in scope["choices"] if c["axis"] == "flow_scope")
    choice["provenance"] = "explicit"
    scope["entries"] = [
        *scope["entries"],
        {
            "axis": "flow_scope",
            "option_id": choice["active"],
            "provenance": "explicit",
            "origin": {"kind": "text", "text": "aid", "start": 0, "end": 3},
        },
    ]
    return block


def _french_health_compared(stated: Mapping[str, Any]) -> list[EvidenceRequirement]:
    return [
        DatasetRequirement(
            id="health_stated",
            decision_ids=["measure"],
            measure="French aid to health with imputed multilateral flows",
            entities=[Entity(name="France", role="donor")],
            period=Period(start=2023, end=2023),
            source_spec_id=stated["spec_id"],
        ),
        ComparisonRequirement(
            id=_COMPARE,
            decision_ids=["measure"],
            minuend=RequirementSide(input_id="health_stated"),
            subtrahend=RequirementSide(input_id=_PART),
        ),
    ]


@pytest.mark.parametrize(
    ("part", "whole", "axis", "compiled"),
    [
        pytest.param(
            "health", "dac1_total_gross", "flow_scope", "health_inclusive", id="bilateral-over-dac1"
        ),
        pytest.param(
            "health",
            "dac1_contributions",
            "flow_scope",
            "health_inclusive",
            id="bilateral-over-dac1-with-provider",
        ),
        pytest.param(
            "health", None, "flow_scope", "health_inclusive", id="bilateral-over-an-unpinned-total"
        ),
        pytest.param(
            "health_inclusive",
            "dac1_total_gross",
            "donor",
            "whole_inclusive",
            id="inclusive-over-dac1",
        ),
        pytest.param(
            "health_inclusive",
            "whole",
            "donor",
            "whole_inclusive",
            id="inclusive-over-crs-bilateral",
        ),
    ],
)
async def test_a_declared_whole_is_counted_from_its_parts_own_dataset(
    decision: DecisionFactory, part: str, whole: str | None, axis: str, compiled: str
) -> None:
    """The whole is posted from the part, whatever the planner pinned it to, with no search and no
    model call. It states no scope row, since each would restate the part's, and the decision it
    cites names the option a provider total counts.
    """
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block(part), *([_us_block(whole)] if whole else []))
    part_pin = us_2023_block(part)["spec_id"]
    answered = us_2023_block(compiled)
    compiled_pin = answered["spec_id"]

    result = await _us_2023(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        part=part,
        whole=whole,
        declared=True,
        whole_axis=axis,
    )

    assert result["outcome"] == Outcome.OK.value, result
    (call,) = surface.calls
    assert (call["spec_id"], call["whole"]) == (part_pin, {"axis": axis})
    assert _pins(ctx) == [(_PART, part_pin), (_WHOLE, compiled_pin)]
    assert searched_pins(ctx.state) == ()
    (whole_compile,) = [pin for pin in aligned_pins(ctx.state) if pin.whole_axis is not None]
    assert (whole_compile.spec_id, whole_compile.origin) == (compiled_pin, part_pin)
    held = whole_compile.block
    assert held is not None
    assert PLANNER_AXES_BLOCK_KEY not in held
    whole_part = answered_part(held)
    assert whole_part is not None
    assert {
        axis.axis: axis.active.settled_by
        for axis in part_alternatives(whole_part).axes
        if axis.active is not None
    } == {
        choice["axis"]: SETTLED_BY[choice["provenance"]]
        for choice in answered["resolved"]["scope_choices"]["choices"]
    }
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [
        d.slot
        for d in plan.decisions
        if d.scope is not None and d.fixes is not None and d.fixes.source_spec_id == compiled_pin
    ] == []
    (stated,) = [d for d in plan.decisions if d.caveat == "derived_whole"]
    whole_requirement = plan.requirement(_WHOLE)
    assert isinstance(whole_requirement, DatasetRequirement)
    assert stated.slot in whole_requirement.decision_ids
    if axis != "flow_scope":
        return
    title = us_2023_block("health")["resolved"]["facets"]["provenance"]["label"]
    assert stated.chosen == f"the {title} total counting bilateral plus imputed multilateral"
    assert stated.rationale.endswith(
        "The total counts bilateral plus imputed multilateral, and the part counts bilateral "
        "flows only."
    )


@pytest.mark.parametrize(
    ("quotient", "divides"),
    [(True, "quotient"), (False, "share")],
    ids=["quotient", "share"],
)
async def test_a_wholes_caveat_names_the_calculation_that_reads_it_through_a_sum(
    decision: DecisionFactory, quotient: bool, divides: str
) -> None:
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), us_2023_block("dac1_total_gross"))

    result = await _us_2023(
        functools.partial(
            call_planner_tool, planner_tools(surface=WholeCompiles())["propose_plan"]
        ),
        ctx,
        decision(),
        part="health",
        whole="dac1_total_gross",
        declared=True,
        quotient=quotient,
        summed_whole=True,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    (stated,) = [d for d in plan.decisions if d.caveat == "derived_whole"]
    assert stated.description == f"Which total the {divides} divides by."


@pytest.mark.parametrize(
    ("declared_after", "whole"),
    [((), True), ((False,), False), ((False, True), True)],
    ids=["declared", "undeclared-later", "declared-again"],
)
async def test_a_declared_whole_offers_no_row_on_the_axis_it_leaves_open(
    decision: DecisionFactory, declared_after: tuple[bool, ...], whole: bool
) -> None:
    """The whole's caveat says what it counts. Amended to a plain requirement on the same pin it is
    no whole, and its sector row returns.
    """
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"))
    propose = functools.partial(
        call_planner_tool, planner_tools(surface=WholeCompiles())["propose_plan"]
    )

    result = await _us_2023(propose, ctx, decision(), part="health", whole=None, declared=True)
    whole_of = load_plan(ctx.state).requirement(_WHOLE).whole_of  # type: ignore[union-attr]
    for declared in declared_after:
        restated = load_plan(ctx.state).requirement(_WHOLE)  # type: ignore[union-attr]
        result = await propose(
            evidence_requirements=[
                restated.model_copy(
                    update={
                        "whole_of": whole_of if declared else None,
                        "entities": ()
                        if declared
                        else (Entity(name="United States", role="donor"),),
                    }
                )
            ],
            amends_version=result["version"],
            tool_context=ctx,
        )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    sectors = {d.slot for d in plan.decisions if d.scope is not None and d.scope.axis == "sector"}
    assert bool(sectors & set(plan.requirement(_PART).decision_ids))
    assert bool(sectors & set(plan.requirement(_WHOLE).decision_ids)) is not whole
    assert any(d.caveat == "derived_whole" for d in plan.decisions) is whole


async def test_a_plain_requirement_on_a_declared_wholes_pin_keeps_its_rows(
    decision: DecisionFactory,
) -> None:
    """The plain requirement is no whole, so it cites the sector row of the whole's compiled
    dataset.
    """
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"))
    propose = functools.partial(
        call_planner_tool, planner_tools(surface=WholeCompiles())["propose_plan"]
    )
    result = await _us_2023(propose, ctx, decision(), part="health", whole=None, declared=True)
    assert result["outcome"] == Outcome.OK.value, result
    pin = dict(_pins(ctx))[_WHOLE]

    result = await propose(
        evidence_requirements=[
            DatasetRequirement(
                id="us_total",
                decision_ids=["measure"],
                measure="US total aid",
                entities=[Entity(name="United States", role="donor")],
                period=Period(start=2023, end=2023),
                source_spec_id=pin,
            ),
            AggregateRequirement(
                id="total_by_year",
                input_id="us_total",
                reduction=Reduction.SUM,
                group_by=(GroupBy.PERIOD,),
            ),
        ],
        amends_version=result["version"],
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    rows = {
        d.slot
        for d in plan.decisions
        if d.scope is not None and d.fixes is not None and d.fixes.source_spec_id == pin
    }
    assert rows
    assert rows <= set(plan.requirement("us_total").decision_ids)
    assert rows.isdisjoint(plan.requirement(_WHOLE).decision_ids)


@pytest.mark.parametrize(
    ("title", "titled"),
    [("OECD CRS", True), ("OECD CRS " + "t" * 700, False)],
    ids=["titled", "untitled"],
)
def test_a_declared_whole_is_stated_whatever_its_parts_dataset_title(
    title: str, titled: bool
) -> None:
    """The title is left out where it would pass the limits on the choice and the rationale."""
    block = json.loads(json.dumps(us_2023_block("health")))
    block["resolved"]["facets"]["provenance"]["label"] = title
    answered = derived_answer(block, us_2023_block("health_inclusive"))
    whole = AlignedPin(
        origin=block["spec_id"],
        option_ids=(),
        spec_id=answered["spec_id"],
        digest={"spec_block": held_part(answered).block},
        whole_axis="flow_scope",
        whole=route5_whole(answered),
    )

    (stated,) = submission_service._whole_decisions(
        {_WHOLE: whole}, [], shown={block["spec_id"]: held_part(block)}
    )[_WHOLE]

    assert stated.caveat == "derived_whole"
    assert (title in stated.chosen, title in stated.rationale) == (titled, titled)
    assert "total counting bilateral plus imputed multilateral" in stated.chosen


async def test_two_wholes_compiled_to_one_pin_each_state_their_own_part(
    decision: DecisionFactory,
) -> None:
    surface = WholeCompiles()
    overlapping = Overlapping(surface)
    ctx = _FakeToolContext()
    narrow = _malaria_block()
    sector = narrow["resolved"]["scope_choices"]["choices"][0]
    sector["active"] = "sector:120"
    show_parts(ctx, us_2023_block("health"), narrow)
    united_states = Entity(name="United States", role="donor")

    result = await _us_2023(
        functools.partial(
            call_planner_tool, planner_tools(surface=cast(Any, overlapping))["propose_plan"]
        ),
        ctx,
        decision(),
        part="health",
        whole=None,
        declared=True,
        extra=[
            DatasetRequirement(
                id="narrow_part",
                decision_ids=["measure"],
                measure="US aid to health, CRS 120",
                entities=[united_states],
                period=Period(start=2023, end=2023),
                source_spec_id=narrow["spec_id"],
            ),
            DatasetRequirement(
                id="narrow_whole",
                decision_ids=["measure"],
                measure="US total ODA",
                period=Period(start=2023, end=2023),
                whole_of=WholeOf(part="narrow_part", axis="flow_scope"),
            ),
            ShareOfRequirement(
                id="narrow_share",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="narrow_part"),
                denominator=RequirementSide(input_id="narrow_whole"),
            ),
        ],
    )

    assert result["outcome"] == Outcome.OK.value, result
    assert (len(surface.calls), overlapping.most) == (2, 2)
    compiled = us_2023_block("health_inclusive")["spec_id"]
    assert [pin for rid, pin in _pins(ctx) if rid in (_WHOLE, "narrow_whole")] == [
        compiled,
        compiled,
    ]
    plan = load_plan(ctx.state)
    assert plan is not None
    stated = {d.slot: d for d in plan.decisions if d.caveat == "derived_whole"}
    named = {}
    for whole_id in (_WHOLE, "narrow_whole"):
        (slot,) = [s for s in plan.requirement(whole_id).decision_ids if s in stated]
        named[whole_id] = stated[slot].rationale
    assert len(stated) == 2
    assert "health incl. population and reproductive health" in named[_WHOLE]
    assert "health, CRS 120 alone" in named["narrow_whole"]


async def test_a_plan_its_own_rules_refuse_makes_no_read_it_would_wait_on(
    decision: DecisionFactory,
) -> None:
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"))
    uncited = decision(slot="denominator_source", description="Which total?")
    propose = functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"])

    async def with_uncited(**arguments: Any) -> Any:
        return await propose(
            **{**arguments, "decisions": [*arguments["decisions"], *drafts([uncited])]}
        )

    result = await _us_2023(with_uncited, ctx, decision(), part="health", whole=None, declared=True)

    assert result["code"] == ProblemCode.INVALID_PLAN.value, result
    assert result["detail"] == {"uncited": ["denominator_source"]}
    assert surface.calls == []


def _uk_total(spec_id: str) -> dict[str, Any]:
    """`US_2023`'s DAC1 total with the United Kingdom as donor."""
    block = json.loads(json.dumps(us_2023_block("dac1_total_gross")))
    block["spec_id"] = spec_id
    scope = block["resolved"]["scope_choices"]
    for identity in (scope["base"]["identity"], scope["compiled"]["identity"]):
        identity["entities"] = {"origin": ["country/GBR"]}
    scope["entries"] = []
    return block


_UK = f"spec_{'a' * 32}"


def _whole_reader(kind: str) -> EvidenceRequirement:
    """Built at call time, since `_WHOLE` is rebound further down this module."""
    if kind == "comparison":
        return ComparisonRequirement(
            id=_COMPARE,
            decision_ids=["measure"],
            minuend=RequirementSide(input_id=_WHOLE),
            subtrahend=RequirementSide(input_id="uk_total"),
        )
    if kind == "quotient-of-another-dataset":
        return QuotientRequirement(
            id="uk_over_us",
            decision_ids=["measure"],
            numerator=RequirementSide(input_id="uk_total"),
            denominator=RequirementSide(input_id=_WHOLE),
        )
    return AggregateRequirement(
        id=_TOTAL,
        decision_ids=["measure"],
        input_id=_WHOLE,
        reduction=Reduction.SUM,
        group_by=[GroupBy.PERIOD],
    )


@pytest.mark.parametrize("kind", ["comparison", "quotient-of-another-dataset", "aggregate"])
async def test_a_declared_whole_read_by_another_calculation_is_refused_for_a_plain_total(
    decision: DecisionFactory, kind: str
) -> None:
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), _uk_total(_UK))
    reader = _whole_reader(kind)

    result = await _us_2023(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole=None,
        declared=True,
        extra=[
            DatasetRequirement(
                id="uk_total",
                decision_ids=["measure"],
                measure="UK total ODA",
                entities=[Entity(name="United Kingdom", role="donor")],
                period=Period(start=2023, end=2023),
                source_spec_id=_UK,
            ),
            reader,
        ],
    )

    assert result["code"] == ProblemCode.INVALID_PLAN.value, result
    assert repr(reader.id) in result["message"]
    assert surface.calls == []
    assert load_plan(ctx.state) is None


def _french(block: dict[str, Any]) -> dict[str, Any]:
    """A part of its own (`PartScope.base`), under a `spec_id` of its own."""
    part = block["resolved"]["scope_choices"]["base"]["spec_id"]
    text = json.dumps(block)
    for us, fr in (
        (part, f"spec_{'7' * 32}"),
        (block["spec_id"], f"spec_{'8' * 32}"),
        ("country/USA", "country/FRA"),
        ("United States of America", "France"),
    ):
        text = text.replace(us, fr)
    return json.loads(text)


@pytest.mark.parametrize(
    ("refused", "code", "admitted"),
    [
        (None, None, True),
        ("health_inclusive", None, False),
        ("whole_inclusive", "upstream_version_changed", True),
        ("whole_inclusive", "open_role_unavailable", False),
    ],
    ids=["aligned", "compile-refused", "whole-compiled-after-refusal", "whole-refused-for-good"],
)
async def test_a_declared_whole_follows_its_part_when_another_calculation_realigns_it(
    decision: DecisionFactory, refused: str | None, code: str | None, admitted: bool
) -> None:
    """The comparison moves the part to the inclusive compile, so the whole is asked for from that
    final pin.

    A refused compile of the part refuses the plan. A refused compile of the whole is lifted when it
    is asked for again, if its code is one a refreshed definition recovers from.
    """
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    inclusive = us_2023_block("health_inclusive")
    if refused is not None:
        _refuse(
            ctx,
            [us_2023_block(refused)["spec_id"]],
            code,
            datetime.now(UTC) - timedelta(seconds=1),
        )
    stated = _stated_provider(_french(inclusive))
    show_parts(ctx, us_2023_block("health"), inclusive, stated)
    save_aligned_pin(
        ctx.state,
        AlignedPin(
            origin=us_2023_block("health")["spec_id"],
            option_ids=("flow_scope:inclusive",),
            spec_id=inclusive["spec_id"],
            digest={},
        ),
        warnings=(),
    )

    result = await _us_2023(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole=None,
        declared=True,
        whole_axis="donor",
        extra=_french_health_compared(stated),
    )

    if refused == "whole_inclusive" and not admitted:
        assert result["code"] == ProblemCode.SOURCE_REFUSED.value, result
        assert result["detail"]["retrieved"] == us_2023_block(refused)["spec_id"]
        return
    if not admitted:
        assert result["code"] == ProblemCode.SOURCE_REFUSED.value, result
        assert result["detail"] == {
            "requirement_id": _PART,
            "spec_id": us_2023_block("health")["spec_id"],
            "retrieved": inclusive["spec_id"],
        }
        return
    assert result["outcome"] == Outcome.OK.value, result
    (call,) = surface.calls
    assert call["whole"] == {"axis": "donor"}
    assert call["spec_id"] == inclusive["spec_id"]
    assert [o for o in call["options"] if option_axis(o) == "flow_scope"] == [
        "flow_scope:inclusive"
    ]
    assert dict(_pins(ctx))[_PART] == inclusive["spec_id"]
    assert dict(_pins(ctx))[_WHOLE] == us_2023_block("whole_inclusive")["spec_id"]


async def test_a_provider_whole_of_a_part_alignment_moves_to_the_inclusive_scope_is_refused(
    decision: DecisionFactory,
) -> None:
    """The inclusive part already counts every provider, so Search refuses its whole."""
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    inclusive = us_2023_block("health_inclusive")
    stated = _stated_provider(_french(inclusive))
    show_parts(ctx, us_2023_block("health"), inclusive, stated)
    save_aligned_pin(
        ctx.state,
        AlignedPin(
            origin=us_2023_block("health")["spec_id"],
            option_ids=("flow_scope:inclusive",),
            spec_id=inclusive["spec_id"],
            digest={},
        ),
        warnings=(),
    )

    result = await _us_2023(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole=None,
        declared=True,
        extra=_french_health_compared(stated),
    )

    assert result["code"] == ProblemCode.SHARE_WHOLE_UNDERIVABLE.value, result
    assert result["detail"]["whole"]["part_spec_id"] == inclusive["spec_id"]
    (call,) = surface.calls
    assert call["spec_id"] == inclusive["spec_id"]
    assert [o for o in call["options"] if option_axis(o) == "flow_scope"] == [
        "flow_scope:inclusive"
    ]


async def test_a_quotient_over_a_declared_whole_divides_by_the_parts_own_total(
    decision: DecisionFactory,
) -> None:
    """The plan a recorded Studio run wrote for "What share of US aid went to health in 2023?"."""
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), us_2023_block("dac1_total_gross"))

    result = await _us_2023(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole="dac1_total_gross",
        declared=True,
        quotient=True,
    )

    assert result["outcome"] == Outcome.OK.value, result
    assert len(surface.calls) == 1
    assert _pins(ctx) == [
        (_PART, us_2023_block("health")["spec_id"]),
        (_WHOLE, us_2023_block("health_inclusive")["spec_id"]),
    ]


async def test_wholes_declaring_one_part_and_axis_share_one_compile(
    decision: DecisionFactory,
) -> None:
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), us_2023_block("dac1_total_gross"))
    reported = DatasetRequirement(
        id="total_reported",
        decision_ids=["measure"],
        measure="US total ODA",
        period=Period(start=2023, end=2023),
        whole_of=WholeOf(part=_PART, axis="flow_scope"),
    )
    second_share = ShareOfRequirement(
        id=_TOTAL,
        decision_ids=["measure"],
        numerator=RequirementSide(input_id=_PART),
        denominator=RequirementSide(input_id=reported.id),
    )

    result = await _us_2023(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole="dac1_total_gross",
        declared=True,
        extra=[reported, second_share],
    )

    assert result["outcome"] == Outcome.OK.value, result
    assert len(surface.calls) == 1
    whole = us_2023_block("health_inclusive")["spec_id"]
    assert _pins(ctx) == [
        (_PART, us_2023_block("health")["spec_id"]),
        (_WHOLE, whole),
        ("total_reported", whole),
    ]


async def test_a_declared_whole_drops_the_source_the_planner_wrote(
    decision: DecisionFactory,
) -> None:
    """Discovery checks a pin against a stated source, and the CRS words would search the whole back
    to the bilateral CRS total and refuse the plan.
    """
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"))

    result = await _us_2023(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole=None,
        declared=True,
        source="OECD Creditor Reporting System (CRS)",
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    whole = plan.requirement(_WHOLE)
    assert isinstance(whole, DatasetRequirement)
    assert (whole.source_spec_id, whole.source) == (
        us_2023_block("health_inclusive")["spec_id"],
        None,
    )


@pytest.mark.parametrize(
    ("part", "chosen"),
    [
        pytest.param(
            "health",
            "the OECD Creditor Reporting System (CRS) total counting bilateral plus imputed multilateral",
            id="named-dataset",
        ),
        pytest.param(
            "untitled_health",
            "the total counting bilateral plus imputed multilateral",
            id="no-dataset-name",
        ),
    ],
)
@pytest.mark.parametrize("later_turn", [False, True], ids=["same-turn", "restated-next-turn"])
async def test_a_declared_whole_replaces_the_planners_decision_on_its_source(
    decision: DecisionFactory, later_turn: bool, part: str, chosen: str
) -> None:
    """The planner's decision names the DAC1 total, which is false once the whole is compiled from
    the health figures' dataset. From a recorded Studio run.
    """
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, _us_block(part), us_2023_block("dac1_total_gross"))
    source_choice = decision(
        slot="denominator_source",
        description="Source for total aid denominator",
        options=["dac1_total_aid", "crs_total_aid"],
        chosen="dac1_total_aid",
        rationale="The search results identified DAC1 total aid as the measure for total aid.",
        fixes=DecisionFixes(measure="US total ODA"),
    )
    propose = functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"])

    result = await _us_2023(
        propose,
        ctx,
        decision(),
        part=part,
        whole="dac1_total_gross",
        declared=not later_turn,
        denominator=source_choice,
    )
    if later_turn:
        assert result["outcome"] == Outcome.OK.value, result
        first = load_plan(ctx.state)
        assert first is not None
        pinned = first.requirement(_WHOLE)
        assert "denominator_source" in pinned.decision_ids
        result = await propose(
            evidence_requirements=[
                pinned.model_copy(
                    update={
                        "source_spec_id": None,
                        "entities": (),
                        "whole_of": WholeOf(part=_PART, axis="flow_scope"),
                    }
                )
            ],
            amends_version=result["version"],
            tool_context=ctx,
        )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    whole = plan.requirement(_WHOLE)
    assert "denominator_source" not in {d.slot for d in plan.decisions}
    assert "denominator_source" not in whole.decision_ids
    (stated,) = [
        d for d in plan.decisions if d.slot in whole.decision_ids and d.caveat == "derived_whole"
    ]
    assert stated.chosen == chosen
    assert "  " not in stated.rationale
    assert "DAC1" not in stated.rationale and "dac1" not in stated.rationale
    assert (
        "the health incl. population and reproductive health (CRS 120 + 130) figures"
        in stated.rationale
    )


@pytest.mark.parametrize(
    "fixes",
    [
        pytest.param(DecisionFixes(period=Period(start=2023, end=2023)), id="fixes-the-period"),
        pytest.param(None, id="rationale-only"),
    ],
)
async def test_a_declared_whole_keeps_a_planners_decision_on_what_it_does_not_replace(
    decision: DecisionFactory, fixes: DecisionFixes | None
) -> None:
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), us_2023_block("dac1_total_gross"))
    latest = decision(
        slot="latest_year",
        description="Which year to read",
        options=["latest complete year", "latest year with any data"],
        chosen="latest complete year",
        rationale="2023 is the latest year every donor has reported in full.",
        fixes=fixes,
    )

    result = await _us_2023(
        functools.partial(
            call_planner_tool, planner_tools(surface=WholeCompiles())["propose_plan"]
        ),
        ctx,
        decision(),
        part="health",
        whole="dac1_total_gross",
        declared=True,
        denominator=latest,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert latest.slot in {d.slot for d in plan.decisions}
    assert latest.slot in plan.requirement(_WHOLE).decision_ids


async def test_a_restated_decision_a_carried_requirement_cites_stays_beside_a_whole(
    decision: DecisionFactory,
) -> None:
    """The part, carried by the amendment, still cites it."""
    tools = planner_tools(surface=WholeCompiles())
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), us_2023_block("dac1_total_gross"))
    source_choice = decision(
        slot="denominator_source",
        description="Source for total aid denominator",
        options=["dac1_total_aid", "crs_total_aid"],
        chosen="dac1_total_aid",
        rationale="The search results identified DAC1 total aid as the measure for total aid.",
    )
    first = await _us_2023(
        functools.partial(call_planner_tool, tools["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole="dac1_total_gross",
        declared=True,
        own=[source_choice],
    )
    assert first["outcome"] == Outcome.OK.value, first
    plan = load_plan(ctx.state)
    assert plan is not None
    whole = plan.requirement(_WHOLE)

    second = await call_planner_tool(
        tools["propose_plan"],
        decisions=drafts([source_choice]),
        evidence_requirements=[
            whole.model_copy(update={"decision_ids": (*whole.decision_ids, source_choice.slot)})
        ],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    assert source_choice.slot in {d.slot for d in plan.decisions}
    assert source_choice.slot in plan.requirement(_PART).decision_ids
    assert source_choice.slot in plan.requirement(_WHOLE).decision_ids


@pytest.mark.parametrize(
    ("part", "whole", "stated"),
    [
        pytest.param("malaria", "health", False, id="malaria-over-health-aid"),
        pytest.param("health", "health_inclusive", True, id="bilateral-over-inclusive-stated"),
        pytest.param("health", "dac1_total_gross", False, id="dac1-with-no-provider-record"),
    ],
)
async def test_a_share_declaring_no_whole_is_never_rewritten(
    decision: DecisionFactory, part: str, whole: str, stated: bool
) -> None:
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    blocks = [_us_block(part), _us_block(whole)]
    show_parts(ctx, *([_stated_provider(block) for block in blocks] if stated else blocks))

    result = await _us_2023(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        part=part,
        whole=whole,
    )

    assert result["outcome"] == Outcome.OK.value, result
    assert surface.calls == []
    assert _pins(ctx) == [
        (_PART, _us_block(part)["spec_id"]),
        (_WHOLE, _us_block(whole)["spec_id"]),
    ]


@pytest.mark.parametrize(
    ("share", "quotient", "step_id"),
    [
        pytest.param(True, False, _SHARE, id="share"),
        pytest.param(True, True, _SHARE, id="quotient-of-summed-part"),
        pytest.param(False, False, _COMPARE, id="comparison"),
    ],
)
@pytest.mark.parametrize("accept", [False, True], ids=["undeclared", "user-asked"])
async def test_a_calculation_over_a_total_counting_other_providers_is_served_only_when_the_user_asks(
    decision: DecisionFactory, accept: bool, share: bool, quotient: bool, step_id: str
) -> None:
    """No whole is declared and the total serves no bilateral option. The plan is refused and never
    rewritten, unless the user asked for that total and the calculation accepts the provider
    difference.
    """
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, _us_block("health"), _us_block("no_bilateral"))

    result = await _us_2023(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole="no_bilateral",
        accept=accept,
        share=share,
        quotient=quotient,
    )

    assert surface.calls == []
    if not accept:
        assert result["code"] == ProblemCode.PROVIDERS_UNALIGNED.value, result
        assert result["outcome"] == Outcome.INVALID_INPUT.value
        assert result["detail"]["provider"] == {
            "step_id": step_id,
            "requirement_id": _WHOLE,
            "spec_id": us_2023_block("dac1_total_gross")["spec_id"],
            "option_id": "flow_scope:bilateral",
        }
        _names_the_requirement(result, _WHOLE)
        assert load_plan(ctx.state) is None
        return
    assert result["outcome"] == Outcome.OK.value, result
    dac1 = us_2023_block("dac1_total_gross")["spec_id"]
    assert _pins(ctx) == [(_PART, us_2023_block("health")["spec_id"]), (_WHOLE, dac1)]
    plan = load_plan(ctx.state)
    assert plan is not None
    (stated,) = [d for d in plan.decisions if d.caveat == "providers_differ"]
    assert stated.slot in plan.requirement(step_id).decision_ids
    assert stated.resolved_by is ResolvedBy.PLANNER_DEFAULT
    assert (
        f"{_HEALTH_NAME} counts bilateral flows only, from OECD Creditor Reporting System (CRS)."
    ) in stated.rationale
    assert (
        "US total ODA counts bilateral plus core contributions to multilaterals, from OECD DAC1."
    ) in stated.rationale
    reader_text = " ".join((stated.rationale, *stated.options))
    assert not [rid for rid in (_PART, _WHOLE, step_id) if rid in reader_text]


@pytest.mark.parametrize("repinned", [True, False], ids=["repinned", "declined"])
async def test_a_providers_unaligned_refusal_is_repaired_or_declined(
    decision: DecisionFactory, repinned: bool
) -> None:
    """Another total owes no decline. Declining the share is allowed because the refusal earned it."""
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), total_without_bilateral())
    propose = functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"])

    refused = await _us_2023(propose, ctx, decision(), part="health", whole="no_bilateral")
    assert refused["code"] == ProblemCode.PROVIDERS_UNALIGNED.value, refused

    if repinned:
        show_parts(ctx, us_2023_block("health"), us_2023_block("dac1_total_gross"))
        result = await _us_2023(propose, ctx, decision(), part="health", whole="dac1_total_gross")
    else:
        result = await propose(
            question="What share of US aid went to health in 2023?",
            answer_mode=AnswerMode.SERIES,
            decisions=drafts([decision()]),
            evidence_requirements=[
                DatasetRequirement(
                    id=_PART,
                    decision_ids=["measure"],
                    measure="US aid to health",
                    entities=[Entity(name="United States", role="donor")],
                    period=Period(start=2023, end=2023),
                    source_spec_id=us_2023_block("health")["spec_id"],
                )
            ],
            declined=[
                Decline(
                    ask="health aid against total aid", code=UnsupportedOperation.UNSUPPORTED_ASK
                )
            ],
            tool_context=ctx,
        )
    assert result["outcome"] == Outcome.OK.value, result


@pytest.mark.parametrize(
    ("whole", "declared", "caveat"),
    [
        pytest.param("dac1_total_gross", True, "derived_whole", id="derived-whole"),
        pytest.param("dac1_contributions", False, "providers_differ", id="providers-differ"),
    ],
)
async def test_a_plan_at_the_decision_cap_still_carries_its_caveats(
    decision: DecisionFactory, whole: str, declared: bool, caveat: str
) -> None:
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), _us_block(whole))
    own = [decision(slot=f"d{index}") for index in range(MAX_PLAN_DECISIONS - 1)]

    result = await _us_2023(
        functools.partial(
            call_planner_tool, planner_tools(surface=WholeCompiles())["propose_plan"]
        ),
        ctx,
        decision(),
        part="health",
        whole=whole,
        declared=declared,
        accept=not declared,
        own=own,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    (noted,) = [d for d in plan.decisions if d.caveat == caveat]
    assert len([d for d in plan.decisions if d.caveat is None]) == MAX_PLAN_DECISIONS
    assert any(noted.slot in r.decision_ids for r in plan.evidence_requirements)


@pytest.mark.parametrize(
    ("whole", "declared", "caveat"),
    [
        pytest.param("dac1_total_gross", True, "derived_whole", id="derived-whole"),
        pytest.param("dac1_contributions", False, "providers_differ", id="providers-differ"),
    ],
)
async def test_a_caveat_survives_a_revision_restating_its_slot(
    decision: DecisionFactory, whole: str, declared: bool, caveat: str
) -> None:
    tools = planner_tools(surface=WholeCompiles())
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), _us_block(whole))
    first = await _us_2023(
        functools.partial(call_planner_tool, tools["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole=whole,
        declared=declared,
        accept=not declared,
    )
    assert first["outcome"] == Outcome.OK.value, first
    plan = load_plan(ctx.state)
    assert plan is not None
    (noted,) = [d for d in plan.decisions if d.caveat == caveat]

    second = await call_planner_tool(
        tools["propose_plan"],
        decisions=drafts(
            [noted.model_copy(update={"rationale": "Planner rewording.", "caveat": None})]
        ),
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    (kept,) = [d for d in plan.decisions if d.slot == noted.slot]
    assert kept == noted
    assert any(noted.slot in r.decision_ids for r in plan.evidence_requirements)


@pytest.mark.parametrize(
    ("whole", "whole_counts"),
    [
        pytest.param("whole", None, id="one-scope"),
        pytest.param(
            "dac1_total_gross",
            "US total ODA, from OECD DAC1, does not say which providers it counts.",
            id="no-provider-record",
        ),
        pytest.param(
            "dac1_contributions",
            "US total ODA counts bilateral plus core contributions to multilaterals, from "
            "OECD DAC1.",
            id="contributions-total",
        ),
        pytest.param(
            "dac1_multilateral",
            "US total ODA counts core contributions to multilaterals, from OECD DAC1.",
            id="multilateral-total",
        ),
        pytest.param(
            "untitled_dac1_total_gross",
            "US total ODA does not say which providers it counts.",
            id="no-provider-record-or-dataset-name",
        ),
        pytest.param(
            "untitled_dac1_contributions",
            "US total ODA counts bilateral plus core contributions to multilaterals.",
            id="contributions-total-no-dataset-name",
        ),
    ],
)
async def test_a_share_accepting_a_provider_difference_states_one_unless_its_inputs_match(
    decision: DecisionFactory,
    whole: str,
    whole_counts: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A total whose dataset states no provider scope counts as different, since nothing says it
    counts the same providers.
    """
    named: list[object] = []
    card_names = submission_service._card_names

    def counted(*args: Any, **kwargs: Any) -> dict[str, str]:
        named.append(args)
        return card_names(*args, **kwargs)

    monkeypatch.setattr(submission_service, "_card_names", counted)
    ctx = _FakeToolContext()
    show_parts(ctx, _us_block("health"), _us_block(whole))

    result = await _us_2023(
        functools.partial(
            call_planner_tool, planner_tools(surface=WholeCompiles())["propose_plan"]
        ),
        ctx,
        decision(),
        part="health",
        whole=whole,
        accept=True,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    stated = [d for d in plan.decisions if d.caveat == "providers_differ"]
    assert len(stated) == (whole_counts is not None)
    assert bool(named) == (whole_counts is not None)
    for noted in stated:
        assert "counts bilateral flows only, from OECD Creditor Reporting System (CRS)." in (
            noted.rationale
        )
        assert whole_counts is not None and whole_counts in noted.rationale


async def test_a_provider_difference_names_inputs_of_one_concept_as_the_card_does(
    decision: DecisionFactory,
) -> None:
    """Search names both "official development assistance", so the card has to tell the two apart."""
    ctx = _FakeToolContext()
    blocks = [_us_block("whole"), _us_block("dac1_contributions")]
    show_parts(ctx, *blocks)

    result = await _us_2023(
        functools.partial(
            call_planner_tool, planner_tools(surface=WholeCompiles())["propose_plan"]
        ),
        ctx,
        decision(),
        part="whole",
        whole="dac1_contributions",
        share=False,
        accept=True,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    (stated,) = [d for d in plan.decisions if d.caveat == "providers_differ"]
    # The card's names before compile, read off the blocks the inputs pin.
    uncompiled = plan.model_copy(update={"translation": None, "workflow": None})
    pinned = {block["spec_id"]: held_source(block) for block in blocks}
    names = plan_words(uncompiled, pinned=pinned).names
    subjects = {f"{names[rid][:1].upper()}{names[rid][1:]} counts " for rid in (_PART, _WHOLE)}
    assert len(subjects) == 2, subjects
    for subject in subjects:
        assert subject in stated.rationale, (subject, stated.rationale)


async def test_a_revisions_provider_difference_names_its_inputs_as_the_revisions_card_does(
    decision: DecisionFactory,
) -> None:
    """The added part serves a measure of the same name, so the revision's card names both inputs
    afresh.
    """
    ctx = _FakeToolContext()
    blocks = [_us_block(name) for name in ("health", "health_inclusive")]
    show_parts(ctx, *blocks)
    tools = planner_tools(surface=WholeCompiles())
    health = DatasetRequirement(
        id=_PART,
        decision_ids=["measure"],
        measure="US aid to health",
        entities=[Entity(name="United States", role="donor")],
        period=Period(start=2023, end=2023),
        source_spec_id=us_2023_block("health")["spec_id"],
    )
    first = await call_planner_tool(
        tools["propose_plan"],
        question="How much US aid went to health in 2023?",
        answer_mode=AnswerMode.SERIES,
        decisions=drafts([decision()]),
        evidence_requirements=[health],
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value, first
    prior = load_plan(ctx.state)
    assert prior is not None
    by_spec_id = {block["spec_id"]: held_source(block) for block in blocks}
    discovered = {
        r.id: by_spec_id[r.source_spec_id]
        for r in prior.evidence_requirements
        if isinstance(r, DatasetRequirement) and r.source_spec_id is not None
    }
    tools_listed = await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()
    translation = build_translation(prior, {rid: s.spec_id for rid, s in discovered.items()})
    compiled = compile_plan(
        plan=prior,
        translation=translation,
        schemas={tool.name: tool for tool in tools_listed},
        discovered=discovered,
    )
    assert compiled.workflow is not None, compiled.issues
    shown = prior.with_translation(translation=translation, workflow=compiled.workflow)
    assert plan_words(shown).names[_PART] == _HEALTH_CARD_NAME
    save_plan(ctx.state, shown)
    inclusive = "health_inclusive"

    second = await call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[
            health.model_copy(update={"scope_options": _keeping_its_own(us_2023_block("health"))}),
            health.model_copy(
                update={
                    "id": inclusive,
                    "source_spec_id": us_2023_block(inclusive)["spec_id"],
                    "scope_options": _keeping_its_own(us_2023_block(inclusive)),
                }
            ),
            ComparisonRequirement(
                id=_COMPARE,
                decision_ids=["measure"],
                minuend=RequirementSide(input_id=inclusive),
                subtrahend=RequirementSide(input_id=_PART),
            ),
        ],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    (stated,) = [
        d for d in plan.decisions if d.caveat == "providers_differ" and d.slot.endswith(_COMPARE)
    ]
    uncompiled = plan.model_copy(update={"translation": None, "workflow": None})
    names = plan_words(uncompiled, pinned=by_spec_id).names
    assert names[_PART] != _HEALTH_CARD_NAME, names
    for requirement_id in (_PART, inclusive):
        name = names[requirement_id]
        subject = f"{name[:1].upper()}{name[1:]} comes from "
        assert subject in stated.rationale, (subject, stated.rationale)


async def test_a_provider_difference_names_namesake_inputs_by_the_scope_each_counts_once(
    decision: DecisionFactory,
) -> None:
    """The card names each input by the provider scope it counts, so the difference says only the
    dataset each comes from.
    """
    ctx = _FakeToolContext()
    inclusive = _another_part(_us_block("whole"))
    provider = next(
        c for c in inclusive["resolved"]["scope_choices"]["choices"] if c["axis"] == "flow_scope"
    )
    provider["active"] = "flow_scope:inclusive"
    blocks = {_WHOLE: inclusive, _PART: _us_block("whole")}
    show_parts(ctx, *blocks.values())
    datasets = [
        DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure="US total ODA",
            entities=[Entity(name="United States of America", role="donor")],
            period=Period(start=2023, end=2023),
            source_spec_id=block["spec_id"],
            scope_options=_keeping_its_own(block),
        )
        for requirement_id, block in blocks.items()
    ]
    compared = ComparisonRequirement(
        id=_COMPARE,
        decision_ids=["measure"],
        minuend=RequirementSide(input_id=_WHOLE),
        subtrahend=RequirementSide(input_id=_PART),
    )

    result = await call_planner_tool(
        planner_tools(surface=WholeCompiles())["propose_plan"],
        question="How does US ODA with imputed multilateral flows compare with bilateral?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[*datasets, compared],
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    (stated,) = [d for d in plan.decisions if d.caveat == "providers_differ"]
    tools = await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()
    discovered = {rid: held_source(block) for rid, block in blocks.items()}
    translation = build_translation(plan, {rid: s.spec_id for rid, s in discovered.items()})
    compiled = compile_plan(
        plan=plan,
        translation=translation,
        schemas={tool.name: tool for tool in tools},
        discovered=discovered,
    )
    assert compiled.workflow is not None, compiled.issues
    plan = plan.with_translation(translation=translation, workflow=compiled.workflow)
    pinned = {block["spec_id"]: held_source(block) for block in blocks.values()}
    names = plan_words(plan, pinned=pinned).names
    for requirement_id, block in blocks.items():
        (choice,) = [
            c for c in block["resolved"]["scope_choices"]["choices"] if c["axis"] == "flow_scope"
        ]
        (label,) = [o["label"] for o in choice["options"] if o["option_id"] == choice["active"]]
        name = names[requirement_id]
        assert name.endswith(f", {label}"), names
        dataset = block["resolved"]["facets"]["provenance"]["label"]
        sentence = f"{name[:1].upper()}{name[1:]} comes from {dataset}."
        assert sentence in stated.rationale, (sentence, stated.rationale)
        assert stated.rationale.count(label) == 1, (label, stated.rationale)


@pytest.mark.parametrize(
    "cited",
    [
        pytest.param((), id="difference-uncited"),
        # The check made before any Search read has to take the slot as one code writes.
        pytest.param((f"bases_differ_{_COMPARE}",), id="difference-cited"),
    ],
)
async def test_a_basis_difference_names_namesake_inputs_by_the_basis_each_is_counted_on_once(
    decision: DecisionFactory, cited: tuple[str, ...]
) -> None:
    """The card names each input by its basis, which the difference then does not repeat."""
    ctx = _FakeToolContext()
    blocks = {
        "net": basis_block(TOTAL, narrow=False, active="measure_basis:net", provenance="explicit"),
        "grant_equivalent": _another_part(
            basis_block(
                TOTAL,
                narrow=False,
                active="measure_basis:grant_equivalent",
                provenance="explicit",
            )
        ),
    }
    show_parts(ctx, *blocks.values())
    datasets = [
        DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure="US total ODA",
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2023, end=2023),
            source_spec_id=block["spec_id"],
        )
        for requirement_id, block in blocks.items()
    ]

    result = await call_planner_tool(
        planner_tools(surface=BasisCompiles())["propose_plan"],
        question="How does US net ODA compare with US ODA in grant equivalents?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            *datasets,
            ComparisonRequirement(
                id=_COMPARE,
                decision_ids=["measure", *cited],
                minuend=RequirementSide(input_id="net"),
                subtrahend=RequirementSide(input_id="grant_equivalent"),
            ),
        ],
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    (stated,) = [d for d in plan.decisions if d.caveat == "bases_differ"]
    assert stated.slot in plan.requirement(_COMPARE).decision_ids
    # The card reads each input off the dataset it pins, route 5's copy over 2023.
    pinned = {
        str(requirement.source_spec_id): held_source(blocks[requirement.id])
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement)
    }
    words = plan_words(plan, pinned=pinned)
    for requirement_id, block in blocks.items():
        (choice,) = [
            c for c in block["resolved"]["scope_choices"]["choices"] if c["axis"] == "measure_basis"
        ]
        (label,) = [o["label"] for o in choice["options"] if o["option_id"] == choice["active"]]
        name = words.names[requirement_id]
        assert name.endswith(f", {label}"), words.names
        assert f"{name[:1].upper()}{name[1:]}" in stated.rationale, (name, stated.rationale)
        assert "is counted as" not in stated.rationale, stated.rationale


# The part's measure, provider scope and dataset, each as Search labels it.
_INCLUSIVE_HEALTH_COUNTS = (
    f"{_HEALTH_NAME} counts bilateral plus imputed multilateral, from bilateral plus "
    "imputed multilateral (OECD CRS and ONE Imputed Multilateral Sectors)."
)


@pytest.mark.parametrize(
    ("whole", "counted"),
    [
        pytest.param(
            "dac1_contributions",
            f"{_INCLUSIVE_HEALTH_COUNTS} US total ODA counts bilateral plus core "
            "contributions to multilaterals, from OECD DAC1.",
            id="contributions-total",
        ),
        pytest.param(
            "dac1_total_gross",
            f"{_INCLUSIVE_HEALTH_COUNTS} US total ODA, from OECD DAC1, does not say which "
            "providers it counts.",
            id="no-provider-record",
        ),
    ],
)
async def test_a_carried_share_restates_its_provider_difference_when_an_input_is_repinned(
    decision: DecisionFactory, whole: str, counted: str
) -> None:
    tools = planner_tools(surface=WholeCompiles())
    ctx = _FakeToolContext()
    show_parts(ctx, _us_block("health"), _us_block("health_inclusive"), _us_block(whole))
    first = await _us_2023(
        functools.partial(call_planner_tool, tools["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole=whole,
        accept=True,
    )
    assert first["outcome"] == Outcome.OK.value, first
    plan = load_plan(ctx.state)
    assert plan is not None
    part = plan.requirement(_PART)
    assert isinstance(part, DatasetRequirement)

    second = await call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[
            part.model_copy(
                update={
                    "source_spec_id": us_2023_block("health_inclusive")["spec_id"],
                    "scope_options": _keeping_its_own(us_2023_block("health_inclusive")),
                }
            )
        ],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    (stated,) = [d for d in plan.decisions if d.caveat == "providers_differ"]
    assert stated.slot in plan.requirement(_SHARE).decision_ids
    lead = (
        "One input's dataset does not say which providers it counts, so the inputs may "
        "count different providers' spending."
        if whole == "dac1_total_gross"
        else "The inputs are set to different provider scopes, so they count different "
        "providers' spending."
    )
    assert stated.rationale == f"{lead} {counted}"


@pytest.mark.parametrize(
    ("title", "measure", "form"),
    [
        pytest.param("OECD CRS", "US aid", "titled", id="titled"),
        pytest.param("OECD CRS " + "t" * 200, "US aid", "untitled", id="untitled"),
        pytest.param(
            "OECD CRS " + "t" * 200,
            "US aid " + "m" * 190,
            "counted",
            id="counted",
        ),
    ],
)
def test_a_provider_difference_over_four_inputs_is_stated_within_the_rationale_limit(
    title: str, measure: str, form: str
) -> None:
    """Past the limit it drops the dataset titles, then keeps its first sentence and how many inputs
    the sum reads.
    """
    ids = ("a", "b", "c", "d")
    blocks = {}
    for index, input_id in enumerate(ids):
        spec_id = f"spec_{str(index + 5) * 32}"
        block = provider_block(
            spec_id,
            narrow=False,
            active="flow_scope:bilateral" if index < 2 else "flow_scope:inclusive",
        )
        block["resolved"]["facets"] = {"provenance": {"ref": "dataset", "label": title}}
        # With no other measure to offer, the part is named by the planner's words.
        block["resolved"]["alternative_measures"] = []
        blocks[input_id] = block
    requirements: list[EvidenceRequirement] = [
        DatasetRequirement(
            id=input_id,
            measure=f"{measure} {input_id}",
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2023, end=2023),
            source_spec_id=block["spec_id"],
        )
        for input_id, block in blocks.items()
    ]
    requirements += [
        SumOfRequirement(
            id="ab", left=RequirementSide(input_id="a"), right=RequirementSide(input_id="b")
        ),
        SumOfRequirement(
            id="cd", left=RequirementSide(input_id="c"), right=RequirementSide(input_id="d")
        ),
        SumOfRequirement(
            id="all", left=RequirementSide(input_id="ab"), right=RequirementSide(input_id="cd")
        ),
    ]
    shown = {block["spec_id"]: held_part(block) for block in blocks.values()}

    (stated,) = submission_service._difference_decisions(
        requirements, sources=SourceReadings.of_shown(shown)
    )["all"]

    lead = (
        "The inputs are set to different provider scopes, so they count different "
        "providers' spending."
    )
    assert stated.caveat == "providers_differ"
    assert len(stated.rationale) <= MAX_DECISION_RATIONALE_CHARS
    assert stated.rationale.startswith(lead)
    assert (title in stated.rationale) is (form == "titled")
    if form == "counted":
        assert stated.rationale == f"{lead} The calculation reads 4 inputs."
    else:
        assert stated.rationale.count(" counts ") == 4


@pytest.mark.parametrize(
    ("b_counts", "differs"),
    [
        pytest.param("flow_scope:inclusive", True, id="set-apart"),
        pytest.param("flow_scope:bilateral", False, id="one-scope"),
    ],
)
def test_a_sum_states_the_provider_difference_of_its_inputs_beside_one_with_no_record(
    b_counts: str, differs: bool
) -> None:
    """The missing record of c does not hide that a and b differ, and states nothing where they
    match.
    """
    a = provider_block(
        f"spec_{'a' * 32}", narrow=False, active="flow_scope:bilateral", provenance="explicit"
    )
    b = provider_block(f"spec_{'b' * 32}", narrow=False, active=b_counts, provenance="explicit")
    c = us_2023_block("dac1_total_gross")
    requirements: list[EvidenceRequirement] = [
        DatasetRequirement(
            id=input_id,
            measure=f"US aid {input_id}",
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2023, end=2023),
            source_spec_id=block["spec_id"],
        )
        for input_id, block in (("a", a), ("b", b), ("c", c))
    ]
    requirements += [
        SumOfRequirement(
            id="ab", left=RequirementSide(input_id="a"), right=RequirementSide(input_id="b")
        ),
        SumOfRequirement(
            id="abc",
            left=RequirementSide(input_id="ab"),
            right=RequirementSide(input_id="c"),
        ),
    ]
    shown = {block["spec_id"]: held_part(block) for block in (a, b, c)}

    stated = submission_service._difference_decisions(
        requirements, sources=SourceReadings.of_shown(shown)
    )

    assert [d.caveat for d in stated["abc"]] == ["providers_differ"] * differs
    assert [d.caveat for d in stated["ab"]] == ["providers_differ"] * differs


def test_a_calculations_difference_reads_its_input_groups_without_their_sides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def derived(*_: object) -> None:
        raise AssertionError("a difference decision derived a calculation's sides")

    monkeypatch.setattr(derivations, "_side_derivations", derived)
    a = provider_block(
        f"spec_{'a' * 32}", narrow=False, active="flow_scope:bilateral", provenance="explicit"
    )
    b = provider_block(
        f"spec_{'b' * 32}", narrow=False, active="flow_scope:inclusive", provenance="explicit"
    )
    requirements: list[EvidenceRequirement] = [
        DatasetRequirement(
            id=input_id,
            measure=f"US aid {input_id}",
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2023, end=2023),
            source_spec_id=block["spec_id"],
        )
        for input_id, block in (("a", a), ("b", b))
    ]
    requirements.append(
        SumOfRequirement(
            id="ab", left=RequirementSide(input_id="a"), right=RequirementSide(input_id="b")
        )
    )
    shown = {block["spec_id"]: held_part(block) for block in (a, b)}

    stated = submission_service._difference_decisions(
        requirements, sources=SourceReadings.of_shown(shown)
    )

    assert [d.caveat for d in stated["ab"]] == ["providers_differ"]


def test_a_share_over_the_dac1_total_moves_it_to_bilateral_oda(decision: DecisionFactory) -> None:
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), dac1_with_contributions())

    refused = _us_2023(
        functools.partial(call_planner_tool, planner_tools()["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole="dac1_contributions",
    )

    assert refused["code"] == ProblemCode.BASES_UNALIGNED.value, refused
    assert [
        (r["spec_id"], r["option_ids"], r["requirement_id"]) for r in refused["detail"]["realign"]
    ] == [(us_2023_block("dac1_total_gross")["spec_id"], ["flow_scope:bilateral"], _WHOLE)]


async def test_a_comparison_with_a_total_stating_no_provider_scope_keeps_both_datasets(
    decision: DecisionFactory,
) -> None:
    """Nothing says the sides count different providers."""
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), us_2023_block("dac1_total_gross"))

    result = await _us_2023(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole="dac1_total_gross",
        share=False,
    )

    assert result["outcome"] == Outcome.OK.value, result
    assert surface.calls == []
    assert _pins(ctx) == [
        (_PART, us_2023_block("health")["spec_id"]),
        (_WHOLE, us_2023_block("dac1_total_gross")["spec_id"]),
    ]


async def test_a_comparison_and_a_sum_over_a_total_serving_no_bilateral_option_refuse_in_order(
    decision: DecisionFactory,
) -> None:
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), total_without_bilateral())
    summed = SumOfRequirement(
        id=_SUM,
        decision_ids=["measure"],
        left=RequirementSide(input_id=_PART),
        right=RequirementSide(input_id=_WHOLE),
    )

    result = await _us_2023(
        functools.partial(
            call_planner_tool, planner_tools(surface=WholeCompiles())["propose_plan"]
        ),
        ctx,
        decision(),
        part="health",
        whole="no_bilateral",
        share=False,
        extra=[summed],
    )

    assert result["code"] == ProblemCode.PROVIDERS_UNALIGNED.value, result
    assert result["detail"]["provider"]["step_id"] == _COMPARE
    assert load_plan(ctx.state) is None


@pytest.mark.parametrize(
    ("refusal", "code"),
    [
        pytest.param(
            {"code": "requested_option_unavailable", "retry_mode": "do_not_retry"},
            ProblemCode.SHARE_WHOLE_UNDERIVABLE,
            id="option-unavailable",
        ),
        pytest.param(
            {"code": "upstream_unavailable", "retry_mode": "retry_after_delay"},
            ProblemCode.SURFACE_UNAVAILABLE,
            id="search-unavailable",
        ),
    ],
)
async def test_a_declared_whole_that_cannot_be_counted_from_its_part_is_refused_for_repair(
    decision: DecisionFactory, refusal: dict[str, str], code: ProblemCode
) -> None:
    """An older Search states no cause. Search not answering stays a retry."""
    surface = WholeCompiles(refusal=refusal)
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), us_2023_block("dac1_total_gross"))

    refused = await _us_2023(
        functools.partial(call_planner_tool, planner_tools(surface=surface)["propose_plan"]),
        ctx,
        decision(),
        part="health",
        whole="dac1_total_gross",
        declared=True,
    )

    assert refused["code"] == code.value, refused
    assert len(surface.calls) == 1
    underivable = code is ProblemCode.SHARE_WHOLE_UNDERIVABLE
    assert (UnsupportedOperation.UNSUPPORTED_ASK in OPTIONAL_DECLINES_SLOT.read(ctx.state)) is (
        underivable
    )
    if underivable:
        assert refused["outcome"] == Outcome.INVALID_INPUT.value
        assert refused["detail"]["whole"] == {
            "whole_id": _WHOLE,
            "part_spec_id": us_2023_block("health")["spec_id"],
            "cause": None,
            "alternatives": [],
        }
        assert "`declined`" in refused["message"]
        _names_the_requirement(refused, _WHOLE)
    assert load_plan(ctx.state) is None


def _unreadable_scope(block: dict[str, Any]) -> dict[str, Any]:
    copied = json.loads(json.dumps(block))
    copied["resolved"]["scope_choices"] = {"id": "not a scope"}
    return copied


@pytest.mark.parametrize(
    ("whole_of", "entities", "across"),
    [
        pytest.param(WholeOf(part=_SHARE, axis="flow_scope"), (), (), id="part-is-a-calculation"),
        pytest.param(WholeOf(part=_WHOLE, axis="flow_scope"), (), (), id="part-is-itself"),
        pytest.param(
            WholeOf(part=_PART, axis="flow_scope"),
            [Entity(name="France", role="donor")],
            (),
            id="states-entities",
        ),
        pytest.param(WholeOf(part=_PART, axis="donor"), (), ("donor",), id="states-across"),
        pytest.param(
            WholeOf(part=_PART, axis="recipient"),
            (),
            (),
            id="recipient-whole-of-a-part-naming-none",
        ),
    ],
)
def test_a_whole_of_naming_no_part_it_can_be_counted_from_is_an_invalid_plan(
    decision: DecisionFactory,
    whole_of: WholeOf,
    entities: list[Entity],
    across: tuple[str, ...],
) -> None:
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"))
    whole = DatasetRequirement(
        id=_WHOLE,
        decision_ids=["measure"],
        measure="total ODA",
        entities=entities,
        across=across,
        period=Period(start=2023, end=2023),
        whole_of=whole_of,
    )

    refused = call_planner_tool(
        planner_tools()["propose_plan"],
        question="What share of US aid went to health in 2023?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            DatasetRequirement(
                id=_PART,
                decision_ids=["measure"],
                measure="US aid to health",
                entities=[Entity(name="United States", role="donor")],
                period=Period(start=2023, end=2023),
                source_spec_id=us_2023_block("health")["spec_id"],
            ),
            whole,
            ShareOfRequirement(
                id=_SHARE,
                decision_ids=["measure"],
                numerator=RequirementSide(input_id=_PART),
                denominator=RequirementSide(input_id=_WHOLE),
            ),
        ],
        tool_context=ctx,
    )

    assert refused["outcome"] == Outcome.INVALID_INPUT.value, refused
    assert refused["code"] == ProblemCode.INVALID_PLAN.value, refused
    assert load_plan(ctx.state) is None


# Search's answers for ODA to Kenya with no donor named. `dac_total` binds `origin` to the published
# total of official donors (DAC), and `donor_open` leaves 143 providers open on it.
_KENYA_ODA_NO_DONOR: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[2]
        / "fixtures"
        / "agents"
        / "search_spec_dac_total_and_donor_open.json"
    ).read_text()
)
# The offline engine of dfo-apis answering the resubmit `compile_whole` posts for a DAC1 or DAC2a
# donor's whole over every donor.
_DAC_DONOR_WHOLES: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[2] / "fixtures" / "agents" / "share_whole_dac_donor_wholes.json"
    ).read_text()
)
_AFRICA_PART = f"spec_{'a' * 32}"
_OPENED_WHOLE = {"donor": f"spec_{'b' * 32}", "recipient": f"spec_{'e' * 32}"}


def _us_health_to_africa() -> dict[str, Any]:
    """Africa's countries are bound on `destination` with Search's named set for them and the region
    choice dfo-apis gives a summed region.
    """
    block = json.loads(json.dumps(us_2023_block("health")))
    block["spec_id"] = _AFRICA_PART
    africa = ["country/KEN", "country/NGA", "country/ETH"]
    scope = block["resolved"]["scope_choices"]
    scope["id"] = scope["base"]["spec_id"] = scope["compiled"]["spec_id"] = _AFRICA_PART
    for identity in (scope["base"]["identity"], block["definition"]["identity"]):
        identity["entities"]["destination"] = africa
    scope["compiled"]["identity"]["entities"]["destination"] = [*africa, "AfricaRegional"]
    block["resolved"]["entity_groups"] = {"destination": {"label": "Africa", "ref": "africa"}}
    available = {"status": "available", "detail": {}}
    scope["choices"].append(
        {
            "id": f"{_AFRICA_PART}:region",
            "axis": "region",
            "rule": "region_residuals",
            "provenance": "default",
            "active": "region:members_and_residuals",
            "options": [
                {
                    "option_id": "region:members_and_residuals",
                    "label": "Africa with aid to Africa not allocated by country",
                    "binding": {
                        "kind": "entities",
                        "role": "destination",
                        "add": ["AfricaRegional"],
                    },
                    "availability": available,
                },
                {
                    "option_id": "region:members_only",
                    "label": "Africa's countries only",
                    "binding": {"kind": "entities", "role": "destination", "add": []},
                    "availability": available,
                },
            ],
        }
    )
    return block


class _OpenedWholeCompiles:
    """Answers a whole request on `part` with that role left open. `groups` are the sets Search
    names on a published total. Without them it counts the members left open, as Search does
    where no total covers them (`sum_of_members`). With `bound`, the answer binds those parties
    on the opened role.
    """

    def __init__(
        self,
        part: dict[str, Any],
        *,
        groups: Mapping[str, Any] | None = None,
        bound: list[str] | None = None,
        scope_choices: bool = True,
    ) -> None:
        self.part = part
        self.groups = groups
        self.bound = bound
        self.scope_choices = scope_choices
        self.calls: list[Mapping[str, Any]] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        assert op == "resolve_definition", op
        self.calls.append(arguments)
        assert arguments["spec_id"] == self.part["spec_id"], arguments
        axis = arguments["whole"]["axis"]
        opened = "origin" if axis == "donor" else "destination"
        held = self.part["resolved"]["scope_choices"]
        base = held["base"]["identity"]
        spec_id = _OPENED_WHOLE[axis]
        kept = {role: refs for role, refs in base["entities"].items() if role != opened}
        identity = {
            **base,
            "entities": kept if self.bound is None else {**kept, opened: self.bound},
        }
        block = json.loads(json.dumps(self.part))
        block["spec_id"] = spec_id
        block["definition"] = {"schema_version": 1, "spec_id": spec_id, "identity": identity}
        resolved = block["resolved"]
        resolved["entities"] = [e for e in resolved["entities"] if e.get("role") != opened]
        resolved["entity_groups"] = {
            role: group
            for role, group in (resolved.get("entity_groups") or {}).items()
            if role != opened
        } | dict(self.groups or {})
        if self.groups is None:
            resolved["role_axis_facts"] = [
                {"role": opened, "member_count": 143, "members_available": True}
            ]
        else:
            resolved["role_axis_facts"] = [
                fact for fact in resolved.get("role_axis_facts") or () if fact["role"] != opened
            ]
        # A published total binds the opened role, as Search writes it in the
        # answer's entities.
        resolved["entities"] += [
            {"ref": ref, "label": ref, "entity_type": "Place", "role": opened}
            for ref in self.bound or ()
        ]
        scope = resolved["scope_choices"]
        scope["id"] = scope["base"]["spec_id"] = scope["compiled"]["spec_id"] = spec_id
        scope["base"]["identity"] = scope["compiled"]["identity"] = identity
        scope["entries"] = held["entries"]
        posted = {entry["axis"] for entry in held["entries"]}
        scope["choices"] = [
            {
                **choice,
                "id": f"{spec_id}:{choice['axis']}",
                "provenance": "explicit" if choice["axis"] in posted else choice["provenance"],
            }
            for choice in scope["choices"]
            if choice["axis"] in posted or choice["axis"] in ("sector", "flow_scope")
        ]
        summed = self.groups is None and self.bound is None
        provider = next(
            (
                {"flow_scope": choice["active"]}
                for choice in self.part["resolved"]["scope_choices"]["choices"]
                if choice["axis"] == "flow_scope"
            ),
            {},
        )
        scope["derived"] = {
            "axis": axis,
            "kind": "sum_of_members" if summed else "published_total",
            "part": {
                "spec_id": self.part["spec_id"],
                "option_id": f"{axis}:named",
                "populations": base["entities"],
                **provider,
            },
            "whole": {
                "spec_id": spec_id,
                "option_id": f"{axis}:members" if summed else f"{axis}:total",
                "populations": identity["entities"],
                **provider,
            },
            **({"members": ["country/USA", "country/GBR"]} if summed else {}),
        }
        if not self.scope_choices:
            del resolved["scope_choices"]
        part = {"status": "definite", "spec": block}
        return ToolCallResult(is_error=False, meta={WHOLE_ANSWER_META_KEY: {"parts": [part]}})


async def _share_over_every(
    surface: _OpenedWholeCompiles,
    ctx: _FakeToolContext,
    block: dict[str, Any],
    axis: str,
    decision: DecisionFactory,
    *,
    year: int = 2023,
    pooled: bool = True,
    donor: str | None = None,
    years: tuple[int, int] | None = None,
) -> dict[str, object]:
    """`block` is the part, over every `axis`, which is donor, recipient or provider. With `pooled`
    the whole is summed by year before the share reads it.
    """
    show_parts(ctx, block)
    resolved = block["resolved"]
    labels = {e["role"]: e["label"] for e in resolved["entities"]}
    held = resolved["scope_choices"]["base"]["identity"]["entities"]
    named = [Entity(name=donor or labels["origin"], role="donor")]
    if "destination" in held:
        group = (resolved.get("entity_groups") or {}).get("destination")
        recipient = group["label"] if group else labels["destination"]
        named.append(Entity(name=recipient, role="recipient"))
    start, end = years or (year, year)
    period = Period(start=start, end=end)
    when = f"in {start}" if start == end else f"from {start} to {end}"
    return await call_planner_tool(
        planner_tools(surface=cast(ToolSurface, surface))["propose_plan"],
        question=f"What share of the aid came from {named[0].name} {when}?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            DatasetRequirement(
                id=_PART,
                decision_ids=["measure"],
                measure="US aid",
                entities=named,
                period=period,
                source_spec_id=block["spec_id"],
            ),
            DatasetRequirement(
                id=_WHOLE,
                decision_ids=["measure"],
                measure="total aid",
                period=period,
                whole_of=WholeOf(part=_PART, axis=axis),
            ),
            *(
                [
                    AggregateRequirement(
                        id=_TOTAL,
                        decision_ids=["measure"],
                        input_id=_WHOLE,
                        reduction=Reduction.SUM,
                        group_by=(GroupBy.PERIOD,),
                    )
                ]
                if pooled
                else []
            ),
            ShareOfRequirement(
                id=_SHARE,
                decision_ids=["measure"],
                numerator=RequirementSide(input_id=_PART),
                denominator=RequirementSide(input_id=_TOTAL if pooled else _WHOLE),
            ),
        ],
        tool_context=ctx,
    )


@pytest.mark.parametrize(
    ("part", "axis", "total", "alike", "refused"),
    [
        pytest.param(
            "africa",
            "donor",
            "sum over every donor",
            "recipients, sectors, measure basis and providers",
            None,
            id="donor-crs-bilateral",
        ),
        pytest.param(
            "africa",
            "recipient",
            "sum over every recipient",
            "donors, sectors, measure basis and providers",
            None,
            id="recipient-crs",
        ),
        # Search's set for Africa names a class of party this release does not know. The whole posts
        # only its label and ref.
        pytest.param(
            "africa_unknown_class",
            "donor",
            "sum over every donor",
            "recipients, sectors, measure basis and providers",
            None,
            id="donor-part-set-of-an-unknown-class",
        ),
        # The whole widens the side the set sits on, so it posts no set there.
        pytest.param(
            "africa_unreadable_id",
            "recipient",
            "sum over every recipient",
            "donors, sectors, measure basis and providers",
            None,
            id="recipient-part-set-unreadable",
        ),
    ],
)
async def test_a_declared_whole_over_every_donor_or_recipient_leaves_that_role_open(
    decision: DecisionFactory,
    part: str,
    axis: str,
    total: str,
    alike: str,
    refused: str | None,
) -> None:
    """The part's named set on the side the whole widens is not posted."""
    block = _us_health_to_africa() if part.startswith("africa") else _us_block(part)
    if part == "africa_unknown_class":
        block["resolved"]["entity_groups"]["destination"]["whole_of"] = ["sovereign_fund"]
    if part == "africa_unreadable_id":
        block["resolved"]["entity_groups"]["destination"]["group_id"] = 7
    surface = _OpenedWholeCompiles(block)
    ctx = _FakeToolContext()

    result = await _share_over_every(surface, ctx, block, axis, decision)

    if refused is not None:
        assert result.get("code") == ProblemCode.SHARE_WHOLE_UNDERIVABLE.value, result
        assert result["detail"]["whole"]["cause"] == refused
        assert surface.calls == []
        # The refusal comes before Search is asked. It is a fault of the harness, so it earns no
        # decline.
        assert UnsupportedOperation.UNSUPPORTED_ASK not in OPTIONAL_DECLINES_SLOT.read(ctx.state)
        assert "declined" not in result["message"]
        return
    assert result["outcome"] == Outcome.OK.value, result
    (call,) = surface.calls
    assert (call["spec_id"], call["whole"]) == (block["spec_id"], {"axis": axis})
    assert _pins(ctx) == [(_PART, block["spec_id"]), (_WHOLE, _OPENED_WHOLE[axis])]
    plan = load_plan(ctx.state)
    assert plan is not None
    (stated,) = [d for d in plan.decisions if d.caveat == "derived_whole"]
    assert stated.chosen.endswith(total), stated.chosen
    assert stated.rationale.endswith(f"count the same {alike}."), stated.rationale
    assert stated.slot in plan.requirement(_WHOLE).decision_ids


def _summed_whole(plan: Plan) -> tuple[DatasetRequirement, list[EvidenceRequirement]]:
    (whole,) = [
        r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement) and r.whole_of
    ]
    return whole, [r for r in plan.evidence_requirements if whole.id in inputs_of(r)]


# The donors are bound to the published total of official donors as DAC2a does, where the CRS leaves
# them open.
_DONORS_BOUND: dict[str, Any] = {
    "groups": {
        "origin": {
            "label": "official donors",
            "total": "DACOfficialDonors",
            "members": ["country/USA", "country/FRA"],
        }
    },
    "bound": ["DACOfficialDonors"],
}


@pytest.mark.parametrize(
    ("answer", "pooled", "summed"),
    [
        pytest.param({}, False, True, id="donors-open-read-directly"),
        pytest.param({}, True, True, id="donors-open-planner-pool"),
        pytest.param(_DONORS_BOUND, False, False, id="donors-bound"),
    ],
)
async def test_a_whole_search_leaves_open_is_summed_by_one_step_admission_adds(
    decision: DecisionFactory, answer: dict[str, Any], pooled: bool, summed: bool
) -> None:
    """Every reader of the whole reads the sum, a pool the planner wrote included. The planner is
    shown the plan without it.
    """
    block = _us_health_to_africa()
    surface = _OpenedWholeCompiles(block, **answer)
    ctx = _FakeToolContext()

    result = await _share_over_every(surface, ctx, block, "donor", decision, pooled=pooled)

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    whole, readers = _summed_whole(plan)
    if not summed:
        assert plan.whole_sums == ()
        assert [type(reader) for reader in readers] == [
            AggregateRequirement if pooled else ShareOfRequirement
        ]
        return
    (added,) = readers
    assert plan.whole_sums == (WholeSum(whole_id=whole.id, sum_id=added.id),)
    assert isinstance(added, AggregateRequirement)
    assert (added.reduction, added.group_by) == (Reduction.SUM, (GroupBy.PERIOD, GroupBy.ENTITY))
    over_sum = [r for r in plan.evidence_requirements if added.id in inputs_of(r)]
    assert [type(r) for r in over_sum] == [AggregateRequirement if pooled else ShareOfRequirement]
    shown = as_authored(plan)
    assert shown is not None
    assert added.id not in [r["id"] for r in shown["evidence_requirements"]]
    assert "whole_sums" not in shown


async def test_a_part_moved_between_datasets_takes_or_drops_the_sum_with_its_whole(
    decision: DecisionFactory,
) -> None:
    """The CRS leaves the donors of the whole open, and DAC2a binds their total."""
    crs = _us_health_to_africa()
    dac2a = json.loads(json.dumps(crs).replace(_AFRICA_PART, f"spec_{'d' * 32}"))
    surface = _OpenedWholeCompiles(crs)
    ctx = _FakeToolContext()
    await _share_over_every(surface, ctx, crs, "donor", decision, pooled=False)
    show_parts(ctx, crs, dac2a)
    surface.part, surface.groups, surface.bound = (
        dac2a,
        _DONORS_BOUND["groups"],
        _DONORS_BOUND["bound"],
    )
    tool = planner_tools(surface=cast(ToolSurface, surface))["propose_plan"]
    summed: list[int] = []
    for block in (dac2a, crs):
        plan = load_plan(ctx.state)
        assert plan is not None
        part = plan.requirement(_PART)
        assert isinstance(part, DatasetRequirement)

        result = await call_planner_tool(
            tool,
            decisions=drafts([decision()]),
            evidence_requirements=[part.model_copy(update={"source_spec_id": block["spec_id"]})],
            amends_version=plan.version,
            tool_context=ctx,
        )

        assert result["outcome"] == Outcome.OK.value, result
        amended = load_plan(ctx.state)
        assert amended is not None
        summed.append(len(amended.whole_sums))
    assert summed == [0, 1]


async def test_an_added_sum_takes_an_id_no_requirement_of_the_plan_holds(
    decision: DecisionFactory,
) -> None:
    block = _us_health_to_africa()
    surface = _OpenedWholeCompiles(block)
    ctx = _FakeToolContext()
    await _share_over_every(surface, ctx, block, "donor", decision, pooled=False)
    plan = load_plan(ctx.state)
    assert plan is not None
    whole, _ = _summed_whole(plan)
    (pin,) = [pin for pin in aligned_pins(ctx.state) if pin.whole_axis is not None]
    planners = AggregateRequirement(
        id=f"{whole.id}_sum", input_id=whole.id, reduction=Reduction.SUM, group_by=()
    )

    sums = submission_service._whole_sums(
        {whole.id: pin}, [*authored(plan).evidence_requirements, planners]
    )

    assert sums == (WholeSum(whole_id=whole.id, sum_id=f"{whole.id}_sum_2"),)


async def test_a_whole_compiled_with_no_spec_block_on_record_is_compiled_again(
    decision: DecisionFactory,
) -> None:
    """With no spec block, nothing says whether Search leaves the donors open."""
    block = _us_health_to_africa()
    surface = _OpenedWholeCompiles(block)
    ctx = _FakeToolContext()
    blockless = AlignedPin(
        origin=block["spec_id"],
        option_ids=(),
        spec_id=_OPENED_WHOLE["donor"],
        digest={},
        whole_axis="donor",
    )
    save_aligned_pin(ctx.state, blockless, warnings=())

    result = await _share_over_every(surface, ctx, block, "donor", decision, pooled=False)

    assert result["outcome"] == Outcome.OK.value, result
    assert len(surface.calls) == 1
    (pin,) = [pin for pin in aligned_pins(ctx.state) if pin.whole_axis is not None]
    assert pin.block is not None
    plan = load_plan(ctx.state)
    assert plan is not None
    whole, (added,) = _summed_whole(plan)
    assert plan.whole_sums == (WholeSum(whole_id=whole.id, sum_id=added.id),)


async def test_a_whole_search_answers_with_no_spec_block_is_refused_unheld(
    decision: DecisionFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = planner_source_reads.answer_digest

    def blockless(answer: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        return {**digest(answer, **kwargs), "spec_block": None}

    monkeypatch.setattr(planner_source_reads, "answer_digest", blockless)
    block = _us_health_to_africa()
    surface = _OpenedWholeCompiles(block)
    ctx = _FakeToolContext()

    result = await _share_over_every(surface, ctx, block, "donor", decision, pooled=False)

    assert result.get("code") == ProblemCode.SHARE_WHOLE_UNDERIVABLE.value, result
    assert len(surface.calls) == 1
    assert [pin for pin in aligned_pins(ctx.state) if pin.whole_axis is not None] == []


async def test_a_whole_compiled_again_within_a_call_is_refused(
    decision: DecisionFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the refusal, each compile with no spec block would ask for another."""
    block = _us_health_to_africa()
    compiles: list[Realignment] = []

    async def holding_blockless(
        surface: ToolSurface, realignment: Realignment, *, state: SessionState
    ) -> planner_source_reads.SourceRead:
        del surface, state
        compiles.append(realignment)
        if len(compiles) > 1:
            return lambda _: {"code": "compiled_twice"}
        pin = AlignedPin(
            origin=realignment.spec_id,
            option_ids=(),
            spec_id=_OPENED_WHOLE["donor"],
            digest={},
            whole_axis=realignment.whole_axis,
        )
        return lambda into: save_aligned_pin(into, pin, warnings=())

    monkeypatch.setattr(planner_source_reads, "compile_whole", holding_blockless)
    ctx = _FakeToolContext()

    result = await _share_over_every(
        _OpenedWholeCompiles(block), ctx, block, "donor", decision, pooled=False
    )

    assert result.get("code") == ProblemCode.SHARE_WHOLE_UNDERIVABLE.value, result
    assert len(compiles) == 1


async def test_a_whole_with_a_second_open_side_is_summed_keeping_that_side_apart(
    decision: DecisionFactory,
) -> None:
    """The sum is over donors and keeps each recipient apart."""
    block = _us_health_to_africa()
    surface = _OpenedWholeCompiles(block)
    ctx = _FakeToolContext()
    show_parts(ctx, block)
    labels = {e["role"]: e["label"] for e in block["resolved"]["entities"]}
    period = Period(start=2023, end=2023)

    result = await call_planner_tool(
        planner_tools(surface=cast(ToolSurface, surface))["propose_plan"],
        question="What share of the aid to each recipient came from the United States?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            DatasetRequirement(
                id=_PART,
                decision_ids=["measure"],
                measure="US aid",
                entities=[Entity(name=labels["origin"], role="donor")],
                across=["recipient"],
                period=period,
                source_spec_id=block["spec_id"],
            ),
            DatasetRequirement(
                id="every_donor",
                decision_ids=["measure"],
                measure="total aid",
                period=period,
                whole_of=WholeOf(part=_PART, axis="donor"),
            ),
            ShareOfRequirement(
                id=_SHARE,
                decision_ids=["measure"],
                numerator=RequirementSide(input_id=_PART),
                denominator=RequirementSide(input_id="every_donor"),
                axis="recipient",
                denominator_scope=DenominatorScope.PER_AXIS,
            ),
        ],
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    whole, (added,) = _summed_whole(plan)
    assert plan.whole_sums == (WholeSum(whole_id=whole.id, sum_id=added.id),)
    assert split_of(plan).kept_open == {added.id: ("recipient",)}
    assert isinstance(added, AggregateRequirement)
    assert added.group_by == (GroupBy.PERIOD, GroupBy.ENTITY)


@pytest.mark.parametrize("restated", [False, True], ids=["whole-carried", "whole-restated"])
async def test_an_amended_plan_keeps_one_sum_over_its_whole(
    decision: DecisionFactory, restated: bool
) -> None:
    block = _us_health_to_africa()
    surface = _OpenedWholeCompiles(block)
    ctx = _FakeToolContext()
    await _share_over_every(surface, ctx, block, "donor", decision, pooled=False)
    first = load_plan(ctx.state)
    assert first is not None
    whole, (added,) = _summed_whole(first)
    shown = authored(first)
    patch = [r for r in shown.evidence_requirements if r.id in {whole.id, _SHARE}]

    amended = await call_planner_tool(
        planner_tools(surface=cast(ToolSurface, surface))["propose_plan"],
        decisions=drafts([decision(rationale="Reconsidered.")]),
        evidence_requirements=patch if restated else [],
        amends_version=first.version,
        tool_context=ctx,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.whole_sums == first.whole_sums == (WholeSum(whole_id=whole.id, sum_id=added.id),)
    ids = [r.id for r in plan.evidence_requirements]
    assert len(ids) == len(set(ids)) == len(first.evidence_requirements)


def test_a_whole_search_counts_on_another_provider_scope_says_what_each_counts() -> None:
    """The inclusive part's whole is counted on bilateral flows, so the caveat claims no shared
    scope.
    """
    part = us_2023_block("health_inclusive")
    answered = derived_answer(part, us_2023_block("whole"), axis="donor", kind="sum_of_members")
    whole = AlignedPin(
        origin=part["spec_id"],
        option_ids=(),
        spec_id=_OPENED_WHOLE["donor"],
        digest={"spec_block": held_part(answered).block},
        whole_axis="donor",
        whole=route5_whole(answered),
    )

    (stated,) = submission_service._whole_decisions(
        {_WHOLE: whole}, [], shown={part["spec_id"]: held_part(part)}
    )[_WHOLE]

    assert stated.rationale.endswith(
        "so both sides count the same recipients, sectors and measure basis. The total "
        "counts bilateral flows only, and the part counts bilateral plus imputed multilateral."
    ), stated.rationale


@pytest.mark.parametrize(
    ("unstated", "providers"),
    [
        (
            "whole",
            "The total does not say which providers it counts, and the part counts "
            "bilateral plus imputed multilateral.",
        ),
        (
            "health_inclusive",
            "The total counts bilateral flows only, and the part does not say which "
            "providers it counts.",
        ),
    ],
    ids=["whole-unstated", "part-unstated"],
)
def test_a_whole_one_side_of_which_states_no_provider_claims_no_difference(
    unstated: str, providers: str
) -> None:
    """A side that states no provider scope leaves the difference unknown."""
    blocks = {
        name: json.loads(json.dumps(us_2023_block(name))) for name in ("health_inclusive", "whole")
    }
    part = blocks["health_inclusive"]
    part["resolved"].pop("role_axis_facts")
    for name, block in blocks.items():
        scope = block["resolved"]["scope_choices"]
        scope["choices"] = [
            choice
            for choice in scope["choices"]
            if choice["axis"] == "flow_scope" and name != unstated
        ]
    answered = derived_answer(part, blocks["whole"], axis="donor", kind="sum_of_members")
    whole = AlignedPin(
        origin=part["spec_id"],
        option_ids=(),
        spec_id=_OPENED_WHOLE["donor"],
        digest={"spec_block": held_part(answered).block},
        whole_axis="donor",
        whole=route5_whole(answered),
    )

    (stated,) = submission_service._whole_decisions(
        {_WHOLE: whole}, [], shown={part["spec_id"]: held_part(part)}
    )[_WHOLE]

    assert stated.rationale.endswith(providers), stated.rationale
    assert "different providers" not in stated.rationale, stated.rationale


# One the user's words asked for, and one carried from another reading's choice.
_OTHER_DROPPED: list[dict[str, Any]] = [
    {
        "entry": {
            "axis": "measure_basis",
            "option_id": "measure_basis:net",
            "provenance": "explicit",
            "origin": {"kind": "text", "text": "net", "start": 0, "end": 3},
        },
        "code": "stated_choice_not_applied",
        "cause": "option_unavailable",
    },
    {
        "entry": {
            "axis": "flow_scope",
            "option_id": "flow_scope:inclusive",
            "provenance": "carried",
            "origin": {"kind": "choice", "choice_id": f"spec_{'f' * 32}:flow_scope"},
        },
        "code": "carried_choice_not_applied",
        "cause": "option_unavailable",
    },
]


class _NoInclusiveWithoutDonor(_OpenedWholeCompiles):
    """Copies dfo-apis' provider rule that a total naming no donor never adds imputed figures (why
    `all_providers`). An explicit inclusive entry is refused (`requested_option_unavailable`),
    and a carried one is dropped (`carried_choice_not_applied`) and the whole counted on
    bilateral flows.
    """

    @override
    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        entries = arguments["scope_entries"]
        position, provider = next(
            (n, entry) for n, entry in enumerate(entries) if entry["axis"] == "flow_scope"
        )
        if "origin" in arguments["identity"]["entities"] or provider["option_id"] != (
            "flow_scope:inclusive"
        ):
            return await super().call_tool(op=op, arguments=arguments)
        if provider["provenance"] == "explicit":
            self.calls.append(arguments)
            refused = to_tool_result(
                ToolRefusal.upstream_error(
                    upstream_code="requested_option_unavailable",
                    detail=f"Scope entry {position} cannot apply to this part: "
                    "provider_not_offered.",
                    retry_after_s=None,
                    service_failure=False,
                )
            )
            return ToolCallResult(is_error=True, structured_content=refused.structured_content)
        answer = await super().call_tool(op=op, arguments=arguments)
        (part,) = cast(dict[str, Any], answer.meta)[WHOLE_ANSWER_META_KEY]["parts"]
        scope = part["spec"]["resolved"]["scope_choices"]
        scope["entries"] = [entry for entry in entries if entry is not provider]
        scope["dropped_entries"] = [
            {
                "entry": provider,
                "code": "carried_choice_not_applied",
                "cause": "option_unavailable",
            },
            *_OTHER_DROPPED,
        ]
        for choice in scope["choices"]:
            if choice["axis"] == "flow_scope":
                choice.update(
                    active="flow_scope:bilateral", provenance="default", rule="bilateral_flows"
                )
        return answer


# A total of official donors, beside which DAC2a also publishes private donors.
_OFFICIAL_DONORS = _KENYA_ODA_NO_DONOR["dac_total"]["resolved"]["entity_groups"]["origin"]
_DAC_COUNTRIES = _DAC_DONOR_WHOLES["dac1"]["whole"]["resolved"]["entity_groups"]["origin"]


_G7 = [
    "country/CAN",
    "country/DEU",
    "country/FRA",
    "country/GBR",
    "country/ITA",
    "country/JPN",
    "country/USA",
]


def _donor_health_to_africa(ref: str, label: str) -> dict[str, Any]:
    block = _us_health_to_africa()
    scope = block["resolved"]["scope_choices"]
    for identity in (
        scope["base"]["identity"],
        scope["compiled"]["identity"],
        block["definition"]["identity"],
    ):
        identity["entities"]["origin"] = [ref]
    block["resolved"]["entities"] = [
        {"ref": ref, "label": label, "entity_type": "Place", "role": "origin"}
    ]
    return block


def _g7_health_to_africa(members: list[str] | None) -> dict[str, Any]:
    """`GroupOfSeven` is bound on `origin`, under Search's named set for it listing `members`."""
    block = _donor_health_to_africa("GroupOfSeven", "G7")
    group: dict[str, Any] = {"label": "G7", "total": "GroupOfSeven"}
    if members is not None:
        group["members"] = members
    block["resolved"]["entity_groups"]["origin"] = group
    return block


class _RecordedWhole:
    """It answers once the post is the one recorded."""

    def __init__(self, name: str) -> None:
        self.recorded = _DAC_DONOR_WHOLES[name]
        self.calls: list[Mapping[str, Any]] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        assert op == "resolve_definition", op
        self.calls.append(arguments)
        posted = self.recorded["posted"]
        assert arguments["identity"] == posted["identity"]
        assert arguments["scope_entries"] == posted["scope_entries"]
        part = {"status": "definite", "spec": json.loads(json.dumps(self.recorded["whole"]))}
        return ToolCallResult(is_error=False, meta={WHOLE_ANSWER_META_KEY: {"parts": [part]}})


# The total dfo-apis serves DAC2a over every recipient as, which no name resolves to. Regional aid
# is the side's residual.
_DEVELOPING_COUNTRIES = {
    "label": "developing countries (DAC)",
    "ref": "DACDevelopingCountries",
    "total": "DACDevelopingCountries",
    "whole_of": ["official"],
    "side_classes": ["official", "residual"],
}


@pytest.mark.parametrize("pooled", [False, True], ids=["read-directly", "summed-by-year"])
async def test_a_whole_stating_no_entity_compiles_from_its_part(
    decision: DecisionFactory, pooled: bool
) -> None:
    """From the first plan of a recorded Studio turn on "G7 aid to Africa as a share of its total
    aid".
    """
    block = _us_health_to_africa()
    surface = _OpenedWholeCompiles(
        block,
        groups={"destination": _DEVELOPING_COUNTRIES},
        bound=[_DEVELOPING_COUNTRIES["ref"]],
    )
    ctx = _FakeToolContext()

    result = await _share_over_every(surface, ctx, block, "recipient", decision, pooled=pooled)

    assert result["outcome"] == Outcome.OK.value, result
    assert _pins(ctx) == [(_PART, block["spec_id"]), (_WHOLE, _OPENED_WHOLE["recipient"])]
    plan = load_plan(ctx.state)
    assert plan is not None
    whole = plan.requirement(_WHOLE)
    assert isinstance(whole, DatasetRequirement)
    assert (whole.entities, whole.across) == ((), ())


@pytest.mark.parametrize("recipients", ["bound", "open"])
def test_a_part_with_no_scope_record_counts_the_recipients_its_definition_binds(
    recipients: str,
) -> None:
    block = _us_health_to_africa()
    del block["resolved"]["scope_choices"]
    block["resolved"].pop("role_axis_facts", None)
    held = held_part(block)
    assert held.definition is not None and held.definition["roles"].get("recipient")
    if recipients == "open":
        roles = {k: v for k, v in held.definition["roles"].items() if k != "recipient"}
        held = held.model_copy(
            update={"definition": {**held.definition, "roles": roles, "open_roles": ["recipient"]}}
        )
    part = held_origin(block["spec_id"], SourceReadings.of_shown({block["spec_id"]: held}))
    whole = DatasetWhole.of(
        {
            "axis": "donor",
            "kind": "sum_of_members",
            "option": {"id": "donor:every", "label": "every donor"},
        }
    )

    assert submission_service._whole_shares(whole, held.block, part, None) == (
        ", so both sides count the same recipients."
    )


def test_an_origin_with_no_dataset_or_definition_on_record_is_its_pin() -> None:
    """With neither known, alignment keeps the two series apart."""
    parts = {}
    for spec_id in ("spec_" + "1a" * 16, "spec_" + "2b" * 16):
        block = {**_us_health_to_africa(), "spec_id": spec_id}
        held = held_part(block)
        answer = {key: value for key, value in (held.answer or {}).items() if key != "dataset"}
        held = held.model_copy(update={"answer": answer, "definition": None})
        origin = held_origin(spec_id, SourceReadings.of_shown({spec_id: held}))
        assert origin is not None
        parts[spec_id] = origin.series

    assert parts == {spec_id: spec_id for spec_id in parts}


# As dfo-apis answered the `whole` request.
_SEARCH_WHOLES: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[2] / "fixtures" / "turn" / "share_wholes_through_search.json"
    ).read_text()
)


class _SearchWhole:
    """The whole's block keeps the `/v2` part route 4 describes its dataset with (`block_part`),
    each side it leaves open counted.
    """

    def __init__(self, name: str, *, edit: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.recorded = _SEARCH_WHOLES[name]
        self.whole = json.loads(json.dumps(self.recorded["whole"]))
        if edit is not None:
            edit(self.whole)
        self.calls: list[Mapping[str, Any]] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        assert op == "resolve_definition", op
        self.calls.append(arguments)
        assert arguments["spec_id"] == self.recorded["part"]["spec_id"], arguments
        assert arguments["whole"] == self.recorded["posted"]["whole"], arguments
        spec = json.loads(json.dumps(self.whole))
        spec[ANSWER_ENTRY_KEY] = block_part(spec)
        part = {"status": "definite", "spec": spec}
        return ToolCallResult(is_error=False, meta={WHOLE_ANSWER_META_KEY: {"parts": [part]}})


def _without_derived(block: dict[str, Any]) -> dict[str, Any]:
    """As any answer for its `spec_id` other than to the `whole` request states it, with no
    `resolved.scope_choices.derived`.
    """
    stated = json.loads(json.dumps(block))
    del stated["resolved"]["scope_choices"]["derived"]
    return stated


@pytest.mark.parametrize("pooled", [True, False], ids=["summed-by-year", "read-directly"])
@pytest.mark.parametrize(
    ("name", "summed"),
    [
        pytest.param("us_health_kenya", True, id="crs-summed"),
        pytest.param("us_bilateral_to_kenya", False, id="dac2a-published"),
        pytest.param("us_dac1", False, id="dac1-published"),
    ],
)
async def test_a_donor_whole_searchs_answer_compiles(
    decision: DecisionFactory, name: str, summed: bool, pooled: bool
) -> None:
    """Admission sums the donor side only where Search derived the whole summed over its members.
    The compiler reads the side off the whole's source, which is the same from any answer for its
    `spec_id`.
    """
    surface = _SearchWhole(name)
    ctx = _FakeToolContext()
    block = json.loads(json.dumps(surface.recorded["part"]))
    proposed = await _share_over_every(
        cast(Any, surface), ctx, block, "donor", decision, year=2019, pooled=pooled
    )
    assert proposed["outcome"] == Outcome.OK.value, proposed

    plan = load_plan(ctx.state)
    assert plan is not None
    assert [entry.whole_id for entry in plan.whole_sums] == ([_WHOLE] if summed else [])
    refused = _SearchRefused()
    discover_source = build_discover_source(surface=cast(ToolSurface, refused))
    for requirement_id in (_PART, _WHOLE):
        found = await discover_source(requirement_id=requirement_id, state=ctx.state)
        assert found["status"] == "definite", (requirement_id, found)
    assert refused.calls == []

    pins = dict(_pins(ctx))
    shown = held_sources(ctx.state)
    discovered = {
        rid: block_source(
            cast(Any, shown[spec_id].spec_block(spec_id)), definition=shown[spec_id].definition
        )
        for rid, spec_id in pins.items()
        if spec_id is not None
    }
    tools = await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()
    translation = build_translation(plan, {rid: s.spec_id for rid, s in discovered.items()})
    compiled = compile_plan(
        plan=plan,
        translation=translation,
        schemas={tool.name: tool for tool in tools},
        discovered=discovered,
    )
    assert compiled.workflow is not None, compiled.issues


def _part_source(
    block: dict[str, Any], route: str, donor: str, refs: list[str]
) -> SelectedSource | None:
    """`None` where the source built from its shown block stands. By `route`, the name is bound by
    the graph's refs (`entity_refs`), or the source is a pin Search answered again over another
    window, whose answer names no provider.
    """
    if route == "entity-refs":
        source = held_source(block)
    elif route == "answered-again":
        part = block_part(block)
        part["names"] = [name for name in part["names"] if name["kind"] not in ("provider",)]
        answered = outcome_from_answer({"parts": [part]}).sources[0]
        source = answered.model_copy(update={"identity": held_source(block).identity})
    else:
        return None
    assert source.bound_refs == ()
    return source.model_copy(update={"entity_refs": {donor.casefold(): refs[0]}})


@pytest.mark.parametrize(
    ("name", "route", "donor", "refs", "years"),
    [
        pytest.param(
            "us_bilateral", "bound-row", "United States", ["country/USA"], (2010, 2023), id="us"
        ),
        pytest.param("g7_bilateral", "bound-row", "G7", ["GroupOfSeven"], (2015, 2023), id="g7"),
        pytest.param(
            "us_bilateral",
            "entity-refs",
            "United States",
            ["country/USA"],
            (2010, 2023),
            id="us-entity-refs",
        ),
        pytest.param(
            "us_bilateral",
            "answered-again",
            "United States",
            ["country/USA"],
            (2010, 2023),
            id="us-answered-again",
        ),
    ],
)
async def test_a_provider_whole_reads_its_parts_names_by_the_party_each_resolved_to(
    decision: DecisionFactory,
    name: str,
    route: str,
    donor: str,
    refs: list[str],
    years: tuple[int, int],
) -> None:
    """Search labels the donor differently on the whole and restates no entity row, so the whole
    reads its donor through its part. Nothing is written into the whole's source.
    """
    surface = _SearchWhole(name)
    ctx = _FakeToolContext()
    block = json.loads(json.dumps(surface.recorded["part"]))
    if route == "bound-row":
        block["_bound_refs"] = [{"identity": donor, "text": donor, "refs": refs}]
    proposed = await _share_over_every(
        cast(Any, surface), ctx, block, "flow_scope", decision, years=years, donor=donor
    )
    assert proposed["outcome"] == Outcome.OK.value, proposed

    plan = load_plan(ctx.state)
    assert plan is not None
    refused = _SearchRefused()
    discover_source = build_discover_source(surface=cast(ToolSurface, refused))
    for requirement_id in (_PART, _WHOLE):
        found = await discover_source(requirement_id=requirement_id, state=ctx.state)
        assert found["status"] == "definite", (requirement_id, found)
    shown = held_sources(ctx.state)
    discovered = {
        rid: block_source(
            cast(Any, shown[spec_id].spec_block(spec_id)), definition=shown[spec_id].definition
        )
        for rid, spec_id in dict(_pins(ctx)).items()
        if spec_id is not None
    }
    if (part_source := _part_source(block, route, donor, refs)) is not None:
        discovered[_PART] = part_source
    tools = await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()
    translation = build_translation(plan, {rid: s.spec_id for rid, s in discovered.items()})
    compiled = compile_plan(
        plan=plan,
        translation=translation,
        schemas={tool.name: tool for tool in tools},
        discovered=discovered,
    )
    assert compiled.workflow is not None, compiled.issues
    stored = {
        b.requirement_id: cast(SelectedSource, compiled.workflow.source_of(b.step_id))
        for b in compiled.workflow.evidence_bindings
    }
    assert stored[_WHOLE] == discovered[_WHOLE].model_copy(
        update={
            "stat_var_reading": stored[_WHOLE].stat_var_reading,
            "stat_var_reading_set_by": stored[_WHOLE].stat_var_reading_set_by,
        }
    )
    assert stored[_WHOLE].bound_refs == ()
    requirements = {r.id: r for r in plan.evidence_requirements}
    approved = sources_named_by_parts(requirements, stored)
    whole = wholes_on_their_sources(requirements, approved, summed=())[_WHOLE]
    assert [(e.name, e.dcid) for e in whole.entities] == [(donor, None)]
    retrieved = RetrievalEvidence(
        origin="manifest",
        spec_id=stored[_WHOLE].spec_id,
        has_data=True,
        entities=stored[_WHOLE].entities,
    )
    assert _entity_codes(check_evidence(whole, retrieved, approved=approved[_WHOLE])) == []
    assert _entity_codes(check_evidence(whole, retrieved, approved=stored[_WHOLE])) == [
        EvidenceIssueCode.ENTITY_MISSING
    ]
    compiled_plan = plan.with_translation(translation=translation, workflow=compiled.workflow)
    viewed = compiled_source(compiled_plan, _WHOLE)
    assert viewed == approved[_WHOLE]
    named = populations_._named_entities(covered(whole, compiled_plan), viewed)
    assert [population.named for population in named.values()] == [True]
    assert populations_._named_entities(covered(whole, compiled_plan), stored[_WHOLE]) == {}


_ENTITY_CODES = {EvidenceIssueCode.ENTITY_MISSING, EvidenceIssueCode.ENTITY_NO_SERIES}


def _entity_codes(findings: list[EvidenceIssue]) -> list[EvidenceIssueCode]:
    return [f.code for f in findings if f.code in _ENTITY_CODES]


def _fixture_sources(
    name: str,
    *,
    part_rows: Sequence[tuple[str, Sequence[str]]] = (),
    part_edit: Callable[[dict[str, Any]], None] | None = None,
    whole_edit: Callable[[dict[str, Any]], None] | None = None,
    whole_from_part: bool = False,
) -> tuple[SelectedSource, SelectedSource]:
    """With `whole_from_part`, the whole's block starts from the part's, for a whole the recording
    has no answer for.
    """
    recorded = _SEARCH_WHOLES[name]
    part_block = json.loads(json.dumps(recorded["part"]))
    whole_block = json.loads(json.dumps(recorded["part" if whole_from_part else "whole"]))
    whole_block["spec_id"] = recorded["whole"]["spec_id"]
    part_block["_bound_refs"] = [
        {"identity": text, "text": text, "refs": list(refs)} for text, refs in part_rows
    ]
    if part_edit is not None:
        part_edit(part_block)
    if whole_edit is not None:
        whole_edit(whole_block)
    return held_source(part_block), held_source(whole_block)


def _whole_read(
    part: DatasetRequirement,
    axis: str,
    whole_source: SelectedSource,
    part_source: SelectedSource,
) -> DatasetRequirement:
    stated = DatasetRequirement(
        id="whole",
        decision_ids=["measure"],
        measure="total",
        period=part.period,
        whole_of=WholeOf(part=part.id, axis=axis),
    )
    return whole_on_source(stated, part, whole_source, summed=False, part_source=part_source)


def _dataset_named(*entities: Entity, period: tuple[int, int] = (2010, 2023)) -> DatasetRequirement:
    return DatasetRequirement(
        id="part",
        decision_ids=["measure"],
        measure="ODA",
        entities=entities,
        period=Period(start=period[0], end=period[1]),
    )


@pytest.mark.parametrize(
    ("rows", "graph"),
    [
        pytest.param((("United States", ("country/USA",)),), {}, id="bound-row"),
        # The part's search bound no row, so the graph resolves the name.
        pytest.param((), {"united states": "country/USA"}, id="graph-door"),
    ],
)
def test_a_whole_reads_its_parts_names_on_the_view_of_its_source(
    rows: tuple[tuple[str, tuple[str, ...]], ...], graph: dict[str, str]
) -> None:
    part_source, whole_source = _fixture_sources("us_bilateral", part_rows=rows)
    part_source = part_source.model_copy(update={"entity_refs": graph})
    part = _dataset_named(Entity(name="United States", role="donor"))
    whole = _whole_read(part, "flow_scope", whole_source, part_source)
    view = named_by_part(whole_source, part_source, opened=None)

    assert not errors(check_evidence(whole, evidence_from_source(view)))
    assert [f.code for f in errors(check_evidence(whole, evidence_from_source(whole_source)))] == [
        EvidenceIssueCode.ENTITY_MISSING
    ]


def test_a_whole_reads_the_words_of_the_part_it_is_paired_with() -> None:
    """One search wrote "US" and the other "United States", so a name follows the search of the part
    the whole is paired with.
    """
    part_us, whole_source = _fixture_sources("us_bilateral", part_rows=[("US", ["country/USA"])])
    part_named, _ = _fixture_sources("us_bilateral", part_rows=[("United States", ["country/USA"])])
    assert part_us.spec_id == part_named.spec_id
    part = _dataset_named(Entity(name="United States", role="donor"))
    whole = _whole_read(part, "flow_scope", whole_source, part_named)

    def missing(part_source: SelectedSource) -> list[EvidenceIssueCode]:
        view = named_by_part(whole_source, part_source, opened=None)
        return [f.code for f in errors(check_evidence(whole, evidence_from_source(view)))]

    assert missing(part_named) == []
    assert missing(part_us) == [EvidenceIssueCode.ENTITY_MISSING]


def _g7_recipient_whole(block: dict[str, Any], *, total: bool = False) -> None:
    """The G7 is read as its members, or as its published total where `total`."""
    resolved = block["resolved"]
    resolved["entities"] = [
        *(e for e in resolved["entities"] if e["role"] != "destination"),
        {
            "ref": "DACDevelopingCountries",
            "label": "developing countries (DAC)",
            "role": "destination",
        },
    ]
    resolved["entity_groups"]["origin"]["label"] = "Group of Seven"
    if not total:
        _g7_as_members(block)
    block["definition"]["identity"]["entities"]["destination"] = ["DACDevelopingCountries"]


def _g7_as_members(block: dict[str, Any]) -> None:
    resolved = block["resolved"]
    group = resolved["entity_groups"]["origin"]
    group.pop("total", None)
    resolved["entities"] = [
        *(e for e in resolved["entities"] if e["role"] != "origin"),
        *(
            {"ref": ref, "label": ref.removeprefix("country/"), "role": "origin"}
            for ref in group["members"]
        ),
    ]
    block["definition"]["identity"]["entities"]["origin"] = list(group["members"])


def test_a_recipient_whole_reads_the_set_its_part_named() -> None:
    """The part's search bound "G7", which names nothing on the whole's source alone."""
    part_source, whole_source = _fixture_sources(
        "g7_to_kenya",
        part_rows=[("G7", ["GroupOfSeven"]), ("Kenya", ["country/KEN"])],
        part_edit=_g7_as_members,
        whole_edit=_g7_recipient_whole,
        whole_from_part=True,
    )
    g7 = Entity(name="G7", role="donor")
    part = _dataset_named(g7, Entity(name="Kenya", role="recipient"), period=(2019, 2019))
    whole = _whole_read(part, "recipient", whole_source, part_source)
    view = named_by_part(whole_source, part_source, opened=whole_side("recipient"))

    group = resolve_group(g7, view)
    assert group is not None and group.label == "Group of Seven"
    assert g7 in whole.entities
    assert named_members(g7, view)
    assert resolve_group(g7, whole_source) is None
    assert not named_members(g7, whole_source)


def test_a_whole_reading_a_set_as_its_total_refuses_a_part_asking_its_members() -> None:
    """On the view the whole's set decides, so the check reports `group_read_as_total`."""
    part_source, whole_source = _fixture_sources(
        "g7_to_kenya",
        part_rows=[("G7", ["GroupOfSeven"])],
        whole_edit=lambda block: _g7_recipient_whole(block, total=True),
        whole_from_part=True,
    )
    part = _dataset_named(
        Entity(name="G7", role="donor", members=True),
        Entity(name="Kenya", role="recipient"),
        period=(2019, 2019),
    )
    whole = _whole_read(part, "recipient", whole_source, part_source)
    view = named_by_part(whole_source, part_source, opened=whole_side("recipient"))

    codes = [f.code for f in errors(check_evidence(whole, evidence_from_source(view)))]
    raw = [f.code for f in errors(check_evidence(whole, evidence_from_source(whole_source)))]

    assert EvidenceIssueCode.GROUP_READ_AS_TOTAL in codes
    assert EvidenceIssueCode.GROUP_READ_AS_TOTAL not in raw
    assert EvidenceIssueCode.ENTITY_MISSING in raw


def test_a_whole_carries_no_part_name_on_the_side_it_opens() -> None:
    """The whole opens the recipient side, so the part's "Africa" names nothing there though the
    whole's source states Africa's total.
    """

    def whole_edit(block: dict[str, Any]) -> None:
        _g7_recipient_whole(block)
        block["resolved"]["entities"].append(
            {"ref": "DACAfrica", "label": "Africa (DAC)", "role": "destination"}
        )

    part_source, whole_source = _fixture_sources(
        "g7_to_kenya",
        part_rows=[("G7", ["GroupOfSeven"]), ("Africa", ["DACAfrica"])],
        whole_edit=whole_edit,
        whole_from_part=True,
    )
    africa = Entity(name="Africa", role="recipient")

    opened = named_by_part(whole_source, part_source, opened=whole_side("recipient"))
    unopened = named_by_part(whole_source, part_source, opened=None)

    assert resolve_name(africa, opened) is None
    assert resolve_name(africa, unopened) is not None


_CONGOS = [
    {"ref": "country/COD", "label": "Democratic Republic of the Congo", "role": "destination"},
    {"ref": "country/COG", "label": "Republic of the Congo", "role": "destination"},
]


@pytest.mark.parametrize(
    ("whole_row", "expected"),
    [
        pytest.param(True, "country/COD", id="whole-row"),
        pytest.param(False, "country/COG", id="part-row-alone"),
    ],
)
def test_a_wholes_own_row_takes_precedence_over_its_parts(whole_row: bool, expected: str) -> None:
    """Both Congos are among the whole's recipients. With no row of the whole's, the view reads the
    part's.
    """

    def recipients(block: dict[str, Any]) -> None:
        block["resolved"]["entities"] += _CONGOS

    def whole_edit(block: dict[str, Any]) -> None:
        recipients(block)
        if whole_row:
            block["_bound_refs"] = [{"identity": "Congo", "text": "Congo", "refs": ["country/COD"]}]

    part_source, whole_source = _fixture_sources(
        "us_bilateral",
        part_rows=[("Congo", ["country/COG"])],
        part_edit=recipients,
        whole_edit=whole_edit,
    )
    view = named_by_part(whole_source, part_source, opened=None)

    found = resolve_name(Entity(name="Congo", role="recipient"), view)

    assert found is not None and found.ref == expected
    assert len([row for row in view.bound_refs if row.text == "Congo"]) == 1


def test_a_whole_reads_a_name_as_the_part_it_is_paired_with_binds_it_now() -> None:
    def recipients(block: dict[str, Any]) -> None:
        block["resolved"]["entities"] += _CONGOS

    congo = Entity(name="Congo", role="recipient")
    resolved = {}
    views = {}
    for ref in ("country/COG", "country/COD"):
        part_source, whole_source = _fixture_sources(
            "us_bilateral",
            part_rows=[("Congo", [ref])],
            part_edit=recipients,
            whole_edit=recipients,
        )
        views[ref] = named_by_part(whole_source, part_source, opened=None)
        found = resolve_name(congo, views[ref])
        resolved[ref] = None if found is None else found.ref

    assert resolved == {"country/COG": "country/COG", "country/COD": "country/COD"}
    refs = {r for row in views["country/COD"].bound_refs for r in row.refs}
    assert "country/COG" not in refs


async def test_a_whole_pin_an_earlier_release_compiled_is_asked_of_search_once(
    decision: DecisionFactory,
) -> None:
    """An earlier release compiled the pin by editing the part's identity, so its block states no
    derived whole.
    """
    surface = _SearchWhole("us_health_kenya")
    ctx = _FakeToolContext()
    block = json.loads(json.dumps(surface.recorded["part"]))
    old = _without_derived(surface.recorded["whole"])
    ctx.state[ALIGNED_PINS_STATE_KEY] = [
        AlignedPin(
            origin=block["spec_id"],
            option_ids=(),
            spec_id=old["spec_id"],
            digest={"spec_block": old},
            whole_axis="donor",
        ).model_dump(mode="json")
    ]

    result = await _share_over_every(
        cast(Any, surface), ctx, block, "donor", decision, year=2019, pooled=False
    )

    assert result["outcome"] == Outcome.OK.value, result
    assert len(surface.calls) == 1
    (held,) = [pin for pin in aligned_pins(ctx.state) if pin.whole_axis == "donor"]
    assert held.current
    assert len(ctx.state[ALIGNED_PINS_STATE_KEY]) == 1


def _unmarked(block: dict[str, Any]) -> dict[str, Any]:
    """No `/v2` part states `multilateral` or `holds_multilaterals`, so the copy's donors are read
    by the parties its definition binds.
    """
    copied = json.loads(json.dumps(block))
    resolved = copied["resolved"]
    for held in (
        *(resolved.get("entities") or ()),
        *(resolved.get("entity_groups") or {}).values(),
        *(resolved.get("role_axis_facts") or ()),
    ):
        held.pop("multilateral", None)
        held.pop("holds_multilaterals", None)
    return copied


@pytest.mark.parametrize(
    ("first", "second", "unmarked", "refused"),
    [
        # Multilateral ODA counts the DAC countries' core contributions, which IDA spends.
        pytest.param(
            "dac_countries_multilateral",
            "ida_health_to_kenya",
            None,
            "flow_scope:multilateral",
            id="multilateral-oda-and-ida",
        ),
        pytest.param(
            "dac_countries_contributions",
            "ida_health_to_kenya",
            None,
            "flow_scope:contributions",
            id="total-oda-and-ida",
        ),
        # Bilateral ODA counts the DAC countries' flows alone, and IDA's spending is not theirs.
        pytest.param(
            "dac_countries_bilateral", "ida_health_to_kenya", None, None, id="bilateral-oda"
        ),
        pytest.param(
            "us_health_to_kenya", "ida_health_to_kenya", None, None, id="us-bilateral-and-ida"
        ),
        # With no marker on IDA, its outflows may be a multilateral's.
        pytest.param(
            "dac_countries_multilateral",
            "ida_health_to_kenya",
            _PART,
            "flow_scope:multilateral",
            id="multilateral-oda-and-unmarked-ida",
        ),
        # With no marker on the DAC total, its bilateral ODA may be a multilateral's outflows, which
        # spend the contributions multilateral ODA counts.
        pytest.param(
            "dac_countries_bilateral",
            "dac_countries_multilateral",
            _TOTAL,
            "flow_scope:bilateral",
            id="unmarked-bilateral-oda-and-multilateral-oda",
        ),
        # The bilateral ODA of the two counts IDA's outflows, which spend the contributions
        # multilateral ODA counts.
        pytest.param(
            "dac_countries_and_ida_bilateral",
            "dac_countries_multilateral",
            None,
            "flow_scope:bilateral",
            id="bilateral-oda-of-dac-countries-and-ida-and-multilateral-oda",
        ),
        # The marker of the DAC set speaks for the donors it covers, and IDA beside it counts its
        # outflows.
        pytest.param(
            "dac_countries_unnamed_and_ida_bilateral",
            "dac_countries_multilateral",
            None,
            "flow_scope:bilateral",
            id="bilateral-oda-of-an-unnamed-set-and-ida-and-multilateral-oda",
        ),
        # The option counts core contributions alone and no reporter's flows, so both count one
        # stream.
        pytest.param(
            "dac_countries_multilateral",
            "dac_countries_multilateral_again",
            _PART,
            None,
            id="multilateral-oda-and-unmarked-multilateral-oda",
        ),
    ],
)
async def test_a_sum_with_a_multilaterals_outflows_is_refused_where_the_other_counts_its_funding(
    decision: DecisionFactory,
    first: str,
    second: str,
    unmarked: str | None,
    refused: str | None,
) -> None:
    """IDA's outflows spend the core contributions its funders paid, so a figure counting those
    contributions would count the money twice. No `/v2` part states whether a party is a
    multilateral, so a donor bound to no country may be one.

    `unmarked` names a figure shown without the version 1 markers. `refused` is the second figure
    and the option the first is counted on.
    """
    blocks = {
        _TOTAL: _SUM_BLOCKS[first],
        _PART: _SUM_BLOCKS[second],
    }
    if unmarked is not None:
        blocks[unmarked] = _unmarked(blocks[unmarked])
    ctx = _FakeToolContext()
    show_parts(ctx, *blocks.values())
    period = Period(start=2019, end=2019)

    result = await call_planner_tool(
        planner_tools(surface=WholeCompiles())["propose_plan"],
        question="How much did these two give in 2019, together?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            *(
                DatasetRequirement(
                    id=requirement_id,
                    decision_ids=["measure"],
                    measure=f"figure {requirement_id}",
                    entities=_named(block),
                    period=period,
                    source_spec_id=block["spec_id"],
                    scope_options=_keeping_its_own(block),
                )
                for requirement_id, block in blocks.items()
            ),
            SumOfRequirement(
                id=_SUM,
                decision_ids=["measure"],
                left=RequirementSide(input_id=_TOTAL),
                right=RequirementSide(input_id=_PART),
            ),
        ],
        tool_context=ctx,
    )

    if refused is None:
        assert result["outcome"] == Outcome.OK.value, result
        return
    assert result["code"] == ProblemCode.OPERATION_UNSUPPORTED.value, result
    assert result["detail"]["basis"] == {
        "spec_id": blocks[_PART]["spec_id"],
        "option_ids": [refused],
        "requirement_id": _PART,
        "step_id": _SUM,
    }
    assert load_plan(ctx.state) is None


# The donor set of the two rows states nothing of multilaterals on `/v2`.
_UNMARKED_DAC_DONORS = pytest.mark.xfail(
    strict=True,
    reason="no multilateral marker on /v2: a /v2 part names the DAC countries' total with "
    "no members and no holds_multilaterals, so alignment.bases._Origin.own_flows reads "
    "any reporters' money and the sum is refused as counting core contributions twice",
)


@pytest.mark.parametrize(
    ("second", "stated", "refused"),
    [
        pytest.param(
            "dac_countries_multilateral",
            True,
            None,
            id="rows-read-in-words",
            marks=_UNMARKED_DAC_DONORS,
        ),
        # Both rows read one DAC1 part, so counting the multilateral row as bilateral would add the
        # bilateral series to itself.
        pytest.param(
            "dac_countries_multilateral",
            False,
            None,
            id="rows-the-planner-compiled",
            marks=_UNMARKED_DAC_DONORS,
        ),
        # The total is of the same part, so it keeps its scope, which already has the bilateral
        # flows, and the sum is refused.
        pytest.param(
            "dac_countries_contributions", False, "flow_scope:bilateral", id="total-by-default"
        ),
    ],
)
async def test_a_sum_of_provider_rows_searched_in_words_keeps_each_row(
    decision: DecisionFactory, second: str, stated: bool, refused: str | None
) -> None:
    """Bilateral flows and core contributions count no money twice. Alignment never puts two rows of
    one part on one row.
    """
    blocks = {
        _TOTAL: _searched_in_words(_SUM_BLOCKS["dac_countries_bilateral"], stated=stated),
        _PART: _searched_in_words(_SUM_BLOCKS[second], stated=stated),
    }
    ctx = _FakeToolContext()
    show_parts(ctx, *blocks.values())

    result = await call_planner_tool(
        planner_tools(surface=compiles_among(*blocks.values()))["propose_plan"],
        question="How much US bilateral plus multilateral ODA was there in 2019?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            *(_dac_countries(rid, block) for rid, block in blocks.items()),
            SumOfRequirement(
                id=_SUM,
                decision_ids=["measure"],
                left=RequirementSide(input_id=_TOTAL),
                right=RequirementSide(input_id=_PART),
            ),
        ],
        tool_context=ctx,
    )

    if refused is not None:
        assert result["code"] == ProblemCode.OPERATION_UNSUPPORTED.value, result
        assert result["detail"]["basis"] == {
            "spec_id": blocks[_PART]["spec_id"],
            "option_ids": [refused],
            "requirement_id": _PART,
            "step_id": _SUM,
        }
        assert load_plan(ctx.state) is None
        return
    assert result["outcome"] == Outcome.OK.value, result
    assert _pins(ctx) == [(rid, block["spec_id"]) for rid, block in blocks.items()]


async def test_a_search_for_an_unpinned_input_is_shown_with_the_requests_warnings() -> None:
    """A warning on the answer covers its part too. The source has the answer's warnings first, as
    the compiler reads them.
    """
    block = _SUM_BLOCKS["dac_countries_bilateral"]
    part = {**block_part(block), "warnings": [{"code": "wide_scope", "detail": "m"}]}
    answer = {
        "release": RELEASE,
        "warnings": [{"code": "role_text_not_recognised", "detail": "m"}],
        "parts": [part],
    }

    class _Searches:
        async def call_tool(self, **_: Any) -> ToolCallResult:
            return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: answer})

    state: dict[str, Any] = {}
    async with route5_wholes(None, state):
        read = await planner_source_reads.pin_by_search(cast(Any, _Searches()), _unpinned())
    assert read is not None
    assert read(state) is None

    assert PIN_SOURCES_SLOT.read(state)[block["spec_id"]].warnings == (
        "role_text_not_recognised",
        "wide_scope",
    )


def _unpinned() -> pins_.Unpinned:
    return pins_.Unpinned(
        requirement_id="r",
        step_id="s",
        requirement_key="k",
        part={},
        asked_roles=(),
        open_roles=(),
    )


async def test_a_warning_stating_no_code_reads_the_same_on_both_pin_source_paths() -> None:
    """Both paths name it `unspecified`, as the digest does: the planner's search (`pin_by_search`)
    and the block the orchestrator stored (`_pin_sources`).
    """
    block = _SUM_BLOCKS["dac_countries_bilateral"]
    spec_id = block["spec_id"]
    warnings = [{"detail": "m"}, {"code": "wide_scope", "detail": "m"}]
    expected = ("unspecified", "wide_scope")
    part = {**block_part(block), "warnings": warnings}

    class _Searches:
        async def call_tool(self, **_: Any) -> ToolCallResult:
            answer = {"release": RELEASE, "parts": [part]}
            return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: answer})

    state: dict[str, Any] = {}
    async with route5_wholes(None, state):
        read = await planner_source_reads.pin_by_search(cast(Any, _Searches()), _unpinned())
    assert read is not None
    assert read(state) is None
    stored = _pin_sources(
        [SearchReading.model_validate({"text": "t", "status": "definite", "spec_id": spec_id})],
        [spec_id],
        blocks={spec_id: entry_block(part)},
        earlier=set(),
        warnings={spec_id: warnings},
    )

    assert PIN_SOURCES_SLOT.read(state)[spec_id].warnings == expected
    assert stored[spec_id].warnings == expected


@pytest.mark.parametrize("retryable", [True, False])
async def test_a_search_that_did_not_complete_is_asked_again_only_when_it_can_succeed(
    retryable: bool,
) -> None:
    class _Unreachable:
        async def call_tool(self, **_: Any) -> ToolCallResult:
            raise ToolSurfaceUnavailableError("data-mcp is down", retryable=retryable)

    read = await planner_source_reads.pin_by_search(cast(Any, _Unreachable()), _unpinned())
    state: dict[str, Any] = {}
    assert read is not None
    refusal = read(state)

    if retryable:
        assert refusal is not None
        assert refusal["code"] == ProblemCode.SURFACE_UNAVAILABLE.value
        assert searched_pins(state) == ()
    else:
        assert refusal is None
        assert [(pin.requirement_key, pin.status) for pin in searched_pins(state)] == [
            ("k", "refused")
        ]


async def test_a_search_against_a_server_that_is_down_is_asked_again() -> None:
    read = await planner_source_reads.pin_by_search(unreachable_surface(), _unpinned())
    state: dict[str, Any] = {}
    assert read is not None
    refusal = read(state)

    assert refusal is not None
    assert refusal["code"] == ProblemCode.SURFACE_UNAVAILABLE.value
    assert searched_pins(state) == ()


@pytest.mark.parametrize(
    ("stated", "realigned"),
    [
        pytest.param(True, None, id="rows-read-in-words", marks=_UNMARKED_DAC_DONORS),
        pytest.param(
            False,
            "flow_scope:bilateral",
            id="rows-the-planner-compiled",
            marks=_UNMARKED_DAC_DONORS,
        ),
    ],
)
def test_provider_rows_of_two_parts_read_in_words_keep_their_own(
    decision: DecisionFactory, stated: bool, realigned: str | None
) -> None:
    """Neither row would read the other's series, and Search read each in the words the planner
    searched, so each is stated.
    """
    blocks = {
        _TOTAL: _searched_in_words(_SUM_BLOCKS["dac_countries_bilateral"], stated=stated),
        _PART: _french_dac1(
            _searched_in_words(_SUM_BLOCKS["dac_countries_multilateral"], stated=stated)
        ),
    }
    ctx = _FakeToolContext()
    show_parts(ctx, *blocks.values())

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="How much US bilateral ODA plus France's multilateral ODA was there in 2019?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            *(_dac_countries(rid, block) for rid, block in blocks.items()),
            SumOfRequirement(
                id=_SUM,
                decision_ids=["measure"],
                left=RequirementSide(input_id=_TOTAL),
                right=RequirementSide(input_id=_PART),
            ),
        ],
        tool_context=ctx,
    )

    if realigned is not None:
        assert result["code"] == ProblemCode.BASES_UNALIGNED.value, result
        assert [(r["spec_id"], r["option_ids"]) for r in result["detail"]["realign"]] == [
            (blocks[_PART]["spec_id"], [realigned])
        ]
        return
    assert result["outcome"] == Outcome.OK.value, result
    assert _pins(ctx) == [(rid, block["spec_id"]) for rid, block in blocks.items()]


def _added(left: str, right: str) -> SumOfRequirement:
    return SumOfRequirement(
        id=_SUM,
        decision_ids=["measure"],
        left=RequirementSide(input_id=left),
        right=RequirementSide(input_id=right),
    )


@pytest.mark.parametrize(
    ("blocks", "steps", "realigned", "caveated"),
    [
        # One part, so the total counted as multilateral ODA would be the numerator's series and the
        # share 100%.
        pytest.param(
            {"first": _US_MULTILATERAL, "second": _US_TOTAL},
            [_share("first", "second")],
            None,
            [_SHARE],
            id="multilateral-over-total",
        ),
        pytest.param(
            {
                "first": _US_MULTILATERAL,
                "second": _searched_in_words(
                    _stated_provider(
                        json.loads(json.dumps(_SUM_BLOCKS["dac_countries_contributions"]))
                    )
                ),
            },
            [_share("first", "second")],
            None,
            [_SHARE],
            id="multilateral-over-stated-total",
        ),
        pytest.param(
            {"first": _US_MULTILATERAL, "second": _US_TOTAL},
            [_difference("first", "second")],
            None,
            [_COMPARE],
            id="multilateral-minus-total",
        ),
        # One CRS part, so counting the bilateral figure as inclusive would subtract a figure from
        # itself.
        pytest.param(
            {
                "first": _stated_provider(
                    json.loads(json.dumps(us_2023_block("health_inclusive")))
                ),
                "second": us_2023_block("health"),
            },
            [_difference("first", "second")],
            None,
            [_COMPARE],
            id="inclusive-minus-bilateral-health",
        ),
        # The comparison alone would move the total onto the multilateral row, and the share would
        # read it twice.
        pytest.param(
            {
                "first": _US_MULTILATERAL,
                "second": _US_TOTAL,
                "other": _french_dac1(_US_MULTILATERAL),
            },
            [_share("first", "second"), _difference("second", "other")],
            None,
            [_SHARE, _COMPARE],
            id="a-second-calculation-moves-the-total",
        ),
        # The share wants the total on the multilateral row and the comparison on the bilateral one,
        # and the first would read one series twice. Neither moves it in either step order.
        *(
            pytest.param(
                {
                    "first": _US_MULTILATERAL,
                    "second": _US_TOTAL,
                    "other": _french_dac1(
                        _searched_in_words(_SUM_BLOCKS["dac_countries_bilateral"])
                    ),
                },
                steps,
                None,
                [_SHARE, _COMPARE],
                id=f"two-calculations-want-the-total-on-two-rows-{order}",
            )
            for order, steps in (
                ("share-first", [_share("first", "second"), _difference("second", "other")]),
                ("comparison-first", [_difference("second", "other"), _share("first", "second")]),
            )
        ),
        # The share alone would move the bilateral row onto the multilateral one, and the sum would
        # add one series to itself.
        pytest.param(
            {
                "first": _searched_in_words(_SUM_BLOCKS["dac_countries_bilateral"], stated=False),
                "second": _searched_in_words(
                    _SUM_BLOCKS["dac_countries_multilateral"], stated=False
                ),
                "other": _french_dac1(_US_MULTILATERAL),
            },
            [_added("first", "second"), _share(_SUM, "other")],
            None,
            [_SUM, _SHARE],
            id="a-share-of-a-sum-moves-a-sum-input",
            marks=_UNMARKED_DAC_DONORS,
        ),
        # The aggregate only reduces rows, so the total counted as multilateral ODA would still
        # divide one series by itself.
        pytest.param(
            {"first": _US_MULTILATERAL, "second": _US_TOTAL},
            [
                _reduced("by_year", "first", Reduction.SUM, (GroupBy.PERIOD,)),
                _share("by_year", "second"),
            ],
            None,
            [_SHARE],
            id="multilateral-by-year-over-total",
        ),
        # Different parts, so the total moves to the narrower part's scope.
        pytest.param(
            {
                "first": _searched_in_words(_SUM_BLOCKS["us_health_to_kenya"]),
                "second": _US_TOTAL,
            },
            [_share("first", "second")],
            [("second", "flow_scope:bilateral")],
            [],
            id="health-over-total",
        ),
    ],
)
async def test_two_sides_never_read_one_series(
    decision: DecisionFactory,
    blocks: dict[str, dict[str, Any]],
    steps: list[EvidenceRequirement],
    realigned: list[tuple[str, str]] | None,
    caveated: list[str],
) -> None:
    """Where two inputs read one part, one compiled onto the other's row is the other's dataset, so
    every pin is kept and each calculation in `caveated` states what its inputs count.
    `realigned` is each input moved and the option route 5 counts it on.
    """
    ctx = _FakeToolContext()
    show_parts(ctx, *blocks.values())
    surface = compiles_among(*blocks.values())

    result = await call_planner_tool(
        planner_tools(surface=surface)["propose_plan"],
        question="What share of US ODA goes to multilaterals?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            *(_dac_countries(rid, block) for rid, block in blocks.items()),
            *steps,
        ],
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    if realigned is not None:
        assert [(c["spec_id"], c["scope_options"]) for c in surface.calls] == [
            (blocks[rid]["spec_id"], [option]) for rid, option in realigned
        ]
        return
    assert _pins(ctx) == [
        (rid, _over_period(block, Period(start=2019, end=2019))) for rid, block in blocks.items()
    ]
    plan = load_plan(ctx.state)
    assert plan is not None
    differ = {d.slot for d in plan.decisions if d.caveat == "providers_differ"}
    assert [
        step_id for step_id in caveated if differ & set(plan.requirement(step_id).decision_ids)
    ] == caveated


_US_TOTAL_ENTITY = _named(_US_TOTAL)[0].name
# The same words for both inputs.
_UNPINNED = {"source_spec_id": None, "measure": "US ODA"}


@pytest.mark.parametrize(
    ("blocks", "updates", "steps", "refused"),
    [
        # The planner pins the DAC1 total on both sides, so the share would divide one series by
        # itself and answer 100%.
        pytest.param(
            {"first": _US_TOTAL, "second": _US_TOTAL},
            {},
            [_share("first", "second")],
            ("first", "second"),
            id="total-over-itself",
        ),
        # Each unpinned input sends Search the same words, so both settle on one series.
        pytest.param(
            {"first": _US_TOTAL, "second": _US_TOTAL},
            {"first": _UNPINNED, "second": _UNPINNED},
            [_share("first", "second")],
            ("first", "second"),
            id="total-over-itself-unpinned",
        ),
        # The one entity the filter keeps is all the series has, so it keeps every row.
        pytest.param(
            {"first": _US_TOTAL, "second": _US_TOTAL},
            {},
            [
                ShareOfRequirement(
                    id=_SHARE,
                    decision_ids=["measure"],
                    numerator=RequirementSide(input_id="first", entity=_US_TOTAL_ENTITY),
                    denominator=RequirementSide(input_id="second"),
                )
            ],
            ("first", "second"),
            id="total-at-its-only-entity-over-itself",
        ),
        pytest.param(
            {"first": _US_TOTAL, "second": _US_TOTAL},
            {},
            [
                _reduced("by_year", "first", Reduction.SUM, (GroupBy.PERIOD,)),
                _share("by_year", "second"),
            ],
            ("by_year", "second"),
            id="total-by-year-over-itself",
        ),
        pytest.param(
            {"first": _US_TOTAL, "second": _US_TOTAL},
            {
                "first": {"period": Period(start=2019, end=2020)},
                "second": {"period": Period(start=2018, end=2019)},
            },
            [
                QuotientRequirement(
                    id=_SHARE,
                    decision_ids=["measure"],
                    numerator=RequirementSide(input_id="first"),
                    denominator=RequirementSide(input_id="second"),
                )
            ],
            None,
            id="growth-over-another-year",
        ),
        pytest.param(
            {"first": _US_MULTILATERAL, "second": _US_TOTAL},
            {},
            [_share("first", "second")],
            None,
            id="part-over-whole",
        ),
        pytest.param(
            {"first": _US_TOTAL, "second": _french_dac1(_US_TOTAL)},
            {},
            [_share("first", "second")],
            None,
            id="two-series",
        ),
    ],
)
async def test_a_share_of_one_series_over_itself_is_refused(
    decision: DecisionFactory,
    blocks: dict[str, dict[str, Any]],
    updates: dict[str, dict[str, Any]],
    steps: list[EvidenceRequirement],
    refused: tuple[str, str] | None,
) -> None:
    """The planner is told to search for the numerator's part in Search's words for the other
    provider scopes, never by an option id it cannot compile.
    """
    ctx = _FakeToolContext()
    show_parts(ctx, *{block["spec_id"]: block for block in blocks.values()}.values())

    result = await call_planner_tool(
        planner_tools(surface=compiles_among(*blocks.values()))["propose_plan"],
        question="What share of US ODA went to multilateral organisations?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts(
            [
                decision(),
                decision(
                    slot="multilateral_scope",
                    description="Which provider scope to measure for multilateral organisations",
                    options=["core contributions to multilaterals", "all multilateral ODA"],
                    chosen="core contributions to multilaterals",
                    rationale="The question asks for core contributions to multilaterals.",
                ),
            ]
        ),
        evidence_requirements=[
            *(
                _dac_countries(rid, block).model_copy(update=updates.get(rid, {}))
                for rid, block in blocks.items()
            ),
            *(
                step.model_copy(update={"decision_ids": ("measure", "multilateral_scope")})
                if step.id == _SHARE
                else step
                for step in steps
            ),
        ],
        tool_context=ctx,
    )

    if refused is None:
        assert result["outcome"] == Outcome.OK.value, result
        return
    assert result["outcome"] == Outcome.INVALID_INPUT.value, result
    assert result["code"] == ProblemCode.SHARE_OF_ITSELF.value, result
    numerator, denominator = refused
    assert result["detail"] == {
        "requirement_id": _SHARE,
        "numerator": numerator,
        "denominator": denominator,
    }
    assert load_plan(ctx.state) is None
    provider = next(
        choice
        for choice in _US_TOTAL["resolved"]["scope_choices"]["choices"]
        if choice["axis"] == "flow_scope"
    )
    others = [o for o in provider["options"] if o["option_id"] != provider["active"]]
    assert not [o for o in others if o["option_id"] in result["message"]]
    if updates.get("first", {}).get("source_spec_id", True) is not None:
        assert [o for o in others if o["label"] in result["message"]], result["message"]


# The US donor total on `TOTAL`'s part, counted net by default.
_TOTAL_NET_DEFAULT = f"spec_{'7' * 32}"


def _recipients(requirement_id: str, input_id: str, *names: str) -> FilterRequirement:
    return FilterRequirement(
        id=requirement_id,
        decision_ids=["measure"],
        input_id=input_id,
        predicates=(EntityIn(names=names, role="recipient"),),
    )


_BY_PERIOD_AND_ENTITY = (GroupBy.PERIOD, GroupBy.ENTITY)


@pytest.mark.parametrize(
    ("steps", "realigned"),
    [
        # A total of gross disbursements less an average of net ones: the operations differ, so
        # aligning on gross reads no series twice.
        pytest.param(
            [
                _reduced("one", "first", Reduction.SUM),
                _reduced("two", "second", Reduction.MEAN),
                _difference("one", "two"),
            ],
            "measure_basis:gross",
            id="total-less-average",
        ),
        # Aligned, the sides would read one series and the difference would be 0, so each keeps its
        # basis.
        pytest.param(
            [
                _reduced("one", "first", Reduction.SUM),
                _reduced("two", "second", Reduction.SUM),
                _difference("one", "two"),
            ],
            None,
            id="total-less-total",
        ),
        # The peak is a figure of its own, so the net input is counted on gross.
        pytest.param(
            [
                _reduced("one", "first", Reduction.MAX),
                _reduced("two", "second", Reduction.SUM),
                _share("one", "two"),
            ],
            "measure_basis:gross",
            id="peak-year-over-total",
        ),
        # The denominator's sum folds Ghana and Kenya into one figure a year, so the two sides read
        # different data.
        pytest.param(
            [
                _reduced("one", "first", Reduction.SUM, _BY_PERIOD_AND_ENTITY),
                _reduced("two", "second", Reduction.SUM, (GroupBy.PERIOD,)),
                _share("one", "two"),
            ],
            "measure_basis:gross",
            id="each-recipient-over-recipients-summed",
        ),
        pytest.param(
            [
                _reduced("two", "second", Reduction.SUM, (GroupBy.PERIOD,)),
                ShareOfRequirement(
                    id=_SHARE,
                    decision_ids=["measure"],
                    numerator=RequirementSide(input_id="first"),
                    denominator=RequirementSide(input_id="two"),
                    axis="recipient",
                    denominator_scope=DenominatorScope.POOLED,
                ),
            ],
            "measure_basis:gross",
            id="keyed-share-of-recipients-summed",
        ),
        pytest.param(
            [
                _reduced("one", "first", Reduction.SUM, _BY_PERIOD_AND_ENTITY),
                _reduced("two", "second", Reduction.SUM, _BY_PERIOD_AND_ENTITY[::-1]),
                _difference("one", "two"),
            ],
            None,
            id="group-by-in-another-order",
        ),
        pytest.param(
            [
                _recipients("one", "first", "Ghana", "Kenya"),
                _recipients("two", "second", "Kenya", "Ghana"),
                _difference("one", "two"),
            ],
            None,
            id="recipients-in-another-order",
        ),
        # A filter keeping every recipient its input names keeps every row.
        pytest.param(
            [_recipients("two", "second", "Ghana", "Kenya"), _difference("first", "two")],
            None,
            id="filter-keeping-every-row",
        ),
        pytest.param(
            [_recipients("two", "second", "Ghana"), _difference("first", "two")],
            "measure_basis:gross",
            id="filter-keeping-one-recipient",
        ),
    ],
)
async def test_sides_read_one_series_only_through_one_derivation(
    decision: DecisionFactory, steps: list[EvidenceRequirement], realigned: str | None
) -> None:
    """Alignment keeps two sides apart only where their whole derivations would read one series once
    route 5 compiles the net input on gross. That takes every operation, parameter and entity
    selector alike, in any order that computes the same. Elsewhere the net input is realigned on
    gross.
    """
    gross = basis_block(TOTAL, narrow=False, active="measure_basis:gross", provenance="explicit")
    net = json.loads(
        json.dumps(
            basis_block(_TOTAL_NET_DEFAULT, narrow=False, active="measure_basis:net")
        ).replace(f"{_TOTAL_NET_DEFAULT}_base", f"{TOTAL}_base")
    )
    ctx = _FakeToolContext()
    show_parts(ctx, gross, net)
    question = "How does US gross ODA over 2015-2023 compare with its yearly average?"
    ctx.state[ASKS_STATE_KEY] = [question]
    ctx.state[ASKS_ACROSS_YEARS_STATE_KEY] = [0]

    def dataset(requirement_id: str, pin: str) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure="US total ODA",
            entities=[
                Entity(name="United States", role="donor"),
                Entity(name="Ghana", role="recipient"),
                Entity(name="Kenya", role="recipient"),
            ],
            period=Period(start=2015, end=2023),
            source_spec_id=pin,
        )

    surface = CompilesAmong(gross, net) if realigned is None else None
    answer = call_planner_tool(
        planner_tools(surface=surface)["propose_plan"],
        question=question,
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        answered=[AskAnswer(ask=0, outputs=(steps[-1].id,))],
        evidence_requirements=[
            dataset("first", TOTAL),
            dataset("second", _TOTAL_NET_DEFAULT),
            *steps,
        ],
        tool_context=ctx,
    )
    result = answer if surface is None else await answer

    if realigned is not None:
        assert result.get("code") == ProblemCode.BASES_UNALIGNED.value, result
        assert [(r["spec_id"], r["option_ids"]) for r in result["detail"]["realign"]] == [
            (_TOTAL_NET_DEFAULT, [realigned])
        ]
        return
    assert result["outcome"] == Outcome.OK.value, result
    period = Period(start=2015, end=2023)
    assert _pins(ctx) == [
        ("first", held_copy_id(gross, period)),
        ("second", held_copy_id(net, period)),
    ]
    plan = load_plan(ctx.state)
    assert plan is not None
    differ = {d.slot for d in plan.decisions if d.caveat == "bases_differ"}
    assert differ & set(plan.requirement(steps[-1].id).decision_ids)


@pytest.mark.parametrize(
    ("wholes", "kept_apart"),
    [
        # Each declared whole is its own series.
        pytest.param(("whole_a", "whole_b"), False, id="two-wholes"),
        # One whole on both sides is one series.
        pytest.param(("whole_a", "whole_a"), True, id="one-whole-twice"),
    ],
)
def test_two_unpinned_leaves_read_one_series_only_when_they_are_one_leaf(
    wholes: tuple[str, str], kept_apart: bool
) -> None:
    """A declared whole has no basis and no reads
    (`harness.agents.planner.submit.alignment.bases.Reads`) while alignment runs, and two
    different wholes count different totals.
    """
    gross = basis_block(TOTAL, narrow=False, active="measure_basis:gross", provenance="explicit")
    net = json.loads(
        json.dumps(
            basis_block(_TOTAL_NET_DEFAULT, narrow=False, active="measure_basis:net")
        ).replace(f"{_TOTAL_NET_DEFAULT}_base", f"{TOTAL}_base")
    )
    reads = bases_.Reads.of(
        DatasetRequirement(
            id="first",
            decision_ids=["measure"],
            measure="US total ODA",
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2015, end=2023),
            source_spec_id=TOTAL,
        ),
        None,
    )

    def basis(requirement_id: str, block: dict[str, Any]) -> Any:
        origin = bases_.held_origin(
            block["spec_id"],
            bases_.SourceReadings.of_shown({block["spec_id"]: held_part(block)}),
        )
        assert origin is not None
        choice = origin.axes["measure_basis"]
        assert choice.active is not None
        return bases_.InputBasis(
            requirement_id=requirement_id,
            pin=block["spec_id"],
            choice=choice,
            active=choice.active.id,
            stated=False,
            held=origin,
            reads=reads,
        )

    group = bases_.InputGroup(
        members=frozenset({"first", "second", *wholes}),
        sides=(
            bases_.Derivation(b"s", (("first", TOTAL), (wholes[0], None))),
            bases_.Derivation(b"s", (("second", _TOTAL_NET_DEFAULT), (wholes[1], None))),
        ),
    )

    first = basis("first", gross)
    moved = derivations._sides_one_series(
        group,
        {"first": first, "second": basis("second", net)},
        {"first": reads, "second": reads},
        "measure_basis",
        {},
        {"second": {"measure_basis:gross"}},
        compiles={(_TOTAL_NET_DEFAULT, ("measure_basis:gross",)): first.held.series},
    )

    assert moved == ({("second", "measure_basis:gross")} if kept_apart else set())


def test_a_chain_reading_each_step_twice_is_derived_once_per_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each of ten levels reads the one below twice, so deriving each read anew would take 3 *
    (2**10 - 1) derivations.
    """
    depth = 10
    derived: list[str] = []
    canonical = derivations._canonical

    def counted(requirement: EvidenceRequirement) -> dict[str, Any]:
        derived.append(requirement.id)
        return canonical(requirement)

    monkeypatch.setattr(derivations, "_canonical", counted)
    requirements: dict[str, EvidenceRequirement] = {
        "s0": DatasetRequirement(
            id="s0",
            decision_ids=["measure"],
            measure="US total ODA",
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2015, end=2023),
            source_spec_id=TOTAL,
        )
    }
    for level in range(1, depth + 1):
        for reduction in (Reduction.MAX, Reduction.MIN):
            requirements[f"{reduction.value}{level}"] = AggregateRequirement(
                id=f"{reduction.value}{level}",
                decision_ids=["measure"],
                input_id=f"s{level - 1}",
                reduction=reduction,
                group_by=(GroupBy.PERIOD,),
            )
        requirements[f"s{level}"] = SumOfRequirement(
            id=f"s{level}",
            decision_ids=["measure"],
            left=RequirementSide(input_id=f"max{level}"),
            right=RequirementSide(input_id=f"min{level}"),
        )

    found = derivations._derivation(
        RequirementSide(input_id=f"s{depth}"), requirements, lambda _pin: None
    )

    assert sorted(derived) == sorted(set(requirements) - {"s0"})
    assert found.leaves == (("s0", TOTAL),)


_US_DONOR = Entity(name="United States", role="donor")


@pytest.mark.parametrize(
    ("both_reads", "second_reads", "served_count"),
    [
        pytest.param({}, {"period": Period(start=2019, end=2023)}, 1, id="another-period"),
        pytest.param(
            {},
            {"entities": [_US_DONOR, Entity(name="Ghana", role="recipient")]},
            1,
            id="another-recipient",
        ),
        pytest.param(
            {"entities": [_US_DONOR]}, {"across": ("recipient",)}, 1, id="across-recipients"
        ),
        pytest.param(
            {},
            {"breakdown": Breakdown(dimension=BreakdownDimension.SECTOR, level=0)},
            1,
            id="by-sector",
        ),
        # A family whose axes are not summable takes this reading by default.
        pytest.param(
            {"stat_vars": StatVarReading.SUM},
            {"stat_vars": StatVarReading.SEPARATE},
            2,
            id="separate-stat-vars",
        ),
    ],
)
def test_one_part_over_other_years_or_entities_is_aligned(
    decision: DecisionFactory,
    both_reads: dict[str, Any],
    second_reads: dict[str, Any],
    served_count: int,
) -> None:
    """Two pins of one part read one series only over one period and one set of entities, into one
    frame (`across`, `breakdown`, `stat_vars`).
    """
    gross, net = (
        json.loads(
            json.dumps(basis_block(spec_id, narrow=False, active=active, provenance=provenance))
            .replace(f"{spec_id}_base", f"{TOTAL}_base")
            .replace('"served_count": 1', f'"served_count": {served_count}')
        )
        for spec_id, active, provenance in (
            (TOTAL, "measure_basis:gross", "explicit"),
            (_TOTAL_NET_DEFAULT, "measure_basis:net", "default"),
        )
    )
    ctx = _FakeToolContext()
    show_parts(ctx, gross, net)
    question = "How does US gross ODA to Ghana and Kenya compare with net ODA?"
    ctx.state[ASKS_STATE_KEY] = [question]
    reads: dict[str, Any] = {
        "entities": [
            Entity(name="United States", role="donor"),
            Entity(name="Ghana", role="recipient"),
            Entity(name="Kenya", role="recipient"),
        ],
        "period": Period(start=2015, end=2023),
        **both_reads,
    }

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question=question,
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        answered=[AskAnswer(ask=0, outputs=(_COMPARE,))],
        evidence_requirements=[
            DatasetRequirement(
                id="first",
                decision_ids=["measure"],
                measure="US total ODA",
                source_spec_id=TOTAL,
                **reads,
            ),
            DatasetRequirement(
                id="second",
                decision_ids=["measure"],
                measure="US total ODA",
                source_spec_id=_TOTAL_NET_DEFAULT,
                **(reads | second_reads),
            ),
            _difference("first", "second"),
        ],
        tool_context=ctx,
    )

    assert result.get("code") == ProblemCode.BASES_UNALIGNED.value, result
    assert [(r["spec_id"], r["option_ids"]) for r in result["detail"]["realign"]] == [
        (_TOTAL_NET_DEFAULT, ["measure_basis:gross"])
    ]


@pytest.mark.parametrize(
    ("other_across", "realigned"),
    [
        # Aligned on gross, the two sides would be one series.
        pytest.param((), False, id="one-frame"),
        # One takes US aid to each recipient and the other its total, so the sides differ whatever
        # the first leaves count.
        pytest.param(("recipient",), True, id="another-frame"),
    ],
)
async def test_leaves_with_no_choice_read_one_series_only_in_one_frame(
    decision: DecisionFactory, other_across: tuple[str, ...], realigned: bool
) -> None:
    """The second leaf of each sum pins one `spec_id` with no basis choice. The two read one series
    only where they read that pin alike, in one frame.
    """
    gross, net = (
        json.loads(
            json.dumps(
                basis_block(spec_id, narrow=False, active=active, provenance=provenance)
            ).replace(f"{spec_id}_base", f"{TOTAL}_base")
        )
        for spec_id, active, provenance in (
            (TOTAL, "measure_basis:gross", "explicit"),
            (_TOTAL_NET_DEFAULT, "measure_basis:net", "default"),
        )
    )
    unchosen = f"spec_{'8' * 32}"
    plain = basis_block(unchosen, narrow=False, active="measure_basis:net")
    plain["resolved"] = {
        key: value for key, value in plain["resolved"].items() if key != "scope_choices"
    }
    ctx = _FakeToolContext()
    show_parts(ctx, gross, net, plain)
    question = "How does US gross ODA plus its loans compare with net ODA plus its loans?"
    ctx.state[ASKS_STATE_KEY] = [question]

    def dataset(requirement_id: str, pin: str, across: tuple[str, ...] = ()) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure="US total ODA",
            entities=[_US_DONOR],
            across=across,
            period=Period(start=2015, end=2023),
            source_spec_id=pin,
        )

    def plus(requirement_id: str, left: str, right: str) -> SumOfRequirement:
        return SumOfRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            left=RequirementSide(input_id=left),
            right=RequirementSide(input_id=right),
        )

    surface = None if realigned else CompilesAmong(gross, net)
    answer = call_planner_tool(
        planner_tools(surface=surface)["propose_plan"],
        question=question,
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        answered=[AskAnswer(ask=0, outputs=(_COMPARE,))],
        evidence_requirements=[
            dataset("first", TOTAL),
            dataset("second", _TOTAL_NET_DEFAULT),
            dataset("first_plus", unchosen),
            dataset("second_plus", unchosen, other_across),
            plus("first_sum", "first", "first_plus"),
            plus("second_sum", "second", "second_plus"),
            _difference("first_sum", "second_sum"),
        ],
        tool_context=ctx,
    )
    result = answer if surface is None else await answer

    if realigned:
        assert result.get("code") == ProblemCode.BASES_UNALIGNED.value, result
        assert [(r["spec_id"], r["option_ids"]) for r in result["detail"]["realign"]] == [
            (_TOTAL_NET_DEFAULT, ["measure_basis:gross"])
        ]
        return
    assert result.get("outcome") == Outcome.OK.value, result
    period = Period(start=2015, end=2023)
    assert _pins(ctx) == [
        ("first", held_copy_id(gross, period)),
        ("second", held_copy_id(net, period)),
        ("first_plus", held_copy_id(plain, period)),
        ("second_plus", held_copy_id(plain, period)),
    ]


def test_sides_on_one_series_before_alignment_move_together(decision: DecisionFactory) -> None:
    """The two sides read one series before alignment, so moving both onto gross, as the share's
    group asks, puts them on no series they were not on.
    """
    first_net = f"spec_{'8' * 32}"
    france = f"spec_{'9' * 32}"
    blocks = [
        json.loads(
            json.dumps(basis_block(spec_id, narrow=False, active="measure_basis:net")).replace(
                f"{spec_id}_base", f"{TOTAL}_base"
            )
        )
        for spec_id in (first_net, _TOTAL_NET_DEFAULT)
    ]
    blocks.append(
        basis_block(france, narrow=False, active="measure_basis:gross", provenance="explicit")
    )
    ctx = _FakeToolContext()
    show_parts(ctx, *blocks)

    def dataset(requirement_id: str, pin: str) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure="total ODA",
            entities=[Entity(name="United States", role="donor")],
            period=Period(start=2015, end=2023),
            source_spec_id=pin,
        )

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="How does US ODA compare with itself, and as a share of France's gross ODA?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            dataset("first", first_net),
            dataset("second", _TOTAL_NET_DEFAULT),
            dataset("france", france),
            _difference("first", "second"),
            _share("second", "france"),
        ],
        tool_context=ctx,
    )

    assert result.get("code") == ProblemCode.BASES_UNALIGNED.value, result
    assert sorted((r["spec_id"], r["option_ids"]) for r in result["detail"]["realign"]) == [
        (_TOTAL_NET_DEFAULT, ["measure_basis:gross"]),
        (first_net, ["measure_basis:gross"]),
    ]


# Two definitions of Guatemala's GDP, as data-mcp stored them: over every year with data, and over
# 1960-2024. They differ only in `requested_window`.
_GDP_ALL, _GDP_1960_2024 = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "turn" / "gdp_guatemala_definitions.json").read_text()
)


@pytest.fixture
def gdp_on_record() -> Iterator[None]:
    recorded = RecordedIdentity(identity=_GDP_ALL["identity"])
    token = current_recorded_identity.set({_GDP_ALL["spec_id"]: recorded}.get)
    yield
    current_recorded_identity.reset(token)


def _propose_gdp(
    tools: dict[str, PlannerTool],
    ctx: _FakeToolContext,
    decision: Decision,
    requirements: RequirementPair,
    period: Period,
    *,
    amends_version: int | None = None,
) -> dict[str, object]:
    dataset, derived = requirements
    pinned = dataset.model_copy(update={"source_spec_id": _GDP_ALL["spec_id"], "period": period})
    return _propose_one(tools, ctx, decision, [pinned, derived], amends_version=amends_version)


@pytest.mark.usefixtures("gdp_on_record")
def test_two_pins_of_one_dataset_over_one_period_keep_their_own_decisions(
    decision: DecisionFactory, requirement: Callable[..., DatasetRequirement]
) -> None:
    """Route 5's copy of the first over 1960-2024 is the second's dataset, so both pin that dataset
    and no copy is recorded.
    """
    every, period = _GDP_ALL["spec_id"], _GDP_1960_2024["spec_id"]
    window = {"kind": "range", "from": 1960, "to": 2024}
    copy = WindowedPin(
        spec_id=period, identity=_GDP_1960_2024["identity"], windowed_from=every, block={}
    )
    minted = MintedWindow(origin=every, window=window, windowed=copy)
    pins = (every, period)
    plan = Plan(
        question="q",
        answer_mode=AnswerMode.SERIES,
        decisions=[
            decision(),
            *(
                decision(slot=search_pin_slot(pin), fixes=DecisionFixes(source_spec_id=pin))
                for pin in pins
            ),
        ],
        evidence_requirements=[
            requirement(
                id=f"gdp_{index}",
                source_spec_id=pin,
                period=Period(start=1960, end=2024),
                decision_ids=["measure", search_pin_slot(pin)],
            )
            for index, pin in enumerate(pins)
        ],
    )
    shown = {pin: PinSource(settled=True) for pin in pins}

    windowed, copies = _window_pins(
        plan,
        shown=shown,
        copies={},
        minted={minted.key: minted},
        definition_lookup=None,
        narrowed=(),
    )

    assert copies == []
    assert [
        (r.source_spec_id, r.decision_ids)
        for r in windowed.evidence_requirements
        if isinstance(r, DatasetRequirement)
    ] == [(period, ("measure", search_pin_slot(pin))) for pin in pins]
    assert windowed.decisions == plan.decisions


def _source_pin(plan: Plan | None) -> str | None:
    assert plan is not None
    (dataset,) = [
        item for item in plan.evidence_requirements if isinstance(item, DatasetRequirement)
    ]
    return dataset.source_spec_id


@pytest.mark.usefixtures("gdp_on_record")
def test_propose_plan_pins_a_recorded_identity_over_the_requirements_period(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The copy is pinned, so no search is needed to find it."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    _show(ctx, _GDP_ALL["spec_id"], earlier_turn=True)

    result = _propose_gdp(tools, ctx, decision(), requirements, Period(start=1960, end=2024))

    assert result["outcome"] == Outcome.OK.value, result
    (copy,) = WINDOWED_PINS_SLOT.read(ctx.state).values()
    plan = load_plan(ctx.state)
    assert _source_pin(plan) == copy.spec_id != _GDP_ALL["spec_id"]
    assert plan is not None
    assert plan.decisions == (decision(),)
    assert copy.windowed_from == _GDP_ALL["spec_id"]
    assert copy.identity["window"] == {"kind": "range", "from": 1960, "to": 2024}


@pytest.mark.usefixtures("gdp_on_record")
def test_an_amendment_reasons_about_a_recorded_pin_by_the_spec_id_shown(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _show(ctx, _GDP_ALL["spec_id"], earlier_turn=True)
    first = _propose_gdp(tools, ctx, decision(), requirements, Period(start=1960, end=2024))
    assert first["outcome"] == Outcome.OK.value, first

    second = _propose_gdp(
        tools,
        ctx,
        decision(),
        requirements,
        Period(start=2000, end=2024),
        amends_version=int(first["version"]),
    )

    assert second["outcome"] == Outcome.OK.value, second
    (copy,) = WINDOWED_PINS_SLOT.read(ctx.state).values()
    assert _source_pin(load_plan(ctx.state)) == copy.spec_id
    assert copy.windowed_from == _GDP_ALL["spec_id"]
    assert copy.identity["window"] == {"kind": "range", "from": 2000, "to": 2024}


def test_propose_plan_keeps_a_pin_with_no_identity_on_record(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _show(ctx, _GDP_ALL["spec_id"], earlier_turn=True)

    result = _propose_gdp(tools, ctx, decision(), requirements, Period(start=1960, end=2024))

    assert result["outcome"] == Outcome.OK.value, result
    assert _source_pin(load_plan(ctx.state)) == _GDP_ALL["spec_id"]
    assert WINDOWED_PINS_SLOT.read(ctx.state) == {}


def test_a_windowed_pin_stored_with_member_lists_is_left_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A session stored by an earlier release has a copy with `stat_vars`, which `WindowedPin` does
    not have.
    """
    kept = WindowedPin(
        spec_id=_GDP_1960_2024["spec_id"],
        identity=_GDP_1960_2024["identity"],
        windowed_from=_GDP_ALL["spec_id"],
    )
    stale = kept.model_dump(mode="json") | {"spec_id": "spec_" + "9" * 32, "stat_vars": ["GDP"]}
    state: dict[str, Any] = {WINDOWED_PINS_STATE_KEY: [stale, kept.model_dump(mode="json")]}

    with caplog.at_level(logging.WARNING, logger="harness.plan.state.plan_slots"):
        held = WINDOWED_PINS_SLOT.read(state)

    assert held == {kept.spec_id: kept}
    (logged,) = caplog.records
    assert logged.levelno == logging.WARNING
    assert logged.args == (WINDOWED_PINS_STATE_KEY, 1, "stat_vars")


def _period_decision(**fixes: object) -> dict[str, object]:
    """With `fixes` as given."""
    return {
        "slot": "window",
        "description": "Which years to cover.",
        "options": ["2015 to 2024", "2010 to 2024"],
        "chosen": "2015 to 2024",
        "resolved_by": "planner_default",
        "rationale": "The years every source reports.",
        **fixes,
    }


def test_a_decision_naming_its_fields_records_the_plan_its_values_would(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """`fixes` names the fields, and the values come off the requirements citing it."""
    dataset, derived = requirements
    assert isinstance(dataset, DatasetRequirement)
    cited = [dataset.model_copy(update={"decision_ids": ("measure", "window")}), derived]
    ctx = _FakeToolContext()

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[*drafts([decision()]), _period_decision(fixes=["period", "unit"])],
        evidence_requirements=cited,
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value
    recorded = load_plan(ctx.state)
    assert recorded is not None
    stated = Plan(
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[
            decision(),
            Decision.model_validate(
                _period_decision(fixes=DecisionFixes(period=dataset.period, unit=dataset.unit))
            ),
        ],
        evidence_requirements=cited,
    )
    assert recorded.decisions == stated.decisions
    assert plan_revision(recorded) == plan_revision(stated)
    (period,) = periods(recorded)
    assert (period.decision, period.assumed) == ("window", True)


@pytest.mark.parametrize(
    ("fixes", "options", "derived_cites", "unpriced_cites"),
    [
        (["reduction"], ["sum", "mean"], (), ()),
        (["reduction"], ["sum", "mean"], ("window",), ()),
        (["unit"], ["2015 to 2024", "2010 to 2024"], (), ("window",)),
    ],
    ids=["field_the_kind_lacks", "values_disagree", "partly_stated"],
)
def test_a_field_its_requirements_do_not_settle_is_left_off_the_decision(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    requirements: RequirementPair,
    derived_requirement: DerivedRequirementFactory,
    fixes: list[str],
    options: list[str],
    derived_cites: tuple[str, ...],
    unpriced_cites: tuple[str, ...],
) -> None:
    """A named field no citing requirement states, or two state differently, has no one value."""
    dataset, derived = requirements
    ctx = _FakeToolContext()

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        decisions=[
            *drafts([decision()]),
            _period_decision(fixes=fixes, options=options, chosen=options[0]),
        ],
        evidence_requirements=[
            dataset.model_copy(update={"decision_ids": ("measure", "window")}),
            derived.model_copy(update={"decision_ids": ("measure", *derived_cites)}),
            derived_requirement(
                id="second_totals",
                reduction=Reduction.MEAN,
                decision_ids=("measure", *derived_cites),
            ),
            requirement(id="unpriced", unit=None, decision_ids=("measure", *unpriced_cites)),
        ],
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert next(d for d in plan.decisions if d.slot == "window").fixes is None


def test_a_decision_naming_the_pin_is_refused_as_invalid_data(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """`source_spec_id` is code's to write."""
    dataset, derived = requirements
    ctx = _FakeToolContext()

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[*drafts([decision()]), _period_decision(fixes=["source_spec_id"])],
        evidence_requirements=[dataset, derived],
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.INVALID_INPUT.value
    assert PLAN_STATE_KEY not in ctx.state


@pytest.mark.parametrize("raw", [42, True])
def test_requirements_that_are_no_list_are_an_invalid_plan(
    decision: DecisionFactory, raw: object
) -> None:
    """`convert_arguments` passes a value that is no list unconverted."""
    ctx = _FakeToolContext()

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=raw,
        tool_context=ctx,
    )

    assert (result["outcome"], result["code"]) == ("invalid_input", "invalid_plan")
    assert PLAN_STATE_KEY not in ctx.state


def test_an_amendment_moving_a_value_a_planner_decision_fixes_drops_it_and_rebuilds_a_restated_one(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    dataset, derived = requirements
    cited = dataset.model_copy(update={"decision_ids": ("measure", "window")})
    moved = cited.model_copy(update={"period": Period(start=2010, end=2024)})
    tools = planner_tools()
    ctx = _FakeToolContext()
    drafted = _period_decision(fixes=["period"])
    first = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[*drafts([decision()]), drafted],
        evidence_requirements=[cited, derived],
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value

    carried = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[moved],
        amends_version=first["version"],
        tool_context=ctx,
    )
    assert carried["outcome"] == Outcome.OK.value, carried
    pruned = load_plan(ctx.state)
    assert pruned is not None
    assert [d.slot for d in pruned.decisions] == ["measure"]
    assert pruned.requirement(dataset.id).decision_ids == ("measure",)
    restated = call_planner_tool(
        tools["propose_plan"],
        decisions=[drafted],
        evidence_requirements=[moved],
        amends_version=carried["version"],
        tool_context=ctx,
    )

    assert restated["outcome"] == Outcome.OK.value, restated
    plan = load_plan(ctx.state)
    assert plan is not None
    window = next(d for d in plan.decisions if d.slot == "window")
    assert window.fixes == DecisionFixes(period=Period(start=2010, end=2024))


_DECIDED = Period(start=2015, end=2024)
_MOVED = Period(start=2010, end=2024)
_DROPPED = {"slot": "window", "chosen": "2015 to 2024", "removed": False}


def _period_moved(
    requirement_id: str | None = "annual_debt_service", stated: object = _MOVED
) -> dict[str, object]:
    return {
        "slot": "window",
        "field": "period",
        "decided": _DECIDED.model_dump(mode="json"),
        "stated": to_jsonable_python(stated),
        "requirement_id": requirement_id,
    }


def _recorded(ctx: _FakeToolContext, answer: dict[str, object]) -> None:
    ctx.records = [*ctx.records, response_event("propose_plan", answer)]


@pytest.mark.parametrize(
    ("route", "code", "detail"),
    [
        ("still_cited", ProblemCode.USER_DECISION_CONTRADICTED, _period_moved()),
        ("uncited", ProblemCode.USER_DECISION_DROPPED, _DROPPED),
        ("renamed", ProblemCode.USER_DECISION_DROPPED, _DROPPED),
        ("removed", ProblemCode.USER_DECISION_DROPPED, {**_DROPPED, "removed": True}),
        ("restated_same_text", ProblemCode.USER_DECISION_CONTRADICTED, _period_moved()),
        (
            "restated_without_fixes",
            ProblemCode.USER_DECISION_CONTRADICTED,
            _period_moved(stated=None),
        ),
        (
            "restated_as_planner_same_text",
            ProblemCode.USER_DECISION_CONTRADICTED,
            {
                "slot": "window",
                "field": "resolved_by",
                "decided": "user",
                "stated": "planner_default",
                "requirement_id": None,
            },
        ),
        (
            "restated_as_planner",
            ProblemCode.USER_DECISION_CONTRADICTED,
            {
                "slot": "window",
                "field": "chosen",
                "decided": "2015 to 2024",
                "stated": "2010 to 2024",
                "requirement_id": None,
            },
        ),
    ],
)
def test_a_user_decision_stands_until_the_user_speaks_again(
    decision: DecisionFactory,
    requirements: RequirementPair,
    route: str,
    code: ProblemCode,
    detail: dict[str, object],
) -> None:
    """A patch may not drop, uncite, remove or change the decision while the user has said nothing
    since.
    """
    dataset, derived = requirements
    cited = dataset.model_copy(update={"decision_ids": ("measure", "window")})
    moved = cited.model_copy(update={"period": _MOVED})
    uncited = moved.model_copy(update={"decision_ids": ("measure",)})
    patches: dict[str, dict[str, object]] = {
        "still_cited": {"evidence_requirements": [moved]},
        "uncited": {"evidence_requirements": [uncited]},
        "renamed": {
            "evidence_requirements": [
                uncited.model_copy(update={"id": "debt_service"}),
                derived.model_copy(update={"input_id": "debt_service"}),
            ],
            "removed_evidence_requirements": [dataset.id],
        },
        "removed": {"evidence_requirements": [uncited], "removed_decisions": ["window"]},
        "restated_same_text": {
            "decisions": [_period_decision(fixes=["period"], resolved_by="user")],
            "evidence_requirements": [moved],
        },
        "restated_without_fixes": {
            "decisions": [_period_decision(resolved_by="user")],
            "evidence_requirements": [moved],
        },
        "restated_as_planner": {
            "decisions": [_period_decision(fixes=["period"], chosen="2010 to 2024")],
            "evidence_requirements": [moved],
        },
        "restated_as_planner_same_text": {
            "decisions": [_period_decision(fixes=["period"])],
            "evidence_requirements": [cited],
        },
    }
    tools = planner_tools()
    ctx = _FakeToolContext()
    first = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[*drafts([decision()]), _period_decision(fixes=["period"], resolved_by="user")],
        evidence_requirements=[cited, derived],
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value
    _recorded(ctx, first)

    refused = call_planner_tool(
        tools["propose_plan"], **patches[route], amends_version=first["version"], tool_context=ctx
    )

    assert refused["outcome"] == Outcome.REFUSED.value, refused
    assert refused["code"] == code.value
    assert refused["detail"] == detail
    assert refused["action"] == {"call": PLANNER_ASK}
    kept = load_plan(ctx.state)
    assert kept is not None
    assert kept.version == first["version"]

    ctx.records = [*ctx.records, *_amendment_events("cover 2010 to 2024")]
    landed = call_planner_tool(
        tools["propose_plan"], **patches[route], amends_version=first["version"], tool_context=ctx
    )
    assert landed["outcome"] == Outcome.OK.value, landed


def test_a_user_decision_restated_and_left_uncited_is_refused_as_dropped(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The refusal as dropped sends the planner to the user, so it comes before the one for an
    uncited draft.
    """
    dataset, derived = requirements
    cited = dataset.model_copy(update={"decision_ids": ("measure", "window")})
    user_window = _period_decision(fixes=["period"], resolved_by="user")
    tools = planner_tools()
    ctx = _FakeToolContext()
    first = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[*drafts([decision()]), user_window],
        evidence_requirements=[cited, derived],
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value
    _recorded(ctx, first)

    refused = call_planner_tool(
        tools["propose_plan"],
        decisions=[user_window],
        evidence_requirements=[cited.model_copy(update={"decision_ids": ("measure",)})],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.USER_DECISION_DROPPED.value, refused
    assert refused["detail"] == _DROPPED
    assert refused["action"] == {"call": PLANNER_ASK}


def _typed(text: str) -> AgentRecord:
    return transcript.user_message(text)


def test_a_users_choice_of_one_figure_over_every_row_stands_against_a_regrouping(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The decision records the empty group, so a patch grouping the total by entity contradicts it."""
    dataset, derived = requirements
    one_year = dataset.model_copy(update={"period": Period(start=2024, end=2024)})
    one_figure = derived.model_copy(
        update={"decision_ids": ("measure", "grouping"), "group_by": ()}
    )
    grouping = {
        "slot": "grouping",
        "description": "Whether the total is one figure or one per year.",
        "options": ["one figure", "one per year"],
        "chosen": "one figure",
        "resolved_by": "user",
        "rationale": "The user asked for one figure.",
        "fixes": ["group_by"],
    }
    tools = planner_tools()
    ctx = _FakeToolContext()
    first = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[*drafts([decision()]), grouping],
        evidence_requirements=[one_year, one_figure],
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value, first
    recorded = load_plan(ctx.state)
    assert recorded is not None
    (made,) = [d for d in recorded.decisions if d.slot == "grouping"]
    assert made.fixes == DecisionFixes(group_by=())
    _recorded(ctx, first)

    regrouped = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[one_figure.model_copy(update={"group_by": (GroupBy.ENTITY,)})],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert regrouped["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, regrouped
    assert {key: regrouped["detail"][key] for key in ("field", "decided", "stated")} == {
        "field": "group_by",
        "decided": [],
        "stated": ["entity"],
    }


@pytest.mark.parametrize(
    ("recorded", "after", "lands"),
    [
        (True, lambda version: [_typed("Actually, cover 2010 to 2024.")], True),
        (
            True,
            lambda version: [
                *_amendment_events("cover 2010 to 2024"),
                response_event("propose_plan", {"outcome": "ok", "version": version}),
            ],
            True,
        ),
        (False, lambda version: [], True),
    ],
    ids=["user_message", "amendment_then_retry_echo", "not_recorded_here"],
)
def test_what_counts_as_the_user_speaking_after_the_plan_was_recorded(
    decision: DecisionFactory,
    requirements: RequirementPair,
    recorded: bool,
    after: Callable[[int], list[Any]],
    lands: bool,
) -> None:
    """A bare retry's answer repeating the version moves no mark, and a plan this session never
    recorded was recorded before the turn's message.
    """
    dataset, derived = requirements
    cited = dataset.model_copy(update={"decision_ids": ("measure", "window")})
    tools = planner_tools()
    ctx = _FakeToolContext()
    first = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[*drafts([decision()]), _period_decision(fixes=["period"], resolved_by="user")],
        evidence_requirements=[cited, derived],
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value
    if recorded:
        _recorded(ctx, first)
    ctx.records = [*ctx.records, *after(first["version"])]

    result = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[cited.model_copy(update={"period": _MOVED})],
        amends_version=first["version"],
        tool_context=ctx,
    )

    expected = Outcome.OK.value if lands else ProblemCode.USER_DECISION_CONTRADICTED.value
    assert result.get("code", result["outcome"]) == expected, result


_LCU_PART = "spec_" + "f" * 32


def _propose_one(
    tools: dict[str, PlannerTool],
    ctx: _FakeToolContext,
    decision: Decision,
    requirements: Sequence[Any],
    *,
    answer_mode: AnswerMode = AnswerMode.COMPUTED,
    **fields: Any,
) -> dict[str, Any]:
    """`fields` are passed to the call as given."""
    return call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=answer_mode,
        decisions=drafts([decision]),
        evidence_requirements=list(requirements),
        tool_context=ctx,
        **fields,
    )


def _user_prices(part: str, requirement_id: str, **more: Any) -> dict[str, Any]:
    return {
        "slot": f"user_prices_{part}",
        "chosen": "constant prices",
        "part": part,
        "requirement_id": requirement_id,
        **more,
    }


def _prices_options_ask(call_id: str = "ask-prices") -> AgentRecord:
    """As a prices refusal's action states them."""
    return model_response(
        tool_call(
            call_id,
            PLANNER_ASK,
            {"message": "Go on in current prices?", "options": [dict(o) for o in PRICES_OPTIONS]},
        )
    )


@pytest.mark.parametrize(
    ("pick", "outcome", "code"),
    [
        ("prices:current", Outcome.OK.value, None),
        ("prices:constant", Outcome.REFUSED.value, ProblemCode.PRICES_UNSERVED.value),
    ],
    ids=["current", "keep"],
)
def test_constant_prices_the_user_chose_hold_a_plan_that_states_no_unit(
    decision: DecisionFactory,
    requirements: RequirementPair,
    pick: str,
    outcome: str,
    code: str | None,
) -> None:
    """No search listed the constant prices. Keeping them ends the planner's entry on
    `prices_unserved` with no second ask, since only a search can find a series in them.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    ctx.records = _prices_ask_events()
    dataset, derived = requirements
    unpriced = dataset.model_copy(update={"source_spec_id": _GROSS, "unit": None})

    refused = _propose_one(tools, ctx, decision(), [unpriced, derived])

    assert refused["code"] == ProblemCode.USER_DECISION_DROPPED.value, refused
    assert refused["detail"] == _user_prices(_GROSS, dataset.id)
    assert refused["action"] == {
        "call": PLANNER_ASK,
        "arguments": {"options": [dict(o) for o in PRICES_OPTIONS]},
        "needs": ["message"],
    }
    assert load_plan(ctx.state) is None

    ctx.records = [
        *ctx.records,
        response_event("propose_plan", refused),
        _prices_options_ask(),
        _answer_event(pick, call_id="ask-prices"),
    ]
    current = dataset.model_copy(
        update={"source_spec_id": _GROSS, "unit": Unit(currency="USD", prices="current")}
    )
    again = _propose_one(tools, ctx, decision(), [current, derived])
    assert (again["outcome"], again.get("code")) == (outcome, code), again
    assert "action" not in again


def _prices_refused_event(part: str, *, asks_user: bool) -> Any:
    action = (
        {"call": PLANNER_ASK, "arguments": {"options": [dict(o) for o in PRICES_OPTIONS]}}
        if asks_user
        else {"call": "propose_plan", "needs": ["evidence_requirements"]}
    )
    return response_event(
        "propose_plan",
        {
            "outcome": "refused",
            "code": "user_decision_dropped",
            "detail": _user_prices(part, "oda"),
            "action": action,
        },
    )


_LANDED = response_event("propose_plan", {"outcome": "ok", "status": "draft", "version": 1})


def test_prices_unserved_names_the_series_the_requirement_pins(
    requirement: Callable[..., DatasetRequirement],
) -> None:
    """The plan reads the net count the planner compiled from the gross part, with no constant
    series of it shown, so net is the reading to search for.
    """
    ctx = _FakeToolContext()
    edits, gross = _gross_part(ctx)
    counted = compile_edit(ctx, edits, gross, ["measure_basis:net"])
    net = requirement(id="net", source_spec_id=counted, unit=None)

    refused = prices_decisions(
        {gross: PricesChoice("constant", asked=True)},
        [net],
        [net],
        parts=_parts_on_record(ctx),
        propose="propose_plan",
    )

    assert isinstance(refused, dict), refused
    assert refused["code"] == ProblemCode.PRICES_UNSERVED.value
    assert (refused["detail"]["part"], refused["detail"]["reading"]) == (gross, counted)


_CONSTANT_2023 = {"currency": "USD", "prices": "constant", "base_year": 2023}


def _imported_gross(ctx: _FakeToolContext) -> tuple[Route5Edits, str]:
    """The part counts gross disbursements and offers net ones. Returns the edits serving dfo-apis
    and the gross dataset's id.
    """
    edits = Route5Edits()
    gross = show_part(ctx, edits)
    net = import_dataset(edits, _counted_net(copy.deepcopy(_FRANCE_KENYA)))
    edits.count_on(gross, "measure_basis:net", net, holds="measure_basis:gross")
    return edits, gross


def _unshow(ctx: _FakeToolContext, spec_id: str) -> None:
    PIN_SOURCES_SLOT.write(
        ctx.state, {k: v for k, v in PIN_SOURCES_SLOT.read(ctx.state).items() if k != spec_id}
    )


def _parts_on_record(ctx: _FakeToolContext) -> Parts:
    """As one proposal reads them, keyed by the definitions on record and offering the counts
    compiled from them.
    """
    shown = PIN_SOURCES_SLOT.read(ctx.state)
    sources = SourceReadings.of_shown(shown)
    return Parts.of_shown(
        shown,
        sources.get,
        sources.block,
        definitions=definitions_on_record(ctx.state),
        compiled=compiled_counts(ctx.state),
    )


def _gross_part(ctx: _FakeToolContext) -> tuple[Route5Edits, str]:
    """With route 5's ready edit for net disbursements. Returns the edits serving dfo-apis and the
    gross dataset's id.
    """
    edits = Route5Edits()
    gross = import_described(edits, copy.deepcopy(_FRANCE_KENYA))
    net = import_described(edits, _counted_net(copy.deepcopy(_FRANCE_KENYA)))
    edits.count_on(gross, "measure_basis:net", net, holds="measure_basis:gross")
    show_dataset(ctx, edits, gross)
    return edits, gross


def _constant_part(ctx: _FakeToolContext) -> tuple[Route5Edits, str, str]:
    """The copy is in constant 2023 US dollars. Returns the edits, the gross dataset's id and the
    copy's.
    """
    edits, gross = _gross_part(ctx)
    return edits, gross, show_edit(ctx, edits, gross, {"unit": _CONSTANT_2023})


def test_current_prices_move_a_constant_net_pin_to_the_net_count(
    requirement: Callable[..., DatasetRequirement],
) -> None:
    """The net count in current prices is the same measure. The planner compiled it from the part
    and was not shown it.
    """
    ctx = _FakeToolContext()
    edits, gross = _gross_part(ctx)
    counted = edits.search.datasets[gross].part["alternatives"][-1]["edit"]
    net = compile_edit(ctx, edits, gross, counted["options"])
    later = show_edit(ctx, edits, net, {"unit": _CONSTANT_2023})
    pinned = requirement(
        id="net", source_spec_id=later, unit=Unit(currency="USD", prices="current")
    )

    refused = prices_decisions(
        {gross: PricesChoice("current")},
        [pinned],
        [pinned],
        parts=_parts_on_record(ctx),
        propose="propose_plan",
    )

    assert isinstance(refused, dict), refused
    assert refused["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value
    assert refused["detail"]["pin"] == net


@pytest.mark.parametrize("net_priced", [True, False], ids=["both-priced", "net-unpriced"])
def test_a_gross_part_and_a_net_part_each_hold_their_own_prices(
    requirement: Callable[..., DatasetRequirement], net_priced: bool
) -> None:
    """Each requirement reads only its part, so the plan lands with no gross decision on the net
    part.
    """
    ctx = _FakeToolContext()
    edits, gross = _gross_part(ctx)
    net = show_edit(ctx, edits, gross, options=["measure_basis:net"])
    net_part = show_edit(ctx, edits, net, {"window": {"kind": "range", "from": 2010, "to": 2022}})
    constant_gross = show_edit(ctx, edits, gross, {"unit": _CONSTANT_2023})
    show_edit(ctx, edits, net, {"unit": _CONSTANT_2023})
    _unshow(ctx, net)
    choices = {gross: PricesChoice("constant", constant_gross)}
    if net_priced:
        choices[net_part] = PricesChoice("current")
    gross_reqt = requirement(
        id="gross",
        source_spec_id=constant_gross,
        unit=Unit(currency="USD", prices="constant", base_year=2023),
    )
    net_reqt = requirement(
        id="net", source_spec_id=net_part, unit=Unit(currency="USD", prices="current")
    )

    landed = prices_decisions(
        choices,
        [gross_reqt, net_reqt],
        [gross_reqt, net_reqt],
        parts=_parts_on_record(ctx),
        propose="propose_plan",
    )

    assert isinstance(landed, tuple), landed
    cited = {
        reqt.id: {slot for slot in reqt.decision_ids if slot.startswith("user_prices_")}
        for reqt in landed[1]
    }
    assert cited == {
        "gross": {f"user_prices_{gross}"},
        "net": {f"user_prices_{net_part}"} if net_priced else set(),
    }


@pytest.mark.parametrize("window_first", [False, True], ids=["part-first", "window-first"])
@pytest.mark.parametrize("window_priced", [False, True], ids=["part-priced", "window-priced"])
def test_two_windows_of_one_measure_are_one_part(
    requirement: Callable[..., DatasetRequirement], window_first: bool, window_priced: bool
) -> None:
    """Whichever window was priced or shown first, the other is held to that choice."""
    ctx = _FakeToolContext()
    edits = Route5Edits()
    gross = show_part(ctx, edits)
    window = show_edit(ctx, edits, gross, {"window": {"kind": "range", "from": 2015, "to": 2022}})
    constant_series = show_edit(
        ctx, edits, gross, {"unit": {"currency": "USD", "prices": "constant", "base_year": 2023}}
    )
    shown = PIN_SOURCES_SLOT.read(ctx.state)
    order = [window, gross] if window_first else [gross, window]
    shown = {spec_id: shown[spec_id] for spec_id in [*order, constant_series]}
    sources = SourceReadings.of_shown(shown)
    parts = Parts.of_shown(
        shown, sources.get, sources.block, definitions=definitions_on_record(ctx.state)
    )
    priced, unpriced = (window, gross) if window_priced else (gross, window)
    choices = {priced: PricesChoice("constant", asked=True)}
    constant = Unit(currency="USD", prices="constant", base_year=2023)
    held = requirement(id="held", source_spec_id=constant_series, unit=constant)
    other = requirement(id="other", source_spec_id=unpriced, unit=None)

    refused = prices_decisions(choices, [held, other], [held, other], parts=parts, propose="p")

    assert isinstance(refused, dict), refused
    assert refused["code"] == ProblemCode.USER_DECISION_DROPPED.value
    detail = refused["detail"]
    assert (detail["part"], detail["requirement_id"], detail["pin"]) == (
        priced,
        "other",
        constant_series,
    )

    moved = other.model_copy(update={"source_spec_id": constant_series, "unit": constant})
    landed = prices_decisions(choices, [held, moved], [held, moved], parts=parts, propose="p")

    assert isinstance(landed, tuple), landed
    assert [f"user_prices_{priced}" in reqt.decision_ids for reqt in landed[1]] == [True, True]


@pytest.mark.parametrize("same_measure", [True, False], ids=["other-window", "other-count"])
def test_a_later_ask_pricing_another_window_replaces_the_measures_choice(
    same_measure: bool,
) -> None:
    """A second reading of the same measure over other years replaces the first answer. One of
    another count keeps its choice.
    """
    ctx = _FakeToolContext()
    edits, gross = _imported_gross(ctx)
    _unshow(ctx, _GROSS)
    show_dataset(ctx, edits, gross)
    counted = gross if same_measure else show_edit(ctx, edits, gross, options=["measure_basis:net"])
    other = show_edit(ctx, edits, counted, {"window": {"kind": "range", "from": 2010, "to": 2014}})
    if not same_measure:
        _unshow(ctx, counted)
    ctx.records = [
        *_prices_ask_events(gross),
        *_prices_ask_events(other, prices="current"),
    ]

    held = {other: PricesChoice("current")}
    if not same_measure:
        held[gross] = PricesChoice("constant")
    assert prices_chosen(session_call(ctx)) == held


@pytest.mark.parametrize(
    ("result", "held"),
    [
        ({"text": "use current prices"}, {}),
        ({"skip": True}, {_GROSS: PricesChoice("constant", asked=True)}),
        ({"spec_id": "prices:current"}, {_GROSS: PricesChoice("current", asked=True)}),
    ],
    ids=["free-text", "skip", "current-pick"],
)
def test_an_answer_to_the_planners_prices_ask_sets_or_releases_the_choice(
    result: dict[str, Any], held: dict[str, PricesChoice]
) -> None:
    """The user's words release the choice, a skip keeps constant prices as asked, and a pick sets
    the prices it names.
    """
    ctx = _FakeToolContext()
    ctx.records = [
        *_prices_ask_events(),
        _prices_refused_event(_GROSS, asks_user=True),
        _prices_options_ask(),
        _ask_response("ask-prices", {"result": result}),
    ]

    assert prices_chosen(session_call(ctx)) == held


def test_a_refused_prices_ask_leaves_the_prices_refusal_for_the_next_ask() -> None:
    """The refused ask reached nobody, so the refusal binds the ask that follows."""
    ctx = _FakeToolContext()
    ctx.records = [
        *_prices_ask_events(),
        _prices_refused_event(_GROSS, asks_user=True),
        _prices_options_ask(),
        _ask_response("ask-prices", {"outcome": Outcome.INVALID_INPUT.value, "message": "m"}),
        _prices_options_ask(call_id="ask-again"),
        _ask_response("ask-again", {"result": {"spec_id": "prices:current"}}),
    ]

    assert prices_chosen(session_call(ctx)) == {_GROSS: PricesChoice("current", asked=True)}


def test_a_response_of_refused_asks_leaves_the_prices_refusal_for_the_next_ask() -> None:
    refused_body = {"outcome": Outcome.INVALID_INPUT.value, "message": "m"}
    ctx = _FakeToolContext()
    ctx.records = [
        *_prices_ask_events(),
        _prices_refused_event(_GROSS, asks_user=True),
        _event_of(_prices_options_ask("ask-1"), _prices_options_ask("ask-2")),
        _event_of(_ask_response("ask-1", refused_body), _ask_response("ask-2", refused_body)),
        _prices_options_ask("ask-3"),
        _ask_response("ask-3", dict(ASK_ACCEPTED)),
        _ask_response("ask-3", {"result": {"spec_id": "prices:current"}}),
    ]

    assert prices_chosen(session_call(ctx)) == {_GROSS: PricesChoice("current", asked=True)}


def test_a_refused_ask_beside_a_plan_that_clears_the_prices_refusal_leaves_it_cleared() -> None:
    """The refused ask reached nobody and restores nothing, so a later ask offering `PRICES_OPTIONS`
    binds to no part.
    """
    ctx = _FakeToolContext()
    ctx.records = [
        _prices_refused_event(_GROSS, asks_user=True),
        _prices_options_ask("ask-1"),
        _event_of(
            _LANDED,
            _ask_response("ask-1", {"outcome": Outcome.INVALID_INPUT.value, "message": "m"}),
        ),
        _prices_options_ask("ask-2"),
        _ask_response("ask-2", dict(ASK_ACCEPTED)),
        _ask_response("ask-2", {"result": {"spec_id": "prices:current"}}),
    ]

    assert prices_chosen(session_call(ctx)) == {}


def test_a_typed_message_clears_a_pending_prices_refusal() -> None:
    """A typed message releases every choice, so a later ask offering `PRICES_OPTIONS` is bound to
    no part.
    """
    ctx = _FakeToolContext()
    ctx.records = [
        *_prices_ask_events(),
        _prices_refused_event(_GROSS, asks_user=True),
        _typed("actually, GDP"),
        _prices_options_ask(),
        _answer_event("prices:current", call_id="ask-prices"),
    ]

    assert prices_chosen(session_call(ctx)) == {}


@pytest.mark.parametrize("asks_user", [True, False], ids=["asked-then-landed", "restated"])
def test_a_landed_plan_clears_a_prices_refusal_so_later_asks_keep_their_picks(
    asks_user: bool,
) -> None:
    """The first part's choice stands, and the later answers are read as what they are."""
    other = "spec_" + "f" * 32
    ctx = _FakeToolContext()
    ctx.records = [
        *_prices_ask_events(),
        _prices_refused_event(_GROSS, asks_user=asks_user),
        _LANDED,
        _ask_event([{"spec_id": SPEC, "label": "a"}], call_id="ask-9"),
        _answer_event(SPEC, call_id="ask-9"),
        *_prices_ask_events(other),
    ]

    assert prices_chosen(session_call(ctx)) == {
        _GROSS: PricesChoice("constant"),
        other: PricesChoice("constant"),
    }


_UNIT_EUR = "spec_" + "9" * 32
_OTHER_QUESTION = {
    "id": "q2",
    "question": "Which Congo?",
    "candidates": [{"spec_id": "o1", "label": "DR Congo"}],
}


@pytest.mark.parametrize(
    ("questions", "answer", "reads", "chosen"),
    [
        (
            [_UNIT_QUESTION],
            {"answers": {"q1": {"kind": "unit", "currency": "USD", "prices": "current"}}},
            {},
            {_GROSS: "current", _UNIT_OTHER: "current"},
        ),
        ([_UNIT_QUESTION], {"skip": True}, {}, {_GROSS: "constant", _UNIT_OTHER: "constant"}),
        ([_UNIT_QUESTION, _OTHER_QUESTION], {"skip": True}, {}, {}),
        (
            [_UNIT_QUESTION],
            {"answers": {"q1": {"kind": "unit", "currency": "EUR", "prices": "current"}}},
            {_GROSS: [_UNIT_EUR]},
            {_GROSS: "current", _UNIT_EUR: "current", _UNIT_OTHER: "current"},
        ),
    ],
    ids=["answered", "skipped", "whole-pause-skipped", "currency-changed"],
)
def test_a_unit_answer_sets_the_prices_of_every_part_its_question_covers(
    questions: list[dict[str, Any]],
    answer: dict[str, Any],
    reads: dict[str, list[str]],
    chosen: dict[str, str],
) -> None:
    """A currency change leaves each re-read series outside the part's currency, so those are set
    too. A skip of the question goes on with the unit the chips started on. A skip of a whole
    pause of several questions sets no prices.
    """
    ctx = _FakeToolContext()
    ctx.state[ORCHESTRATOR_UNIT_READ_KEY] = reads
    ctx.records = [
        turn_pause("ask", _ASK_PAUSE_ID, {"questions": questions}),
        user_answer(_ASK_PAUSE_ID, answer),
    ]

    assert prices_chosen(session_call(ctx)) == {
        part: PricesChoice(prices) for part, prices in chosen.items()
    }


_READ_2020 = "spec_" + "7" * 32
_USD_2020 = {"currency": "USD", "prices": "constant", "base_year": 2020}
_USD_2023 = {"currency": "USD", "prices": "constant", "base_year": 2023}
_USD = {"currency": "USD", "prices": "current"}
_EUR_2020 = {"currency": "EUR", "prices": "constant", "base_year": 2020}
# A search found it apart from the part, whose block does not offer it.
_EUR_2020_FOUND = "spec_" + "3a" * 16


_USD_READ = "spec_" + "9e" * 16


def _switch_unit_row(
    ctx: _FakeToolContext,
    plan: Plan,
    requirements: Sequence[DatasetRequirement],
    units: Mapping[str, Unit],
) -> dict[str, object]:
    """The requirements are restated as `harness.graph.nodes.switch` re-pins them, with no model
    call.
    """
    unit_of = {
        requirement.id: next(
            (unit for slot, unit in units.items() if slot in requirement.decision_ids),
            requirement.unit,
        )
        for requirement in requirements
    }
    return with_window_copies(
        ctx.state,
        lambda: submission_service.submit(
            RevisionSession(call=session_call(ctx), units=dict(units)),
            submission_service.Proposal(
                evidence_requirements=[
                    r.model_copy(update={"unit": unit_of[r.id]}).model_dump(mode="json")
                    for r in requirements
                ],
                amends_version=plan.version,
            ),
            proposer=submission_service.PROPOSE_PLAN,
        ),
    )


def _landed(ctx: _FakeToolContext, answer: Mapping[str, Any]) -> None:
    ctx.records = [*ctx.records, tool_answers(("landed", "propose_plan", answer))]


def _gross_2020_2024() -> dict[str, Any]:
    later = copy.deepcopy(_FRANCE_KENYA)
    later["spec_id"] = later["definition"]["spec_id"] = _GROSS_2020
    later["definition"]["identity"]["requested_window"] = {
        "kind": "range",
        "start_year": 2020,
        "end_year": 2024,
    }
    return later


def _eur_served_over_both_windows(
    ctx: _FakeToolContext,
    reads: Sequence[tuple[str, str]] | None = None,
    *,
    group: str = _GROSS,
) -> None:
    """`reads` are the `(part, read)` pairs the `ask` node recorded for the unit question."""
    for part, read in reads or ((_GROSS, _EUR_READ), (_GROSS_2020, _EUR_READ_2020)):
        record_unit_read(ctx.state, part, read)
        record_unit_served(
            ctx.state,
            part,
            read,
            UnitChoice.model_validate(_EUR),
            group=group,
            chosen=UnitChoice.model_validate(_EUR),
        )


def _answered_in_eur(ctx: _FakeToolContext, parts: list[str]) -> None:
    question = {**_UNIT_QUESTION, "unit": {**_UNIT_QUESTION["unit"], "parts": parts}}
    ctx.records = [
        turn_pause("ask", _ASK_PAUSE_ID, {"questions": [question]}),
        user_answer(_ASK_PAUSE_ID, {"answers": {"q1": {"kind": "unit", **_EUR}}}),
    ]


@pytest.mark.parametrize(
    ("chose", "pinned", "stated"),
    [
        (_EUR, None, _USD),
        (_USD_2020, _USD_2023, _USD_2023),
        (_EUR, _EUR_2020, _EUR_2020),
    ],
    ids=["currency", "base-year", "chosen-currency-found-apart"],
)
def test_a_plan_in_another_unit_than_the_user_chose_is_refused_and_told_the_series(
    decision: DecisionFactory,
    requirements: RequirementPair,
    chose: dict[str, Any],
    pinned: dict[str, Any] | None,
    stated: dict[str, Any],
) -> None:
    """A series in the same prices but another currency or base year is refused, as is one in the
    chosen currency but other prices. Each refusal tells the unit and the re-read series to pin.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    edits = Route5Edits()
    gross = show_part(ctx, edits)
    fetched = show_edit(ctx, edits, gross, {"unit": chose})
    pin = gross if pinned is None else show_edit(ctx, edits, gross, {"unit": pinned})
    _unit_answered(ctx, chose, fetched, chose)
    dataset, derived = requirements

    refused = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": pin, "unit": Unit(**stated)}), derived],
    )

    assert refused["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, refused
    assert (refused["detail"]["unit"], refused["detail"]["pin"]) == (chose, fetched)
    assert load_plan(ctx.state) is None

    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": fetched, "unit": Unit(**chose)}), derived],
    )

    assert landed["outcome"] == Outcome.OK.value, landed
    plan = load_plan(ctx.state)
    assert plan is not None
    prices = [d.slot for d in plan.decisions if d.fixes is not None and d.fixes.prices is not None]
    assert prices == [f"user_unit_{_GROSS}"]
    assert plan.requirement(dataset.id).decision_ids.count(prices[0]) == 1


def test_a_plan_on_the_part_in_another_unit_is_refused_with_no_block_for_the_re_read(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The refusal tells the series the agent fetches."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    _unit_answered(ctx, _EUR, _EUR_READ, _EUR)
    dataset, derived = requirements

    refused = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": _GROSS, "unit": Unit(**_USD)}), derived],
    )

    assert refused["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, refused
    assert (refused["detail"]["unit"], refused["detail"]["pin"]) == (_EUR, _EUR_READ)
    assert load_plan(ctx.state) is None


_EUR_READ_2020 = "spec_" + "5" * 32


@pytest.mark.parametrize("wrong", ["all", "recent"], ids=["first-window", "later-window"])
def test_a_unit_answer_holds_every_window_of_the_measure_its_question_covers(
    decision: DecisionFactory, requirements: RequirementPair, wrong: str
) -> None:
    """The question covers two windows of one measure, and each has its re-read series. Both
    requirements cite its one decision, under the lead part.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    later = _gross_2020_2024()
    show_parts(ctx, _FRANCE_KENYA, later)
    _eur_served_over_both_windows(ctx)
    _answered_in_eur(ctx, [_GROSS, _GROSS_2020])

    assert prices_chosen(session_call(ctx)) == {
        _GROSS: PricesChoice("current", _EUR_READ, unit=Unit(**_EUR), group=_GROSS),
        _GROSS_2020: PricesChoice("current", _EUR_READ_2020, unit=Unit(**_EUR), group=_GROSS),
    }

    dataset, _ = requirements
    in_eur = {"unit": Unit(**_EUR)}
    windows = {
        "all": (_GROSS, _EUR_READ, None),
        "recent": (_GROSS_2020, _EUR_READ_2020, Period(start=2020, end=2024)),
    }
    refused = _propose_one(
        tools,
        ctx,
        decision(),
        [
            dataset.model_copy(
                update={
                    "id": rid,
                    **({"period": period} if period is not None else {}),
                    **(
                        {"source_spec_id": part, "unit": Unit(**_USD)}
                        if rid == wrong
                        else {"source_spec_id": read, **in_eur}
                    ),
                }
            )
            for rid, (part, read, period) in windows.items()
        ],
        answer_mode=AnswerMode.SERIES,
    )

    assert refused["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, refused
    assert (refused["detail"]["unit"], refused["detail"]["pin"]) == (_EUR, windows[wrong][1])
    assert refused["detail"]["requirement_id"] == wrong
    assert refused["detail"]["slot"] == f"user_unit_{_GROSS}"

    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [
            dataset.model_copy(update={"id": "all", "source_spec_id": _EUR_READ, **in_eur}),
            dataset.model_copy(
                update={
                    "id": "recent",
                    "source_spec_id": _EUR_READ_2020,
                    "period": Period(start=2020, end=2024),
                    **in_eur,
                }
            ),
        ],
        answer_mode=AnswerMode.SERIES,
    )

    assert landed["outcome"] == Outcome.OK.value, landed
    plan = load_plan(ctx.state)
    assert plan is not None
    priced = [d for d in plan.decisions if d.fixes is not None and d.fixes.prices is not None]
    assert [(d.slot, d.chosen) for d in priced] == [
        (f"user_unit_{_GROSS}", "current prices in EUR")
    ]
    assert [
        plan.requirement(rid).decision_ids.count(priced[0].slot) for rid in ("all", "recent")
    ] == [1, 1]


_CONSTANT_2015 = "spec_" + "c1" * 16
_CONSTANT_2015_EUR = "spec_" + "c2" * 16
_EUR_WINDOW = "spec_" + "c3" * 16


def test_a_planner_window_in_the_currency_a_constant_part_is_held_to_cites_the_unit_row(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """A search found the window apart from the question, but it measures what the part measures, so
    it is the part's.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    edits = Route5Edits()
    gross = show_part(ctx, edits)
    _unshow(ctx, gross)
    constant_2015 = show_edit(
        ctx, edits, gross, {"unit": {"currency": "USD", "prices": "constant", "base_year": 2015}}
    )
    constant_2015_eur = show_edit(ctx, edits, constant_2015, {"unit": _EUR})
    eur_window = show_edit(
        ctx,
        edits,
        gross,
        {"unit": _EUR, "window": {"kind": "range", "from": 2020, "to": 2024}},
    )
    eur = UnitChoice.model_validate(_EUR)
    record_unit_read(ctx.state, constant_2015, constant_2015_eur)
    record_unit_served(
        ctx.state, constant_2015, constant_2015_eur, eur, group=constant_2015, chosen=eur
    )
    _answered_in_eur(ctx, [constant_2015])
    dataset, _ = requirements
    in_eur = {"unit": Unit(**_EUR)}

    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [
            dataset.model_copy(update={"id": "all", "source_spec_id": constant_2015_eur, **in_eur}),
            dataset.model_copy(
                update={
                    "id": "recent",
                    "source_spec_id": eur_window,
                    "period": Period(start=2020, end=2024),
                    **in_eur,
                }
            ),
        ],
        answer_mode=AnswerMode.SERIES,
    )

    assert landed["outcome"] == Outcome.OK.value, landed
    plan = load_plan(ctx.state)
    assert plan is not None
    row = f"user_unit_{constant_2015}"
    assert [row in plan.requirement(rid).decision_ids for rid in ("all", "recent")] == [
        True,
        True,
    ]


_EUR_WHOLE = "spec_" + "4" * 32


@pytest.mark.parametrize("reads_shown", [True, False], ids=["reads-shown", "reads-unshown"])
def test_a_window_the_planner_pins_in_the_unit_the_user_answered_falls_under_that_answer(
    decision: DecisionFactory, requirements: RequirementPair, reads_shown: bool
) -> None:
    """The third window measures what the question's parts measure, in the unit the user chose, so
    it is held to that answer.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    edits = Route5Edits()
    gross = show_part(ctx, edits)
    later = show_edit(ctx, edits, gross, {"window": {"kind": "range", "from": 2020, "to": 2024}})
    eur_read = show_edit(ctx, edits, gross, {"unit": _EUR})
    eur_read_2020 = show_edit(ctx, edits, later, {"unit": _EUR})
    whole = show_edit(
        ctx, edits, gross, {"unit": _EUR, "window": {"kind": "range", "from": 2010, "to": 2024}}
    )
    if not reads_shown:
        _unshow(ctx, eur_read)
        _unshow(ctx, eur_read_2020)
    _eur_served_over_both_windows(ctx, ((_GROSS, eur_read), (later, eur_read_2020)))
    _answered_in_eur(ctx, [_GROSS, later])
    dataset, _ = requirements
    in_eur = {"unit": Unit(**_EUR)}

    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [
            dataset.model_copy(update={"id": "all", "source_spec_id": eur_read, **in_eur}),
            dataset.model_copy(
                update={
                    "id": "recent",
                    "source_spec_id": eur_read_2020,
                    "period": Period(start=2020, end=2024),
                    **in_eur,
                }
            ),
            dataset.model_copy(
                update={
                    "id": "series",
                    "source_spec_id": whole,
                    "period": Period(start=2010, end=2024),
                    **in_eur,
                }
            ),
        ],
        answer_mode=AnswerMode.SERIES,
    )

    assert landed["outcome"] == Outcome.OK.value, landed
    plan = load_plan(ctx.state)
    assert plan is not None
    slot = f"user_unit_{_GROSS}"
    assert [slot in plan.requirement(rid).decision_ids for rid in ("all", "recent", "series")] == [
        True,
        True,
        True,
    ]


@pytest.mark.parametrize(
    ("answer", "fixing_unit", "cited"),
    [
        ("unit", ["user_unit"], ["user_unit"]),
        ("none", ["currency_unit"], ["currency_unit"]),
        ("bare-prices", ["currency_unit"], ["currency_unit"]),
    ],
    ids=["unit-answered", "no-answer", "bare-prices-answered"],
)
def test_a_planner_decision_stating_the_unit_the_user_answered_goes_from_the_plan(
    decision: DecisionFactory,
    requirements: RequirementPair,
    answer: str,
    fixing_unit: list[str],
    cited: list[str],
) -> None:
    """With no citation left, the planner's decision goes. With no unit answer, or a bare current
    prices answer, which has no currency, it stands.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    later = _gross_2020_2024()
    show_parts(ctx, _FRANCE_KENYA, later)
    answered = answer == "unit"
    unit = _EUR if answered else _USD
    if answered:
        _eur_served_over_both_windows(ctx)
        _answered_in_eur(ctx, [_GROSS, _GROSS_2020])
    elif answer == "bare-prices":
        ctx.records = _prices_ask_events(prices="current")
    dataset, _ = requirements
    currency = decision(
        slot="currency_unit",
        description="Currency and price basis for the flows.",
        options=["current euros", "current USD"],
        chosen="current euros" if answered else "current USD",
        resolved_by=ResolvedBy.USER if answered else ResolvedBy.PLANNER_DEFAULT,
        rationale="The figures are stated in one currency.",
        fixes=DecisionFixes(unit=Unit(**unit)),
    )
    stated = {"unit": Unit(**unit), "decision_ids": ["currency_unit"]}

    landed = _propose_one(
        tools,
        ctx,
        currency,
        [
            dataset.model_copy(
                update={
                    "id": "all",
                    "source_spec_id": _EUR_READ if answered else _GROSS,
                    **stated,
                }
            ),
            dataset.model_copy(
                update={
                    "id": "recent",
                    "source_spec_id": _EUR_READ_2020 if answered else _GROSS_2020,
                    "period": Period(start=2020, end=2024),
                    **stated,
                }
            ),
        ],
        answer_mode=AnswerMode.SERIES,
    )

    assert landed["outcome"] == Outcome.OK.value, landed
    plan = load_plan(ctx.state)
    assert plan is not None
    named = {"user_unit": f"user_unit_{_GROSS}", "currency_unit": "currency_unit"}
    assert [
        d.slot
        for d in plan.decisions
        if d.fixes is not None and (d.fixes.unit is not None or d.slot == named["user_unit"])
    ] == [named[slot] for slot in fixing_unit]
    assert [
        [slot for slot in plan.requirement(rid).decision_ids if slot in named.values()]
        for rid in ("all", "recent")
    ] == [[named[slot] for slot in cited]] * 2


def test_a_planner_decision_fixing_the_unit_and_the_years_is_restated_without_the_unit(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The user's row states the unit. Restated with the years alone, the planner's decision stays
    on the card through a switch of that row.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA, _read_in(_EUR_READ, _EUR), _read_in(_USD_READ, _USD))
    _unit_answered(ctx, _EUR, _EUR_READ, _EUR)
    dataset, _ = requirements
    years = Period(start=2015, end=2020)
    window = {
        "slot": "window",
        "description": "Which years the figures cover.",
        "options": ["2015-2020", "every year"],
        "chosen": "2015-2020",
        "resolved_by": ResolvedBy.PLANNER_DEFAULT,
        "rationale": "The question asks about 2015 to 2020.",
    }
    pinned = dataset.model_copy(
        update={
            "source_spec_id": _EUR_READ,
            "unit": Unit(**_EUR),
            "period": years,
            "decision_ids": ["window"],
        }
    )

    refused = _propose_one(
        tools,
        ctx,
        decision(**window, fixes=DecisionFixes(unit=Unit(**_EUR), period=years)),
        [pinned],
        answer_mode=AnswerMode.SERIES,
    )

    assert refused["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, refused
    assert refused["detail"] == {
        "slot": "window",
        "requirement_id": dataset.id,
        "fields": ["period"],
    }

    landed = _propose_one(
        tools,
        ctx,
        decision(**window, fixes=DecisionFixes(period=years)),
        [pinned],
        answer_mode=AnswerMode.SERIES,
    )

    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    plan = load_plan(ctx.state)
    assert plan is not None
    (kept,) = (d for d in plan.decisions if d.slot == "window")
    assert switchable_decision(kept)
    assert "window" in plan.requirement(dataset.id).decision_ids

    switched = _switch_unit_row(
        ctx,
        plan,
        [plan.requirement(dataset.id).model_copy(update={"source_spec_id": _USD_READ})],
        {f"user_unit_{_GROSS}": Unit(**_USD)},
    )

    assert switched["outcome"] == Outcome.OK.value, switched
    revised = load_plan(ctx.state)
    assert revised is not None
    assert [d for d in revised.decisions if d.slot == "window"] == [kept]
    assert "window" in revised.requirement(dataset.id).decision_ids


_DE_KENYA_EUR = "spec_" + "d1" * 16


def test_a_planner_unit_decision_stays_whole_on_a_requirement_the_user_s_unit_does_not_hold(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """No unit question covered the aid from Germany, so that requirement may cite the planner's
    unit decision and the gross part's may not. A switch of the user's row leaves the planner's
    decision as it is.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    german = _read_in(_DE_KENYA_EUR, _EUR)
    german["definition"]["identity"]["entities"] = {
        "destination": ["country/KEN"],
        "origin": ["country/DEU"],
    }
    show_parts(ctx, _FRANCE_KENYA, _read_in(_EUR_READ, _EUR), _read_in(_USD_READ, _USD), german)
    _unit_answered(ctx, _EUR, _EUR_READ, _EUR)
    dataset, _ = requirements
    currency = decision(
        slot="currency_unit",
        description="Currency and price basis for the flows.",
        options=["current euros", "current USD"],
        chosen="current euros",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="The figures are stated in one currency.",
        fixes=DecisionFixes(unit=Unit(**_EUR), measure=dataset.measure),
    )
    stated = {"unit": Unit(**_EUR), "decision_ids": ["currency_unit"]}
    germany = dataset.model_copy(
        update={"id": "germany", "source_spec_id": _DE_KENYA_EUR, **stated}
    )
    france = dataset.model_copy(update={"id": "france", "source_spec_id": _EUR_READ, **stated})

    refused = _propose_one(tools, ctx, currency, [france, germany], answer_mode=AnswerMode.SERIES)

    assert refused["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, refused
    assert refused["detail"] == {
        "slot": "currency_unit",
        "requirement_id": "france",
        "fields": ["measure"],
    }

    landed = _propose_one(
        tools,
        ctx,
        currency,
        [france.model_copy(update={"decision_ids": ()}), germany],
        answer_mode=AnswerMode.SERIES,
    )

    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    plan = load_plan(ctx.state)
    assert plan is not None
    row = f"user_unit_{_GROSS}"
    cites = {
        rid: [s for s in plan.requirement(rid).decision_ids if s in {row, "currency_unit"}]
        for rid in ("france", "germany")
    }
    assert cites == {"france": [row], "germany": ["currency_unit"]}

    switched = _switch_unit_row(
        ctx,
        plan,
        [plan.requirement("france").model_copy(update={"source_spec_id": _USD_READ})],
        {row: Unit(**_USD)},
    )

    assert switched["outcome"] == Outcome.OK.value, switched
    revised = load_plan(ctx.state)
    assert revised is not None
    kept = next(d for d in revised.decisions if d.slot == "currency_unit")
    assert kept.fixes is not None and kept.fixes.unit == Unit(**_EUR)
    assert [
        "currency_unit" in revised.requirement(rid).decision_ids for rid in ("france", "germany")
    ] == [False, True]
    assert revised.requirement("germany").unit == Unit(**_EUR)


_GBP_READ = "spec_" + "e8" * 16
_GBP = {"currency": "GBP", "prices": "current"}


@pytest.mark.parametrize(
    ("count", "proposed", "cites_row", "told"),
    [
        (True, "net", True, (_EUR, "net_eur")),
        (False, "gross", False, (_GBP, "gbp")),
        (False, "germany", True, (_GBP, None)),
    ],
    ids=["count-the-part-s-own", "unit-the-part-citing-nothing", "unit-another-measure-citing-it"],
)
def test_a_re_proposal_after_a_switch_is_told_the_series_and_unit_the_plan_holds(
    decision: DecisionFactory,
    requirements: RequirementPair,
    count: bool,
    proposed: str,
    cites_row: bool,
    told: tuple[dict[str, Any], str | None],
) -> None:
    """The unit answer's record still names the euro read after the switch, and the refusal has to
    tell what the plan states. A proposal is told the count, the read or the unit it departs
    from.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    edits, gross = _gross_part(ctx)
    net = compile_edit(ctx, edits, gross, ["measure_basis:net"])
    eur = show_edit(ctx, edits, gross, {"unit": _EUR})
    net_eur = show_edit(ctx, edits, net, {"unit": _EUR})
    _unshow(ctx, net_eur)
    edits.count_on(eur, "measure_basis:net", net_eur, holds="measure_basis:gross")
    show_dataset(ctx, edits, eur)
    germany = copy.deepcopy(_FRANCE_KENYA)
    germany["definition"]["identity"]["entities"] = {
        "destination": ["country/KEN"],
        "origin": ["country/DEU"],
    }
    held = {
        "net": net,
        "net_eur": net_eur,
        "gross": gross,
        "gbp": show_edit(ctx, edits, gross, {"unit": _GBP}),
        "germany": show_described(ctx, edits, germany),
    }
    _unit_answered(ctx, _EUR, eur, _EUR, part=gross)
    dataset, derived = requirements
    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": eur, "unit": Unit(**_EUR)}), derived],
    )
    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    plan = load_plan(ctx.state)
    assert plan is not None
    if count:
        pin = show_edit(ctx, edits, eur, options=["measure_basis:net"])
        assert pin == net_eur
        switch: dict[str, Any] = {"inherits": {pin: eur}, "picked": frozenset({pin})}
        restated = {}
    else:
        pin = held["gbp"]
        switch = {"inherits": {pin: eur}, "units": {f"user_unit_{gross}": Unit(**_GBP)}}
        restated = {"unit": Unit(**_GBP)}
    switched = with_window_copies(
        ctx.state,
        lambda: submission_service.submit(
            RevisionSession(call=session_call(ctx), **switch),
            submission_service.Proposal(
                evidence_requirements=[
                    plan.requirement(dataset.id)
                    .model_copy(update={"source_spec_id": pin, **restated})
                    .model_dump(mode="json")
                ],
                amends_version=plan.version,
            ),
            proposer=submission_service.PROPOSE_PLAN,
        ),
    )
    assert switched["outcome"] == Outcome.OK.value, switched
    moved = load_plan(ctx.state)
    assert moved is not None
    holding = moved.requirement(dataset.id)
    cited = holding.decision_ids if cites_row else ()

    refused = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        amends_version=moved.version,
        decisions=[],
        evidence_requirements=[
            holding.model_copy(
                update={
                    "source_spec_id": held[proposed],
                    "unit": Unit(**_USD),
                    "decision_ids": cited,
                }
            )
        ],
        tool_context=ctx,
    )

    unit, series = told
    assert refused["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, refused
    assert (refused["detail"]["unit"], refused["detail"].get("pin")) == (
        unit,
        held[series] if series is not None else None,
    )


def _two_windows_answered(ctx: _FakeToolContext) -> None:
    """Search re-read each window in current euros, and every block is on record."""
    later = _gross_2020_2024()
    later_read = _read_in(_EUR_READ_2020, _EUR)
    later_read["definition"]["identity"]["requested_window"] = later["definition"]["identity"][
        "requested_window"
    ]
    show_parts(ctx, _FRANCE_KENYA, later, _read_in(_EUR_READ, _EUR), later_read)
    _eur_served_over_both_windows(ctx)
    _answered_in_eur(ctx, [_GROSS, _GROSS_2020])


def test_a_window_the_first_plan_left_out_keeps_the_unit_its_answer_chose(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The plan's unit row absorbs only the window it reads. The window added later is told its read
    in euros, and not the whole history's.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    _two_windows_answered(ctx)
    dataset, _ = requirements
    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [
            dataset.model_copy(
                update={"id": "all", "source_spec_id": _EUR_READ, "unit": Unit(**_EUR)}
            )
        ],
        answer_mode=AnswerMode.SERIES,
    )
    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    plan = load_plan(ctx.state)
    assert plan is not None

    refused = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        amends_version=plan.version,
        decisions=[],
        evidence_requirements=[
            dataset.model_copy(
                update={
                    "id": "recent",
                    "period": Period(start=2020, end=2024),
                    "source_spec_id": _GROSS_2020,
                    "unit": Unit(**_USD),
                }
            )
        ],
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, refused
    assert (refused["detail"]["unit"], refused["detail"]["pin"]) == (_EUR, _EUR_READ_2020)


def test_a_unit_answer_given_after_the_plan_landed_holds_the_row_over_the_plan(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA, _read_in(_EUR_READ, _EUR), _read_in(_GBP_READ, _GBP))
    _unit_answered(ctx, _EUR, _EUR_READ, _EUR)
    dataset, _ = requirements
    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": _EUR_READ, "unit": Unit(**_EUR)})],
        answer_mode=AnswerMode.SERIES,
    )
    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    plan = load_plan(ctx.state)
    assert plan is not None
    record_unit_served(
        ctx.state,
        _GROSS,
        _GBP_READ,
        UnitChoice.model_validate(_GBP),
        group=_GROSS,
        chosen=UnitChoice.model_validate(_GBP),
    )
    question = {**_UNIT_QUESTION, "unit": {**_UNIT_QUESTION["unit"], "parts": [_GROSS]}}
    ctx.records = [
        *ctx.records,
        transcript.user_message("In pounds, please."),
        turn_pause("ask", "int_ask_again", {"questions": [question]}),
        user_answer("int_ask_again", {"answers": {"q1": {"kind": "unit", **_GBP}}}),
    ]

    again = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        amends_version=plan.version,
        decisions=[],
        evidence_requirements=[
            plan.requirement(dataset.id).model_copy(
                update={"source_spec_id": _GBP_READ, "unit": Unit(**_GBP)}
            )
        ],
        tool_context=ctx,
    )

    assert again["outcome"] == Outcome.OK.value, again
    revised = load_plan(ctx.state)
    assert revised is not None
    assert [d.chosen for d in revised.decisions if d.slot == f"user_unit_{_GROSS}"] == [
        "current prices in GBP"
    ]


def test_a_bare_prices_answer_on_a_row_s_series_keeps_the_series_off_the_row() -> None:
    row = f"user_unit_{_GROSS}"
    plan = Plan(
        question="q",
        decisions=[
            Decision(
                slot=row,
                description="Which prices the figures are in.",
                options=("current prices in EUR", "constant prices"),
                chosen="current prices in EUR",
                resolved_by=ResolvedBy.USER,
                rationale="The user chose current prices in EUR.",
                fixes=DecisionFixes(prices="current"),
            )
        ],
        evidence_requirements=[
            DatasetRequirement(
                id="aid",
                decision_ids=[row],
                measure="aid",
                entities=[Entity(name="Kenya", role="recipient")],
                period=Period(start=2018, end=2022),
                source_spec_id=_EUR_READ,
                unit=Unit(**_EUR),
            )
        ],
        version=1,
    )
    bare = PricesChoice("constant", asked=True)
    choices = {
        _GROSS: PricesChoice("current", _EUR_READ, unit=Unit(**_EUR), group=_GROSS),
        _EUR_READ: bare,
    }

    assert plan_held_choices(choices, plan, units={})[_EUR_READ] == bare


def test_a_part_refused_the_unit_chosen_states_no_whole_unit_row() -> None:
    """The part's prices row records no whole unit the user chose, so the planner's unit decisions
    on it stand.
    """
    refused = PricesChoice("current", _GROSS, unit=Unit(**_USD))

    assert whole_unit_slots({_GROSS: refused}) == frozenset()


def test_a_unit_switch_after_a_typed_message_moves_the_row_s_decision(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The typed message releases the turn's choices and the plan's unit rows, but the switch is a
    revision stating the row's new unit.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA, _read_in(_EUR_READ, _EUR), _read_in(_USD_READ, _USD))
    _unit_answered(ctx, _EUR, _EUR_READ, _EUR)
    dataset, _ = requirements
    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": _EUR_READ, "unit": Unit(**_EUR)})],
        answer_mode=AnswerMode.SERIES,
    )
    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    ctx.records = [*ctx.records, transcript.user_message("Show it as a chart.")]
    plan = load_plan(ctx.state)
    assert plan is not None
    row = f"user_unit_{_GROSS}"

    switched = _switch_unit_row(
        ctx,
        plan,
        [plan.requirement(dataset.id).model_copy(update={"source_spec_id": _USD_READ})],
        {row: Unit(**_USD)},
    )

    assert switched["outcome"] == Outcome.OK.value, switched
    revised = load_plan(ctx.state)
    assert revised is not None
    assert [d.chosen for d in revised.decisions if d.slot == row] == ["current prices in USD"]


@dataclass(frozen=True)
class _TwoWindows:
    """Each window in current euros, and the whole history in current US dollars, are shown."""

    edits: Route5Edits
    gross: str
    recent: str
    eur: str
    eur_recent: str
    usd: str

    @property
    def row(self) -> str:
        return f"user_unit_{self.gross}"


def _two_windows_shown(ctx: _FakeToolContext) -> _TwoWindows:
    edits = Route5Edits()
    gross = show_part(ctx, edits)
    recent = show_edit(ctx, edits, gross, {"window": {"kind": "range", "from": 2020, "to": 2024}})
    windows = _TwoWindows(
        edits=edits,
        gross=gross,
        recent=recent,
        eur=show_edit(ctx, edits, gross, {"unit": _EUR}),
        eur_recent=show_edit(ctx, edits, recent, {"unit": _EUR}),
        usd=show_edit(ctx, edits, gross, {"unit": _USD}),
    )
    _eur_served_over_both_windows(
        ctx, ((gross, windows.eur), (recent, windows.eur_recent)), group=gross
    )
    _answered_in_eur(ctx, [gross, recent])
    return windows


def _recent_reread(ctx: _FakeToolContext, windows: _TwoWindows) -> str:
    """The plan left the 2020-2024 window out. Returns the id of that window's copy in current US
    dollars.
    """
    read = show_edit(ctx, windows.edits, windows.recent, {"unit": _USD})
    record_units_reread(ctx.state, {windows.recent: (read, Unit(**_USD))})
    return read


def _window_left_out_then_switched(
    tools: dict[str, PlannerTool],
    ctx: _FakeToolContext,
    dataset: DatasetRequirement,
    decision: Decision,
) -> tuple[_TwoWindows, Plan]:
    """The plan reads the whole history alone."""
    windows = _two_windows_shown(ctx)
    landed = _propose_one(
        tools,
        ctx,
        decision,
        [
            dataset.model_copy(
                update={"id": "all", "source_spec_id": windows.eur, "unit": Unit(**_EUR)}
            )
        ],
        answer_mode=AnswerMode.SERIES,
    )
    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    plan = load_plan(ctx.state)
    assert plan is not None
    switched = _switch_unit_row(
        ctx,
        plan,
        [plan.requirement("all").model_copy(update={"source_spec_id": windows.usd})],
        {windows.row: Unit(**_USD)},
    )
    assert switched["outcome"] == Outcome.OK.value, switched
    revised = load_plan(ctx.state)
    assert revised is not None
    return windows, revised


@pytest.mark.parametrize(
    "reread", [True, False], ids=["window-read-by-the-switch", "window-never-read"]
)
def test_a_window_the_plan_left_out_is_told_a_series_in_the_unit_a_switch_picked(
    decision: DecisionFactory, requirements: RequirementPair, reread: bool
) -> None:
    """The switch read the left-out window in dollars too, so a proposal adding it in euros is told
    that read. With no such read on record, the proposal is told the series the row reads in
    dollars.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    dataset, _ = requirements
    windows, revised = _window_left_out_then_switched(tools, ctx, dataset, decision())
    told = _recent_reread(ctx, windows) if reread else windows.usd
    recent = dataset.model_copy(update={"id": "recent", "period": Period(start=2020, end=2024)})

    refused = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        amends_version=revised.version,
        decisions=[],
        evidence_requirements=[
            recent.model_copy(update={"source_spec_id": windows.eur_recent, "unit": Unit(**_EUR)})
        ],
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, refused
    assert (refused["detail"]["unit"], refused["detail"].get("pin")) == (_USD, told), refused

    landed = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        amends_version=revised.version,
        decisions=[],
        evidence_requirements=[
            recent.model_copy(update={"source_spec_id": told, "unit": Unit(**_USD)})
        ],
        tool_context=ctx,
    )

    assert landed["outcome"] == Outcome.OK.value, landed
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.requirement("recent").unit == Unit(**_USD)


def test_a_fresh_plan_s_base_year_refusal_reads_the_answer_not_the_plan_on_record(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """A new plan amends nothing, so its refusal tells the 2020 base year the user answered, not the
    switched 2023.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _offering_constant(), _constant_block(), _read_in(_READ_2020, _USD_2020))
    _unit_answered(ctx, _USD_2020, _READ_2020, _USD_2020)
    dataset, _ = requirements
    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": _READ_2020, "unit": Unit(**_USD_2020)})],
        answer_mode=AnswerMode.SERIES,
    )
    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    plan = load_plan(ctx.state)
    assert plan is not None
    switched = _switch_unit_row(
        ctx,
        plan,
        [plan.requirement(dataset.id).model_copy(update={"source_spec_id": _CONSTANT_GROSS})],
        {f"user_unit_{_GROSS}": Unit(**_USD_2023)},
    )
    assert switched["outcome"] == Outcome.OK.value, switched

    refused = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        decisions=[],
        evidence_requirements=[
            dataset.model_dump(mode="json")
            | {
                "source_spec_id": _READ_2020,
                "unit": {"currency": "USD", "prices": "constant"},
            }
        ],
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.INVALID_PLAN.value, refused
    assert refused["detail"]["unit"] == _USD_2020, refused


def test_a_typed_message_after_the_plan_landed_releases_its_unit_row(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """ "Use US dollars instead" releases the row as it releases every choice."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA, _read_in(_EUR_READ, _EUR), _read_in(_USD_READ, _USD))
    _unit_answered(ctx, _EUR, _EUR_READ, _EUR)
    dataset, _ = requirements
    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": _EUR_READ, "unit": Unit(**_EUR)})],
        answer_mode=AnswerMode.SERIES,
    )
    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    ctx.records = [*ctx.records, transcript.user_message("Use US dollars instead.")]
    plan = load_plan(ctx.state)
    assert plan is not None

    again = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        amends_version=plan.version,
        decisions=[],
        evidence_requirements=[
            plan.requirement(dataset.id).model_copy(
                update={"source_spec_id": _USD_READ, "unit": Unit(**_USD)}
            )
        ],
        tool_context=ctx,
    )

    assert again["outcome"] == Outcome.OK.value, again
    revised = load_plan(ctx.state)
    assert revised is not None
    assert revised.requirement(dataset.id).unit == Unit(**_USD)


def _constant_row_switched(
    tools: dict[str, PlannerTool], ctx: _FakeToolContext, decision: Decision, dataset: Any
) -> Plan:
    show_parts(ctx, _offering_constant(), _constant_block(), _read_in(_READ_2020, _USD_2020))
    _unit_answered(ctx, _USD_2020, _READ_2020, _USD_2020)
    landed = _propose_one(
        tools,
        ctx,
        decision,
        [dataset.model_copy(update={"source_spec_id": _READ_2020, "unit": Unit(**_USD_2020)})],
        answer_mode=AnswerMode.SERIES,
    )
    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    plan = load_plan(ctx.state)
    assert plan is not None
    switched = _switch_unit_row(
        ctx,
        plan,
        [plan.requirement(dataset.id).model_copy(update={"source_spec_id": _CONSTANT_GROSS})],
        {f"user_unit_{_GROSS}": Unit(**_USD_2023)},
    )
    assert switched["outcome"] == Outcome.OK.value, switched
    revised = load_plan(ctx.state)
    assert revised is not None
    return revised


def test_a_skip_of_the_prices_ask_after_a_unit_switch_keeps_the_switched_unit(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """A skip only marks the constant choice asked, so it sets nothing newer than the switch."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    dataset, _ = requirements
    revised = _constant_row_switched(tools, ctx, decision(), dataset)
    ctx.records = [
        *ctx.records,
        _prices_refused_event(_GROSS, asks_user=True),
        _prices_options_ask(),
        _ask_response("ask-prices", {"result": {"skip": True}}),
    ]

    again = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        amends_version=revised.version,
        decisions=[],
        evidence_requirements=[revised.requirement(dataset.id)],
        tool_context=ctx,
    )

    assert again["outcome"] == Outcome.OK.value, again
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.requirement(dataset.id).unit == Unit(**_USD_2023)


_OTHER_GBP = "spec_" + "0d" * 16


@pytest.mark.parametrize(
    ("answer", "left"),
    [
        (PricesChoice("current", asked=True), True),
        (
            PricesChoice("current", _EUR_READ, unit=Unit(**_EUR), group=_GROSS),
            False,
        ),
    ],
    ids=["prices-answer", "unit-answer"],
)
def test_a_member_answered_after_a_unit_switch_leaves_the_row_and_the_rest_hold_it(
    answer: PricesChoice, left: bool
) -> None:
    """The other part's requirement stops citing the row, so the row states one unit and stays
    switchable. A new unit answer on the row sets the whole row.
    """
    row = f"user_unit_{_GROSS}"
    gbp, eur = Unit(**_GBP), Unit(**_EUR)
    plan = Plan(
        question="q",
        decisions=[
            Decision(
                slot=row,
                description="Which prices the figures are in.",
                options=("current prices in GBP", "constant prices"),
                chosen="current prices in GBP",
                resolved_by=ResolvedBy.USER,
                rationale="The user chose current prices in GBP.",
                fixes=DecisionFixes(prices="current"),
            )
        ],
        evidence_requirements=[
            DatasetRequirement(
                id=rid,
                decision_ids=[row],
                measure=rid,
                entities=[Entity(name="Kenya", role="recipient")],
                period=Period(start=2018, end=2022),
                source_spec_id=pin,
                unit=gbp,
            )
            for rid, pin in (("gross", _GBP_READ), ("other", _OTHER_GBP))
        ],
        version=2,
    )
    answered = {
        _GROSS: AnsweredPart(_GROSS, _EUR_READ, eur),
        _UNIT_OTHER: AnsweredPart(_GROSS, _UNIT_OTHER, eur),
    }
    rows = {row: {_GROSS: ("gross",), _UNIT_OTHER: ("other",)}}
    first = PricesChoice("current", _EUR_READ, unit=eur, group=_GROSS)
    choices = {_GROSS: first, _UNIT_OTHER: answer}
    fresh = {_UNIT_OTHER}

    held = plan_held_choices(choices, plan, units={}, answered=answered, rows=rows, fresh=fresh)
    moved = row_members_left(choices, plan, answered=answered, rows=rows, fresh=fresh)

    if left:
        assert held == {
            _UNIT_OTHER: answer,
            _GBP_READ: PricesChoice("current", _GBP_READ, unit=gbp, group=_GROSS),
        }
        assert moved == {"other": frozenset({row})}
    else:
        assert held == choices
        assert moved == {}


def test_a_count_switch_after_a_refused_amendment_keeps_the_switched_unit(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The amendment came before the unit switch's plan, so it releases nothing. A count or scope
    switch moves no unit row.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    edits = Route5Edits()
    gross = show_part(ctx, edits)
    eur_read = show_edit(ctx, edits, gross, {"unit": _EUR})
    usd_read = show_edit(ctx, edits, gross, {"unit": _USD})
    _unit_answered(ctx, _EUR, eur_read, _EUR, part=gross)
    dataset, _ = requirements
    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": eur_read, "unit": Unit(**_EUR)})],
        answer_mode=AnswerMode.SERIES,
    )
    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    plan = load_plan(ctx.state)
    assert plan is not None
    ctx.records = [
        *ctx.records,
        turn_pause("approve", "int_card", {}),
        user_answer("int_card", {"amendment": "Add 2023 too."}),
    ]
    row = f"user_unit_{gross}"
    switched = _switch_unit_row(
        ctx,
        plan,
        [plan.requirement(dataset.id).model_copy(update={"source_spec_id": usd_read})],
        {row: Unit(**_USD)},
    )
    assert switched["outcome"] == Outcome.OK.value, switched
    revised = load_plan(ctx.state)
    assert revised is not None

    counted = _switch_unit_row(
        ctx,
        revised,
        [
            revised.requirement(dataset.id).model_copy(
                update={"source_spec_id": eur_read, "unit": Unit(**_EUR)}
            )
        ],
        {},
    )

    assert counted["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, counted
    assert (counted["detail"]["unit"], counted["detail"].get("pin")) == (_USD, usd_read)


def test_a_unit_switch_discards_a_unit_answer_whose_entry_was_refused(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The euro answer came before the switch's plan."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA, _read_in(_EUR_READ, _EUR), _read_in(_GBP_READ, _GBP))
    _unit_answered(ctx, _USD, _GROSS, _USD)
    dataset, _ = requirements
    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": _GROSS, "unit": Unit(**_USD)})],
        answer_mode=AnswerMode.SERIES,
    )
    assert landed["outcome"] == Outcome.OK.value, landed
    _landed(ctx, landed)
    plan = load_plan(ctx.state)
    assert plan is not None
    record_unit_served(
        ctx.state,
        _GROSS,
        _EUR_READ,
        UnitChoice.model_validate(_EUR),
        group=_GROSS,
        chosen=UnitChoice.model_validate(_EUR),
    )
    question = {**_UNIT_QUESTION, "unit": {**_UNIT_QUESTION["unit"], "parts": [_GROSS]}}
    ctx.records = [
        *ctx.records,
        turn_pause("approve", "int_card", {}),
        user_answer("int_card", {"amendment": "In euros, please."}),
        turn_pause("ask", "int_ask_again", {"questions": [question]}),
        user_answer("int_ask_again", {"answers": {"q1": {"kind": "unit", **_EUR}}}),
    ]
    row = f"user_unit_{_GROSS}"
    switched = _switch_unit_row(
        ctx,
        plan,
        [plan.requirement(dataset.id).model_copy(update={"source_spec_id": _GBP_READ})],
        {row: Unit(**_GBP)},
    )
    assert switched["outcome"] == Outcome.OK.value, switched
    revised = load_plan(ctx.state)
    assert revised is not None

    replanned = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        amends_version=revised.version,
        decisions=[],
        evidence_requirements=[revised.requirement(dataset.id)],
        tool_context=ctx,
    )

    assert replanned["outcome"] == Outcome.OK.value, replanned
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [d.chosen for d in plan.decisions if d.slot == row] == ["current prices in GBP"]


@pytest.mark.parametrize("first_reads_gross", [True, False], ids=["at-once", "on-amendment"])
def test_a_fresh_plan_does_not_read_what_an_earlier_plan_s_unit_row_absorbed(
    decision: DecisionFactory, requirements: RequirementPair, first_reads_gross: bool
) -> None:
    """The fresh plan's row never absorbed the 2020-2024 window, though an earlier plan read it
    under the same id "r1". A proposal adding it in euros is told its read in dollars.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    windows = _two_windows_shown(ctx)
    germany = copy.deepcopy(_FRANCE_KENYA)
    germany["definition"]["identity"]["entities"] = {
        "destination": ["country/KEN"],
        "origin": ["country/DEU"],
    }
    in_euros = show_edit(ctx, windows.edits, hold_described(windows.edits, germany), {"unit": _EUR})
    dataset, _ = requirements
    recent = {"period": Period(start=2020, end=2024), "source_spec_id": windows.eur_recent}
    first = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"id": "r1", **recent, "unit": Unit(**_EUR)})],
        answer_mode=AnswerMode.SERIES,
    )
    assert first["outcome"] == Outcome.OK.value, first
    _landed(ctx, first)
    clear_plan(ctx.state)

    whole = dataset.model_copy(
        update={"id": "r1", "source_spec_id": windows.eur, "unit": Unit(**_EUR)}
    )
    german = dataset.model_copy(
        update={"id": "de", "source_spec_id": in_euros, "unit": Unit(**_EUR)}
    )
    fresh = _propose_one(
        tools,
        ctx,
        decision(),
        [whole if first_reads_gross else german],
        answer_mode=AnswerMode.SERIES,
    )
    assert fresh["outcome"] == Outcome.OK.value, fresh
    if not first_reads_gross:
        _landed(ctx, fresh)
        drafted = load_plan(ctx.state)
        assert drafted is not None
        fresh = call_planner_tool(
            tools["propose_plan"],
            question="q",
            answer_mode=AnswerMode.SERIES,
            amends_version=drafted.version,
            decisions=[],
            evidence_requirements=[whole],
            tool_context=ctx,
        )
        assert fresh["outcome"] == Outcome.OK.value, fresh
    _landed(ctx, fresh)
    plan = load_plan(ctx.state)
    assert plan is not None
    switched = _switch_unit_row(
        ctx,
        plan,
        [plan.requirement("r1").model_copy(update={"source_spec_id": windows.usd})],
        {windows.row: Unit(**_USD)},
    )
    assert switched["outcome"] == Outcome.OK.value, switched
    reread = _recent_reread(ctx, windows)
    revised = load_plan(ctx.state)
    assert revised is not None

    refused = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        amends_version=revised.version,
        decisions=[],
        evidence_requirements=[
            dataset.model_copy(update={"id": "r2", **recent, "unit": Unit(**_EUR)})
        ],
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, refused
    assert (refused["detail"]["unit"], refused["detail"].get("pin")) == (_USD, reread), refused


def test_a_carried_planner_decision_stating_the_unit_the_user_answered_goes_on_amendment(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The stored plan has both decisions on the unit, each cited by both windows."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    later = _gross_2020_2024()
    show_parts(ctx, _FRANCE_KENYA, later)
    _eur_served_over_both_windows(ctx)
    _answered_in_eur(ctx, [_GROSS, _GROSS_2020])
    dataset, _ = requirements
    in_eur = {"unit": Unit(**_EUR)}
    windows = [
        dataset.model_copy(update={"id": "all", "source_spec_id": _EUR_READ, **in_eur}),
        dataset.model_copy(
            update={
                "id": "recent",
                "source_spec_id": _EUR_READ_2020,
                "period": Period(start=2020, end=2024),
                **in_eur,
            }
        ),
    ]
    landed = _propose_one(tools, ctx, decision(), windows, answer_mode=AnswerMode.SERIES)
    assert landed["outcome"] == Outcome.OK.value, landed
    plan = load_plan(ctx.state)
    assert plan is not None
    currency = decision(
        slot="currency_unit",
        description="Currency and price basis for the flows.",
        options=["current euros", "current USD"],
        chosen="current euros",
        resolved_by=ResolvedBy.USER,
        rationale="The figures are stated in one currency.",
        fixes=DecisionFixes(unit=Unit(**_EUR)),
    )
    save_plan(
        ctx.state,
        Plan.model_validate(
            {
                **plan.model_dump(),
                "decisions": [*plan.decisions, currency],
                "evidence_requirements": [
                    r.model_copy(update={"decision_ids": (*r.decision_ids, "currency_unit")})
                    if r.id in {"all", "recent"}
                    else r
                    for r in plan.evidence_requirements
                ],
            }
        ),
    )

    amended = _propose(
        tools,
        ctx,
        decision(),
        [windows[0].model_copy(update={"measure": "aid from France to Kenya"})],
        answer_mode=AnswerMode.SERIES,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    revised = load_plan(ctx.state)
    assert revised is not None
    assert "currency_unit" not in {d.slot for d in revised.decisions}
    assert [
        "currency_unit" in revised.requirement(rid).decision_ids for rid in ("all", "recent")
    ] == [False, False]
    assert f"user_unit_{_GROSS}" in revised.requirement("recent").decision_ids


def test_a_unit_search_refused_holds_the_plan_to_the_unit_the_series_is_served_in(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    _unit_answered(ctx, {**_USD_2020, "currency": "EUR"}, _GROSS, _USD)
    dataset, derived = requirements

    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": _GROSS, "unit": Unit(**_USD)}), derived],
    )

    assert landed["outcome"] == Outcome.OK.value, landed


@pytest.mark.parametrize("lead_refused", [False, True], ids=["window-refused", "lead-refused"])
def test_a_window_search_refused_the_unit_keeps_a_prices_decision_of_its_own(
    decision: DecisionFactory, requirements: RequirementPair, lead_refused: bool
) -> None:
    """The refused window is fetched as served, so its unit is a decision apart from the question's."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    later = _gross_2020_2024()
    show_parts(ctx, _FRANCE_KENYA, later)
    eur, usd = UnitChoice.model_validate(_EUR), UnitChoice.model_validate(_USD)
    read, refused = (_GROSS_2020, _GROSS) if lead_refused else (_GROSS, _GROSS_2020)
    read_as = _EUR_READ_2020 if lead_refused else _EUR_READ
    record_unit_read(ctx.state, read, read_as)
    record_unit_served(ctx.state, read, read_as, eur, group=_GROSS, chosen=eur)
    record_unit_served(ctx.state, refused, refused, usd, group=_GROSS, chosen=eur)
    _answered_in_eur(ctx, [_GROSS, _GROSS_2020])
    dataset, _ = requirements
    pins = {read: (read_as, _EUR), refused: (refused, _USD)}

    landed = _propose_one(
        tools,
        ctx,
        decision(),
        [
            dataset.model_copy(
                update={
                    "id": "all",
                    "source_spec_id": pins[_GROSS][0],
                    "unit": Unit(**pins[_GROSS][1]),
                }
            ),
            dataset.model_copy(
                update={
                    "id": "recent",
                    "source_spec_id": pins[_GROSS_2020][0],
                    "period": Period(start=2020, end=2024),
                    "unit": Unit(**pins[_GROSS_2020][1]),
                }
            ),
        ],
        answer_mode=AnswerMode.SERIES,
    )

    assert landed["outcome"] == Outcome.OK.value, landed
    plan = load_plan(ctx.state)
    assert plan is not None
    cited = {
        rid: [slot for slot in plan.requirement(rid).decision_ids if slot.startswith("user_")]
        for rid in ("all", "recent")
    }
    row, own = f"user_unit_{_GROSS}", f"user_prices_{refused}"
    on_row = "recent" if lead_refused else "all"
    off_row = "all" if lead_refused else "recent"
    assert cited == {on_row: [row], off_row: [own]}
    chosen = {d.slot: d.chosen for d in plan.decisions if d.slot.startswith("user_")}
    assert chosen == {row: "current prices in EUR", own: "current prices in USD"}


_DAC2A = "provenance/OECDDAC2A"


def _with_provenance(block: dict[str, Any], provenance: str) -> dict[str, Any]:
    """The identity of `block` and of each series it offers."""
    block = copy.deepcopy(block)
    for definition in (
        block["definition"],
        *(alt["definition"] for alt in block["resolved"]["alternative_measures"]),
    ):
        definition["identity"]["facets"] = {"provenance": {"state": "value", "ref": provenance}}
    return block


def _counted_net(block: dict[str, Any]) -> dict[str, Any]:
    for slot in block["definition"]["identity"]["slots"]:
        if slot["property"] == "nettingBasis":
            slot["binding"]["ref"] = "Net"
    return block


@pytest.mark.parametrize(
    ("currency", "provenance", "net", "found"),
    [
        ("USD", _DAC2A, False, True),
        ("USD", _DAC2A, True, True),
        ("EUR", _DAC2A, False, False),
        ("USD", "provenance/OECDCreditorReportingSystem", False, False),
    ],
    ids=["same-measure", "other-count", "other-currency", "other-provenance"],
)
def test_constant_prices_a_later_search_found_name_that_series(
    decision: DecisionFactory,
    requirements: RequirementPair,
    currency: str,
    provenance: str,
    net: bool,
    found: bool,
) -> None:
    """The series is named only where it measures what the pin measures, from the part's provenance
    and in its currency. Otherwise the planner asks the user.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    edits = Route5Edits()
    gross = hold_described(edits, _with_provenance(_FRANCE_KENYA, _DAC2A))
    counted = hold_described(edits, _counted_net(_with_provenance(_FRANCE_KENYA, _DAC2A)))
    edits.count_on(gross, "measure_basis:net", counted, holds="measure_basis:gross")
    show_dataset(ctx, edits, gross)
    pinned = compile_edit(ctx, edits, gross, ["measure_basis:net"]) if net else gross
    base = (
        pinned
        if provenance == _DAC2A
        else hold_described(edits, _with_provenance(_FRANCE_KENYA, provenance))
    )
    unit = {"currency": "USD", "prices": "constant", "base_year": 2023}
    later = show_edit(ctx, edits, base, {"unit": {**unit, "currency": currency}})
    ctx.records = _prices_ask_events(gross)
    dataset, derived = requirements

    refused = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": pinned, "unit": None}), derived],
    )

    if not found:
        assert refused["detail"] == _user_prices(gross, dataset.id), refused
        assert refused["action"]["call"] == PLANNER_ASK
        return
    assert refused["detail"] == _user_prices(gross, dataset.id, unit=unit, pin=later), refused
    assert refused["action"] == {"call": "propose_plan", "needs": ["evidence_requirements"]}

    ctx.records = [*ctx.records, response_event("propose_plan", refused)]
    moved = dataset.model_copy(update={"source_spec_id": later, "unit": Unit(**unit)})
    landed = _propose_one(tools, ctx, decision(), [moved, derived])

    assert landed["outcome"] == Outcome.OK.value, landed
    plan = load_plan(ctx.state)
    assert plan is not None
    assert f"user_prices_{gross}" in plan.requirement(dataset.id).decision_ids


async def test_a_part_alignment_moves_is_held_to_the_user_s_prices(
    decision: DecisionFactory,
) -> None:
    ctx = _FakeToolContext()
    health = us_2023_block("health")
    inclusive = us_2023_block("health_inclusive")
    stated = _stated_provider(_french(inclusive))
    show_parts(ctx, health, inclusive, stated)
    save_aligned_pin(
        ctx.state,
        AlignedPin(
            origin=health["spec_id"],
            option_ids=("flow_scope:inclusive",),
            spec_id=inclusive["spec_id"],
            digest={},
        ),
        warnings=(),
    )
    ctx.records = _prices_ask_events(part=health["spec_id"])
    extra = _french_health_compared(stated)

    result = await _us_2023(
        functools.partial(
            call_planner_tool, planner_tools(surface=WholeCompiles())["propose_plan"]
        ),
        ctx,
        decision(),
        part="health",
        whole=None,
        declared=True,
        whole_axis="donor",
        extra=extra,
    )

    assert result["code"] == ProblemCode.USER_DECISION_DROPPED.value, result
    assert result["detail"]["part"] == health["spec_id"]


def test_a_whole_declared_from_a_priced_part_is_held_to_the_user_s_prices(
    requirement: Callable[..., DatasetRequirement],
) -> None:
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    sources = _shown_readings(ctx)
    parts = Parts(sources.get, sources.block, shown=PIN_SOURCES_SLOT.read(ctx.state).keys())
    part = requirement(id="part", source_spec_id=_GROSS)
    total = requirement(
        id="total",
        source_spec_id="spec_" + "2" * 32,
        unit=None,
        whole_of=WholeOf(part="part", axis="flow_scope"),
    )

    refused = prices_decisions(
        {_GROSS: PricesChoice("constant")},
        [total],
        [total, part],
        parts=parts,
        propose="propose_plan",
    )

    assert isinstance(refused, dict), refused
    assert refused["code"] == ProblemCode.USER_DECISION_DROPPED.value
    assert refused["detail"]["part"] == _GROSS
    assert refused["detail"]["requirement_id"] == "total"


def test_a_direct_pin_of_an_unshown_compile_is_held_to_the_user_s_prices(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The compile was made for another input and never shown to the planner, but it reads what the
    priced part measures.
    """
    ctx = _FakeToolContext()
    edits = Route5Edits()
    gross = show_part(ctx, edits)
    compiled = show_edit(ctx, edits, gross, {"window": {"kind": "range", "from": 2020, "to": 2024}})
    held = PIN_SOURCES_SLOT.read(ctx.state)[compiled]
    _unshow(ctx, compiled)
    save_aligned_pin(
        ctx.state,
        AlignedPin(
            origin="spec_" + "4" * 32,
            option_ids=("measure_basis:gross",),
            spec_id=compiled,
            digest={"spec_block": held.block},
            definition=held.definition,
        ),
        warnings=(),
    )
    ctx.records = _prices_ask_events(gross)
    dataset, derived = requirements
    direct = dataset.model_copy(update={"source_spec_id": compiled, "unit": None})

    refused = _propose_one(planner_tools(), ctx, decision(), [direct, derived])

    assert refused["code"] == ProblemCode.USER_DECISION_DROPPED.value, refused
    assert refused["detail"]["part"] == gross
    assert refused["detail"]["requirement_id"] == dataset.id


def test_an_answer_to_another_question_leaves_the_prices_choice_standing(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    ctx.records = [*_prices_ask_events(), *_measure_ask_events(_GROSS)]
    dataset, derived = requirements

    refused = _propose_one(
        tools,
        ctx,
        decision(),
        [dataset.model_copy(update={"source_spec_id": _GROSS, "unit": None}), derived],
    )

    assert refused["code"] == ProblemCode.USER_DECISION_DROPPED.value, refused
    assert refused["detail"]["part"] == _GROSS


def test_a_constant_unit_with_no_base_year_is_told_the_base_year_its_source_states(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _, gross, constant = _constant_part(ctx)
    ctx.records = _prices_ask_events(gross)
    dataset, derived = requirements
    stated = dataset.model_dump(mode="json") | {
        "source_spec_id": constant,
        "unit": {"currency": "USD", "prices": "constant"},
    }

    refused = _propose_one(tools, ctx, decision(), [stated, derived.model_dump(mode="json")])

    assert refused["code"] == ProblemCode.INVALID_PLAN.value, refused
    assert refused["detail"] == _user_prices(
        gross, dataset.id, unit={"currency": "USD", "prices": "constant", "base_year": 2023}
    )
    assert refused["action"] == {"call": "propose_plan", "needs": ["evidence_requirements"]}


def test_a_constant_unit_with_no_base_year_and_no_prices_choice_is_refused_as_before(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _offering_constant(), _constant_block())
    dataset, derived = requirements
    stated = dataset.model_dump(mode="json") | {
        "source_spec_id": _CONSTANT_GROSS,
        "unit": {"currency": "USD", "prices": "constant"},
    }

    refused = _propose_one(tools, ctx, decision(), [stated, derived.model_dump(mode="json")])

    assert refused["code"] == ProblemCode.INVALID_PLAN.value, refused
    assert list(refused["detail"]) == ["errors"]
    assert "constant prices need a base_year" in refused["message"]


@pytest.mark.parametrize(
    "unit",
    [{"currency": "USD", "prices": "constant"}, None],
    ids=["constant-without-base-year", "no-unit"],
)
def test_current_prices_on_the_constant_series_get_one_instruction(
    decision: DecisionFactory, requirements: RequirementPair, unit: dict[str, str] | None
) -> None:
    """The pin is in constant 2023 US dollars, whether its unit lacks a base year or is left out."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    _, gross, constant = _constant_part(ctx)
    ctx.records = _prices_ask_events(gross, prices="current")
    dataset, derived = requirements
    stated = dataset.model_dump(mode="json") | {"source_spec_id": constant, "unit": unit}

    refused = _propose_one(tools, ctx, decision(), [stated, derived.model_dump(mode="json")])

    assert refused["detail"] == {
        "slot": f"user_prices_{gross}",
        "chosen": "current prices",
        "part": gross,
        "requirement_id": dataset.id,
        "unit": {"currency": "USD", "prices": "current"},
        "pin": gross,
    }, refused
    assert refused["action"] == {"call": "propose_plan", "needs": ["evidence_requirements"]}


def test_a_prices_choice_binds_only_the_part_it_was_asked_about(
    decision: DecisionFactory, requirement: Callable[..., DatasetRequirement]
) -> None:
    """A second requirement of another measure is told neither the base year nor the `spec_id` of
    the aid series.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    edits, gross, constant = _constant_part(ctx)
    gni = show_described(ctx, edits, _priced_block(_LCU_PART, "CurrencyKES", "KES", measured="gni"))
    ctx.records = _prices_ask_events(gross)
    aid = requirement(
        id="oda",
        source_spec_id=constant,
        unit=Unit(currency="USD", prices="constant", base_year=2023),
    )
    other = requirement(id="gni", source_spec_id=gni, unit=None)

    result = _propose_one(tools, ctx, decision(), [aid, other], answer_mode=AnswerMode.SERIES)

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert f"user_prices_{gross}" in plan.requirement("oda").decision_ids
    assert f"user_prices_{gross}" not in plan.requirement("gni").decision_ids


_GDP_PART = "spec_" + "9" * 32


def _priced_block(
    spec_id: str,
    ref: str,
    currency: str,
    *,
    offers: Sequence[str] = (),
    measured: str | None = None,
) -> dict[str, Any]:
    """Each of `offers` is its count in other prices (axis `unit`). With `measured` it reads as
    another measure.
    """
    block = copy.deepcopy(_FRANCE_KENYA)
    block["spec_id"] = spec_id
    block["definition"]["spec_id"] = spec_id
    if measured is not None:
        block["definition"]["identity"]["shape"]["measured_property"] = measured
    if ref.startswith("Constant"):
        block["definition"]["identity"]["shape"]["measurement_qualifier"] = "RealValue"
    block["resolved"]["facets"]["unit"] = {"basis": "fallback", "ref": ref, "currency": currency}
    block["resolved"]["alternative_measures"] = [
        *block["resolved"]["alternative_measures"],
        *(
            {
                "definition": {**block["definition"], "spec_id": offered},
                "label": "constant prices",
                "axis": "unit",
                "measure_axis_values": [],
            }
            for offered in offers
        ),
    ]
    return block


@pytest.mark.parametrize(
    ("current", "pins", "units"),
    [
        (
            True,
            ("gross", "net_eur"),
            (Unit(currency="USD", prices="current"), Unit(currency="EUR", prices="current")),
        ),
        (
            False,
            ("constant_2023", "constant_2015"),
            (
                Unit(currency="USD", prices="constant", base_year=2023),
                Unit(currency="USD", prices="constant", base_year=2015),
            ),
        ),
    ],
    ids=["usd-and-eur", "two-base-years"],
)
def test_one_prices_choice_fixes_the_price_basis_alone(
    decision: DecisionFactory,
    requirement: Callable[..., DatasetRequirement],
    current: bool,
    pins: tuple[str, str],
    units: tuple[Unit, Unit],
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    edits = Route5Edits()
    gross = show_part(ctx, edits)
    net = hold_described(edits, _counted_net(_priced_block(_NET, "CurrencyEUR", "EUR")))
    edits.count_on(gross, "measure_basis:net", net, holds="measure_basis:gross")
    held = {
        "gross": gross,
        "constant_2023": show_edit(ctx, edits, gross, {"unit": _CONSTANT_2023}),
        "constant_2015": show_edit(
            ctx,
            edits,
            gross,
            {"unit": {"currency": "USD", "prices": "constant", "base_year": 2015}},
        ),
        "net_eur": compile_edit(ctx, edits, gross, ["measure_basis:net"]),
    }
    show_dataset(ctx, edits, held["net_eur"])
    shown = PIN_SOURCES_SLOT.read(ctx.state)
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            **shown,
            held["net_eur"]: shown[held["net_eur"]].model_copy(update={"other_count_of": gross}),
        },
    )
    ctx.records = _prices_ask_events(gross, prices="current" if current else "constant")
    first, second = (
        requirement(id=rid, source_spec_id=held[pin], unit=unit)
        for rid, pin, unit in zip(("first", "second"), pins, units, strict=True)
    )

    result = _propose_one(tools, ctx, decision(), [first, second], answer_mode=AnswerMode.SERIES)

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    for rid in ("first", "second"):
        assert f"user_prices_{gross}" in plan.requirement(rid).decision_ids


def _aid_and_gdp(ctx: _FakeToolContext) -> tuple[str, str, str]:
    """The prices answers are current for aid and the constant copy for GDP. Returns the ids of the
    aid part, the GDP part and the copy.
    """
    edits = Route5Edits()
    gross = show_part(ctx, edits)
    gdp = show_described(ctx, edits, _priced_block(_GDP_PART, "CurrencyUSD", "USD", measured="gdp"))
    gdp_constant = show_edit(
        ctx, edits, gdp, {"unit": {"currency": "USD", "prices": "constant", "base_year": 2015}}
    )
    ctx.records = [*_prices_ask_events(gross, prices="current"), *_prices_ask_events(gdp)]
    return gross, gdp, gdp_constant


def test_current_prices_for_aid_and_constant_prices_for_gdp_both_hold(
    decision: DecisionFactory, requirement: Callable[..., DatasetRequirement]
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    gross, gdp, gdp_constant = _aid_and_gdp(ctx)
    aid = requirement(id="oda", source_spec_id=gross, unit=Unit(currency="USD", prices="current"))
    gdp_reqt = requirement(
        id="gdp",
        source_spec_id=gdp_constant,
        unit=Unit(currency="USD", prices="constant", base_year=2015),
    )

    result = _propose_one(tools, ctx, decision(), [aid, gdp_reqt], answer_mode=AnswerMode.SERIES)

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    fixed = {
        d.slot: d.fixes.prices if d.fixes else None
        for d in plan.decisions
        if d.slot.startswith("user_prices_")
    }
    assert fixed == {f"user_prices_{gross}": "current", f"user_prices_{gdp}": "constant"}


def test_each_prices_row_of_the_card_names_its_part(
    decision: DecisionFactory, requirement: Callable[..., DatasetRequirement]
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    gross, gdp, gdp_constant = _aid_and_gdp(ctx)
    aid = requirement(
        id="oda",
        measure="aid to Kenya",
        source_spec_id=gross,
        unit=Unit(currency="USD", prices="current"),
    )
    gdp_reqt = requirement(
        id="gdp",
        measure="Kenya's GDP",
        source_spec_id=gdp_constant,
        unit=Unit(currency="USD", prices="constant", base_year=2015),
    )
    result = _propose_one(tools, ctx, decision(), [aid, gdp_reqt], answer_mode=AnswerMode.SERIES)
    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    names = plan_words(plan).names
    rows = card_questions(plan)

    assert rows[f"user_prices_{gross}"] == f"Prices: {names['oda']}"
    assert rows[f"user_prices_{gdp}"] == f"Prices: {names['gdp']}"
    assert names["oda"] != names["gdp"]


async def test_constant_prices_restated_with_their_base_year_land_as_the_user_s_decision(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The decision fixes the price basis alone."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    _, gross, constant = await asyncio.to_thread(_constant_part, ctx)
    ctx.records = _prices_ask_events(gross)
    dataset, derived = requirements
    priced = dataset.model_copy(
        update={
            "source_spec_id": constant,
            "unit": Unit(currency="USD", prices="constant", base_year=2023),
        }
    )

    result = _propose_one(tools, ctx, decision(), [priced, derived])

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    (prices,) = [d for d in plan.decisions if d.slot == f"user_prices_{gross}"]
    assert (prices.chosen, prices.resolved_by) == ("constant prices", ResolvedBy.USER)
    assert prices.fixes == DecisionFixes(prices="constant")
    assert prices.slot in plan.requirement(dataset.id).decision_ids
    schemas = await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()
    pin = plan.requirement(dataset.id).source_spec_id
    assert pin is not None
    copied = WINDOWED_PINS_SLOT.read(ctx.state)[pin]
    assert (copied.windowed_from, copied.block is not None) == (constant, True)
    compiled = compile_plan(
        plan=plan,
        translation=build_translation(plan, {dataset.id: pin}),
        schemas={tool.name: tool for tool in schemas},
        discovered={dataset.id: block_source(copied.block or {}, definition=copied.identity)},
    )
    assert compiled.workflow is not None, compiled.issues


def test_a_user_decision_the_user_s_answer_supersedes_goes_with_it(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    dataset, derived = requirements
    ctx.records = _measure_ask_events(_GROSS)
    first = _propose_one(
        tools, ctx, decision(), [dataset.model_copy(update={"source_spec_id": _GROSS}), derived]
    )
    assert first["outcome"] == Outcome.OK.value, first
    _recorded(ctx, first)
    ctx.records = [*ctx.records, *_measure_ask_events(_NET)]

    second = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[dataset.model_copy(update={"source_spec_id": _NET}), derived],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [(d.slot, d.resolved_by) for d in plan.decisions] == [
        ("measure", ResolvedBy.PLANNER_DEFAULT),
        (search_pin_slot(_NET), ResolvedBy.USER),
    ]


@pytest.mark.parametrize("amended", [True, False], ids=["amended", "silent"])
def test_an_amendment_at_approval_may_re_pin_a_measure_the_user_picked(
    decision: DecisionFactory, requirements: RequirementPair, amended: bool
) -> None:
    """With no word from the user, the same re-pin is refused."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    show_parts(ctx, _FRANCE_KENYA)
    dataset, derived = requirements
    ctx.records = _measure_ask_events(_GROSS)
    first = _propose_one(
        tools, ctx, decision(), [dataset.model_copy(update={"source_spec_id": _GROSS}), derived]
    )
    assert first["outcome"] == Outcome.OK.value, first
    _recorded(ctx, first)
    if amended:
        ctx.records = [*ctx.records, *_amendment_events("use net disbursements")]

    second = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[dataset.model_copy(update={"source_spec_id": _NET}), derived],
        amends_version=first["version"],
        tool_context=ctx,
    )

    if not amended:
        assert second["code"] == ProblemCode.USER_DECISION_DROPPED.value, second
        return
    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    assert search_pin_slot(_GROSS) not in {d.slot for d in plan.decisions}


@pytest.mark.parametrize("answered", [True, False], ids=["answered", "silent"])
def test_the_user_may_drop_the_series_their_decision_fixed(
    decision: DecisionFactory, requirement: RequirementFactory, answered: bool
) -> None:
    debt = requirement(decision_ids=("measure", "window"))
    stock = requirement(id="debt_stock", measure="external debt stock")
    tools = planner_tools()
    ctx = _FakeToolContext()
    first = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        decisions=[*drafts([decision()]), _period_decision(fixes=["period"], resolved_by="user")],
        evidence_requirements=[debt, stock],
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value, first
    _recorded(ctx, first)
    if answered:
        ctx.records = [*ctx.records, *_amendment_events("drop debt service")]

    second = call_planner_tool(
        tools["propose_plan"],
        removed_evidence_requirements=[debt.id],
        amends_version=first["version"],
        tool_context=ctx,
    )

    if not answered:
        assert second["code"] == ProblemCode.USER_DECISION_DROPPED.value, second
        return
    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [d.slot for d in plan.decisions] == ["measure"]


def test_a_patch_moving_a_shared_planner_decision_s_value_is_refused_until_restated() -> None:
    """The decision also fixes the rank's `direction`, so it still backs the rank once the patch
    moves the dataset's period.
    """
    flows = DatasetRequirement(
        id="flows",
        decision_ids=["scope"],
        measure="aid received",
        entities=[Entity(name="Kenya", role="recipient")],
        period=Period(start=2024, end=2024),
    )
    ranked = RankRequirement(
        id="ranked",
        decision_ids=["scope"],
        input_id="flows",
        direction=RankDirection.HIGHEST_FIRST,
        among=RankAmong.POPULATION,
    )
    scope = {
        "slot": "scope",
        "description": "Which year, and which end of the ranking first.",
        "options": ["2024, highest first", "2023, highest first"],
        "chosen": "2024, highest first",
        "resolved_by": "planner_default",
        "rationale": "The latest year, largest recipients first.",
        "fixes": ["period", "direction"],
    }
    moved = flows.model_copy(update={"period": Period(start=2023, end=2023)})
    tools = planner_tools()
    ctx = _FakeToolContext()
    first = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[scope],
        evidence_requirements=[flows, ranked],
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value, first

    refused = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[moved],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.SHARED_DECISION_CONTRADICTED.value, refused
    assert refused["detail"] == {
        "slot": "scope",
        "field": "period",
        "decided": Period(start=2024, end=2024).model_dump(mode="json"),
        "stated": Period(start=2023, end=2023).model_dump(mode="json"),
        "requirement_id": "flows",
        "still_cited_by": ["ranked"],
    }
    assert refused["action"] == {"call": "propose_plan", "needs": ["decisions"]}
    kept = load_plan(ctx.state)
    assert kept is not None
    assert kept.version == first["version"]
    restated = call_planner_tool(
        tools["propose_plan"],
        decisions=[{**scope, "chosen": "2023, highest first"}],
        evidence_requirements=[moved],
        amends_version=first["version"],
        tool_context=ctx,
    )
    assert restated["outcome"] == Outcome.OK.value, restated
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.decisions[0].fixes == DecisionFixes(
        period=Period(start=2023, end=2023), direction=RankDirection.HIGHEST_FIRST
    )


def test_the_card_after_an_amendment_shows_no_decision_the_plan_contradicts(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The card's decisions (`shown_decisions`) and the `plan.proposed` frame have to agree with the
    recorded requirements.
    """
    dataset, derived = requirements
    assert isinstance(dataset, DatasetRequirement)
    cited = dataset.model_copy(update={"decision_ids": ("measure", "window", "currency")})
    currency = {
        "slot": "currency",
        "description": "Which unit to report in.",
        "options": ["current US dollars", "constant 2020 US dollars"],
        "chosen": "current US dollars",
        "resolved_by": "planner_default",
        "rationale": "The unit every source reports.",
        "fixes": ["unit"],
    }
    tools = planner_tools()
    ctx = _FakeToolContext()
    first = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[
            *drafts([decision()]),
            _period_decision(fixes=["period"], resolved_by="user"),
            currency,
        ],
        evidence_requirements=[cited, derived],
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value
    _recorded(ctx, first)

    def shown() -> list[tuple[str, str, ResolvedBy]]:
        # The card is offered for a compiled plan only.
        plan = _translate(ctx)
        for requirement in plan.evidence_requirements:
            for slot in requirement.decision_ids:
                cited_decision = next(d for d in plan.decisions if d.slot == slot)
                assert fix_disagreements(requirement, cited_decision) == []
        card = [(d.slot, d.chosen, d.resolved_by) for d in shown_decisions(plan)]
        payload = {**plan.model_dump(mode="json"), "summary": "", "revision": plan_revision(plan)}
        offered = Paused(kind="approve", interrupt_id=wire_id("int"), round=1, payload=payload)
        (frame,) = _studio_translator()._interrupt_frames(offered)
        wire = {"user": ResolvedBy.USER, "default": ResolvedBy.PLANNER_DEFAULT}
        assert [(d.id, d.chosen, wire[d.resolved_by]) for d in frame.decisions] == card
        return card

    refused = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[cited.model_copy(update={"period": Period(start=2010, end=2024)})],
        amends_version=first["version"],
        tool_context=ctx,
    )
    assert refused["code"] == ProblemCode.USER_DECISION_CONTRADICTED.value, refused
    assert shown() == [
        ("measure", "annual debt service", ResolvedBy.PLANNER_DEFAULT),
        ("window", "2015 to 2024", ResolvedBy.USER),
        ("currency", "current US dollars", ResolvedBy.PLANNER_DEFAULT),
    ]

    repriced = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[
            cited.model_copy(
                update={"unit": Unit(currency="USD", prices="constant", base_year=2020)}
            )
        ],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert repriced["outcome"] == Outcome.OK.value, repriced
    assert shown() == [
        ("measure", "annual debt service", ResolvedBy.PLANNER_DEFAULT),
        ("window", "2015 to 2024", ResolvedBy.USER),
    ]


def test_an_amendment_unpinning_a_settled_pin_drops_the_decision_written_for_it(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The model never wrote the pin's decision and has no reason to remove it, so `propose_plan`
    drops it once nothing cites it.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    _show(ctx, SPEC)
    dataset, derived = requirements
    first = _propose(
        tools, ctx, decision(), [dataset.model_copy(update={"source_spec_id": SPEC}), derived]
    )
    assert first["outcome"] == Outcome.OK.value

    second = call_planner_tool(
        tools["propose_plan"],
        evidence_requirements=[dataset],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [d.slot for d in plan.decisions] == ["measure"]


@pytest.mark.parametrize(
    "shown",
    [{}, {POPULATION_SPEC: True}, {SPEC: False}],
    ids=["nothing_shown", "another_id_shown", "shown_as_a_candidate"],
)
def test_a_pin_no_search_settled_on_records_as_written(
    decision: DecisionFactory, requirements: RequirementPair, shown: dict[str, bool]
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    for spec_id, settled in shown.items():
        _show(ctx, spec_id, settled=settled)
    dataset, derived = requirements
    pinned = dataset.model_copy(update={"source_spec_id": SPEC})

    result = _propose_one(tools, ctx, decision(), [pinned, derived])

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.decisions == (decision(),)
    assert plan.requirement(dataset.id) == pinned


def test_propose_plan_accepts_a_user_election_from_the_graphs_clarify_interrupt(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The `clarify` interrupt has its candidates at `args["payload"]["candidates"]`, and `ask_user`
    at `args["candidates"]`. `harness.agents.planner.call._offered_candidates` reads both.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    ctx.records = [
        _clarify_ask_event(
            [{"spec_id": SPEC, "label": "a"}, {"spec_id": POPULATION_SPEC, "label": "b"}]
        ),
        _clarify_answer_event(_option(SPEC)),
    ]
    dataset, derived = requirements
    elected = decision(
        chosen="total debt stock",
        resolved_by=ResolvedBy.USER,
        fixes=DecisionFixes(source_spec_id=SPEC),
    )

    result = _propose_one(
        tools, ctx, elected, [dataset.model_copy(update={"source_spec_id": SPEC}), derived]
    )

    assert result["outcome"] == Outcome.OK.value
    assert PLAN_STATE_KEY in ctx.state


def test_elected_spec_ids_pairs_a_response_with_the_call_that_precedes_it() -> None:
    """Two rounds share one wire id and offer disjoint sets, so an answer is matched to the pause
    just before it.
    """
    other_spec = "spec_" + "d" * 32
    tool_context = _FakeToolContext()
    tool_context.records = [
        _clarify_ask_event(
            [{"spec_id": SPEC, "label": "a"}, {"spec_id": POPULATION_SPEC, "label": "b"}]
        ),
        _clarify_answer_event(_option(SPEC)),
        _clarify_ask_event([{"spec_id": other_spec, "label": "c"}]),
    ]

    assert elected_spec_ids(session_call(tool_context)) == frozenset({SPEC})


def test_propose_plan_accepts_an_explicit_null_for_an_optional_field(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    dataset, derived = (
        requirement.model_dump(mode="json", exclude_none=True) for requirement in requirements
    )
    dataset |= {"unit": None, "source": None, "stat_vars": None}

    result = _propose_one(
        tools,
        ctx,
        decision().model_dump(mode="json", exclude_none=True),
        [dataset, derived],
        amends_version=None,
    )

    assert result["outcome"] == Outcome.OK.value


def test_declaring_a_plan_ready_twice_changes_nothing(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    # Approval is the graph's business, so `declare_ready` makes no transition.
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    _translate(ctx)

    first = _declare(ctx)
    second = _declare(ctx)

    assert first == second
    stored = load_plan(ctx.state)
    assert stored is not None
    assert stored.status == PlanStatus.PENDING_APPROVAL


@pytest.mark.parametrize("kind", list(REPAIR_OF), ids=lambda kind: kind.value)
def test_a_referral_whose_kind_carries_a_repair_is_refused_without_it(kind: ReferralKind) -> None:
    """A kind in `REPAIR_OF` is told as the referral's `repair`."""
    valid = _referral_of(kind, "a")
    assert valid.repair == REPAIR_OF[kind]
    with pytest.raises(ValidationError, match="carries its own guidance as repair"):
        Referral.model_validate(valid.model_dump() | {"repair": None})


def test_the_summary_carries_nothing_the_plan_record_already_states(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """The plan card and translation read the plan record, and a second description here could
    disagree with it.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)
    _translate(ctx)

    result = _declare(ctx)

    assert set(cast("dict[str, Any]", result["summary"])) == {"version", "revision", "warnings"}


def test_the_entity_role_field_declares_the_party_words() -> None:
    # `search` drops a role word outside its lexicon, so the enum is the closed set a model is held
    # to.
    schema = Entity.model_json_schema()["properties"]["role"]
    assert schema["enum"] == list(PARTY_ROLES)
    for party in PARTY_ROLES:
        assert flow_side(party) is not None
        assert party_role(party) == party


async def test_an_accepted_proposal_answers_with_the_translation(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    """A proposal that records nothing translates nothing."""
    translated: list[int] = []

    async def translate(call: Any) -> dict[str, object]:
        stored = load_plan(call.state)
        assert stored is not None
        translated.append(stored.version)
        return {"outcome": Outcome.OK.value}

    tools = planner_tools(translate=translate)
    ctx = _FakeToolContext()

    accepted = await _propose_translated(tools, ctx, decision(), requirements)
    refused = await _propose_translated(tools, ctx, decision(), requirements, amends_version=7)

    assert accepted["outcome"] == Outcome.OK.value
    assert accepted["translation"] == {"outcome": Outcome.OK.value}
    assert refused["outcome"] != Outcome.OK.value
    assert "translation" not in refused
    assert translated == [1]


async def test_a_referred_translation_leaves_the_proposed_version_recorded(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    dataset, _derived = requirements
    referral = _referral_of(ReferralKind.NO_DATA, dataset.id)

    async def translate(call: Any) -> dict[str, object]:
        save_referral(call.state, referral)
        return {"kind": referral.kind.value, "outcome": referral.outcome.value}

    tools = planner_tools(translate=translate)
    ctx = _FakeToolContext()

    result = await _propose_translated(tools, ctx, decision(), requirements)

    assert (result["outcome"], result["version"]) == (Outcome.OK.value, 1)
    assert result["translation"] == {"kind": "no_data", "outcome": "invalid_input"}
    stored = load_plan(ctx.state)
    assert stored is not None
    assert (stored.version, stored.status) == (1, PlanStatus.DRAFT)
    assert load_referral(ctx.state) == referral


@pytest.mark.parametrize(
    ("kind", "restated", "version"),
    [
        pytest.param(ReferralKind.SURFACE_UNAVAILABLE, {}, 1, id="transient-retried"),
        pytest.param(
            ReferralKind.DISCOVERY_UNAVAILABLE,
            {"question": "q", "answer_mode": AnswerMode.COMPUTED},
            1,
            id="transient-retried-restating-the-question",
        ),
        pytest.param(ReferralKind.NO_DATA, {}, 2, id="not-transient"),
        pytest.param(
            ReferralKind.SURFACE_UNAVAILABLE,
            {"answer_mode": AnswerMode.SERIES},
            2,
            id="transient-with-a-change",
        ),
    ],
)
async def test_a_bare_reproposal_after_a_transient_verdict_spends_no_round(
    decision: DecisionFactory,
    requirements: RequirementPair,
    kind: ReferralKind,
    restated: dict[str, Any],
    version: int,
) -> None:
    """After any other verdict, or with a change, the same call is an ordinary amendment."""
    dataset, _derived = requirements
    verdicts = [_referral_of(kind, dataset.id), None]
    translated: list[int] = []

    async def translate(call: Any) -> dict[str, object]:
        stored = load_plan(call.state)
        assert stored is not None
        translated.append(stored.version)
        referral = verdicts.pop(0)
        if referral is None:
            return {"outcome": Outcome.OK.value}
        save_referral(call.state, referral)
        return {"kind": referral.kind.value, "outcome": referral.outcome.value}

    tools = planner_tools(translate=translate)
    ctx = _FakeToolContext()
    await _propose_translated(tools, ctx, decision(), requirements)

    retried = await cast(
        "Awaitable[dict[str, object]]",
        call_planner_tool(tools["propose_plan"], amends_version=1, tool_context=ctx, **restated),
    )

    assert (retried["outcome"], retried["version"]) == (Outcome.OK.value, version)
    assert retried["translation"] == {"outcome": Outcome.OK.value}
    assert translated == [1, version]
    assert PLAN_ROUNDS_SLOT.read(ctx.state) == version
    assert load_referral(ctx.state) is None


def test_an_amendment_past_the_plan_size_limit_is_an_invalid_plan_that_costs_no_round() -> None:
    # The amendment lengthens one rationale past the limit. A refusal leaves the allowance
    # untouched.
    base = Plan.model_validate(plan_record(MAX_PLAN_RECORD_CHARS - 1))
    tools = planner_tools()
    ctx = _FakeToolContext()
    first = call_planner_tool(
        tools["propose_plan"],
        question=base.question,
        answer_mode=base.answer_mode,
        decisions=drafts(list(base.decisions)),
        evidence_requirements=list(base.evidence_requirements),
        tool_context=ctx,
    )
    assert first["outcome"] == Outcome.OK.value
    rounds = PLAN_ROUNDS_SLOT.read(ctx.state)

    longer = base.decisions[0].model_copy(update={"rationale": "r" * 10})
    refused = call_planner_tool(
        tools["propose_plan"],
        question=base.question,
        decisions=drafts([longer]),
        amends_version=1,
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.INVALID_PLAN.value
    message = str(refused["message"])
    assert f"over the {MAX_PLAN_RECORD_CHARS:,} a plan may take" in message
    assert "requirement 'dataset_0'" in message
    assert PLAN_ROUNDS_SLOT.read(ctx.state) == rounds
    recorded = load_plan(ctx.state)
    assert recorded is not None
    assert recorded.version == 1


# The path, type, message and limit are a few hundred characters in the message and again in the
# detail.
ONE_REFUSED_FIELD_CHARS = 1_000
MAX_REPORTED_ERRORS = submission_service._MAX_REPORTED_ERRORS


def _wire_chars(problem: dict[str, object]) -> int:
    return len(json.dumps(problem))


def test_a_refused_field_is_named_without_repeating_its_value(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    oversized = decision().model_dump(mode="json") | {"description": "d" * 300_000}

    refused = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts([oversized]),
        evidence_requirements=list(requirements),
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.INVALID_PLAN.value
    assert _wire_chars(refused) < ONE_REFUSED_FIELD_CHARS
    assert "d" * 20 not in json.dumps(refused)
    message = str(refused["message"])
    assert "decisions.0.description" in message
    assert f"at most {MAX_DECISION_DESCRIPTION_CHARS} characters" in message
    assert PLAN_STATE_KEY not in ctx.state


def test_a_refused_question_is_named_without_repeating_it(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    refused = call_planner_tool(
        tools["propose_plan"],
        question="q" * 300_000,
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=list(requirements),
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.INVALID_PLAN.value
    assert _wire_chars(refused) < ONE_REFUSED_FIELD_CHARS
    assert "q" * 20 not in json.dumps(refused)
    assert "question" in str(refused["message"])
    assert f"at most {MAX_QUESTION_CHARS} characters" in str(refused["message"])


def test_a_refusal_reports_the_first_failing_fields_and_counts_the_rest(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    failing = [
        decision().model_dump(mode="json", exclude={"fixes"})
        | {"slot": f"slot_{index}", "description": "d" * 600}
        for index in range(MAX_PLAN_DECISIONS)
    ]

    refused = call_planner_tool(
        tools["propose_plan"],
        question="q",
        decisions=drafts(failing),
        evidence_requirements=list(requirements),
        tool_context=ctx,
    )

    reported = refused["detail"]["errors"]  # type: ignore[index]
    assert len(reported) == MAX_REPORTED_ERRORS
    message = str(refused["message"])
    assert f"decisions.{MAX_REPORTED_ERRORS - 1}.description" in message
    assert f"decisions.{MAX_REPORTED_ERRORS}.description" not in message
    assert f"and {MAX_PLAN_DECISIONS - MAX_REPORTED_ERRORS} more" in message
    assert _wire_chars(refused) < MAX_REPORTED_ERRORS * ONE_REFUSED_FIELD_CHARS


@pytest.mark.parametrize(
    ("argument", "cap"),
    [
        ("removed_decisions", MAX_PLAN_DECISIONS),
        ("removed_evidence_requirements", MAX_PLAN_REQUIREMENTS),
    ],
)
def test_a_removal_list_past_the_plan_cap_is_refused_naming_the_argument(
    decision: DecisionFactory, requirements: RequirementPair, argument: str, cap: int
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)

    refused = call_planner_tool(
        tools["propose_plan"],
        question="q",
        amends_version=1,
        tool_context=ctx,
        **{argument: [f"item_{index}" for index in range(cap + 1)]},
    )

    assert refused["code"] == ProblemCode.INVALID_PLAN.value
    assert argument in str(refused["message"])
    assert f"at most {cap} items" in str(refused["message"])
    assert _wire_chars(refused) < ONE_REFUSED_FIELD_CHARS


@pytest.mark.parametrize("argument", ["removed_decisions", "removed_evidence_requirements"])
@pytest.mark.parametrize("length", [65, 200_000])
def test_a_removal_that_cannot_be_an_identifier_is_refused_without_repeating_it(
    decision: DecisionFactory, requirements: RequirementPair, argument: str, length: int
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), requirements)

    refused = call_planner_tool(
        tools["propose_plan"],
        question="q",
        amends_version=1,
        tool_context=ctx,
        **{argument: ["x" * length]},
    )

    assert refused["code"] == ProblemCode.INVALID_PLAN.value
    assert f"{argument}.0" in str(refused["message"])
    assert _wire_chars(refused) < ONE_REFUSED_FIELD_CHARS
    assert "x" * 20 not in json.dumps(refused)
    recorded = load_plan(ctx.state)
    assert recorded is not None
    assert recorded.version == 1


def _summed_join(requirement: RequirementFactory) -> list[EvidenceRequirement]:
    """No plan can state a sum over a join."""
    return [
        requirement(id="bilateral"),
        requirement(id="multilateral", measure="imputed multilateral aid"),
        JoinRequirement(
            id="joined", decision_ids=["measure"], left_id="bilateral", right_id="multilateral"
        ),
        AggregateRequirement(
            id="total",
            decision_ids=["measure"],
            input_id="joined",
            reduction=Reduction.SUM,
            group_by=(GroupBy.PERIOD,),
        ),
    ]


def test_a_calculation_over_a_join_answers_unsupported(
    decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()

    result = _propose(tools, ctx, decision(), _summed_join(requirement))

    assert result["outcome"] == Outcome.UNSUPPORTED.value
    assert result["code"] == ProblemCode.OPERATION_UNSUPPORTED.value
    assert result["detail"]["operation"] == UnsupportedOperation.CALCULATION_OVER_COMBINED.value
    assert result["detail"]["requirement_ids"] == ["total"]
    assert PLAN_STATE_KEY not in ctx.state


@pytest.mark.parametrize(
    ("declines", "after", "code"),
    [
        pytest.param(False, None, ProblemCode.DECLINE_MISSING, id="dropped-silently"),
        pytest.param(True, None, None, id="declined"),
        pytest.param(False, "resume", ProblemCode.DECLINE_MISSING, id="after-a-resume"),
        pytest.param(False, "new-entry", None, id="next-entry"),
        pytest.param(True, "new-entry", ProblemCode.DECLINE_UNEARNED, id="unearned-next-entry"),
    ],
)
def test_a_plan_after_an_unsupported_answer_has_to_decline_the_ask(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    declines: bool,
    after: str | None,
    code: ProblemCode | None,
) -> None:
    """The debt lasts through a resumed invocation. A new entry owes nothing, and a decline it adds
    is unearned.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    _propose(tools, ctx, decision(), _summed_join(requirement))
    if after == "resume":
        ctx.invocation_id = "turn-1-resumed"
    elif after == "new-entry":
        clear_unsupported(ctx.state)
    declined = (
        [Decline(ask="the combined total", code=UnsupportedOperation.CALCULATION_OVER_COMBINED)]
        if declines
        else []
    )

    result = _propose_one(
        tools,
        ctx,
        decision(),
        _summed_join(requirement)[:2],
        answer_mode=AnswerMode.SERIES,
        declined=declined,
    )

    if code is None:
        assert result["outcome"] == Outcome.OK.value, result
        recorded = load_plan(ctx.state)
        assert recorded is not None
        assert [d.model_dump(mode="json") for d in recorded.declined] == [
            d.model_dump(mode="json") for d in declined
        ]
    else:
        assert result["outcome"] == Outcome.INVALID_INPUT.value
        assert result["code"] == code.value
        assert result["detail"] == {
            "operations": [UnsupportedOperation.CALCULATION_OVER_COMBINED.value]
        }
        assert PLAN_STATE_KEY not in ctx.state


@pytest.mark.parametrize(
    "operation",
    [UnsupportedOperation.NO_OPERATION_COVERS, UnsupportedOperation.UNSUPPORTED_ASK],
)
@pytest.mark.parametrize("declines", [None, "whole-question", "naming-an-ask"])
def test_a_translate_unsupported_answer_has_to_be_declined_too(
    decision: DecisionFactory,
    requirements: RequirementPair,
    operation: UnsupportedOperation,
    declines: str | None,
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    record_unsupported(ctx.state, operation)
    if declines == "naming-an-ask":
        ctx.state[ASKS_STATE_KEY] = ["the part asked"]
    declined = (
        [
            Decline(
                ask="the part asked",
                code=operation,
                ask_ref=0 if declines == "naming-an-ask" else None,
            )
        ]
        if declines
        else []
    )

    result = _propose_one(tools, ctx, decision(), list(requirements), declined=declined)

    if declines:
        assert result["outcome"] == Outcome.OK.value, result
    else:
        assert result["code"] == ProblemCode.DECLINE_MISSING.value
        assert result["detail"] == {"operations": [operation.value]}


@pytest.mark.parametrize(
    ("earlier", "whole"),
    [(None, False), ("by-ask", False), ("stored-operation", True)],
)
def test_an_operation_is_owed_ask_by_ask_only_where_each_refusal_named_one(
    earlier: str | None, whole: bool
) -> None:
    """A session stored before the asks were kept has the operation alone, which the plan as a whole
    owes.
    """
    operation = UnsupportedOperation.CALCULATION_OVER_COMBINED
    owed = OwedAsk(operation, "the share", ("share_of", "", "growth:absolute"))
    state: dict[str, Any] = {}
    if earlier == "by-ask":
        record_unsupported(state, operation, [owed])
    elif earlier is not None:
        state["planner:unsupported"] = [operation.value]

    record_unsupported(state, operation, [owed])

    state = json.loads(json.dumps(state))
    assert UNSUPPORTED_SLOT.read(state) == {operation}
    assert OWED_ASKS_SLOT.read(state) == (() if whole else (owed,))
    record_unsupported(state, operation)
    assert OWED_ASKS_SLOT.read(state) == ()


def _drafted_arguments(decision: DecisionFactory, requirements: RequirementPair) -> dict[str, Any]:
    return {
        "question": "q",
        "answer_mode": AnswerMode.COMPUTED.value,
        "decisions": [draft.model_dump(mode="json") for draft in drafts([decision()])],
        "evidence_requirements": [r.model_dump(mode="json") for r in requirements],
    }


async def _compiled_then_rejected(call: Any) -> dict[str, object]:
    _translate(call)
    plan = load_plan(call.state)
    assert plan is not None
    save_plan(call.state, plan.model_copy(update={"status": PlanStatus.REJECTED}))
    return {"outcome": "ok"}


async def _never_translated(call: Any) -> dict[str, object]:
    raise AssertionError("a refused proposal records nothing to translate")


async def test_a_refusal_action_states_the_decline_it_needs(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    operation = next(iter(UnsupportedOperation))
    ctx = _FakeToolContext()
    record_unsupported(ctx.state, operation)
    tools = planner_tools(translate=_never_translated)

    answer = await serve_planner_tool(
        tools["propose_plan"],
        args=_drafted_arguments(decision, requirements),
        tool_context=ctx,  # type: ignore[arg-type]
    )

    assert answer["code"] == ProblemCode.DECLINE_MISSING.value
    assert answer["action"] == {
        "call": "propose_plan",
        "arguments": {"declined": [{"code": operation.value}]},
        "needs": ["declined.ask"],
    }


async def test_a_gate_refusal_action_calls_propose_plan_with_nothing_stated(
    decision: DecisionFactory, requirements: RequirementPair
) -> None:
    tools = planner_tools(translate=_compiled_then_rejected)

    answer = await serve_planner_tool(
        tools["propose_plan"],
        args=_drafted_arguments(decision, requirements),
        tool_context=_FakeToolContext(),  # type: ignore[arg-type]
    )

    assert "summary" not in answer
    assert answer["submission"]["code"] == ProblemCode.PLAN_REJECTED.value
    assert answer["submission"]["action"] == {"call": "propose_plan"}


@pytest.mark.parametrize(
    ("declines", "after", "code"),
    [
        pytest.param(True, None, None, id="declined"),
        pytest.param(False, None, None, id="pin-changed"),
        pytest.param(True, "resume", None, id="declined-after-a-resume"),
        pytest.param(True, "new-entry", ProblemCode.DECLINE_UNEARNED, id="unearned-next-entry"),
        pytest.param(True, "declined-alone", ProblemCode.INVALID_PLAN, id="declined-alone"),
    ],
)
def test_an_optional_decline_may_be_made_and_need_not_be(
    decision: DecisionFactory,
    requirements: RequirementPair,
    declines: bool,
    after: str | None,
    code: ProblemCode | None,
) -> None:
    """The user may want the irreconcilable pair side by side, or may have chosen another source. A
    plan of that decline alone is refused, since the pair can still be shown.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    record_optional_decline(ctx.state, UnsupportedOperation.NO_OPERATION_COVERS)
    if after == "resume":
        ctx.invocation_id = "turn-1-resumed"
    elif after == "new-entry":
        clear_unsupported(ctx.state)
    declined = (
        [Decline(ask="the comparison", code=UnsupportedOperation.NO_OPERATION_COVERS)]
        if declines
        else []
    )

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]) if after != "declined-alone" else [],
        evidence_requirements=list(requirements) if after != "declined-alone" else [],
        declined=declined,
        tool_context=ctx,
    )

    if code is None:
        assert result["outcome"] == Outcome.OK.value, result
    else:
        assert result["code"] == code.value
    if code is ProblemCode.DECLINE_UNEARNED:
        assert result["detail"] == {"operations": [UnsupportedOperation.NO_OPERATION_COVERS.value]}
    if code is ProblemCode.INVALID_PLAN:
        assert result["outcome"] == Outcome.INVALID_INPUT.value


_COMBINED_DECLINE = Decline(
    ask="the combined total", code=UnsupportedOperation.CALCULATION_OVER_COMBINED
)


@pytest.mark.parametrize(
    "restated",
    [
        pytest.param(None, id="left-out"),
        pytest.param(
            _COMBINED_DECLINE.model_copy(update={"ask": "the combined total since 2010"}),
            id="reworded",
        ),
    ],
)
def test_a_decline_is_carried_through_an_amendment(
    decision: DecisionFactory, requirement: RequirementFactory, restated: Decline | None
) -> None:
    """The next entry has no `unsupported` answer of its own."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    record_unsupported(ctx.state, _COMBINED_DECLINE.code)
    _propose_one(
        tools,
        ctx,
        decision(),
        _summed_join(requirement)[:2],
        answer_mode=AnswerMode.SERIES,
        declined=[_COMBINED_DECLINE],
    )
    first = load_plan(ctx.state)
    assert first is not None

    clear_unsupported(ctx.state)

    amended = _propose_one(
        tools,
        ctx,
        decision(rationale="Reconsidered."),
        [],
        answer_mode=AnswerMode.SERIES,
        declined=[restated] if restated is not None else [],
        amends_version=first.version,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    recorded = load_plan(ctx.state)
    assert recorded is not None
    assert recorded.declined == (restated or _COMBINED_DECLINE,)


_ASKS = ["aid from France to Guatemala", "the total of bilateral and multilateral aid"]
_ASK_DECLINE = Decline(ask=_ASKS[1], code=UnsupportedOperation.CALCULATION_OVER_COMBINED, ask_ref=1)


@pytest.mark.parametrize(
    ("asks", "answered", "declined", "code", "detail"),
    [
        pytest.param(
            _ASKS,
            [AskAnswer(ask=0, outputs=("joined",))],
            [],
            ProblemCode.ASKS_UNACCOUNTED,
            {"uncovered": [1], "repeated": []},
            id="uncovered",
        ),
        pytest.param(
            _ASKS,
            [
                AskAnswer(ask=0, outputs=("joined",)),
                AskAnswer(ask=1, outputs=("joined",)),
                AskAnswer(ask=1, outputs=("joined",)),
            ],
            [],
            ProblemCode.ASKS_UNACCOUNTED,
            {"uncovered": [], "repeated": [1]},
            id="answered-twice",
        ),
        pytest.param(
            _ASKS,
            [AskAnswer(ask=0, outputs=("joined",))],
            [
                _ASK_DECLINE,
                _ASK_DECLINE.model_copy(update={"code": UnsupportedOperation.NO_OPERATION_COVERS}),
            ],
            ProblemCode.ASKS_UNACCOUNTED,
            {"uncovered": [], "repeated": [1]},
            id="declined-twice",
        ),
        pytest.param(
            _ASKS,
            [AskAnswer(ask=0, outputs=("joined",)), AskAnswer(ask=1, outputs=("joined",))],
            [_ASK_DECLINE.model_copy(update={"ask": "a total over the two series combined"})],
            None,
            None,
            id="answered-in-part",
        ),
        pytest.param(
            _ASKS,
            [AskAnswer(ask=0, outputs=("joined",))],
            [_ASK_DECLINE],
            None,
            None,
            id="declined",
        ),
        pytest.param(
            _ASKS,
            [AskAnswer(ask=0, outputs=("joined",)), AskAnswer(ask=1, outputs=("total",))],
            [],
            ProblemCode.INVALID_PLAN,
            None,
            id="unknown-output",
        ),
        pytest.param(
            _ASKS,
            [AskAnswer(ask=0, outputs=("bilateral",)), AskAnswer(ask=1, outputs=("joined",))],
            [],
            None,
            None,
            id="output-another-reads",
        ),
        pytest.param(None, [], [], None, None, id="no-asks"),
        pytest.param(
            None,
            [AskAnswer(ask=0, outputs=("joined",))],
            [],
            ProblemCode.INVALID_PLAN,
            None,
            id="answer-without-asks",
        ),
    ],
)
def test_a_plan_accounts_for_each_ask_once(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    asks: list[str] | None,
    answered: list[AskAnswer],
    declined: list[Decline],
    code: ProblemCode | None,
    detail: dict[str, list[int]] | None,
) -> None:
    """An ask is both answered and declined when the plan computes part of it."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    if asks is not None:
        ctx.state[ASKS_STATE_KEY] = asks
    for decline in declined:
        record_unsupported(ctx.state, decline.code)

    result = _propose_one(
        tools,
        ctx,
        decision(),
        _summed_join(requirement)[:3],
        answer_mode=AnswerMode.SERIES,
        answered=answered,
        declined=declined,
    )

    if code is None:
        assert result["outcome"] == Outcome.OK.value, result
        recorded = load_plan(ctx.state)
        assert recorded is not None
        assert recorded.asks == tuple(asks or ())
        assert recorded.answered == tuple(answered)
        assert recorded.declined == tuple(declined)
        return
    assert result["outcome"] == Outcome.INVALID_INPUT.value
    assert result["code"] == code.value
    if detail is not None:
        assert result["detail"] == detail
        action = result.get("action")
        assert (action or {}).get("arguments") == (
            {"answered": [{"ask": number} for number in detail["uncovered"]]}
            if detail["uncovered"]
            else None
        )
    assert PLAN_STATE_KEY not in ctx.state


_CREDITOR_ASKS = ["Debt service by creditor for general government in 2031"]
_BY_CREDITOR = Decline(ask="by creditor", code=UnsupportedOperation.BREAKDOWN_NOT_KEPT, ask_ref=0)
_SPEC_BY_CREDITOR = "spec_" + "9" * 32
_SPEC_ODA_BY_DONOR = "spec_" + "8" * 32


_SPEC_DEBT_STOCK = "spec_" + "7" * 32
_DEBTORS_AND_CREDITORS: dict[str, int | None] = {"destination": 134, "origin": 97}


def _creditor_requirements(
    across: list[str], *, ranked: bool, pin: str | None = None
) -> list[EvidenceRequirement]:
    dataset = DatasetRequirement(
        id="debt_service",
        decision_ids=["measure"],
        measure="general government debt service",
        across=tuple(across),
        period=Period(start=2031, end=2031),
        source_spec_id=pin,
    )
    if not ranked:
        return [dataset]
    return [
        dataset,
        RankRequirement(
            id="by_creditor",
            decision_ids=["measure"],
            input_id="debt_service",
            direction=RankDirection.HIGHEST_FIRST,
            among=RankAmong.POPULATION,
            axis="creditor",
            reduction=Reduction.SUM,
        ),
    ]


# Its `spec_id`, the member count of each column it leaves open, and the parties its search asked
# for.
type _Shown = tuple[str, Mapping[str, int | None], tuple[str, ...]]


def _creditor_context(
    *shown: _Shown,
    asks: Sequence[str] = _CREDITOR_ASKS,
    by: tuple[BreakdownWord, ...] = ("creditor",),
    **source_fields: Any,
) -> _FakeToolContext:
    """`by` breaks the first ask down. Each source in `shown` is settled, with its block, unless
    `source_fields` says otherwise.
    """
    ctx = _FakeToolContext()
    ctx.state[ASKS_STATE_KEY] = list(asks)
    if by:
        ctx.state[ASK_BREAKDOWNS_STATE_KEY] = [AskBreakdown(ask=0, by=by).model_dump(mode="json")]

    def source(spec_id: str, columns: Mapping[str, int | None]) -> PinSource:
        facts = [{"role": column, "member_count": count} for column, count in columns.items()]
        return held_part({"spec_id": spec_id, "resolved": {"role_axis_facts": facts}})

    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            spec_id: source(spec_id, columns).model_copy(
                update={"settled": True, "asked_roles": asked, **source_fields}
            )
            for spec_id, columns, asked in shown
        },
    )
    return ctx


def _propose_for_creditors(
    ctx: _FakeToolContext,
    decision: DecisionFactory,
    *,
    across: list[str],
    ranked: bool = False,
    pin: str | None = None,
    stock_pin: str | None = None,
    declined: Sequence[Decline] = (),
) -> dict[str, Any]:
    """With `stock_pin`, a debt-stock dataset over the same `across` answers ask 1."""
    requirements = _creditor_requirements(across, ranked=ranked, pin=pin)
    answered = [AskAnswer(ask=0, outputs=(requirements[-1].id,))]
    if stock_pin is not None:
        stock = requirements[0].model_copy(
            update={
                "id": "debt_stock",
                "measure": "external debt stock",
                "source_spec_id": stock_pin,
            }
        )
        requirements.append(stock)
        answered.append(AskAnswer(ask=1, outputs=(stock.id,)))
    return call_planner_tool(
        planner_tools()["propose_plan"],
        question="general government debt service by creditor for 2031",
        answer_mode=AnswerMode.SERIES,
        decisions=drafts([decision(fixes=DecisionFixes(across=tuple(across)))]),
        evidence_requirements=requirements,
        answered=answered,
        declined=list(declined),
        tool_context=ctx,
    )


_KENYA_RECEIVES = Entity(name="Kenya", role="recipient")
_ODA = "ODA gross disbursements"
_TOTAL_ODA = f"total {_ODA}"
_US_GIVES = Entity(name="United States", role="donor")


def _propose_us_share_of_kenya(
    decision: DecisionFactory,
    *,
    ask_over: tuple[PartyRole, ...],
    whole_spans_donors: bool,
    over: tuple[PartyRole, ...] | None,
    part_measure: str = _ODA,
) -> dict[str, Any]:
    """The whole spans every donor, or names the United States and Kenya alone."""
    ctx = _FakeToolContext()
    ctx.state[ASKS_STATE_KEY] = ["The United States' share of ODA to Kenya, each year"]
    ctx.state[ASK_BREAKDOWNS_STATE_KEY] = (
        [AskBreakdown(ask=0, over=ask_over).model_dump(mode="json")] if ask_over else []
    )
    period = Period(start=2015, end=2024)
    whole = DatasetRequirement(
        id="whole",
        decision_ids=["measure"],
        measure=_TOTAL_ODA,
        period=period,
        entities=(_KENYA_RECEIVES,) if whole_spans_donors else (_KENYA_RECEIVES, _US_GIVES),
        across=("donor",) if whole_spans_donors else (),
    )
    return call_planner_tool(
        planner_tools()["propose_plan"],
        question="What share of ODA to Kenya came from the United States each year?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            DatasetRequirement(
                id="part",
                decision_ids=["measure"],
                measure=part_measure,
                entities=(_US_GIVES, _KENYA_RECEIVES),
                period=period,
            ),
            whole,
            AggregateRequirement(
                id="whole_by_year",
                decision_ids=["measure"],
                input_id="whole",
                reduction=Reduction.SUM,
                group_by=(GroupBy.PERIOD,),
            ),
            ShareOfRequirement(
                id="share",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="part"),
                denominator=RequirementSide(input_id="whole_by_year"),
                over=over,
            ),
        ],
        answered=[AskAnswer(ask=0, outputs=("share",))],
        tool_context=ctx,
    )


_DIVIDES_BY_ITSELF = {
    "requirement_id": "share",
    "ask": 0,
    "party": "donor",
    "denominator_id": "whole",
    "named": ["United States"],
}


_READS_ITS_WHOLE = {"requirement_id": "share", "numerator": "part", "denominator": "whole_by_year"}


@pytest.mark.parametrize(
    ("ask_over", "whole_spans_donors", "over", "part_measure", "code", "detail"),
    [
        pytest.param(
            ("donor",),
            False,
            None,
            _ODA,
            ProblemCode.WHOLE_IS_ITS_MEMBER,
            _DIVIDES_BY_ITSELF,
            id="ask-over-donor",
        ),
        pytest.param(("donor",), True, None, _ODA, None, None, id="ask-over-donor-whole-spans"),
        pytest.param(
            (),
            False,
            None,
            _ODA,
            ProblemCode.SHARE_WHOLE_UNSTATED,
            {"requirement_id": "share", "ask": 0},
            id="no-party-share-states-none",
        ),
        pytest.param(
            (),
            False,
            ("donor",),
            _ODA,
            ProblemCode.WHOLE_IS_ITS_MEMBER,
            _DIVIDES_BY_ITSELF,
            id="no-party-share-over-donor",
        ),
        pytest.param((), True, ("donor",), _ODA, None, None, id="no-party-share-over-donor-spans"),
        # The whole's measure for the same two parties, listed the other way round, would answer
        # 100%.
        pytest.param(
            (),
            False,
            (),
            _TOTAL_ODA,
            ProblemCode.SHARE_OF_ITSELF,
            _READS_ITS_WHOLE,
            id="no-party-share-over-none-reads-its-whole",
        ),
        # Health aid within all aid between the same two parties is a share by measure.
        pytest.param(
            (),
            False,
            (),
            "ODA gross disbursements to health",
            None,
            None,
            id="no-party-share-over-none-by-measure",
        ),
    ],
)
def test_a_share_whose_whole_names_its_own_donor_is_refused_until_the_whole_spans_donors(
    decision: DecisionFactory,
    ask_over: tuple[PartyRole, ...],
    whole_spans_donors: bool,
    over: tuple[PartyRole, ...] | None,
    part_measure: str,
    code: ProblemCode | None,
    detail: dict[str, Any] | None,
) -> None:
    # A total naming only the two parties divides the United States by itself. With no ask over
    # donors, the share states the party itself.
    result = _propose_us_share_of_kenya(
        decision,
        ask_over=ask_over,
        whole_spans_donors=whole_spans_donors,
        over=over,
        part_measure=part_measure,
    )

    if code is None:
        assert result["outcome"] == Outcome.OK.value, result
        return
    assert result["code"] == code.value, result
    assert result["detail"] == detail


# The CRS and DAC2a pins of a share's part and whole.
_PART_PIN = "spec_" + "1" * 32
_WHOLE_PIN = "spec_" + "2" * 32

# With the graph ref its pin's block states, or `None` where the block resolves no such entity.
type _Donor = tuple[str, str | None]


def _labelled_block(spec_id: str, donors: Sequence[_Donor], source: str) -> dict[str, Any]:
    """It resolves Kenya and each donor of `donors` with a ref."""
    entities = [{"role": "destination", "ref": "country/KEN", "label": "Kenya"}]
    entities += [
        {"role": "origin", "ref": ref, "label": name} for name, ref in donors if ref is not None
    ]
    parties: dict[str, list[str]] = {}
    for entity in entities:
        parties.setdefault("provider" if entity["role"] == "origin" else "recipient", []).append(
            entity["ref"]
        )
    identity = identity_v2.made(
        roles=parties, facets={"provenance": source}, window={"kind": "all"}
    )
    return {
        "spec_id": spec_id,
        "definition": {"identity": identity},
        "resolved": {"entities": entities},
    }


@pytest.mark.parametrize(
    ("part", "whole", "pinned", "summed", "refused"),
    [
        # "United States" on CRS and "United States of America" on DAC2a are one graph ref.
        pytest.param(
            [("United States", "country/USA")],
            [("United States of America", "country/USA")],
            True,
            False,
            True,
            id="alias-one-ref",
        ),
        # Two refs under like words are two donors.
        pytest.param(
            [("Congo", "country/COG")],
            [("Congo, Dem. Rep.", "country/COD")],
            True,
            False,
            False,
            id="similar-names-two-refs",
        ),
        # Japan resolves on the part's pin alone, so it is matched by name.
        pytest.param(
            [("United States", "country/USA"), ("Japan", "country/JPN")],
            [("United States of America", "country/USA"), ("Japan", None)],
            True,
            False,
            True,
            id="mixed-pins",
        ),
        pytest.param(
            [("United States", "country/USA"), ("Japan", "country/JPN")],
            [("United States of America", "country/USA"), ("Japan", None)],
            True,
            True,
            True,
            id="mixed-pins-summed-whole",
        ),
        # No pin resolves a ref, so names decide.
        pytest.param(
            [("United States", "country/USA")],
            [("United States", "country/USA")],
            False,
            False,
            True,
            id="no-refs-equal-names",
        ),
        pytest.param(
            [("United States", "country/USA")],
            [("United States of America", "country/USA")],
            False,
            False,
            False,
            id="no-refs-alias",
        ),
    ],
)
def test_a_share_compares_its_whole_to_its_part_by_ref_where_the_pins_resolve_one(
    decision: DecisionFactory,
    part: list[_Donor],
    whole: list[_Donor],
    pinned: bool,
    summed: bool,
    refused: bool,
) -> None:
    ctx = _FakeToolContext()
    ctx.state[ASKS_STATE_KEY] = ["The donors' share of ODA to Kenya, each year"]
    ctx.state[ASK_BREAKDOWNS_STATE_KEY] = [
        AskBreakdown(ask=0, over=("donor",)).model_dump(mode="json")
    ]
    if pinned:
        PIN_SOURCES_SLOT.write(
            ctx.state,
            {
                spec_id: held_part(_labelled_block(spec_id, donors, source))
                for spec_id, donors, source in (
                    (_PART_PIN, part, "provenance/OECDDCRS"),
                    (_WHOLE_PIN, whole, "provenance/OECDDAC2A"),
                )
            },
        )
    period = Period(start=2015, end=2024)

    def dataset(id: str, measure: str, donors: list[_Donor], pin: str) -> DatasetRequirement:
        return DatasetRequirement(
            id=id,
            decision_ids=["measure"],
            measure=measure,
            entities=(
                *(Entity(name=name, role="donor") for name, _ in donors),
                Entity(name="Kenya", role="recipient"),
            ),
            period=period,
            source_spec_id=pin if pinned else None,
        )

    by_year = AggregateRequirement(
        id="whole_by_year",
        decision_ids=["measure"],
        input_id="whole",
        reduction=Reduction.SUM,
        group_by=(GroupBy.PERIOD,),
    )
    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="What share of ODA to Kenya came from the donors each year?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            dataset("part", "ODA gross disbursements", part, _PART_PIN),
            dataset("whole", "total ODA gross disbursements", whole, _WHOLE_PIN),
            *((by_year,) if summed else ()),
            ShareOfRequirement(
                id="share",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="part"),
                denominator=RequirementSide(input_id=by_year.id if summed else "whole"),
            ),
        ],
        answered=[AskAnswer(ask=0, outputs=("share",))],
        tool_context=ctx,
    )

    if refused:
        assert result["code"] == ProblemCode.WHOLE_IS_ITS_MEMBER.value, result
        assert result["detail"]["named"] == sorted(name for name, _ in whole)
    else:
        assert result["outcome"] == Outcome.OK.value, result


_G7_REFS = tuple(f"country/{code}" for code in ("CAN", "DEU", "FRA", "GBR", "ITA", "JPN", "USA"))


@pytest.mark.parametrize(
    ("members", "refused"),
    [
        # "G7" on CRS and "Group of Seven" on DAC2a bind the same seven donors, so each donor is
        # divided by their total.
        pytest.param(_G7_REFS, False, id="pool-of-seven"),
        pytest.param(_G7_REFS[-1:], True, id="pool-of-one"),
    ],
)
def test_a_pooled_share_counts_the_members_its_whole_resolves_its_group_to(
    decision: DecisionFactory, members: tuple[str, ...], refused: bool
) -> None:
    ctx = _FakeToolContext()
    ctx.state[ASKS_STATE_KEY] = ["Each G7 donor's share of G7 ODA to Kenya, each year"]
    ctx.state[ASK_BREAKDOWNS_STATE_KEY] = [
        AskBreakdown(ask=0, over=("donor",)).model_dump(mode="json")
    ]

    def block(spec_id: str, label: str) -> dict[str, Any]:
        entities = [{"role": "destination", "ref": "country/KEN", "label": "Kenya"}]
        entities += [{"role": "origin", "ref": ref, "label": ref} for ref in members]
        group = {"label": label, "ref": "GroupOfSeven", "members": list(members)}
        return {
            "spec_id": spec_id,
            "resolved": {"entities": entities, "entity_groups": {"origin": group}},
        }

    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            _PART_PIN: held_part(block(_PART_PIN, "G7")),
            _WHOLE_PIN: held_part(block(_WHOLE_PIN, "Group of Seven")),
        },
    )
    period = Period(start=2015, end=2024)
    kenya = Entity(name="Kenya", role="recipient")

    def dataset(id: str, measure: str, group: str, pin: str) -> DatasetRequirement:
        return DatasetRequirement(
            id=id,
            decision_ids=["measure"],
            measure=measure,
            entities=(Entity(name=group, role="donor", members=True), kenya),
            period=period,
            source_spec_id=pin,
        )

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="What share of G7 ODA to Kenya came from each G7 donor each year?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts(
            [
                decision(
                    options=["pooled", "per_axis"],
                    chosen="pooled",
                    fixes=DecisionFixes(denominator_scope=DenominatorScope.POOLED),
                )
            ]
        ),
        evidence_requirements=[
            dataset("part", "ODA gross disbursements", "G7", _PART_PIN),
            dataset("whole", "total ODA gross disbursements", "Group of Seven", _WHOLE_PIN),
            AggregateRequirement(
                id="whole_by_year",
                decision_ids=["measure"],
                input_id="whole",
                reduction=Reduction.SUM,
                group_by=(GroupBy.PERIOD,),
            ),
            ShareOfRequirement(
                id="share",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="part"),
                denominator=RequirementSide(input_id="whole_by_year"),
                axis="donor",
                denominator_scope=DenominatorScope.POOLED,
            ),
        ],
        answered=[AskAnswer(ask=0, outputs=("share",))],
        tool_context=ctx,
    )

    if refused:
        assert result["code"] == ProblemCode.WHOLE_IS_ITS_MEMBER.value, result
    else:
        assert result["outcome"] == Outcome.OK.value, result


def test_a_plan_whose_answer_drops_the_asked_party_is_refused_until_it_keeps_it(
    decision: DecisionFactory,
) -> None:
    ctx = _creditor_context((_SPEC_BY_CREDITOR, {"origin": 97}, ("creditor",)))
    ctx.state[ASKS_ACROSS_YEARS_STATE_KEY] = [0]

    dropped = _propose_for_creditors(ctx, decision, across=["recipient"])
    kept = _propose_for_creditors(ctx, decision, across=["recipient", "creditor"], ranked=True)

    assert dropped["code"] == ProblemCode.ASK_ROLE_DROPPED.value
    assert dropped["detail"] == {"dropped": [{"ask": 0, "by": ["creditor"]}]}
    assert kept["outcome"] == Outcome.OK.value, kept
    recorded = load_plan(ctx.state)
    assert recorded is not None
    assert recorded.ask_breakdowns == (AskBreakdown(ask=0, by=("creditor",)),)
    assert recorded.asks_across_years == (0,)

    amended = call_planner_tool(
        planner_tools()["propose_plan"],
        answered=list(recorded.answered),
        amends_version=1,
        tool_context=ctx,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    amended_plan = load_plan(ctx.state)
    assert amended_plan is not None
    assert amended_plan.version == 2
    assert amended_plan.asks_across_years == (0,)


_OWN_PIN = {"pin": _SPEC_BY_CREDITOR}


@pytest.mark.parametrize(
    ("shown", "plan", "declined", "held_open"),
    [
        pytest.param(
            [(_SPEC_BY_CREDITOR, _DEBTORS_AND_CREDITORS, ("creditor",))],
            _OWN_PIN,
            [_BY_CREDITOR],
            True,
            id="its-own-pin-holds-debtors-and-creditors",
        ),
        pytest.param(
            [(_SPEC_BY_CREDITOR, _DEBTORS_AND_CREDITORS, ())],
            _OWN_PIN,
            [_BY_CREDITOR],
            True,
            id="its-own-pin-from-a-search-naming-no-party",
        ),
        pytest.param(
            [(_SPEC_BY_CREDITOR, {"destination": 134}, ("creditor",))],
            _OWN_PIN,
            [_BY_CREDITOR],
            None,
            id="its-own-pin-holds-no-creditor",
        ),
        pytest.param(
            [(_SPEC_BY_CREDITOR, {"destination": 134, "origin": 1}, ("creditor",))],
            _OWN_PIN,
            [_BY_CREDITOR],
            None,
            id="its-own-pin-holds-one-creditor",
        ),
        pytest.param(
            [(_SPEC_BY_CREDITOR, {"destination": 134, "origin": None}, ("creditor",))],
            _OWN_PIN,
            [_BY_CREDITOR],
            None,
            id="its-own-pin-counts-no-creditors",
        ),
        pytest.param(
            [
                (_SPEC_ODA_BY_DONOR, _DEBTORS_AND_CREDITORS, ("donor", "recipient")),
                (_SPEC_BY_CREDITOR, {"destination": 134}, ("creditor",)),
            ],
            _OWN_PIN,
            [_BY_CREDITOR],
            None,
            id="aid-open-on-donors-beside-debt",
        ),
        pytest.param(
            [
                (_SPEC_BY_CREDITOR, {"destination": 134}, ("creditor",)),
                (_SPEC_DEBT_STOCK, _DEBTORS_AND_CREDITORS, ("creditor",)),
            ],
            _OWN_PIN,
            [_BY_CREDITOR],
            None,
            id="an-unpinned-debt-stock-source-holds-creditors",
        ),
        pytest.param(
            [
                (_SPEC_BY_CREDITOR, {"destination": 134}, ("creditor",)),
                (_SPEC_DEBT_STOCK, _DEBTORS_AND_CREDITORS, ("creditor",)),
            ],
            {**_OWN_PIN, "stock_pin": _SPEC_DEBT_STOCK},
            [_BY_CREDITOR],
            None,
            id="another-asks-pin-holds-creditors",
        ),
        pytest.param(
            [(_SPEC_BY_CREDITOR, _DEBTORS_AND_CREDITORS, ("creditor",))],
            {},
            [_BY_CREDITOR],
            None,
            id="its-root-pins-no-source",
        ),
        pytest.param([], {}, [_BY_CREDITOR], None, id="no-source-shown"),
        pytest.param([], {"across": ["creditor"]}, [_BY_CREDITOR], False, id="nothing-dropped"),
        pytest.param(
            [],
            {"across": ["creditor"]},
            [_BY_CREDITOR.model_copy(update={"ask_ref": None})],
            False,
            id="no-ask-named",
        ),
    ],
)
def test_a_breakdown_decline_is_earned_unless_the_asks_own_pin_holds_the_party(
    decision: DecisionFactory,
    shown: list[_Shown],
    plan: dict[str, Any],
    declined: list[Decline],
    held_open: bool | None,
) -> None:
    """`held_open` is `None` when the decline is earned, `True` when a source the ask's answer pins
    has the party open, and `False` when the decline drops no party.
    """
    asks = [*_CREDITOR_ASKS, "Debt stock by creditor"] if "stock_pin" in plan else _CREDITOR_ASKS
    ctx = _creditor_context(*shown, asks=asks)

    result = _propose_for_creditors(
        ctx, decision, **{"across": ["recipient"], **plan}, declined=declined
    )

    if held_open is None:
        assert result["outcome"] == Outcome.OK.value, result
        recorded = load_plan(ctx.state)
        assert recorded is not None
        assert recorded.declined == tuple(declined)
        return
    assert result["code"] == ProblemCode.DECLINE_UNEARNED.value
    assert result["detail"] == {
        "operations": [UnsupportedOperation.BREAKDOWN_NOT_KEPT.value],
        "held_open": (
            [{"ask": 0, "role": "creditor", "spec_id": _SPEC_BY_CREDITOR}] if held_open else []
        ),
    }
    assert PLAN_STATE_KEY not in ctx.state


@pytest.mark.parametrize(
    "source_fields",
    [
        pytest.param({"settled": False}, id="a-source-no-search-settled-on"),
        pytest.param({"block": None, "earlier_turn": True}, id="an-earlier-turns-pin"),
    ],
)
def test_a_breakdown_decline_stands_on_a_pin_whose_axes_this_entry_does_not_hold(
    decision: DecisionFactory, source_fields: dict[str, Any]
) -> None:
    """The same source, settled with its block, refuses the decline."""
    ctx = _creditor_context(
        (_SPEC_BY_CREDITOR, _DEBTORS_AND_CREDITORS, ("creditor",)), **source_fields
    )

    result = _propose_for_creditors(
        ctx, decision, across=["recipient"], pin=_SPEC_BY_CREDITOR, declined=[_BY_CREDITOR]
    )

    assert result["outcome"] == Outcome.OK.value, result


_COUNTRIES_CREDITORS_AND_DEBTORS: dict[str, int | None] = {
    "observationAbout": 134,
    "origin": 97,
    "destination": 120,
}
_CREDITORS_AND_ONE_DEBTOR = {**_COUNTRIES_CREDITORS_AND_DEBTORS, "destination": 1}


@pytest.mark.parametrize(
    ("columns", "asked", "across", "held"),
    [
        pytest.param(
            _COUNTRIES_CREDITORS_AND_DEBTORS,
            (),
            ["country"],
            ["creditor", "debtor"],
            id="holds-both-parties",
        ),
        pytest.param(
            _CREDITORS_AND_ONE_DEBTOR,
            (),
            ["country"],
            ["creditor"],
            id="holds-creditors-and-the-answer-keeps-neither",
        ),
        pytest.param(
            _CREDITORS_AND_ONE_DEBTOR,
            (),
            ["country", "creditor"],
            None,
            id="holds-creditors-and-the-answer-keeps-them",
        ),
        pytest.param(
            _COUNTRIES_CREDITORS_AND_DEBTORS,
            ("creditor",),
            ["country"],
            None,
            id="its-search-asked-for-creditors-alone",
        ),
        pytest.param(
            {**_COUNTRIES_CREDITORS_AND_DEBTORS, "destination": None},
            (),
            ["country"],
            None,
            id="counts-no-debtors",
        ),
    ],
)
def test_a_decline_of_two_parties_is_tested_against_the_pin_holding_them_together(
    decision: DecisionFactory,
    columns: Mapping[str, int | None],
    asked: tuple[str, ...],
    across: list[str],
    held: list[str] | None,
) -> None:
    """`held` is `None` when the decline is earned, and otherwise the parties the pin has together
    beyond those the answer keeps.
    """
    ctx = _creditor_context((_SPEC_BY_CREDITOR, columns, asked), by=("creditor", "debtor"))

    result = _propose_for_creditors(
        ctx, decision, across=across, pin=_SPEC_BY_CREDITOR, declined=[_BY_CREDITOR]
    )

    if held is None:
        assert result["outcome"] == Outcome.OK.value, result
        return
    assert result["code"] == ProblemCode.DECLINE_UNEARNED.value, result
    assert result["detail"]["held_open"] == [
        {"ask": 0, "role": role, "spec_id": _SPEC_BY_CREDITOR} for role in held
    ]


def test_a_decline_of_two_parties_stands_when_each_pin_holds_one_of_them(
    decision: DecisionFactory,
) -> None:
    ctx = _creditor_context(
        (_SPEC_BY_CREDITOR, {"origin": 97}, ()),
        (_SPEC_DEBT_STOCK, {"destination": 120}, ()),
        by=("creditor", "debtor"),
    )
    by_creditor, by_debtor = (
        DatasetRequirement(
            id=f"by_{party}",
            decision_ids=[party],
            measure="general government debt service",
            across=(party,),
            period=Period(start=2031, end=2031),
            source_spec_id=pin,
        )
        for party, pin in (("creditor", _SPEC_BY_CREDITOR), ("debtor", _SPEC_DEBT_STOCK))
    )

    def propose(declined: list[Decline]) -> dict[str, Any]:
        return call_planner_tool(
            planner_tools()["propose_plan"],
            question="general government debt service by creditor and debtor for 2031",
            answer_mode=AnswerMode.SERIES,
            decisions=drafts(
                [
                    decision(
                        slot=party,
                        fixes=DecisionFixes(across=(party,)),
                    )
                    for party in ("creditor", "debtor")
                ]
            ),
            evidence_requirements=[by_creditor, by_debtor],
            answered=[AskAnswer(ask=0, outputs=("by_creditor", "by_debtor"))],
            declined=declined,
            tool_context=ctx,
        )

    undeclined = propose([])
    declined = propose([_BY_CREDITOR])

    assert undeclined["code"] == ProblemCode.ASK_ROLE_DROPPED.value, undeclined
    assert undeclined["detail"] == {
        "dropped": [{"ask": 0, "by": ["debtor"], "together": ["creditor", "debtor"]}]
    }
    assert declined["outcome"] == Outcome.OK.value, declined


# The recorded first proposal for "external debt service in 2022 for each East African Community
# country by creditor": six debtors named, creditors open.
_EAC_SPEC = "spec_4edb0cc0ba2656490d2f852daef3890a"
_EAC_ASK = "external debt service in 2022 for each East African Community country by creditor"
_EAC_DEBTORS = [
    {"name": name, "role": "debtor"}
    for name in (
        "Burundi",
        "Democratic Republic of the Congo",
        "Kenya",
        "Rwanda",
        "Tanzania",
        "Uganda",
    )
]
_EAC_REQUIREMENT: dict[str, Any] = {
    "source_spec_id": _EAC_SPEC,
    "entities": _EAC_DEBTORS,
    "across": ["creditor"],
    "source": "World Bank International Debt Statistics (IDS)",
    "kind": "dataset",
    "period": {"start": 2022, "end": 2022},
    "id": "req_debt_service",
    "measure": "external debt service",
}
_EAC_SUMMED: dict[str, Any] = {
    "kind": "aggregate",
    "id": "summed",
    "input_id": "req_debt_service",
    "reduction": "sum",
    "group_by": ["entity"],
}
_CREDITORS_DROPPED = {
    "ask": 0,
    "by": ["creditor"],
    "together": ["debtor", "creditor"],
    "held": ["debtor", "creditor"],
}


@pytest.mark.parametrize(
    ("requirements", "output", "declined", "code", "detail"),
    [
        pytest.param([_EAC_REQUIREMENT], "req_debt_service", [], None, None, id="as-proposed"),
        pytest.param(
            [_EAC_REQUIREMENT],
            "req_debt_service",
            [_BY_CREDITOR],
            ProblemCode.DECLINE_UNEARNED,
            {"operations": [UnsupportedOperation.BREAKDOWN_NOT_KEPT.value], "held_open": []},
            id="declined-with-nothing-to-decline",
        ),
        pytest.param(
            [{**_EAC_REQUIREMENT, "across": []}],
            "req_debt_service",
            [],
            ProblemCode.ASK_ROLE_DROPPED,
            {"dropped": [_CREDITORS_DROPPED]},
            id="no-creditors",
        ),
        pytest.param(
            [_EAC_REQUIREMENT, _EAC_SUMMED],
            "summed",
            [],
            ProblemCode.ASK_ROLE_DROPPED,
            {"dropped": [{**_CREDITORS_DROPPED, "requirement_id": "summed", "lost": ["creditor"]}]},
            id="creditors-summed-away",
        ),
    ],
)
def test_an_answer_keeps_a_party_whose_members_it_names(
    requirements: list[dict[str, Any]],
    output: str,
    declined: list[Decline],
    code: ProblemCode | None,
    detail: dict[str, Any] | None,
) -> None:
    ctx = _creditor_context(
        (_EAC_SPEC, {"origin": 97}, ("creditor",)), asks=[_EAC_ASK], by=("debtor", "creditor")
    )

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="External debt service in 2022 for each East African Community country by creditor",
        answer_mode=AnswerMode.SERIES,
        answered=[{"ask": 0, "outputs": [output]}],
        evidence_requirements=requirements,
        declined=declined,
        tool_context=ctx,
    )

    if code is None:
        assert result["outcome"] == Outcome.OK.value, result
        return
    assert result["code"] == code.value, result
    assert result["detail"] == detail


_TWO_DEBTORS = _EAC_DEBTORS[:2]
_SUMMED_OVER_PARTIES = {**_EAC_SUMMED, "group_by": ["period"]}


@pytest.mark.parametrize(
    ("by", "columns", "asked", "requirement", "summed", "held_open", "held_named"),
    [
        pytest.param(
            ("debtor",),
            {"origin": 1},
            (),
            {"entities": _TWO_DEBTORS, "across": []},
            True,
            [],
            ["debtor"],
            id="named-debtors-summed-away",
        ),
        pytest.param(
            ("debtor", "creditor"),
            {"origin": 97},
            ("creditor",),
            {"entities": _TWO_DEBTORS, "across": ["creditor"]},
            True,
            ["creditor"],
            ["debtor"],
            id="named-debtors-and-open-creditors-summed-away",
        ),
        pytest.param(
            ("debtor", "creditor"),
            _DEBTORS_AND_CREDITORS,
            (),
            {"entities": [], "across": ["country", "creditor"]},
            False,
            ["debtor", "creditor"],
            None,
            id="country-stands-for-debtors-beside-creditors",
        ),
        pytest.param(
            ("debtor",),
            {"destination": 120},
            (),
            {"entities": [], "across": ["country"]},
            False,
            ["debtor"],
            None,
            id="country-stands-for-debtors",
        ),
        pytest.param(
            ("creditor", "debtor"),
            _DEBTORS_AND_CREDITORS,
            ("debtor",),
            {"entities": [], "across": ["creditor"]},
            False,
            ["creditor", "debtor"],
            None,
            id="its-across-holds-creditors-its-search-did-not-ask-for",
        ),
        pytest.param(
            ("creditor", "debtor"),
            _DEBTORS_AND_CREDITORS,
            ("creditor",),
            {"entities": [], "across": ["creditor"]},
            False,
            None,
            None,
            id="its-search-asked-for-the-party-it-keeps-alone",
        ),
        pytest.param(
            ("debtor",),
            {"observationAbout": 134},
            (),
            {"entities": [], "across": ["country"]},
            False,
            None,
            None,
            id="country-is-the-place-and-no-axis-holds-debtors",
        ),
        pytest.param(
            ("creditor", "debtor"),
            _DEBTORS_AND_CREDITORS,
            ("donor",),
            {"entities": [], "across": ["debtor"]},
            False,
            ["creditor", "debtor"],
            None,
            id="its-search-asked-for-the-giving-side-in-another-word",
        ),
        pytest.param(
            ("creditor",),
            {"origin": 97},
            ("creditor",),
            {"entities": _TWO_DEBTORS, "across": []},
            False,
            ["creditor"],
            None,
            id="a-bare-total-whose-search-asked-for-creditors",
        ),
        pytest.param(
            ("creditor",),
            {"origin": 97},
            ("debtor",),
            {"entities": _TWO_DEBTORS, "across": []},
            False,
            None,
            None,
            id="a-bare-total-whose-search-asked-for-debtors-only",
        ),
        pytest.param(
            ("country",),
            {"observationAbout": 134},
            (),
            {"entities": [], "across": ["country"]},
            True,
            ["country"],
            None,
            id="every-place-summed-away",
        ),
        pytest.param(
            ("country",),
            {"destination": 120},
            (),
            {"entities": [], "across": ["debtor"]},
            True,
            ["country"],
            None,
            id="every-debtor-of-an-ask-by-country-summed-away",
        ),
        pytest.param(
            ("country",),
            {"origin": 97},
            (),
            {"entities": [], "across": ["creditor"]},
            False,
            None,
            None,
            id="a-source-of-creditors-holds-no-countries",
        ),
        pytest.param(
            ("country",),
            _DEBTORS_AND_CREDITORS,
            ("debtor",),
            {"entities": [], "across": ["creditor"]},
            False,
            ["country"],
            None,
            id="its-search-asked-for-the-debtors-a-country-ask-lists",
        ),
        pytest.param(
            ("country",),
            _DEBTORS_AND_CREDITORS,
            ("creditor",),
            {"entities": [], "across": ["creditor"]},
            False,
            None,
            None,
            id="its-search-asked-for-creditors-and-the-ask-for-countries",
        ),
        pytest.param(
            ("country",),
            {"observationAbout": 134},
            (),
            {"entities": [{"name": "Kenya"}, {"name": "Uganda"}], "across": []},
            True,
            [],
            ["country"],
            id="named-places-summed-away",
        ),
        pytest.param(
            ("country",),
            {"observationAbout": 134},
            (),
            {"entities": [{"name": "East Africa"}], "across": []},
            False,
            None,
            None,
            id="one-region-holds-no-countries",
        ),
        pytest.param(
            ("country",),
            {"destination": 120},
            (),
            {"entities": [{"name": "Germany"}], "across": ["recipient"]},
            True,
            ["country"],
            None,
            id="every-recipient-of-a-donor-named-with-no-role-summed-away",
        ),
    ],
)
def test_a_breakdown_decline_counts_every_party_the_root_can_keep_on_its_pin(
    decision: DecisionFactory,
    by: tuple[BreakdownWord, ...],
    columns: Mapping[str, int | None],
    asked: tuple[str, ...],
    requirement: dict[str, Any],
    summed: bool,
    held_open: list[str] | None,
    held_named: list[str] | None,
) -> None:
    """A party is kept by naming its members or on an open axis. `held_open` is `None` when the
    decline is earned, and `held_named` when the refusal names no party kept by name.
    """
    ctx = _creditor_context((_EAC_SPEC, columns, asked), asks=[_EAC_ASK], by=by)
    dataset = {**_EAC_REQUIREMENT, **requirement, "decision_ids": ["measure"]}
    fixes = DecisionFixes(across=tuple(dataset["across"]) or None)

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="External debt service in 2022 for each East African Community country by creditor",
        answer_mode=AnswerMode.SERIES,
        decisions=drafts([decision(fixes=fixes)]),
        answered=[{"ask": 0, "outputs": ["summed" if summed else "req_debt_service"]}],
        evidence_requirements=[dataset, _SUMMED_OVER_PARTIES] if summed else [dataset],
        declined=[_BY_CREDITOR],
        tool_context=ctx,
    )

    if held_open is None:
        assert result["outcome"] == Outcome.OK.value, result
        return
    assert result["code"] == ProblemCode.DECLINE_UNEARNED.value, result
    entries = {
        key: [{"ask": 0, "role": role, "spec_id": _EAC_SPEC} for role in roles]
        for key, roles in (("held_open", held_open), ("held_named", held_named))
        if roles is not None
    }
    assert result["detail"] == {
        "operations": [UnsupportedOperation.BREAKDOWN_NOT_KEPT.value],
        **entries,
    }


@pytest.mark.parametrize(
    ("by", "columns", "across", "to_state"),
    [
        (("country",), {"observationAbout": 134}, ("country",), ()),
        (("country",), {"destination": 120}, ("countries",), ()),
        (("country",), {"destination": 120}, ("debtor",), ()),
        (("country",), _DEBTORS_AND_CREDITORS, ("creditor",), (("country", None),)),
        (("creditor", "country"), _DEBTORS_AND_CREDITORS, ("country",), (("creditor", None),)),
        (("creditor",), {"origin": 97}, ("country",), (("creditor", "country"),)),
    ],
    ids=[
        "every-place",
        "places-read-as-debtors",
        "debtors",
        "creditors-alone",
        "country-beside-an-unstated-creditor",
        "creditors-read-as-places",
    ],
)
def test_a_held_country_is_stated_only_where_no_word_covers_its_axis(
    by: tuple[BreakdownWord, ...],
    columns: Mapping[str, int | None],
    across: tuple[str, ...],
    to_state: tuple[tuple[str, str | None], ...],
) -> None:
    root = DatasetRequirement.model_validate(
        {**_EAC_REQUIREMENT, "entities": [], "across": across, "decision_ids": ["measure"]}
    )
    ctx = _creditor_context((_EAC_SPEC, columns, ()))

    holding = _answer_pin_holding(
        {root.id: root}, [root.id], PIN_SOURCES_SLOT.read(ctx.state), by, kept=0
    )

    assert holding is not None
    assert (holding.open, holding.to_state) == (by, to_state)


@pytest.mark.parametrize(
    "by", [("debtor",), ()], ids=["the-ask-lists-another-party", "the-ask-lists-no-party"]
)
def test_an_open_party_its_ask_does_not_list_still_needs_its_scope_stated(
    by: tuple[PartyRole, ...],
) -> None:
    """A party an ask totals across (`over`) reaches the plan in no breakdown."""
    ctx = _creditor_context((_EAC_SPEC, {"origin": 97}, ("creditor",)), asks=[_EAC_ASK], by=by)

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="External debt service in 2022 for each East African Community country by creditor",
        answer_mode=AnswerMode.SERIES,
        answered=[{"ask": 0, "outputs": ["req_debt_service"]}],
        evidence_requirements=[_EAC_REQUIREMENT],
        tool_context=ctx,
    )

    assert result["code"] == ProblemCode.RESULT_SCOPE_UNSTATED.value, result
    assert result["detail"]["gaps"] == [
        {
            "requirement_id": "req_debt_service",
            "ask": 0,
            "role": "creditor",
            "dataset_requirement_id": "req_debt_service",
        }
    ]


# Over 2030 to 2031, and over 2031 alone, the period `_creditor_requirements` states.
_DEBT_2030_2031: dict[str, Any] = {
    "identity_version": "spec1",
    "dataset": "debt service by creditor",
    "requested_window": {"kind": "range", "start_year": 2030, "end_year": 2031},
}
_DEBT_2031 = {
    **_DEBT_2030_2031,
    "requested_window": {"kind": "range", "start_year": 2031, "end_year": 2031},
}
_DEBT_2030_2031_SPEC = spec_id_for(canonicalize(_DEBT_2030_2031))
_DEBT_2031_SPEC = spec_id_for(canonicalize(_DEBT_2031))


@pytest.fixture
def debt_on_record() -> Iterator[None]:
    recorded = {
        spec_id_for(canonicalize(identity)): RecordedIdentity(identity=identity)
        for identity in (_DEBT_2030_2031, _DEBT_2031)
    }
    token = current_recorded_identity.set(recorded.get)
    yield
    current_recorded_identity.reset(token)


@pytest.mark.usefixtures("debt_on_record")
@pytest.mark.parametrize(
    "pin", [_DEBT_2031_SPEC, _DEBT_2030_2031_SPEC], ids=["over-the-period", "over-a-wider-one"]
)
def test_a_breakdown_decline_is_refused_on_a_pin_copied_over_the_requirements_period(
    decision: DecisionFactory, pin: str
) -> None:
    ctx = _creditor_context((pin, _DEBTORS_AND_CREDITORS, ("creditor",)))

    result = _propose_for_creditors(
        ctx, decision, across=["recipient"], pin=pin, declined=[_BY_CREDITOR]
    )

    assert result["code"] == ProblemCode.DECLINE_UNEARNED.value, result
    assert result["detail"]["held_open"] == [{"ask": 0, "role": "creditor", "spec_id": pin}]


@pytest.mark.usefixtures("debt_on_record")
def test_a_breakdown_decline_is_refused_on_a_copied_pin_an_amendment_carries(
    decision: DecisionFactory,
) -> None:
    """The decline is checked against the dataset the copy was made from."""
    ctx = _creditor_context((_DEBT_2030_2031_SPEC, _DEBTORS_AND_CREDITORS, ("creditor",)))
    breakdowns = ctx.state.pop(ASK_BREAKDOWNS_STATE_KEY)
    recorded = _propose_for_creditors(ctx, decision, across=["recipient"], pin=_DEBT_2030_2031_SPEC)
    assert recorded["outcome"] == Outcome.OK.value, recorded
    assert {copy.windowed_from for copy in WINDOWED_PINS_SLOT.read(ctx.state).values()} == {
        _DEBT_2030_2031_SPEC
    }
    ctx.state[ASK_BREAKDOWNS_STATE_KEY] = breakdowns

    amended = call_planner_tool(
        planner_tools()["propose_plan"],
        answered=[AskAnswer(ask=0, outputs=("debt_service",))],
        declined=[_BY_CREDITOR],
        amends_version=1,
        tool_context=ctx,
    )

    assert amended["code"] == ProblemCode.DECLINE_UNEARNED.value, amended
    assert amended["detail"]["held_open"] == [
        {"ask": 0, "role": "creditor", "spec_id": _DEBT_2030_2031_SPEC}
    ]


@pytest.mark.parametrize(
    ("repinned", "held_open"),
    [(_SPEC_BY_CREDITOR, False), (_SPEC_DEBT_STOCK, True)],
    ids=["to-the-same-source", "to-a-source-holding-creditors"],
)
def test_a_carried_breakdown_decline_is_checked_against_the_amended_answers_pin(
    decision: DecisionFactory, repinned: str, held_open: bool
) -> None:
    ctx = _creditor_context(
        (_SPEC_BY_CREDITOR, {"destination": 134}, ("creditor",)),
        (_SPEC_DEBT_STOCK, _DEBTORS_AND_CREDITORS, ("creditor",)),
    )
    recorded = _propose_for_creditors(
        ctx, decision, across=["recipient"], pin=_SPEC_BY_CREDITOR, declined=[_BY_CREDITOR]
    )
    assert recorded["outcome"] == Outcome.OK.value, recorded

    amended = call_planner_tool(
        planner_tools()["propose_plan"],
        evidence_requirements=_creditor_requirements(["recipient"], ranked=False, pin=repinned),
        amends_version=1,
        tool_context=ctx,
    )

    if not held_open:
        assert amended["outcome"] == Outcome.OK.value, amended
        plan = load_plan(ctx.state)
        assert plan is not None
        assert plan.declined == (_BY_CREDITOR,)
        return
    assert amended["code"] == ProblemCode.DECLINE_UNEARNED.value, amended
    assert amended["detail"]["held_open"] == [
        {"ask": 0, "role": "creditor", "spec_id": _SPEC_DEBT_STOCK}
    ]


def test_an_amendment_that_answers_a_declined_ask_replaces_the_decline(
    decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    ctx.state[ASKS_STATE_KEY] = _ASKS
    record_unsupported(ctx.state, _ASK_DECLINE.code)
    _propose_one(
        tools,
        ctx,
        decision(),
        _summed_join(requirement)[:2],
        answer_mode=AnswerMode.SERIES,
        answered=[AskAnswer(ask=0, outputs=("bilateral",))],
        declined=[_ASK_DECLINE],
    )
    clear_unsupported(ctx.state)

    amended = call_planner_tool(
        tools["propose_plan"],
        answered=[AskAnswer(ask=1, outputs=("multilateral",))],
        amends_version=1,
        tool_context=ctx,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    recorded = load_plan(ctx.state)
    assert recorded is not None
    assert recorded.declined == ()
    assert recorded.answered == (
        AskAnswer(ask=0, outputs=("bilateral",)),
        AskAnswer(ask=1, outputs=("multilateral",)),
    )


@pytest.mark.parametrize(
    ("asks", "answered"),
    [
        pytest.param(
            ["imputed multilateral aid to Guatemala"],
            [AskAnswer(ask=0, outputs=("multilateral",))],
            id="changed",
        ),
        pytest.param([], [], id="emptied"),
    ],
)
def test_an_amendment_under_other_asks_accounts_for_them_from_scratch(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    asks: list[str],
    answered: list[AskAnswer],
) -> None:
    """They are numbered against the old list."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    ctx.state[ASKS_STATE_KEY] = _ASKS
    record_unsupported(ctx.state, _ASK_DECLINE.code)
    _propose_one(
        tools,
        ctx,
        decision(),
        _summed_join(requirement)[:2],
        answer_mode=AnswerMode.SERIES,
        answered=[AskAnswer(ask=0, outputs=("bilateral",))],
        declined=[_ASK_DECLINE],
    )
    ctx.state[ASKS_STATE_KEY] = asks
    clear_unsupported(ctx.state)

    amended = call_planner_tool(
        tools["propose_plan"],
        answered=answered,
        removed_evidence_requirements=["bilateral"],
        amends_version=1,
        tool_context=ctx,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    recorded = load_plan(ctx.state)
    assert recorded is not None
    assert recorded.asks == tuple(asks)
    assert recorded.answered == tuple(answered)
    assert recorded.declined == ()


_ROLLS_AT_ITS_END = {"window_end": {"anchor": "latest", "offset": 0}}
_ROLLS_AT_BOTH_ENDS = {"window_start": {"anchor": "latest", "offset": -5}, **_ROLLS_AT_ITS_END}
_LAST_FOUR_BACK = {"window_start": {"anchor": "latest", "offset": -4}, **_ROLLS_AT_ITS_END}
_LAST_THREE_BACK = {"window_start": {"anchor": "latest", "offset": -3}, **_ROLLS_AT_ITS_END}


def _growth_as_written(
    dataset: DatasetRequirement, *, start: int, rolling: dict[str, Any] | None
) -> dict[str, Any]:
    growth: dict[str, Any] = {
        "kind": "growth",
        "id": "growth",
        "input_id": dataset.id,
        "window_start": start,
        "window_end": 2024,
    }
    return growth if rolling is None else {**growth, "rolling": rolling}


def _every_year_block(
    identity: dict[str, Any], *, first_year: int, rows: int | None
) -> dict[str, Any]:
    """With its first year and its rows, over no window."""
    return {
        "spec_id": spec_id_for(canonicalize(identity)),
        "definition": {"identity": identity},
        "resolved": {
            "download": {"rows": rows, "window": {"start_year": first_year, "end_year": 2024}}
        },
    }


def _rolling_issue(result: dict[str, Any]) -> tuple[str, str | None, list[str]]:
    assert result["code"] == ProblemCode.INVALID_PLAN.value, result
    detail = result["detail"]
    return detail["issue"], detail.get("fault"), detail["requirement_ids"]


@pytest.mark.usefixtures("aid_on_record")
def test_a_period_rolling_at_its_end_is_pinned_from_its_own_start_with_no_end_year(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
) -> None:
    """The plan keeps the years it read, and the pin's copy starts in 2015 with no end year."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    dataset = requirement(source_spec_id=_AID_SPEC, period_end_open=True)

    result = _propose_pinned(
        tools,
        ctx,
        pinning_decision(_AID_SPEC, resolved_by=ResolvedBy.PLANNER_DEFAULT),
        [
            dataset.model_dump(mode="json"),
            _growth_as_written(dataset, start=2015, rolling=_ROLLS_AT_ITS_END),
        ],
    )

    assert result["outcome"] == Outcome.OK.value, result
    (opened,) = WINDOWED_PINS_SLOT.read(ctx.state).values()
    plan = load_plan(ctx.state)
    assert plan is not None
    pinned, growth = plan.evidence_requirements
    assert isinstance(pinned, DatasetRequirement)
    assert (pinned.source_spec_id, pinned.period) == (opened.spec_id, Period(start=2015, end=2024))
    assert isinstance(growth, GrowthRequirement)
    assert growth.rolling == RollingWindow(window_end=RelativePeriod(offset=0))
    assert opened.windowed_from == _AID_SPEC
    assert opened.identity["window"] == {"kind": "range", "from": 2015}


@pytest.mark.usefixtures("gdp_on_record")
@pytest.mark.parametrize(
    ("start", "rolling"),
    [
        pytest.param(2019, _ROLLS_AT_BOTH_ENDS, id="from-the-stated-start"),
        pytest.param(
            2010,
            {"window_start": {"anchor": "latest", "offset": -14}, **_ROLLS_AT_ITS_END},
            id="from-before-the-stated-start",
        ),
    ],
)
def test_a_period_rolling_from_its_start_is_pinned_from_the_first_year_the_dataset_holds(
    requirement: Callable[..., DatasetRequirement], start: int, rolling: dict[str, Any]
) -> None:
    """The newest year of the data can be behind the one the plan read, so the retrieval starts
    where the dataset does and not at the plan's 2019.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    pin = _GDP_ALL["spec_id"]
    show_parts(ctx, _every_year_block(_GDP_ALL["identity"], first_year=1960, rows=65))
    dataset = requirement(
        decision_ids=[],
        source_spec_id=pin,
        period=Period(start=2019, end=2024),
        period_end_open=True,
    )

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        evidence_requirements=[
            dataset.model_dump(mode="json"),
            _growth_as_written(dataset, start=start, rolling=rolling),
        ],
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    (opened,) = WINDOWED_PINS_SLOT.read(ctx.state).values()
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.evidence_requirements[0].source_spec_id == opened.spec_id  # type: ignore[union-attr]
    assert opened.windowed_from == pin
    assert ctx.state[WINDOWED_PINS_STATE_KEY][0]["identity"]["window"] == {
        "kind": "range",
        "from": 1960,
    }


@pytest.mark.usefixtures("gdp_on_record")
@pytest.mark.parametrize(
    ("shown", "read", "issue", "fault"),
    [
        # No answer over every year is on record.
        (None, False, "rolling_needs_open_period", "first_year_unknown"),
        # `propose_plan` read the dataset over no window, and the answer stated no first year.
        (None, True, "rolling_needs_open_period", "first_year_read_failed"),
        (
            {"first_year": 1850, "rows": 65},
            False,
            "rolling_needs_open_period",
            "first_year_unknown",
        ),
        # 250,000 rows is the most one retrieval returns (`max_frame_rows`).
        ({"first_year": 1960, "rows": 250_001}, False, "rolling_frame_too_large", None),
    ],
)
def test_a_start_that_follows_the_newest_data_is_refused_without_a_whole_history_to_retrieve(
    requirement: Callable[..., DatasetRequirement],
    shown: dict[str, Any] | None,
    read: bool,
    issue: str,
    fault: str | None,
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    pin = _GDP_ALL["spec_id"]
    if shown is None:
        _show(ctx, pin)
    else:
        show_parts(ctx, _every_year_block(_GDP_ALL["identity"], **shown))
    if read:
        save_full_history(ctx.state, pin, None)
    dataset = requirement(
        decision_ids=[],
        source_spec_id=pin,
        period=Period(start=2019, end=2024),
        period_end_open=True,
    )

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        evidence_requirements=[
            dataset,
            _growth_as_written(dataset, start=2019, rolling=_ROLLS_AT_BOTH_ENDS),
        ],
        tool_context=ctx,
    )

    assert _rolling_issue(result) == (issue, fault, [dataset.id])
    assert load_plan(ctx.state) is None
    assert WINDOWED_PINS_SLOT.read(ctx.state) == {}


@pytest.mark.parametrize(
    ("end_open", "pin", "rolling", "fault"),
    [
        (True, None, _ROLLS_AT_BOTH_ENDS, "no_source_on_record"),
        (False, _AID_SPEC, _ROLLS_AT_ITS_END, "dataset_closed"),
    ],
)
@pytest.mark.usefixtures("aid_on_record")
def test_a_rolling_period_is_refused_over_a_dataset_that_cannot_be_retrieved_open(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    end_open: bool,
    pin: str | None,
    rolling: dict[str, Any],
    fault: str,
) -> None:
    tools = planner_tools()
    ctx = _FakeToolContext()
    dataset = requirement(
        decision_ids=["measure"] if pin else [], source_spec_id=pin, period_end_open=end_open
    )

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=(
            drafts([pinning_decision(pin, resolved_by=ResolvedBy.PLANNER_DEFAULT)]) if pin else []
        ),
        evidence_requirements=[
            dataset,
            _growth_as_written(dataset, start=2019, rolling=rolling),
        ],
        tool_context=ctx,
    )

    assert _rolling_issue(result) == ("rolling_needs_open_period", fault, [dataset.id])
    assert load_plan(ctx.state) is None


@pytest.mark.parametrize(
    ("warnings", "past_cap", "refused"),
    [((), False, True), (("role_text_not_recognised",), False, False), ((), True, True)],
    ids=["clean", "narrower", "identity-past-cap"],
)
def test_a_period_rolling_open_over_a_pin_with_no_identity_on_record(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    warnings: tuple[str, ...],
    past_cap: bool,
    refused: bool,
) -> None:
    ctx = _FakeToolContext()
    pin = _AID_SPEC
    shown = PinSource(block=None, settled=True, warnings=warnings)
    if past_cap:
        fixture = (
            Path(__file__).parents[2] / "fixtures" / "turn" / "search_spec_region_members.json"
        )
        block = json.loads(fixture.read_text())["spec"]
        pin = block["spec_id"]
        held = held_part(block)
        padded = {**(held.definition or {}), "padding": "x" * MAX_IDENTITY_BYTES}
        shown = held.model_copy(update={"definition": padded})
    PIN_SOURCES_SLOT.write(ctx.state, {pin: shown})
    dataset = requirement(source_spec_id=pin, period_end_open=True)

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([pinning_decision(pin, resolved_by=ResolvedBy.PLANNER_DEFAULT)]),
        evidence_requirements=[
            dataset,
            _growth_as_written(dataset, start=2019, rolling=_ROLLS_AT_ITS_END),
        ],
        tool_context=ctx,
    )

    if refused:
        assert _rolling_issue(result) == (
            "rolling_needs_open_period",
            "no_source_on_record",
            [dataset.id],
        )
        if past_cap:
            cause = identity_or_refusal(pin, shown={pin: shown}).reason
            assert cause is not None
            assert cause in result["message"]
        return
    assert result["outcome"] == Outcome.OK.value, result
    assert _source_pin(load_plan(ctx.state)) == pin
    assert WINDOWED_PINS_SLOT.read(ctx.state) == {}


def test_an_unpinned_period_rolling_at_its_end_is_recorded_for_the_translator_to_search(
    requirement: Callable[..., DatasetRequirement],
) -> None:
    """The start is fixed, so the translator's search finds a definition with no end year."""
    tools = planner_tools()
    ctx = _FakeToolContext()
    dataset = requirement(decision_ids=[], period_end_open=True)

    result = call_planner_tool(
        tools["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        evidence_requirements=[
            dataset,
            _growth_as_written(dataset, start=2015, rolling=_ROLLS_AT_ITS_END),
        ],
        tool_context=ctx,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    recorded = plan.evidence_requirements[0]
    assert isinstance(recorded, DatasetRequirement)
    assert (recorded.source_spec_id, recorded.period_end_open) == (None, True)


@pytest.mark.usefixtures("gdp_on_record")
def test_an_open_pin_and_a_closed_period_of_it_are_pinned_apart(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
) -> None:
    """The decision the model writes fixes no pin, so each requirement takes its copy."""
    tools = planner_tools()
    pin = _GDP_ALL["spec_id"]
    opened = requirement(id="recent", source_spec_id=pin, period_end_open=True)
    earlier = requirement(id="earlier", source_spec_id=pin, period=Period(start=2000, end=2010))
    ctx = _FakeToolContext()
    _show(ctx, pin)

    result = _propose_pinned(
        tools,
        ctx,
        pinning_decision(pin, resolved_by=ResolvedBy.PLANNER_DEFAULT),
        [opened, earlier],
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    pins = [
        item.source_spec_id
        for item in plan.evidence_requirements
        if isinstance(item, DatasetRequirement)
    ]
    copies = WINDOWED_PINS_SLOT.read(ctx.state)
    assert len(set(pins)) == 2
    assert {copies[copy].windowed_from for copy in pins if copy is not None} == {pin}


_ON_EVERY_YEAR = _FRANCE_KENYA["definition"]["identity"]
_EVERY_YEAR_FROM = 1978  # `_FRANCE_KENYA`'s first year on record
_RANKED_ON = Decision(
    slot="population",
    description="Whether to rank every donor or only the ones named.",
    options=["every donor", "the donors named"],
    chosen="every donor",
    resolved_by=ResolvedBy.PLANNER_DEFAULT,
    rationale="The question asks for the top donor among all of them.",
)
_BY_DONOR = Decision(
    slot="by_donor",
    description="Whether aid is given per donor or summed over them.",
    options=["per donor", "summed over donors"],
    chosen="per donor",
    resolved_by=ResolvedBy.PLANNER_DEFAULT,
    rationale="The question compares donors.",
    fixes=DecisionFixes(across=("donor",)),
)
_SERIES_AND_TOP = ("aid to Kenya each year since 2015", "Kenya's top donor in the newest year")


def _aid_to_kenya(**overrides: Any) -> DatasetRequirement:
    """Pinned to `_GROSS` with no end year."""
    fields: dict[str, Any] = {
        "id": "aid",
        "decision_ids": ["by_donor"],
        "measure": "gross aid disbursements",
        "entities": [Entity(name="Kenya", role="recipient")],
        "across": ["donor"],
        "period": Period(start=2015, end=2024),
        "unit": Unit(currency="USD", prices="current"),
        "source_spec_id": _GROSS,
        "period_end_open": True,
    }
    return DatasetRequirement(**(fields | overrides))


def _top_donor(input_id: str = "aid", **overrides: Any) -> RankRequirement:
    fields: dict[str, Any] = {
        "id": "top",
        "decision_ids": ["population"],
        "input_id": input_id,
        "direction": RankDirection.HIGHEST_FIRST,
        "among": RankAmong.POPULATION,
        "axis": "donor",
        "reduction": Reduction.SUM,
        "window_start": 2024,
        "window_end": 2024,
        "rolling": RollingWindow(
            window_start=RelativePeriod(offset=0), window_end=RelativePeriod(offset=0)
        ),
    }
    return RankRequirement(**(fields | overrides))


_YEARLY_TOTAL = AggregateRequirement(
    id="yearly", input_id="aid", reduction=Reduction.SUM, group_by=(GroupBy.ENTITY, GroupBy.PERIOD)
)


def _propose_split(
    ctx: _FakeToolContext,
    requirements: Sequence[EvidenceRequirement],
    *,
    asks: Sequence[str],
    answered: Sequence[AskAnswer],
    decisions: Sequence[Decision] = (_BY_DONOR, _RANKED_ON),
    across_years: Sequence[int] = (),
    answer_mode: AnswerMode = AnswerMode.COMPUTED,
    amends_version: int | None = None,
) -> dict[str, object]:
    """`_GROSS` is shown with every year it has. `across_years` numbers the asks marked as one
    figure over several years.
    """
    show_parts(ctx, _FRANCE_KENYA)
    ctx.state[ASKS_STATE_KEY] = list(asks)
    ctx.state[ASKS_ACROSS_YEARS_STATE_KEY] = list(across_years)
    return call_planner_tool(
        planner_tools()["propose_plan"],
        question="q",
        answer_mode=answer_mode,
        decisions=drafts(decisions) if amends_version is None else [],
        evidence_requirements=list(requirements),
        answered=list(answered),
        amends_version=amends_version,
        tool_context=ctx,
    )


def _windows(ctx: _FakeToolContext, plan: Plan) -> dict[str, object]:
    copies = WINDOWED_PINS_SLOT.read(ctx.state)
    return {
        requirement.id: held_window(copies[requirement.source_spec_id].identity)
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement) and requirement.source_spec_id
    }


@pytest.mark.parametrize(
    ("requirements", "asks", "answered", "copies", "starts"),
    [
        pytest.param(
            [_aid_to_kenya(), _top_donor()],
            _SERIES_AND_TOP,
            [AskAnswer(ask=0, outputs=("aid",)), AskAnswer(ask=1, outputs=("top",))],
            [("aid_history", "aid")],
            {"aid": 2015, "aid_history": _EVERY_YEAR_FROM},
            id="a-series-beside-the-rank",
        ),
        pytest.param(
            [_aid_to_kenya(), _YEARLY_TOTAL, _top_donor("yearly", axis="recipient")],
            _SERIES_AND_TOP,
            [AskAnswer(ask=0, outputs=("yearly",)), AskAnswer(ask=1, outputs=("top",))],
            [("aid_history", "aid"), ("yearly_history", "yearly")],
            {"aid": 2015, "aid_history": _EVERY_YEAR_FROM},
            id="a-yearly-total-answering-and-read-by-the-rank",
        ),
        pytest.param(
            [_aid_to_kenya(), _top_donor()],
            _SERIES_AND_TOP[1:],
            [AskAnswer(ask=0, outputs=("top",))],
            [],
            {"aid": _EVERY_YEAR_FROM},
            id="the-rank-alone",
        ),
        pytest.param(
            [_aid_to_kenya(period=Period(start=_EVERY_YEAR_FROM, end=2024)), _top_donor()],
            _SERIES_AND_TOP,
            [AskAnswer(ask=0, outputs=("aid",)), AskAnswer(ask=1, outputs=("top",))],
            [],
            {"aid": _EVERY_YEAR_FROM},
            id="a-first-year-on-record-at-the-stated-start",
        ),
    ],
)
def test_only_a_reader_rolling_from_its_start_retrieves_every_year_the_dataset_holds(
    requirements: list[EvidenceRequirement],
    asks: Sequence[str],
    answered: list[AskAnswer],
    copies: list[tuple[str, str]],
    starts: dict[str, int],
) -> None:
    """`top` ranks the newest year, which can be behind the one the plan read, so it reads from
    1978, the first year of `_GROSS`. A series or a total beside it keeps the stated 2015-2024,
    so the two read copies over different years.
    """
    ctx = _FakeToolContext()

    result = _propose_split(ctx, requirements, asks=asks, answered=answered)

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    windows = _windows(ctx, plan)
    assert windows == {step_id: open_window(start) for step_id, start in starts.items()}
    assert [(copy.copy_id, copy.origin_id) for copy in plan.rolling_copies] == copies
    assert plan.first_years == (FirstYear(requirement_id="aid", year=_EVERY_YEAR_FROM),)
    assert plan.requirement("top").input_id == (copies[-1][0] if copies else requirements[-2].id)  # type: ignore[union-attr]
    assert stored_plan(ctx.state[PLAN_STATE_KEY], state_key=PLAN_STATE_KEY) == plan


_GROWTH_SINCE_2010 = GrowthRequirement(
    id="growth",
    decision_ids=["by_donor"],
    input_id="aid",
    window_start=2010,
    window_end=2024,
    rolling=RollingWindow(
        window_start=RelativePeriod(offset=-14), window_end=RelativePeriod(offset=0)
    ),
)


@pytest.mark.parametrize(
    "requirements",
    [
        pytest.param([_aid_to_kenya(), _top_donor(among=None)], id="the-newest-year"),
        pytest.param(
            [
                _aid_to_kenya(),
                _GROWTH_SINCE_2010,
                _top_donor(
                    "growth",
                    among=None,
                    window_start=None,
                    window_end=None,
                    rolling=None,
                ),
            ],
            id="growth-from-before-the-stated-start",
        ),
    ],
)
def test_a_rank_proposed_without_among_records_the_population_its_axis_admits(
    requirements: list[EvidenceRequirement],
) -> None:
    """No filter narrows the donors, so the rank is over every donor."""
    ctx = _FakeToolContext()

    result = _propose_split(
        ctx,
        requirements,
        asks=_SERIES_AND_TOP[1:],
        answered=[AskAnswer(ask=0, outputs=("top",))],
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.requirement("top").among is RankAmong.POPULATION  # type: ignore[union-attr]


def test_a_stored_plan_reading_a_whole_history_with_no_first_year_is_planned_again() -> None:
    """With no first year recorded, the whole-history read has no year to start at."""
    ctx = _FakeToolContext()
    _propose_split(
        ctx,
        [_aid_to_kenya(), _top_donor()],
        asks=_SERIES_AND_TOP[1:],
        answered=[AskAnswer(ask=0, outputs=("top",))],
    )
    stored = json.loads(ctx.state[PLAN_STATE_KEY])
    del stored["first_years"], stored["rolling_copies"]

    assert load_plan(ctx.state) is not None
    assert stored_plan(json.dumps(stored), state_key=PLAN_STATE_KEY) is None


def test_a_patch_applies_to_the_plan_the_model_wrote_and_is_split_again() -> None:
    """The planner is shown the plan it wrote, and the patch has to reach the copy too."""
    ctx = _FakeToolContext()
    answered = [AskAnswer(ask=0, outputs=("aid",)), AskAnswer(ask=1, outputs=("top",))]
    first = _propose_split(
        ctx, [_aid_to_kenya(), _top_donor()], asks=_SERIES_AND_TOP, answered=answered
    )
    widened = _aid_to_kenya(entities=[Entity(name="Uganda", role="recipient")])

    second = _propose_split(
        ctx,
        [widened],
        asks=_SERIES_AND_TOP,
        answered=answered,
        amends_version=cast("int", first["version"]),
    )

    assert second["outcome"] == Outcome.OK.value, second
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [requirement.id for requirement in plan.evidence_requirements] == [
        "aid",
        "aid_history",
        "top",
    ]
    for step_id in ("aid", "aid_history"):
        requirement = plan.requirement(step_id)
        assert isinstance(requirement, DatasetRequirement)
        assert requirement.entities == (Entity(name="Uganda", role="recipient"),)


def test_a_patch_naming_a_copy_s_id_names_a_requirement_of_its_own() -> None:
    """The model is shown no copy, so 'aid_history' in a patch states a new requirement and the copy
    takes the next free id. 'uganda' totals the new one, since a computed answer reads every
    dataset.
    """
    ctx = _FakeToolContext()
    answered = [AskAnswer(ask=0, outputs=("aid",)), AskAnswer(ask=1, outputs=("top",))]
    first = _propose_split(
        ctx, [_aid_to_kenya(), _top_donor()], asks=_SERIES_AND_TOP, answered=answered
    )
    version = cast("int", first["version"])
    uganda = _aid_to_kenya(id="aid_history", entities=[Entity(name="Uganda", role="recipient")])

    uganda_total = _YEARLY_TOTAL.model_copy(update={"id": "uganda", "input_id": "aid_history"})

    added = _propose_split(
        ctx,
        [uganda, uganda_total],
        asks=_SERIES_AND_TOP,
        answered=[
            AskAnswer(ask=0, outputs=("aid", "uganda")),
            AskAnswer(ask=1, outputs=("top",)),
        ],
        amends_version=version,
    )

    assert added["outcome"] == Outcome.OK.value, added
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [(copy.copy_id, copy.origin_id) for copy in plan.rolling_copies] == [
        ("aid_history_2", "aid")
    ]
    for step_id, place in (("aid", "Kenya"), ("aid_history_2", "Kenya"), ("aid_history", "Uganda")):
        requirement = plan.requirement(step_id)
        assert isinstance(requirement, DatasetRequirement)
        assert requirement.entities == (Entity(name=place, role="recipient"),)
    assert plan.requirement("top").input_id == "aid_history_2"  # type: ignore[union-attr]

    ctx = _FakeToolContext()
    first = _propose_split(
        ctx, [_aid_to_kenya(), _top_donor()], asks=_SERIES_AND_TOP, answered=answered
    )
    removed = call_planner_tool(
        planner_tools()["propose_plan"],
        question="q",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[],
        evidence_requirements=[],
        removed_evidence_requirements=["aid_history"],
        answered=answered,
        amends_version=cast("int", first["version"]),
        tool_context=ctx,
    )

    assert removed["code"] == ProblemCode.INVALID_PLAN.value, removed
    stored = load_plan(ctx.state)
    assert stored is not None
    assert [requirement.id for requirement in stored.evidence_requirements] == [
        "aid",
        "aid_history",
        "top",
    ]


def test_a_plan_reading_no_dataset_from_its_first_year_records_no_first_year() -> None:
    """The plan's revision is that of a plan with no such field."""
    ctx = _FakeToolContext()
    rolling_end = _top_donor(
        window_start=2015, rolling=RollingWindow(window_end=RelativePeriod(offset=0))
    )

    result = _propose_split(
        ctx,
        [_aid_to_kenya(), rolling_end],
        asks=_SERIES_AND_TOP[1:],
        answered=[AskAnswer(ask=0, outputs=("top",))],
        across_years=[0],
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert (plan.rolling_copies, plan.first_years) == ((), ())
    assert _windows(ctx, plan) == {"aid": open_window(2015)}


def _over(step_id: str, input_id: str, threshold: PeriodThreshold) -> FilterRequirement:
    return FilterRequirement(id=step_id, input_id=input_id, predicates=(threshold,))


_ON_THE_NEWEST = RelativePeriod(offset=0)


@pytest.mark.parametrize(
    ("requirements", "code"),
    [
        pytest.param(
            [
                _aid_to_kenya(),
                _over("f", "aid", PeriodThreshold(op="lte", year=2023, rolling=_ON_THE_NEWEST)),
                _YEARLY_TOTAL.model_copy(update={"id": "answer", "input_id": "f"}),
                _top_donor("f"),
            ],
            ProblemCode.INVALID_PLAN,
            id="rolling-years-from-two-newest-years",
        ),
        pytest.param(
            [
                _aid_to_kenya(),
                _over("f", "aid", PeriodThreshold(op="ne", year=2020)),
                _YEARLY_TOTAL.model_copy(update={"id": "answer", "input_id": "f"}),
                _top_donor("f"),
            ],
            ProblemCode.INVALID_PLAN,
            id="a-year-removed-from-years-that-move",
        ),
        pytest.param(
            [
                _aid_to_kenya(),
                _aid_to_kenya(id="other"),
                ComparisonRequirement(
                    id="answer",
                    minuend=RequirementSide(input_id="aid"),
                    subtrahend=RequirementSide(input_id="other"),
                ),
                _top_donor("answer"),
            ],
            ProblemCode.OPERATION_UNSUPPORTED,
            id="a-rank-of-a-comparison",
        ),
    ],
)
def test_a_refusal_of_a_split_plan_names_only_requirements_the_model_wrote(
    requirements: list[EvidenceRequirement], code: ProblemCode
) -> None:
    """`top` and `answer` read one step, and the rules judge a copy of it over every year the
    datasets have.
    """
    ctx = _FakeToolContext()

    refused = _propose_split(
        ctx,
        requirements,
        asks=_SERIES_AND_TOP,
        answered=[AskAnswer(ask=0, outputs=("answer",)), AskAnswer(ask=1, outputs=("top",))],
    )

    assert refused["code"] == code.value, refused
    assert "_history" not in json.dumps(refused)
    assert load_plan(ctx.state) is None


def test_a_source_the_user_picked_stays_admitted_once_a_copy_reads_its_dataset() -> None:
    """The copy has the same source as 'aid', which the patch leaves as the user picked it."""
    ctx = _FakeToolContext()
    kind = ReferralKind.SOURCE_NAME_AMBIGUOUS
    save_referral(ctx.state, _referral_of(kind, "aid"))
    ctx.records.extend(
        [
            _referred_event(kind, "aid"),
            _ask_event([{"spec_id": "provenance/a", "label": "A"}]),
            _answer_event("provenance/a"),
        ]
    )
    named = {"source": "shared", "source_ref": "provenance/a"}
    answered = [AskAnswer(ask=0, outputs=("aid",)), AskAnswer(ask=1, outputs=("top",))]
    first = _propose_split(
        ctx,
        [_aid_to_kenya(source_spec_id=None, **named), _top_donor(rolling=None)],
        asks=_SERIES_AND_TOP,
        answered=answered,
    )
    assert first["outcome"] == Outcome.OK.value, first

    pinned = _propose_split(
        ctx,
        [_aid_to_kenya(**named), _top_donor()],
        asks=_SERIES_AND_TOP,
        answered=answered,
        amends_version=cast("int", first["version"]),
    )
    assert pinned["outcome"] == Outcome.OK.value, pinned
    again = _propose_split(
        ctx,
        [_top_donor()],
        asks=_SERIES_AND_TOP,
        answered=answered,
        amends_version=cast("int", pinned["version"]),
    )

    assert again["outcome"] == Outcome.OK.value, again
    plan = load_plan(ctx.state)
    assert plan is not None
    assert [copy.copy_id for copy in plan.rolling_copies] == ["aid_history"]
    for step_id in ("aid", "aid_history"):
        requirement = plan.requirement(step_id)
        assert isinstance(requirement, DatasetRequirement)
        assert requirement.source_ref == "provenance/a"


_SINCE_2015_IDENTITY = {
    **held_definition(_FRANCE_KENYA),
    "window": dataset_window(open_window(2015)),
}
_SINCE_2015 = minted_id(_SINCE_2015_IDENTITY)
_STALE, _STALE_IDENTITY = windowed_identity(
    _ON_EVERY_YEAR | {"entities": {"destination": ["country/KEN"], "origin": ["country/DEU"]}},
    open_window(2015),
)


@pytest.fixture
def sources_since_on_record() -> Iterator[None]:
    recorded = {
        _SINCE_2015: RecordedIdentity(identity=_SINCE_2015_IDENTITY),
        _STALE: RecordedIdentity(identity=_STALE_IDENTITY),
    }
    token = current_recorded_identity.set(recorded.get)
    yield
    current_recorded_identity.reset(token)


@pytest.mark.usefixtures("sources_since_on_record")
@pytest.mark.parametrize(
    ("whole", "stale", "pin", "refused"),
    [
        pytest.param("aid_history", ("aid",), _SINCE_2015, False, id="both-stale-offered"),
        pytest.param("aid_history", ("aid",), _STALE, True, id="both-stale-not-offered"),
        pytest.param("aid_history", (), _SINCE_2015, False, id="copy-stale-offered"),
        pytest.param("aid_history", (), _STALE, True, id="copy-stale-not-offered"),
        pytest.param("aid", (), _SINCE_2015, False, id="read-whole-offered"),
    ],
)
def test_a_pin_a_source_choice_offered_is_judged_as_the_model_wrote_it(
    whole: str, stale: tuple[str, ...], pin: str, refused: bool
) -> None:
    """`whole` may be the copy of 'aid', and the model reads one choice, for 'aid'. The pin offered
    there is admitted though `whole` retrieves a windowed copy of it.
    """
    ctx = _FakeToolContext()
    for spec_id in (_SINCE_2015, _STALE):
        save_full_history(ctx.state, spec_id, FullHistory(first_year=_EVERY_YEAR_FROM, rows=35))
    answered = [AskAnswer(ask=0, outputs=("aid",)), AskAnswer(ask=1, outputs=("top",))]
    asks = _SERIES_AND_TOP
    if whole == "aid":
        answered, asks = [AskAnswer(ask=0, outputs=("top",))], _SERIES_AND_TOP[1:]
    first = _propose_split(
        ctx, [_aid_to_kenya(source_spec_id=_STALE), _top_donor()], asks=asks, answered=answered
    )
    assert first["outcome"] == Outcome.OK.value, first
    offered = (SelectedSource(spec_id=_SINCE_2015, sentence="gross aid", has_data=True),)
    save_referral(
        ctx.state,
        Referral(
            kind=ReferralKind.PINNED_SOURCE_NOT_FOUND,
            reason="r",
            requirement_id=whole,
            candidates=offered,
            stale_pins=tuple(
                StalePin(requirement_id=step_id, candidates=offered) for step_id in stale
            ),
        ),
    )

    repinned = _propose_split(
        ctx,
        [_aid_to_kenya(source_spec_id=pin)],
        asks=asks,
        answered=answered,
        amends_version=cast("int", first["version"]),
    )

    if refused:
        assert repinned["code"] == ProblemCode.SOURCE_NOT_OFFERED.value, repinned
        assert repinned["detail"] == {"requirement_id": "aid", "candidates": [_SINCE_2015]}
        assert "_history" not in json.dumps(repinned)
    else:
        assert repinned["outcome"] == Outcome.OK.value, repinned
        plan = load_plan(ctx.state)
        assert plan is not None
        read = plan.requirement(whole)
        assert isinstance(read, DatasetRequirement) and read.source_spec_id is not None
        assert WINDOWED_PINS_SLOT.read(ctx.state)[read.source_spec_id].windowed_from == _SINCE_2015
        if whole != "aid":
            assert plan.requirement("aid").source_spec_id == _SINCE_2015  # type: ignore[union-attr]


# As discovery finds it for the copy of 'aid', which searches from the dataset's first year.
_EVERY_YEAR_GROSS, _EVERY_YEAR_GROSS_IDENTITY = windowed_identity(
    _ON_EVERY_YEAR, open_window(_EVERY_YEAR_FROM)
)


@pytest.mark.parametrize(
    "held", ["searched", "discovered", "nowhere"], ids=["on-record", "in-the-log", "not-on-record"]
)
def test_a_pin_offered_for_a_copy_s_whole_history_reads_the_origin_s_stated_years(
    held: str,
) -> None:
    """The model reads the copy's choice for 'aid' and pins it there, so 'aid' reads from its stated
    2015 and the copy from 1978. With no identity on record the years are unknown, so the pin is
    refused.
    """
    on_record = held != "nowhere"
    lookup = {_STALE: RecordedIdentity(identity=_STALE_IDENTITY)}
    if held == "searched":
        lookup[_EVERY_YEAR_GROSS] = RecordedIdentity(identity=_EVERY_YEAR_GROSS_IDENTITY)
    token = current_recorded_identity.set(lookup.get)
    try:
        ctx = _FakeToolContext()
        if held == "discovered":
            found = DiscoveryRecord(
                revision="earlier",
                tool="search",
                requirement_id="aid_history",
                requirement_key="earlier",
                status=DiscoveryStatus.DEFINITE,
                spec_ids=(_EVERY_YEAR_GROSS,),
            )
            whole = SelectedSource(
                spec_id=_EVERY_YEAR_GROSS,
                sentence="gross aid",
                has_data=True,
                identity=_EVERY_YEAR_GROSS_IDENTITY,
            )
            save_log(ctx.state, load_log(ctx.state).with_record(found, (whole,)))
        for spec_id in (_EVERY_YEAR_GROSS, _STALE):
            save_full_history(ctx.state, spec_id, FullHistory(first_year=_EVERY_YEAR_FROM, rows=35))
        answered = [AskAnswer(ask=0, outputs=("aid",)), AskAnswer(ask=1, outputs=("top",))]
        first = _propose_split(
            ctx,
            [_aid_to_kenya(source_spec_id=_STALE), _top_donor()],
            asks=_SERIES_AND_TOP,
            answered=answered,
        )
        assert first["outcome"] == Outcome.OK.value, first
        save_referral(
            ctx.state,
            Referral(
                kind=ReferralKind.PINNED_SOURCE_NOT_FOUND,
                reason="r",
                requirement_id="aid_history",
                candidates=(
                    SelectedSource(spec_id=_EVERY_YEAR_GROSS, sentence="gross aid", has_data=True),
                ),
            ),
        )

        repinned = _propose_split(
            ctx,
            [_aid_to_kenya(source_spec_id=_EVERY_YEAR_GROSS)],
            asks=_SERIES_AND_TOP,
            answered=answered,
            amends_version=cast("int", first["version"]),
        )
    finally:
        current_recorded_identity.reset(token)

    if not on_record:
        assert repinned["code"] == ProblemCode.INVALID_PLAN.value, repinned
        assert repinned["detail"] == {
            "issue": "rolling_needs_open_period",
            "requirement_ids": ["aid"],
            "fault": "no_source_on_record",
        }
        assert load_plan(ctx.state).version == first["version"]  # type: ignore[union-attr]
        return
    assert repinned["outcome"] == Outcome.OK.value, repinned
    plan = load_plan(ctx.state)
    assert plan is not None
    held = WINDOWED_PINS_SLOT.read(ctx.state)
    windows = {}
    for step_id in ("aid", "aid_history"):
        read = plan.requirement(step_id)
        assert isinstance(read, DatasetRequirement) and read.source_spec_id is not None
        windows[step_id] = (
            held_window(held[read.source_spec_id].identity)
            if read.source_spec_id in held
            else _EVERY_YEAR_GROSS_IDENTITY["requested_window"]
        )
    assert windows == {"aid": open_window(2015), "aid_history": open_window(_EVERY_YEAR_FROM)}


@pytest.fixture
def gross_on_record() -> Iterator[None]:
    recorded = RecordedIdentity(identity=_ON_EVERY_YEAR)
    token = current_recorded_identity.set({_GROSS: recorded}.get)
    yield
    current_recorded_identity.reset(token)


@pytest.mark.parametrize(
    ("requirements", "starts"),
    [
        pytest.param(
            [_aid_to_kenya(), _top_donor()],
            {"aid": 2015, "aid_history": _EVERY_YEAR_FROM},
            id="a-dataset-and-its-copy",
        ),
        pytest.param(
            [_aid_to_kenya(), _aid_to_kenya(id="earlier", period=Period(start=2000, end=2024))],
            {"aid": 2015, "earlier": 2000},
            id="two-open-periods",
        ),
        pytest.param(
            [
                _aid_to_kenya(period_end_open=False),
                _aid_to_kenya(
                    id="earlier", period=Period(start=2000, end=2010), period_end_open=False
                ),
            ],
            {"aid": 2015, "earlier": 2000},
            id="two-closed-periods",
        ),
    ],
)
@pytest.mark.usefixtures("gross_on_record")
def test_one_measure_decision_over_several_periods_keeps_its_pin_and_each_its_copy(
    requirements: list[EvidenceRequirement], starts: dict[str, int]
) -> None:
    """The decision keeps the pin it fixes, though each requirement retrieves its copy over its
    period.
    """
    ctx = _FakeToolContext()
    outputs = tuple(requirement.id for requirement in requirements)

    result = _propose_split(
        ctx,
        requirements,
        asks=_SERIES_AND_TOP,
        answered=[AskAnswer(ask=0, outputs=outputs[:1]), AskAnswer(ask=1, outputs=outputs[1:])],
        decisions=[_BY_DONOR, _RANKED_ON] if "top" in outputs else [_BY_DONOR],
        answer_mode=AnswerMode.COMPUTED if "top" in outputs else AnswerMode.SERIES,
    )

    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    (measure,) = [d for d in plan.decisions if d.fixes and d.fixes.source_spec_id]
    assert measure.fixes is not None and measure.fixes.source_spec_id == _GROSS
    citing = {r.id for r in plan.evidence_requirements if measure.slot in r.decision_ids}
    assert citing == set(starts)
    windows = _windows(ctx, plan)
    assert {step_id: windows[step_id]["start_year"] for step_id in starts} == starts  # type: ignore[index]


_AID_EVERY_YEAR_ID = window_copy_id(
    {"spec_id": _AID_2020_2024_SPEC, "definition": {"identity": _AID_2020_2024}}, {"kind": "all"}
)


class _DefinitionReads:
    """It answers route 5's edit setting the window to every year, with data from 1995."""

    def __init__(self) -> None:
        self.calls: list[Mapping[str, object]] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        assert op == "resolve_definition", op
        self.calls.append(arguments)
        part = described_part(_AID_EVERY_YEAR_ID, "education aid", rows=870, years=(1995, 2024))
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: {"parts": [part]}})


# Route 5's edit setting the window to every year.
_FIRST_YEAR_READ = {"spec_id": _AID_2020_2024_SPEC, "set": {"window": {"kind": "all"}}}


@pytest.fixture(params=["searched", "discovered"])
def aid_held(request: pytest.FixtureRequest) -> str:
    if request.param == "searched":
        request.getfixturevalue("aid_on_record")
    return request.param


def _discover_aid(ctx: _FakeToolContext) -> None:
    found = DiscoveryRecord(
        revision="earlier",
        tool="search",
        requirement_id="aid",
        requirement_key="earlier",
        status=DiscoveryStatus.DEFINITE,
        spec_ids=(_AID_2020_2024_SPEC,),
    )
    aid = SelectedSource(
        spec_id=_AID_2020_2024_SPEC, sentence="aid", has_data=True, identity=_AID_2020_2024
    )
    save_log(ctx.state, load_log(ctx.state).with_record(found, (aid,)))


async def test_a_second_proposal_reads_no_first_year_the_turn_already_holds(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    aid_held: str,
) -> None:
    """A dataset only discovery found is on record in its log and read the same way."""
    reads = _DefinitionReads()
    propose = functools.partial(call_planner_tool, planner_tools(surface=reads)["propose_plan"])
    ctx = _FakeToolContext()
    if aid_held == "discovered":
        _discover_aid(ctx)
    dataset = requirement(
        source_spec_id=_AID_2020_2024_SPEC,
        period=Period(start=2020, end=2024),
        period_end_open=True,
    )
    arguments: dict[str, Any] = {
        "question": "q",
        "answer_mode": AnswerMode.SERIES,
        "decisions": drafts(
            [pinning_decision(_AID_2020_2024_SPEC, resolved_by=ResolvedBy.PLANNER_DEFAULT)]
        ),
    }

    first = await propose(
        **arguments,
        evidence_requirements=[
            dataset,
            _growth_as_written(dataset, start=2019, rolling=_ROLLS_AT_BOTH_ENDS)
            | {"window_start": 2020, "rolling": _LAST_FOUR_BACK},
        ],
        tool_context=ctx,
    )
    second = await propose(
        evidence_requirements=[
            _growth_as_written(dataset, start=2019, rolling=_ROLLS_AT_BOTH_ENDS)
            | {"window_start": 2021, "rolling": _LAST_THREE_BACK},
        ],
        amends_version=first["version"],
        tool_context=ctx,
    )

    assert first["outcome"] == second["outcome"] == Outcome.OK.value, (first, second)
    assert reads.calls == [_FIRST_YEAR_READ]
    opened = window_copy_id(
        {"spec_id": _AID_2020_2024_SPEC, "definition": {"identity": _AID_2020_2024}},
        {"kind": "range", "from": 1995},
    )
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.evidence_requirements[0].source_spec_id == opened  # type: ignore[union-attr]


async def test_first_year_reads_name_each_read_propose_plan_can_still_make(
    pinning_decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    aid_held: str,
) -> None:
    """A dataset whose block states its first year needs no read, and neither does one already read."""
    reads = _DefinitionReads()
    ctx = _FakeToolContext()
    if aid_held == "discovered":
        _discover_aid(ctx)
    stated = _every_year_block(_GDP_ALL["identity"], first_year=1960, rows=65)
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            _AID_2020_2024_SPEC: PinSource(settled=True),
            stated["spec_id"]: PinSource(block=stated, settled=True),
        },
    )
    dataset = requirement(
        source_spec_id=_AID_2020_2024_SPEC,
        period=Period(start=2020, end=2024),
        period_end_open=True,
    )

    before = first_year_reads(ctx.state)
    proposed = await call_planner_tool(
        planner_tools(surface=reads)["propose_plan"],
        question="q",
        answer_mode=AnswerMode.SERIES,
        decisions=drafts(
            [pinning_decision(_AID_2020_2024_SPEC, resolved_by=ResolvedBy.PLANNER_DEFAULT)]
        ),
        evidence_requirements=[
            dataset,
            _growth_as_written(dataset, start=2020, rolling=_LAST_FOUR_BACK),
        ],
        tool_context=ctx,
    )

    assert proposed["outcome"] == Outcome.OK.value, proposed
    assert before == [_AID_2020_2024_SPEC]
    assert reads.calls == [_FIRST_YEAR_READ]
    assert first_year_reads(ctx.state) == []


class _SilentSurface:
    """Every call starts and never answers."""

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(self, **kwargs: Any) -> ToolCallResult:
        del kwargs
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


async def test_a_first_year_read_gives_up_at_its_deadline() -> None:
    # Well inside `FIRST_YEAR_READ_DEADLINE_SECONDS`, so only `deadline_s` ends the read.
    async with asyncio.timeout(1.0):
        with pytest.raises(DefinitionNotResolvedError) as raised:
            await read_full_history(_SilentSurface(), _AID_2020_2024, deadline_s=0.01)

    assert raised.value.retryable


@pytest.mark.parametrize("past_cap", [False, True], ids=["shown", "definition-past-cap"])
def test_a_shown_part_puts_its_definition_on_record(past_cap: bool) -> None:
    """A definition past `MAX_IDENTITY_BYTES` puts no pin on record, since data-mcp's
    `resolve_definition` would refuse a copy of it.
    """
    fixture = Path(__file__).parents[2] / "fixtures" / "turn" / "search_spec_region_members.json"
    block = json.loads(fixture.read_text())["spec"]
    spec_id = block["spec_id"]
    shown = held_part(block)
    if past_cap:
        shown = shown.model_copy(
            update={"definition": {**(shown.definition or {}), "padding": "x" * MAX_IDENTITY_BYTES}}
        )

    recorded = identity_on_record(spec_id, shown={spec_id: shown})

    if past_cap:
        assert recorded is None
        return
    assert recorded is not None
    assert recorded.identity == shown.definition


def test_prior_translator_provider_sources_remain_summable(decision, pinning_decision, requirement):

    ctx = _FakeToolContext()
    plan = _sum_of_two_sources(
        ctx,
        datasets=(CRS, DAC2A),
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        decision=decision,
        pinning_decision=pinning_decision,
        requirement=requirement,
    )
    shown_as_parts(ctx)
    readings = [
        {
            "text": "aid to Ghana",
            "status": "definite",
            "spec_id": SPEC_GHANA_AID,
            "provenance_ref": CRS,
            "provenance_account": PROVIDER_ACCOUNT,
        },
        {
            "text": "debt of Ghana",
            "status": "definite",
            "spec_id": SPEC_GHANA_DEBT,
            "provenance_ref": DAC2A,
            "provenance_account": PROVIDER_ACCOUNT,
        },
    ]
    PIN_SOURCES_SLOT.write(
        ctx.state,
        _pin_sources(
            [SearchReading.model_validate(r) for r in readings],
            [r["spec_id"] for r in readings],
            blocks={},
            earlier={r["spec_id"] for r in readings},
            warnings={},
        ),
    )
    assert (
        _combination_unasked(
            plan, CallSession(session_call(ctx)), previous=None, sources=_shown_readings(ctx)
        )
        is None
    )


@pytest.mark.parametrize("target", ["annual_debt_service", "another_dataset"])
def test_chosen_source_reference_is_bound_to_its_requirement(decision, requirements, target):
    dataset, derived = requirements
    plan = Plan(
        question="question", decisions=[decision()], evidence_requirements=[dataset, derived]
    )
    ctx = _FakeToolContext()
    save_referral(ctx.state, _referral_of(ReferralKind.SOURCE_NAME_AMBIGUOUS, dataset.id))
    ctx.records.extend(
        [
            _referred_event(ReferralKind.SOURCE_NAME_AMBIGUOUS, dataset.id),
            _ask_event([{"spec_id": "provenance/a", "label": "A"}]),
            _answer_event("provenance/a"),
        ]
    )
    modified = dataset.model_copy(
        update={"id": target, "source": "shared", "source_ref": "provenance/a"}
    )
    changed = plan.model_copy(update={"evidence_requirements": (modified,)})
    assert (
        _source_ref_unpicked(
            changed, load_referral(ctx.state), CallSession(session_call(ctx)), None
        )
        is None
    ) == (target == dataset.id)
    changed_wording = changed.model_copy(
        update={"evidence_requirements": (modified.model_copy(update={"source": "unrelated"}),)}
    )
    assert (
        _source_ref_unpicked(
            changed_wording, load_referral(ctx.state), CallSession(session_call(ctx)), None
        )
        is not None
    )
    ctx.state.pop("translator:referral")
    assert (
        _source_ref_unpicked(
            changed, load_referral(ctx.state), CallSession(session_call(ctx)), None
        )
        is not None
    )


@pytest.mark.parametrize(
    ("code", "picked", "valid"),
    [
        ("DT.TDS.DEGG.CD", "provenance/a", True),
        ("DT.TDS.DEGG.CD", "provenance/b", False),
        ("DT.DOD.DECT.CD", "provenance/a", False),
    ],
    ids=["picked_holder", "holder_not_picked", "another_code"],
)
def test_a_code_held_by_several_publishers_takes_the_picked_one_as_its_source(
    decision, requirements, code, picked, valid
):
    dataset, derived = requirements
    referral = _referral_of(ReferralKind.SOURCE_NAME_AMBIGUOUS, dataset.id)
    (group,) = referral.ambiguous_sources
    ctx = _FakeToolContext()
    save_referral(
        ctx.state,
        referral.model_copy(
            update={"ambiguous_sources": (group.model_copy(update={"text": "DT.TDS.DEGG.CD"}),)}
        ),
    )
    ctx.records.extend(
        [
            _referred_event(ReferralKind.SOURCE_NAME_AMBIGUOUS, dataset.id),
            _ask_event([{"spec_id": "provenance/a", "label": "a"}]),
            _answer_event(picked),
        ]
    )
    repaired = DatasetRequirement.model_validate(
        dataset.model_dump() | {"source_code": code, "source": "a", "source_ref": "provenance/a"}
    )
    plan = Plan(
        question="question", decisions=[decision()], evidence_requirements=[repaired, derived]
    )
    assert (
        _source_ref_unpicked(plan, load_referral(ctx.state), CallSession(session_call(ctx)), None)
        is None
    ) == valid


@pytest.mark.parametrize(
    ("entity", "referred", "previous", "valid"),
    [
        (Entity(name="Congo", role="donor", dcid="country/COG"), True, None, True),
        (Entity(name="Congo", role="donor", dcid="country/XXX"), True, None, False),
        (Entity(name="Congo", role="recipient", dcid="country/COG"), True, None, False),
        (Entity(name="Congo", role="donor", dcid="country/COG"), False, None, False),
        (
            Entity(name="Congo", role="donor", dcid="country/COG"),
            False,
            Entity(name="Congo", role="donor", dcid="country/COG"),
            True,
        ),
        (
            Entity(name="Congo", role="donor", dcid="country/COG"),
            False,
            Entity(name="Congo", role="donor", dcid="country/COD"),
            False,
        ),
        (Entity(name="Congo", role="donor"), False, None, True),
    ],
    ids=[
        "offered",
        "not_offered",
        "another_entity",
        "no_referral",
        "kept_from_previous",
        "changed_from_previous",
        "unpinned",
    ],
)
def test_an_entity_node_must_be_one_a_referral_offered_for_it(
    decision, requirements, entity, referred, previous, valid
):
    dataset, derived = requirements
    ctx = _FakeToolContext()
    if referred:
        save_referral(ctx.state, _referral_of(ReferralKind.ENTITY_NAME_AMBIGUOUS, dataset.id))

    def plan_naming(named: Entity) -> Plan:
        stated = dataset.model_copy(update={"entities": (named,)})
        return Plan(
            question="question", decisions=[decision()], evidence_requirements=[stated, derived]
        )

    refusal = _entity_dcid_unoffered(
        plan_naming(entity),
        load_referral(ctx.state),
        plan_naming(previous) if previous is not None else None,
    )

    assert (refusal is None) == valid
    if refusal is not None:
        assert refusal["code"] == ProblemCode.INVALID_PLAN.value


def _congo_both_ends(requirement_id: str) -> Referral:
    """ "Aid from Congo to Congo": one reading for each end, each offering both Congos."""
    return Referral(
        kind=ReferralKind.ENTITY_NAME_AMBIGUOUS,
        reason="r",
        requirement_id=requirement_id,
        ambiguous_entities=tuple(
            AmbiguousEntityReading(
                text="Congo",
                candidates=tuple(
                    EntityCandidate(ref=f"country/{code}", label=code) for code in ("COD", "COG")
                ),
                entity=EntityKey(name="Congo", role=role),
            )
            for role in ("donor", "recipient")
        ),
        repair=ENTITY_CHOICE_REPAIR,
    )


_CONGO_REQUIREMENT = "annual_debt_service"


def _congo_pick(role: str, code: str) -> str:
    """As `entity_pick` writes it."""
    return f"{_CONGO_REQUIREMENT}|{role}|Congo|country/{code}"


def _congo_ask(role: str, *, call_id: str) -> Any:
    return _ask_event(
        [{"spec_id": _congo_pick(role, code), "label": code} for code in ("COD", "COG")],
        call_id=call_id,
    )


def _congo_answer(role: str, code: str, *, call_id: str) -> Any:
    return _answer_event(_congo_pick(role, code), call_id=call_id)


@pytest.mark.parametrize(
    ("events", "stated", "valid"),
    [
        (
            [
                _congo_ask("donor", call_id="a1"),
                _congo_answer("donor", "COD", call_id="a1"),
                _congo_ask("recipient", call_id="a2"),
                _congo_answer("recipient", "COG", call_id="a2"),
            ],
            {"donor": "COD", "recipient": "COG"},
            True,
        ),
        (
            [
                _congo_ask("donor", call_id="a1"),
                _congo_answer("donor", "COD", call_id="a1"),
                _congo_ask("recipient", call_id="a2"),
                _congo_answer("recipient", "COG", call_id="a2"),
            ],
            {"donor": "COG", "recipient": "COD"},
            False,
        ),
        (
            [_congo_ask("donor", call_id="a1"), _congo_answer("donor", "COD", call_id="a1")],
            {"donor": "COD", "recipient": "COG"},
            True,
        ),
        (
            [
                _congo_ask("donor", call_id="a1"),
                _congo_answer("donor", "COD", call_id="a1"),
                _congo_ask("donor", call_id="a2"),
                _congo_answer("donor", "COG", call_id="a2"),
            ],
            {"donor": "COG"},
            True,
        ),
        (
            [_congo_ask("donor", call_id="a1"), _ask_response("a1", {"result": {"skip": True}})],
            {"donor": "COD"},
            False,
        ),
        (
            [_congo_ask("donor", call_id="a1")],
            {"donor": "COD"},
            False,
        ),
        (
            [
                _congo_ask("donor", call_id="a1"),
                _ask_response("a1", {"result": {"text": "the Republic"}}),
            ],
            {"donor": "COG"},
            True,
        ),
        (
            [
                _congo_ask("donor", call_id="a1"),
                _congo_answer("donor", "COD", call_id="a1"),
                _referred_event(ReferralKind.ENTITY_NAME_AMBIGUOUS, _CONGO_REQUIREMENT),
            ],
            {"donor": "COG"},
            False,
        ),
        (
            [
                _ask_event(
                    [
                        {"spec_id": _congo_pick("donor", "COD"), "label": "COD"},
                        {"spec_id": _congo_pick("recipient", "COG"), "label": "COG"},
                    ],
                    call_id="a1",
                ),
                _ask_response(
                    "a1",
                    problem(ProblemCode.INVALID_ARGUMENTS, "mixed", outcome=Outcome.INVALID_INPUT),
                ),
            ],
            {"recipient": "COG"},
            True,
        ),
        (
            [
                _ask_event(
                    [
                        {"spec_id": _congo_pick("donor", "COD"), "label": "COD"},
                        {"spec_id": _congo_pick("recipient", "COG"), "label": "COG"},
                    ],
                    call_id="a1",
                ),
                _ask_response("a1", {"error": "missing message"}),
            ],
            {"recipient": "COG"},
            True,
        ),
        (
            [
                _congo_ask("donor", call_id="a1"),
                _congo_answer("donor", "COD", call_id="a1"),
                _congo_ask("donor", call_id="a2"),
                _ask_response("a2", {"result": {"text": "the Republic"}}),
            ],
            {"donor": "COG"},
            True,
        ),
        (
            [
                _congo_ask("donor", call_id="a1"),
                _congo_answer("donor", "COD", call_id="a1"),
                _referred_event(ReferralKind.ENTITY_NAME_AMBIGUOUS, _CONGO_REQUIREMENT),
                _congo_ask("donor", call_id="a2"),
                _ask_response("a2", {"result": {"text": "the Republic"}}),
            ],
            {"donor": "COG"},
            True,
        ),
        (
            [
                _congo_ask("donor", call_id="a1"),
                _congo_answer("donor", "COD", call_id="a1"),
                _referred_event(ReferralKind.ENTITY_NAME_AMBIGUOUS, _CONGO_REQUIREMENT),
                _congo_ask("donor", call_id="a2"),
                _congo_answer("donor", "COG", call_id="a2"),
            ],
            {"donor": "COD"},
            False,
        ),
        (
            [
                _congo_ask("donor", call_id="a1"),
                _congo_answer("donor", "COD", call_id="a1"),
                _typed("I meant the Republic"),
            ],
            {"donor": "COG"},
            True,
        ),
        (
            [
                _congo_ask("donor", call_id="a1"),
                _congo_answer("donor", "COD", call_id="a1"),
                *_amendment_events("the Republic, as donor"),
            ],
            {"donor": "COG"},
            True,
        ),
    ],
    ids=[
        "each_end_answered",
        "ends_swapped",
        "unasked_end_settled_by_the_planner",
        "latest_answer_wins",
        "asked_and_skipped",
        "asked_and_pending",
        "answered_in_own_words",
        "pick_binds_after_a_re_referral",
        "refused_ask_holds_nothing",
        "ask_adk_rejected_holds_nothing",
        "free_text_after_a_pick",
        "free_text_after_a_re_referral",
        "re_picked_after_a_re_referral",
        "user_message_releases_a_pick",
        "amendment_releases_a_pick",
    ],
)
def test_an_entity_node_must_be_the_one_the_user_picked_for_it(
    decision, requirements, events, stated, valid
):
    dataset, derived = requirements
    ctx = _FakeToolContext()
    save_referral(ctx.state, _congo_both_ends(dataset.id))
    ctx.records.extend([_referred_event(ReferralKind.ENTITY_NAME_AMBIGUOUS, dataset.id), *events])
    entities = tuple(
        Entity(name="Congo", role=role, dcid=f"country/{code}") for role, code in stated.items()
    )
    plan = Plan(
        question="question",
        decisions=[decision()],
        evidence_requirements=[dataset.model_copy(update={"entities": entities}), derived],
    )

    refusal = _entity_dcid_unpicked(
        plan, load_referral(ctx.state), CallSession(session_call(ctx)), None
    )

    assert (refusal is None) == valid
    if refusal is not None:
        assert refusal["code"] == ProblemCode.INVALID_PLAN.value


@pytest.mark.parametrize(
    ("serving", "valid"),
    [("plan", True), ("a-later-response", False)],
    ids=["ask-in-the-same-response", "ask-pending-from-an-earlier-one"],
)
def test_an_ask_in_the_proposals_own_response_is_not_an_unanswered_pick(
    decision, requirements, serving, valid
):
    """`run_planner` yields a response's answers after every call ends, so the ask has none while
    the proposal runs. The proposal reads the session as it stood before the response.
    """
    dataset, derived = requirements
    ctx: Any = _FakeToolContext()
    save_referral(ctx.state, _congo_both_ends(dataset.id))
    ask = tool_call(
        "a1",
        PLANNER_ASK,
        _congo_ask("donor", call_id="a1").body["parts"][0]["function_call"]["args"],
    )
    ctx.records.extend(
        [
            _referred_event(ReferralKind.ENTITY_NAME_AMBIGUOUS, dataset.id),
            model_response(ask, tool_call("plan", "propose_plan", {})),
        ]
    )
    ctx.function_call_id = serving
    plan = Plan(
        question="question",
        decisions=[decision()],
        evidence_requirements=[
            dataset.model_copy(
                update={"entities": (Entity(name="Congo", role="donor", dcid="country/COD"),)}
            ),
            derived,
        ],
    )

    refusal = _entity_dcid_unpicked(
        plan, load_referral(ctx.state), CallSession(session_call(ctx)), None
    )

    assert (refusal is None) is valid


def _congo_split_draft(decision):
    draft = split_draft(decision)
    entities = (Entity(name="Congo", role="donor"), Entity(name="Congo", role="recipient"))
    return Plan.model_validate(
        draft.model_dump()
        | {
            "evidence_requirements": [
                requirement.model_copy(update={"entities": entities})
                if isinstance(requirement, DatasetRequirement)
                else requirement
                for requirement in draft.evidence_requirements
            ]
        }
    )


# What `_asked` answers: the ask got past every refusal to the `RequestInput` it pauses on.
def _assert_asked(result: Any, ctx: Any) -> None:
    """The ask waits in `ctx.state` under its call id."""
    assert result == ASK_ACCEPTED
    asked = load_pending_ask(ctx.state)
    assert asked is not None and asked.call_id == ctx.function_call_id
    assert ctx.run_ended is True


def test_a_call_reads_the_session_events_once() -> None:
    """The refused-ask scan is included."""
    ctx: Any = _FakeToolContext()
    ctx.records.extend(_ask_answered_events())
    call = session_call(ctx)

    assert call.steps() is call.steps()
    assert [step.kind for step in call.steps()] == ["call", "answer"]


@pytest.mark.parametrize(("offered_for", "refused"), [("debt", False), ("debt_history", True)])
async def test_an_entity_ask_on_a_history_copy_offers_the_origin_picks(
    decision, offered_for, refused
):
    ctx: Any = _FakeToolContext()
    save_plan(ctx.state, _congo_split_draft(decision))
    save_referral(ctx.state, _congo_both_ends("debt_history"))
    reading = _congo_both_ends(offered_for).ambiguous_entities[0]

    result = await serve_planner_tool(
        planner_tools()[PLANNER_ASK],
        args={
            "message": "Which Congo gave the aid?",
            "candidates": [{"spec_id": c.pick, "label": c.label} for c in reading.candidates],
        },
        tool_context=ctx,
    )

    if refused:
        assert result["code"] == ProblemCode.INVALID_ARGUMENTS.value
        assert load_pending_ask(ctx.state) is None
    else:
        _assert_asked(result, ctx)


@pytest.mark.parametrize(
    ("answer", "stated", "referred_again", "valid"),
    [
        ("COD", "COD", False, True),
        ("COD", "COG", False, False),
        (None, "COD", False, False),
        ("skip", "COD", False, False),
        ("COD", "COG", True, False),
    ],
    ids=["as-picked", "other-node", "pending", "skipped", "referred-to-origin"],
)
def test_an_entity_answer_on_a_history_copy_binds_its_origin(
    decision, answer, stated, referred_again, valid
):
    draft = _congo_split_draft(decision)
    ctx: Any = _FakeToolContext()
    save_plan(ctx.state, draft)
    referral = _congo_both_ends("debt_history")
    save_referral(ctx.state, referral)
    shown = authored_answer(referral.model_dump(mode="json"), split_of(draft))
    readings = cast("list[dict[str, Any]]", shown["ambiguous_entities"])
    candidates = [
        {"spec_id": candidate["pick"], "label": candidate["label"]}
        for candidate in readings[0]["candidates"]
    ]
    ctx.records.extend(
        [_referred_event(referral.kind, str(shown["requirement_id"])), _ask_event(candidates)]
    )
    if answer == "skip":
        ctx.records.append(_ask_response("call-1", {"result": {"skip": True}}))
    elif answer is not None:
        ctx.records.append(_answer_event(candidates[0]["spec_id"]))
    if referred_again:
        save_referral(ctx.state, _congo_both_ends("debt"))
        ctx.records.append(_referred_event(referral.kind, "debt"))
    entities = (
        Entity(name="Congo", role="donor", dcid=f"country/{stated}"),
        Entity(name="Congo", role="recipient"),
    )
    plan = draft.model_copy(
        update={
            "evidence_requirements": tuple(
                requirement.model_copy(update={"entities": entities})
                if isinstance(requirement, DatasetRequirement)
                else requirement
                for requirement in draft.evidence_requirements
            )
        }
    )
    view = CallSession(session_call(ctx))

    refusal = _entity_dcid_unpicked(
        plan, submission_service._authored_referral(view, draft), view, draft
    )

    assert (refusal is None) == valid
    if refusal is not None:
        assert refusal["code"] == ProblemCode.INVALID_PLAN.value


def _central_africa(requirement_id: str) -> Referral:
    """The UN's group node is restated by its registered name, since the row asks for its members.
    The African Union's and the World Bank's regions are beside it.
    """
    return Referral(
        kind=ReferralKind.ENTITY_NAME_AMBIGUOUS,
        reason="r",
        requirement_id=requirement_id,
        ambiguous_entities=(
            AmbiguousEntityReading(
                text="Central Africa",
                candidates=(
                    EntityCandidate(
                        ref="region/UN_CentralAfrica",
                        label="UN",
                        restate_as="Central Africa (UN)",
                    ),
                    EntityCandidate(ref="region/AU_CentralAfrica", label="AU"),
                    EntityCandidate(ref="region/WB_CentralAfrica", label="WB"),
                ),
                entity=EntityKey(name="Central Africa", role="recipient"),
            ),
        ),
        repair=ENTITY_CHOICE_REPAIR,
    )


_PICK_UN = f"{_CONGO_REQUIREMENT}|recipient|Central Africa|Central Africa (UN)"
_PICK_AU = f"{_CONGO_REQUIREMENT}|recipient|Central Africa|region/AU_CentralAfrica"
_RESTATED_UN = Entity(name="Central Africa (UN)", role="recipient", members=True)
_PINNED_UN = Entity(
    name="Central Africa", role="recipient", members=True, dcid="region/UN_CentralAfrica"
)
_PINNED_AU = Entity(
    name="Central Africa", role="recipient", members=True, dcid="region/AU_CentralAfrica"
)


@pytest.mark.parametrize(
    ("answer", "entity", "valid"),
    [
        (_PICK_UN, _RESTATED_UN, True),
        (_PICK_UN, _PINNED_AU, False),
        (_PICK_UN, _PINNED_UN, False),
        (_PICK_AU, _RESTATED_UN, False),
        (_PICK_AU, _PINNED_AU, True),
        (None, _RESTATED_UN, True),
        (None, _PINNED_UN, False),
        ("", _RESTATED_UN, False),
    ],
    ids=[
        "group_picked_and_restated",
        "group_picked_node_stated",
        "group_picked_and_pinned",
        "node_picked_group_restated",
        "node_picked_and_stated",
        "unasked_group_restated",
        "unasked_group_pinned",
        "asked_and_pending",
    ],
)
def test_a_group_restated_by_its_name_counts_as_its_candidate(
    decision, requirements, answer, entity, valid
):
    # The entity is matched by the candidate whose `restate_as` it names.
    dataset, derived = requirements
    ctx = _FakeToolContext()
    save_referral(ctx.state, _central_africa(dataset.id))
    ctx.records.append(_referred_event(ReferralKind.ENTITY_NAME_AMBIGUOUS, dataset.id))
    if answer is not None:
        ctx.records.append(
            _ask_event(
                [{"spec_id": pick, "label": pick} for pick in (_PICK_UN, _PICK_AU)],
                call_id="a1",
            )
        )
    if answer:
        ctx.records.append(_answer_event(answer, call_id="a1"))
    plan = Plan(
        question="question",
        decisions=[decision()],
        evidence_requirements=[dataset.model_copy(update={"entities": (entity,)}), derived],
    )
    referral = load_referral(ctx.state)

    refusal = _entity_dcid_unoffered(plan, referral, None) or _entity_dcid_unpicked(
        plan, referral, CallSession(session_call(ctx)), None
    )

    assert (refusal is None) == valid
    if refusal is not None:
        assert refusal["code"] == ProblemCode.INVALID_PLAN.value


@pytest.mark.parametrize(
    ("referred", "spec_ids", "refused"),
    [
        (True, [_congo_pick("donor", "COD"), _congo_pick("donor", "COG")], False),
        (True, [_congo_pick("donor", "COD"), _congo_pick("recipient", "COG")], True),
        (True, [_congo_pick("donor", "COD"), _congo_pick("donor", "CGO")], True),
        (True, [_congo_pick("donor", "COD")], True),
        (True, ["country/COD", "country/COG"], True),
        (True, [], False),
        (False, ["country/COD", "country/COG"], False),
    ],
    ids=[
        "one_reading",
        "readings_mixed",
        "pick_mistyped",
        "one_pick_only",
        "bare_ref",
        "no_candidates",
        "no_referral",
    ],
)
async def test_an_ask_under_an_entity_referral_offers_one_reading_by_its_picks(
    referred, spec_ids, refused
):
    ctx = _FakeToolContext()
    if referred:
        save_referral(ctx.state, _congo_both_ends(_CONGO_REQUIREMENT))

    result = await serve_planner_tool(
        planner_tools()[PLANNER_ASK],
        args={
            "message": "Which Congo gave the aid?",
            "candidates": [{"spec_id": spec_id, "label": spec_id} for spec_id in spec_ids],
        },
        tool_context=ctx,
    )

    if refused:
        assert result["code"] == ProblemCode.INVALID_ARGUMENTS.value
        assert load_pending_ask(ctx.state) is None
    else:
        _assert_asked(result, ctx)


def test_an_entity_referral_leaves_a_kept_pin_as_it_is(
    decision, pinning_decision, requirement, derived_requirement
):
    # The referral offers graph nodes and no sources, so the pin stays until the entity is settled.
    pinned = requirement(decision_ids=["source"], source_spec_id=SPEC_GHANA_AID)
    ctx = _FakeToolContext()
    save_referral(ctx.state, _referral_of(ReferralKind.ENTITY_NAME_AMBIGUOUS, pinned.id))
    plan = Plan(
        question="question",
        decisions=[decision(), pinning_decision(SPEC_GHANA_AID, slot="source")],
        evidence_requirements=[pinned, derived_requirement()],
    )

    assert (
        _choice_not_offered(plan, load_referral(ctx.state), CallSession(session_call(ctx))) is None
    )


@pytest.mark.parametrize("modifier", [{"source_ref": "provenance/a"}, {"source_exclude": True}])
def test_source_modifiers_without_wording_are_refused(requirement, modifier):
    with pytest.raises(ValidationError, match="require source wording"):
        requirement(**modifier)


async def test_a_double_count_refusal_names_the_wider_figure_by_its_label(
    decision: DecisionFactory,
) -> None:
    """The total counts core contributions to multilaterals, so the cause is not imputed
    multilateral flows.
    """
    ctx = _FakeToolContext()
    show_parts(ctx, us_2023_block("health"), dac1_with_contributions())
    summed = SumOfRequirement(
        id=_SUM,
        decision_ids=["measure"],
        left=RequirementSide(input_id=_PART),
        right=RequirementSide(input_id=_WHOLE),
    )

    refused = await _us_2023(
        functools.partial(
            call_planner_tool, planner_tools(surface=WholeCompiles())["propose_plan"]
        ),
        ctx,
        decision(),
        part="health",
        whole="dac1_contributions",
        accept=True,
        extra=[summed],
    )

    assert refused["code"] == ProblemCode.OPERATION_UNSUPPORTED.value, refused
    assert refused["detail"]["basis"]["step_id"] == _SUM
    # Once for the input, once for the figure that includes the bilateral flows.
    assert refused["message"].count("bilateral plus core contributions to multilaterals") == 2


def _education_block(name: str, *, spec_id: str) -> dict[str, Any]:
    """CRS 110 in place of health, in the identities, the resolved slot and the sector choice."""
    block = json.loads(json.dumps(us_2023_block(name)))
    block["spec_id"] = spec_id
    resolved = block["resolved"]
    scope = resolved["scope_choices"]
    for identity in (scope["base"]["identity"], scope["compiled"]["identity"]):
        for slot in identity["slots"]:
            if slot["property"] == "crsPurpose":
                slot["binding"] = {"state": "value", "ref": "CRSPurposeCode110"}
    for slot in resolved["slots"]:
        if slot["key"].get("property", {}).get("ref") == "crsPurpose":
            slot["binding"] = {
                "kind": "value",
                "value": {"ref": {"ref": "CRSPurposeCode110"}, "value_kind": "enum_value"},
            }
            slot["expansion"] = {
                "added": [{"ref": "CRSPurposeCode111"}, {"ref": "CRSPurposeCode11110"}]
            }
    for choice in resolved["scope_choices"]["choices"]:
        if choice["axis"] == "sector":
            option = {
                **choice["options"][0],
                "option_id": "sector:110",
                "binding": {
                    "kind": "slot",
                    "slot": "crsPurpose",
                    "state": "value",
                    "refs": ["CRSPurposeCode110"],
                },
            }
            choice["options"], choice["active"] = [option], "sector:110"
    return block


_EDUCATION, _EDUCATION_INCLUSIVE = (f"spec_{'8' * 32}", f"spec_{'9' * 32}")


def _us_dataset(
    requirement_id: str, measure: str, pin: str | None, whole_of: WholeOf | None = None
) -> DatasetRequirement:
    """A `whole_of` names no entity."""
    return DatasetRequirement(
        id=requirement_id,
        decision_ids=["measure"],
        measure=measure,
        entities=[] if whole_of else [Entity(name="United States", role="donor")],
        period=Period(start=2023, end=2023),
        source_spec_id=pin,
        whole_of=whole_of,
    )


@pytest.mark.parametrize(
    ("wholes", "declares", "pinned", "compiled"),
    [
        pytest.param(
            ("dac1_contributions", "dac1_contributions"),
            (True, True),
            ("dac1_contributions", "dac1_contributions"),
            False,
            id="both-declaring-over-dac1",
        ),
        pytest.param(
            (None, "dac1_contributions"),
            (False, False),
            ("whole", "health"),
            True,
            id="declared-whole-beside-dac1",
        ),
        pytest.param(
            ("dac1_contributions", "whole"),
            (True, False),
            None,
            False,
            id="one-declaring-over-dac1",
        ),
    ],
)
async def test_comparing_two_shares_keeps_each_shares_declared_options(
    decision: DecisionFactory,
    wholes: tuple[str | None, str],
    declares: tuple[bool, bool],
    pinned: tuple[str, str] | None,
    compiled: bool,
) -> None:
    """The comparison counts numerators with numerators and denominators with denominators. Where
    every input declares its option the positions match and nothing is compiled. A declared whole
    stands in for its bilateral part, so the DAC1 denominator beside it is compiled bilateral.
    Inputs that declare beside inputs that do not are refused.
    """
    surface = WholeCompiles()
    ctx = _FakeToolContext()
    blocks = {name: _us_block(name) for name in {*wholes, "whole"} - {None}}
    show_parts(
        ctx,
        us_2023_block("health"),
        _education_block("health", spec_id=_EDUCATION),
        *blocks.values(),
    )

    def dataset(requirement_id: str, measure: str, block: Mapping[str, Any], keep: bool):
        return _us_dataset(requirement_id, measure, block["spec_id"]).model_copy(
            update={"scope_options": _keeping_its_own(block) if keep else ()}
        )

    def total(requirement_id: str, whole: str | None, keep: bool) -> DatasetRequirement:
        if whole is None:
            return _us_dataset(
                requirement_id, "US total ODA", None, WholeOf(part=_PART, axis="donor")
            )
        return dataset(requirement_id, "US total ODA", blocks[whole], keep)

    def share(requirement_id: str, part: str, whole: str) -> ShareOfRequirement:
        return ShareOfRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            numerator=RequirementSide(input_id=part),
            denominator=RequirementSide(input_id=whole),
        )

    result = await call_planner_tool(
        planner_tools(surface=surface)["propose_plan"],
        question="Was a bigger share of US aid spent on health or on education in 2023?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            dataset(_PART, "US aid to health", us_2023_block("health"), declares[0]),
            dataset(
                "education_crs",
                "US aid to education",
                _education_block("health", spec_id=_EDUCATION),
                declares[1],
            ),
            total(_WHOLE, wholes[0], declares[0]),
            total("total_education", wholes[1], declares[1]),
            share(_SHARE, _PART, _WHOLE),
            share("share_education", "education_crs", "total_education"),
            ComparisonRequirement(
                id=_COMPARE,
                decision_ids=["measure"],
                minuend=RequirementSide(input_id=_SHARE),
                subtrahend=RequirementSide(input_id="share_education"),
            ),
        ],
        tool_context=ctx,
    )

    if pinned is None:
        assert result["code"] == ProblemCode.STATED_SCOPE_UNATTRIBUTED.value, result
        assert result["detail"]["requirement_id"] == _COMPARE
        return
    assert result["outcome"] == Outcome.OK.value, result
    assert bool(surface.calls) is compiled
    assert _pins(ctx) == [
        (_PART, us_2023_block("health")["spec_id"]),
        ("education_crs", _EDUCATION),
        (_WHOLE, _us_block(pinned[0])["spec_id"]),
        ("total_education", _us_block(pinned[1])["spec_id"]),
    ]
    # The declared whole's part is bilateral, so the DAC1 total is compiled on bilateral flows.
    assert [
        option
        for call in surface.calls
        if "whole" not in call
        for option in call["scope_options"]
        if option_axis(option) == "flow_scope"
    ] == (["flow_scope:bilateral"] if compiled else [])
    plan = load_plan(ctx.state)
    assert plan is not None
    assert not [
        d
        for d in plan.decisions
        if d.caveat == "providers_differ" and d.slot in plan.requirement(_COMPARE).decision_ids
    ]


def test_comparing_two_quotients_counts_their_numerators_on_one_basis(
    decision: DecisionFactory,
) -> None:
    ctx = _FakeToolContext()
    population = basis_block(f"spec_{'a' * 32}", narrow=False, active="measure_basis:gross")
    del population["resolved"]["scope_choices"]
    show_parts(
        ctx,
        basis_block(HEALTH, narrow=False, active="measure_basis:gross"),
        basis_block(TOTAL, narrow=False, active="measure_basis:net"),
        population,
    )

    def per_person(requirement_id: str, aid: str) -> QuotientRequirement:
        return QuotientRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            numerator=RequirementSide(input_id=aid),
            denominator=RequirementSide(input_id="population"),
        )

    refused = call_planner_tool(
        planner_tools()["propose_plan"],
        question="Did the US or the UK give more ODA per person in 2023?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            _us_dataset("us_oda", "US ODA", HEALTH),
            _us_dataset("uk_oda", "UK ODA", TOTAL),
            _us_dataset("population", "Population", population["spec_id"]),
            per_person("us_per_person", "us_oda"),
            per_person("uk_per_person", "uk_oda"),
            ComparisonRequirement(
                id=_COMPARE,
                decision_ids=["measure"],
                minuend=RequirementSide(input_id="us_per_person"),
                subtrahend=RequirementSide(input_id="uk_per_person"),
            ),
        ],
        tool_context=ctx,
    )

    assert refused["code"] == ProblemCode.BASES_UNALIGNED.value, refused
    assert refused["detail"]["realign"] == [
        {
            "spec_id": TOTAL,
            "option_ids": ["measure_basis:gross"],
            "requirement_id": "uk_oda",
            "step_id": _COMPARE,
        }
    ]


def _windowed(block: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    """The window the definition route 6 stores for its dataset requests."""
    scope = block["resolved"]["scope_choices"]
    for identity in (
        block["definition"]["identity"],
        scope["base"]["identity"],
        scope["compiled"]["identity"],
    ):
        identity["requested_window"] = {"kind": "range", "start_year": start, "end_year": end}
    return block


def _to_recipients(block: dict[str, Any], recipients: list[str]) -> dict[str, Any]:
    scope = block["resolved"]["scope_choices"]
    for identity in (scope["base"]["identity"], scope["compiled"]["identity"]):
        identity["entities"]["destination"] = recipients
    return block


def _inclusive_health(spec_id: str) -> dict[str, Any]:
    block = json.loads(json.dumps(us_2023_block("health_inclusive")))
    block["spec_id"] = spec_id
    return block


@pytest.mark.parametrize(
    ("bilateral", "inclusive", "years", "code"),
    [
        pytest.param(
            lambda b: b,
            lambda: _education_block("health_inclusive", spec_id=_EDUCATION_INCLUSIVE),
            (2023, 2023),
            Outcome.OK.value,
            id="disjoint-sectors",
        ),
        pytest.param(
            lambda b: _windowed(b, 2015, 2023),
            lambda: _windowed(_inclusive_health(_EDUCATION_INCLUSIVE), 2015, 2023),
            (2018, 2023),
            ProblemCode.INVALID_PLAN.value,
            id="disjoint-years",
        ),
        pytest.param(
            lambda b: _to_recipients(b, ["country/KEN"]),
            lambda: _to_recipients(_inclusive_health(_EDUCATION_INCLUSIVE), ["country/GHA"]),
            (2023, 2023),
            Outcome.OK.value,
            id="disjoint-recipients",
        ),
        pytest.param(
            lambda b: b,
            lambda: _inclusive_health(_EDUCATION_INCLUSIVE),
            (2023, 2023),
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="one-sector",
        ),
        pytest.param(
            lambda b: _windowed(b, 2015, 2018),
            lambda: _windowed(_inclusive_health(_EDUCATION_INCLUSIVE), 2020, 2023),
            (2023, 2023),
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="one-year-from-searches-over-other-years",
        ),
        pytest.param(
            lambda b: _to_recipients(b, ["country/KEN"]),
            lambda: _to_recipients(_inclusive_health(_EDUCATION_INCLUSIVE), ["africa"]),
            (2023, 2023),
            ProblemCode.OPERATION_UNSUPPORTED.value,
            id="a-region-holding-the-recipient",
        ),
    ],
)
def test_a_sum_accepting_a_provider_difference_counts_flows_twice_only_where_they_meet(
    decision: DecisionFactory,
    bilateral: Callable[[dict[str, Any]], dict[str, Any]],
    inclusive: Callable[[], dict[str, Any]],
    years: tuple[int, int],
    code: str,
) -> None:
    """The inclusive figure includes the bilateral flows only where the two share a donor, a sector,
    a recipient and a year, whatever years the search that found each pin covered. Figures over
    years apart are refused as a sum sharing no year.
    """
    ctx = _FakeToolContext()
    left = bilateral(json.loads(json.dumps(us_2023_block("health"))))
    right = inclusive()
    show_parts(ctx, left, right)
    read = [Period(start=year, end=year) for year in years]

    result = call_planner_tool(
        planner_tools()["propose_plan"],
        question="US bilateral health aid plus US inclusive aid in 2023?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        evidence_requirements=[
            _us_dataset(_PART, "US bilateral aid to health", left["spec_id"]).model_copy(
                update={"scope_options": _keeping_its_own(left), "period": read[0]}
            ),
            _us_dataset(
                "other_aid", "US aid with imputed multilateral", right["spec_id"]
            ).model_copy(update={"scope_options": _keeping_its_own(right), "period": read[1]}),
            SumOfRequirement(
                id=_SUM,
                decision_ids=["measure"],
                left=RequirementSide(input_id=_PART),
                right=RequirementSide(input_id="other_aid"),
            ),
        ],
        tool_context=ctx,
    )

    assert result.get("outcome") == code or result.get("code") == code, result
    if code == Outcome.OK.value:
        assert _pins(ctx) == [
            (_PART, held_copy_id(left, read[0])),
            ("other_aid", held_copy_id(right, read[1])),
        ]
    elif code == ProblemCode.OPERATION_UNSUPPORTED.value:
        assert result["detail"]["basis"]["step_id"] == _SUM
        assert load_plan(ctx.state) is None


_COUNTRIES = ("ghana", "kenya", "nigeria")


def _country_entities(*countries: str) -> list[Entity]:
    return [Entity(name=country.title(), role="debtor") for country in countries]


def _three_country_plan(
    decision: DecisionFactory, requirement: RequirementFactory, *, shared: bool = False
) -> tuple[_FakeToolContext, Callable[..., dict[str, object]]]:
    """Three asks, one for each of `_COUNTRIES`, each answered by its requirement or, when `shared`,
    all by one.
    """
    ctx = _FakeToolContext()
    ctx.state[ASKS_STATE_KEY] = [f"ODA to {country.title()}" for country in _COUNTRIES]
    propose = functools.partial(call_planner_tool, planner_tools()["propose_plan"])
    if shared:
        requirements = [requirement(id="all", entities=_country_entities(*_COUNTRIES))]
        outputs = ["all"] * len(_COUNTRIES)
    else:
        requirements = [
            requirement(id=country, entities=_country_entities(country)) for country in _COUNTRIES
        ]
        outputs = list(_COUNTRIES)
    first = propose(
        tool_context=ctx,
        question="q",
        answer_mode=AnswerMode.SERIES,
        decisions=drafts([decision()]),
        evidence_requirements=requirements,
        answered=[AskAnswer(ask=n, outputs=(output,)) for n, output in enumerate(outputs)],
    )
    assert first["outcome"] == Outcome.OK.value, first
    return ctx, propose


_NIGERIA_DECLINE = Decline(
    ask="ODA to Nigeria", code=UnsupportedOperation.UNSUPPORTED_ASK, ask_ref=2
)


@pytest.mark.parametrize(
    ("amendment", "removed_asks", "answers", "declines", "code"),
    [
        (True, [2], 2, False, None),
        (False, [2], 2, False, ProblemCode.INVALID_PLAN),
        (True, [3], 2, False, ProblemCode.INVALID_PLAN),
        (True, [2], 3, False, ProblemCode.INVALID_PLAN),
        (True, [2], 2, True, ProblemCode.INVALID_PLAN),
        (True, [], 2, False, ProblemCode.INVALID_PLAN),
        (True, [], 2, True, ProblemCode.DECLINE_UNEARNED),
        (False, [], 2, True, ProblemCode.DECLINE_UNEARNED),
    ],
    ids=[
        "users-amendment",
        "replan",
        "out-of-range",
        "answers-it",
        "declines-it",
        "leaves-it-out",
        "amendment-declines-it",
        "replan-declines-it",
    ],
)
def test_only_the_users_amendment_removes_an_ask_and_it_names_it(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    amendment: bool,
    removed_asks: list[int],
    answers: int,
    declines: bool,
    code: ProblemCode | None,
) -> None:
    """`removed_asks` is refused outside the user's amendment, for a number past the asks, and for
    an ask the patch also answers or declines. An unearned decline in the user's amendment is
    pointed at `removed_asks`.
    """
    ctx, propose = _three_country_plan(decision, requirement)
    ctx.state[AMENDMENT_ENTRY_STATE_KEY] = amendment
    answered = [
        AskAnswer(ask=n, outputs=(c if n < 2 else "kenya",))
        for n, c in enumerate(_COUNTRIES[:answers])
    ]

    amended = propose(
        tool_context=ctx,
        removed_evidence_requirements=["nigeria"],
        answered=answered,
        declined=[_NIGERIA_DECLINE] if declines else [],
        removed_asks=removed_asks,
        amends_version=1,
    )

    if code is None:
        assert amended["outcome"] == Outcome.OK.value, amended
        plan = load_plan(ctx.state)
        assert plan is not None
        assert plan.dropped_asks == (2,)
        assert [answer.ask for answer in plan.answered] == [0, 1]
        return
    assert amended["code"] == code.value, amended
    if code is ProblemCode.DECLINE_UNEARNED:
        assert ("`removed_asks`" in str(amended["message"])) is amendment


def test_a_planner_slip_in_the_users_amendment_is_not_read_as_a_removal(
    decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    """The patch replaces `nigeria` and leaves ask 2's answer on the removed requirement, with
    nothing naming ask 2 in `removed_asks`.
    """
    ctx, propose = _three_country_plan(decision, requirement)
    ctx.state[AMENDMENT_ENTRY_STATE_KEY] = True

    amended = propose(
        tool_context=ctx,
        evidence_requirements=[requirement(id="nigeria2", entities=_country_entities("nigeria"))],
        removed_evidence_requirements=["nigeria"],
        amends_version=1,
    )

    assert amended["code"] == ProblemCode.INVALID_PLAN.value, amended
    plan = load_plan(ctx.state)
    assert plan is not None
    assert (plan.version, plan.dropped_asks) == (1, ())


def test_an_amendment_removes_one_ask_of_a_shared_requirement(
    decision: DecisionFactory, requirement: RequirementFactory
) -> None:
    """The patch narrows the requirement, and the other two asks keep their answers."""
    ctx, propose = _three_country_plan(decision, requirement, shared=True)
    ctx.state[AMENDMENT_ENTRY_STATE_KEY] = True

    amended = propose(
        tool_context=ctx,
        evidence_requirements=[requirement(id="all", entities=_country_entities("ghana", "kenya"))],
        removed_asks=[2],
        amends_version=1,
    )

    assert amended["outcome"] == Outcome.OK.value, amended
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.dropped_asks == (2,)
    assert [(answer.ask, answer.outputs) for answer in plan.answered] == [
        (0, ("all",)),
        (1, ("all",)),
    ]


@pytest.mark.parametrize(
    ("amendment", "accounts", "code", "dropped"),
    [
        (False, "answers", ProblemCode.INVALID_PLAN, (2,)),
        (False, "declines", ProblemCode.INVALID_PLAN, (2,)),
        (False, "leaves", None, (2,)),
        (False, "names", ProblemCode.INVALID_PLAN, (2,)),
        (True, "answers", None, ()),
    ],
    ids=[
        "replan-answers",
        "replan-declines",
        "replan-leaves-it",
        "replan-names-it",
        "users-amendment-answers",
    ],
)
def test_a_dropped_ask_comes_back_only_by_the_users_amendment(
    decision: DecisionFactory,
    requirement: RequirementFactory,
    amendment: bool,
    accounts: str,
    code: ProblemCode | None,
    dropped: tuple[int, ...],
) -> None:
    """A replan that leaves the ask out keeps the drop, and one naming it in `removed_asks` is told
    to leave it out.
    """
    ctx, propose = _three_country_plan(decision, requirement)
    ctx.state[AMENDMENT_ENTRY_STATE_KEY] = True
    first = propose(
        tool_context=ctx,
        removed_evidence_requirements=["nigeria"],
        removed_asks=[2],
        amends_version=1,
    )
    assert first["outcome"] == Outcome.OK.value, first
    ctx.state[AMENDMENT_ENTRY_STATE_KEY] = amendment
    nigeria = requirement(id="nigeria", entities=_country_entities("nigeria"))
    patch: dict[str, Any] = {
        "answers": {
            "evidence_requirements": [nigeria],
            "answered": [AskAnswer(ask=2, outputs=("nigeria",))],
        },
        "declines": {"declined": [_NIGERIA_DECLINE]},
        "leaves": {"evidence_requirements": [nigeria]},
        "names": {"evidence_requirements": [nigeria], "removed_asks": [2]},
    }[accounts]

    again = propose(tool_context=ctx, amends_version=2, **patch)

    if code is None:
        assert again["outcome"] == Outcome.OK.value, again
    else:
        assert again["code"] == code.value, again
    if accounts == "names":
        assert "stays removed with nothing naming it" in str(again["message"])
    plan = load_plan(ctx.state)
    assert plan is not None
    assert plan.dropped_asks == dropped


@pytest.mark.usefixtures("aid_on_record")
@pytest.mark.parametrize(
    ("pin", "refused", "code", "detail"),
    [
        (SPEC, (), None, None),
        (SPEC, (SPEC,), None, {"spec_id": SPEC}),
        (SPEC, (SPEC,), "open_role_unavailable", {"spec_id": SPEC}),
        (SPEC, (SPEC,), "upstream_version_changed", None),
        (_AID_SPEC, (), None, None),
        (
            _AID_SPEC,
            (_AID_COPY_SPEC,),
            None,
            {"spec_id": _AID_SPEC, "retrieved": _AID_COPY_SPEC},
        ),
        (_AID_SPEC, (_AID_COPY_SPEC,), "definition_not_held", None),
    ],
    ids=[
        "shown",
        "executor-refused",
        "refused-for-good",
        "refreshed",
        "windowed",
        "windowed-copy-refused",
        "windowed-copy-re-registered",
    ],
)
def test_a_carried_pin_the_executor_refused_is_refused(
    decision: DecisionFactory,
    requirements: RequirementPair,
    pin: str,
    refused: tuple[str, ...],
    code: str | None,
    detail: dict[str, str] | None,
) -> None:
    """The refusal stands though a search settled on the `spec_id` after it, and a refused windowed
    copy counts too. A code that a refreshed or re-registered definition recovers from does not
    refuse the pin.
    """
    tools = planner_tools()
    ctx = _FakeToolContext()
    dataset, derived = requirements
    pinned = dataset.model_copy(
        update={"source_spec_id": pin, "period": Period(start=2020, end=2024)}
    )
    first = _propose(
        tools, ctx, decision(fixes=DecisionFixes(source_spec_id=pin)), [pinned, derived]
    )
    assert first["outcome"] == Outcome.OK.value, first
    _refuse_then_search(ctx, refused, code)

    replan = _propose(
        tools,
        ctx,
        decision(rationale="Reconsidered.", fixes=DecisionFixes(source_spec_id=pin)),
        (),
    )

    if detail is not None:
        assert replan["code"] == ProblemCode.SOURCE_REFUSED.value, replan
        assert replan["detail"] == {"requirement_id": dataset.id, **detail}
    else:
        assert replan["outcome"] == Outcome.OK.value, replan
