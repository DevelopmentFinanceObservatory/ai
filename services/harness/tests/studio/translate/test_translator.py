"""Unit tests for `harness.studio.translate.translator`'s pure helpers.

The `_interrupt_frames` tests below drive the translator's pause branches
directly with a `Paused` event built from a plain payload, since those
branches' own logic (which shape's `candidates` to read, which option to
mark `recommended`) needs no turn to exercise.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import ssl
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import aiohttp
import anyio
import asyncpg
import httpx2
import pytest
from aiohttp.client_reqrep import ConnectionKey
from common.reading.held_note import NO_PROJECTIONS_NOTE
from google.auth import exceptions as google_auth_errors
from google.genai import errors as genai_errors
from google.genai import types
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.host.decision_pick import decision_pick
from harness.agents.host.events import PlannerStarted, SeedWritten, StepProgress, StepSettled
from harness.agents.host.switch_outcome import offered_slots
from harness.agents.orchestrator.run import ModelResponded, TextDelta, ToolsAnswered
from harness.agents.planner.entry_ends import PlannerAdapterError
from harness.agents.planner.prompt.declaration import NOT_RUN, PLAN_NAME
from harness.agents.planner.pydantic_run import PlannerAnswers, PlannerResponse
from harness.agents.planner.session import PLANNER_ASK_PAUSE, session_steps
from harness.agents.planner.submit.chain import scope_choice_decisions
from harness.agents.planner.submit.pins import COMBINATION_OPTIONS
from harness.cards.frames.provenance import CardLineage, ProvenanceInput
from harness.cards.plan_card.display import decision_choice_id, decision_option_id
from harness.cards.plan_card.sentence_tables import (
    DECLINE_REASONS,
    DROPPED_REASON,
    decline_reason,
)
from harness.cards.plan_card.sentences import failure_sentence
from harness.cards.records.plan import PlanRecord
from harness.graph.nodes.planning import planner_ask_pause
from harness.graph.seeds import SEED_STEP_TOOL
from harness.pipeline.contracts import HarnessCode, ResolverError
from harness.pipeline.execution.entry import RunAbandonedError
from harness.pipeline.execution.ledger import InMemoryRunLedger
from harness.pipeline.execution.records import current_step_id
from harness.pipeline.prices import prices_slot, unit_slot
from harness.pipeline.results import ProblemCode
from harness.pipeline.surface.arguments import step_verb
from harness.pipeline.surface.context import current_conversation_id, current_conversation_key
from harness.pipeline.surface.tool_surface import (
    ProgressCallback,
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
)
from harness.pipeline.translation.discovery.deadline import NoTimeLeftError
from harness.pipeline.translation.referral import (
    ENTITY_CHOICE_REPAIR,
    REFERRAL_STATE_KEY,
    Referral,
    ReferralKind,
)
from harness.plan.model.decisions import (
    Decision,
    DecisionFixes,
    DecisionScope,
    ResolvedBy,
    ScopeOptionState,
)
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.requirements import (
    DatasetRequirement,
    Entity,
    RequirementSide,
    ShareOfRequirement,
    Unit,
    UnsupportedOperation,
    WholeOf,
)
from harness.plan.search.answer import spec_block_view
from harness.plan.state.plan_slots import DECLINE_REASONS_STATE_KEY, PLAN_STATE_KEY, PinSource
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    EntityCandidate,
    EntityKey,
)
from harness.plan.texts import ASK_USER_NAME
from harness.studio.answers import _chip_label
from harness.studio.clients.summaries import _held_periods
from harness.studio.routes.reads import _closed_turn
from harness.studio.runner import _close_work
from harness.studio.translate import closing as closing_module
from harness.studio.translate import details
from harness.studio.translate import translator as studio_translate_module
from harness.studio.translate.details import (
    MODEL_SWITCH_LABEL,
    MODEL_SWITCH_NOTE,
    choice_members,
    plan_approved,
)
from harness.studio.translate.fatal import _timeout_refusal, stream_fatal
from harness.studio.translate.questions import plan_from_payload, planner_question
from harness.studio.translate.recording import (
    ExecutorRecord,
    RecordingExecutor,
    RecordingSurface,
    _Records,
)
from harness.studio.translate.translator import EventRecords, Translator
from harness.turn.budget import ModelSwitched
from harness.turn.conversation.state import (
    ConversationState,
    land_component,
    next_manifest,
    remove_cards,
)
from harness.turn.conversation.store import serialize
from harness.turn.conversation.store.store import StudioStore
from harness.turn.events import NodeDone, Paused, TurnFailed, pause_state
from harness.turn.segment import wire_id
from harness.turn.slots.frames import PlanStepRef
from harness.turn.slots.keys import ORCHESTRATOR_SPECS_KEY
from harness.turn.slots.units import save_card_unit_offers
from harness.turn.store import AgentRecord
from harness.wire.cards import CompositionActor, CompositionManifest
from harness.wire.frames import (
    MessageComplete,
    MessageDelta,
    PlanAction,
    PlanApproved,
    PlanAsk,
    PlanDecision,
    PlanDecisionOption,
    PlanProposed,
    PlanStep,
    StepStatus,
    SuggestionItem,
    Suggestions,
    component_created,
)
from harness.wire.units import ApplyChoice, UnitChoice, UnitCurrency, UnitOffer, UnitPrices
from mcp import MCPError
from mcp.types import CONNECTION_CLOSED, INTERNAL_ERROR
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_ai.exceptions import ModelHTTPError
from sqlalchemy import exc as sa_exc
from sqlalchemy.dialects.postgresql.asyncpg import AsyncAdapt_asyncpg_dbapi
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.data_mcp_definitions import described_part
from testkit.harness.scripted import SCRIPTED_SPEC, ScriptedSurface
from testkit.harness.scripted_genai import (
    Reply,
    Request,
    ScriptedGenai,
    call_part,
    reply,
    text_part,
)
from testkit.harness.scripted_genai import held as held_until
from testkit.harness.scripted_plan import scripted_plan
from testkit.harness.scripted_tools import plan_call, scripted_orchestrator
from testkit.harness.translating import Relay, translated
from testkit.harness.turn_driver import TurnDriver, scripted_models, unconnected_store

from ...support.agents.planner_host import PlannerHarness, planner_answers, served_planner
from ...support.cards.plan_display import (
    donor_rank_plan,
    fixing_measure,
    recorded_payload,
    recorded_plan,
)
from ...support.cards.turn_records import (
    EXAMPLE_LINE,
    example_part,
    fetched_part,
    switchable_scope,
)
from ...support.graph.graph_turns import opening_graph
from ...support.graph.plan_path import (
    describes,
)
from ...support.graph.plan_turns import approve_answer, plan_nodes
from ...support.pipeline.version_results import version_facts, version_result
from ...support.resolved_revision import resolved_revision
from ...support.studio.failure_text import classed_sentence, is_user_sentence

# The recorders these tests drive run with no Studio work around them (`in_a_segment`).
pytestmark = pytest.mark.usefixtures("in_a_segment")


async def _dummy_executor(*, tool: str, args: dict[str, object]) -> dict[str, object]:
    del tool, args
    return {"outcome": "ok"}


def _translator() -> Translator:
    return Translator(
        conversation=ConversationState(conversation_id="c1"),
        recorder=RecordingExecutor(_dummy_executor, store=unconnected_store()),
    )


def _pause(
    kind: str,
    payload: dict[str, Any],
    *,
    message: str = "",
    state: Mapping[str, Any] = MappingProxyType({}),
) -> Paused:
    """The turn's pause of `kind` on `payload`, under a wire id of its own,
    committed with `state`."""
    return Paused(
        kind=kind,
        interrupt_id=wire_id("int"),
        round=1,
        payload=payload,
        message=message,
        state=state,
    )


def _card(payload: dict[str, Any], *, state: Mapping[str, Any] = MappingProxyType({})) -> Paused:
    """The `approve` node's pause offering the plan card `payload`, committed with `state`."""
    return _pause("approve", payload, state=state)


async def _stored_conversation(engine: AsyncEngine) -> tuple[StudioStore, ConversationState]:
    """A store on `engine` holding conversation `c1` as the current one, with
    a segment claimed: the store a landing card is written through, fenced
    on that segment."""
    store = StudioStore(engine)
    conversation = await store.create("principal", "c1")
    store.claim_segment("principal", "c1")
    await store.save("principal", "c1")
    current_conversation_key.set(("principal", "c1"))
    return store, conversation


def _on_canvas(conversation: ConversationState, change: Any) -> Any:
    """A canvas write running `change` on `conversation`, as the turn's
    landings and removals run inside `StudioStore.change_canvas`."""

    def mutate(manifest: CompositionManifest | None, _components: object) -> CompositionManifest:
        change()
        return conversation.composition

    return mutate


_OVER_CEILING_MESSAGE = (
    "Over the coverage ceiling: member_cardinality is 480 for "
    "spec_ed5b608a610cdc5a4bc703cf7d1bc2d0, over the 400 ceiling. This spec_id's definition "
    "has more member series than one request can serve. scope.entities and scope.window do "
    "not change that."
)


@pytest.mark.parametrize(
    "refusal",
    [
        {"code": "unsupported_component_type", "message": "no such component"},
        {"code": "internal_error", "message": "Internal error"},
        {
            "code": "over_ceiling",
            "retry_mode": "correct_and_retry",
            "fix": {"ceiling_kind": "member_cardinality"},
            "message": _OVER_CEILING_MESSAGE,
        },
        # A code no table names, with a message far past any cap.
        {"code": "refused", "retry_mode": "do_not_retry", "message": "word " * 200},
        {"code": "facet_not_available", "fix": {"issues": [{"axis": "gender"}]}},
    ],
    ids=["short", "trace-id", "member-cardinality", "long-message", "structured-fix"],
)
async def test_a_failed_step_states_the_sentence_of_its_code_and_nothing_of_its_refusal(
    refusal: dict[str, Any],
) -> None:
    """A refusal's message, fix and trace id are written for a model or an
    operator. The failed line states the sentence its code has."""
    current_conversation_id.set("c1")
    translator = _translator()
    translator._recorder.record_step(
        tool="get_data",
        args={},
        result={"outcome": "refusal", "refusal": refusal},
        step_id="debt",
    )

    (frame,) = await translator._drain_recorder()

    assert frame.status is StepStatus.FAILED
    assert frame.detail == failure_sentence(
        refusal["code"], refusal.get("retry_mode"), refusal.get("fix")
    )
    assert is_user_sentence(frame.detail)
    assert refusal.get("message", "gender").strip() not in frame.detail
    assert "41d94ed2" not in frame.detail


async def test_two_codes_of_different_classes_read_differently_on_a_failed_step() -> None:
    current_conversation_id.set("c1")
    translator = _translator()
    for step_id, code in (("debt", "over_ceiling"), ("pop", "internal_error")):
        translator._recorder.record_step(
            tool="get_data",
            args={},
            result={"outcome": "refusal", "refusal": {"code": code, "message": "m"}},
            step_id=step_id,
        )

    first, second = await translator._drain_recorder()

    assert first.detail != second.detail


def test_a_planner_ask_marks_the_recommended_option_and_carries_its_rationale() -> None:
    # The planner's ask carries its call's own arguments as its
    # `RequestInput`'s `payload`: `candidates`, `recommended_spec_id` and
    # `rationale` are the question directly.
    args = {
        "message": "Which source did you mean?",
        "candidates": [
            {"spec_id": "spec_a", "label": "reading A"},
            {"spec_id": "spec_b", "label": "reading B"},
        ],
        "recommended_spec_id": "spec_b",
        "rationale": "broader coverage of the requested years",
    }

    (frame,) = _translator()._interrupt_frames(_pause("planner_ask", args))

    assert frame.event == "elicitation.request"
    assert frame.skippable is True
    (question,) = frame.questions
    assert (question.id, question.question) == ("q1", "Which source did you mean?")
    assert [(o.id, o.recommended) for o in question.options] == [
        ("spec_a", False),
        ("spec_b", True),
    ]
    assert question.rationale == "broader coverage of the requested years"
    assert (question.allow_free_text, question.skippable) == (True, False)


def test_a_fixed_options_ask_offers_its_options_and_takes_no_free_text() -> None:
    # The planner's ask whether to add two datasets carries the refusal's `options`;
    # the user's pick of one comes back as its id, and the question takes no free text.
    fixed = COMBINATION_OPTIONS
    args = {"message": "Add them?", "options": [dict(option) for option in fixed]}

    (frame,) = _translator()._interrupt_frames(_pause("planner_ask", args))

    (question,) = frame.questions
    assert [(o.id, o.label) for o in question.options] == [
        (option["id"], option["label"]) for option in fixed
    ]
    assert question.allow_free_text is False
    assert frame.skippable is True


def _asked(number: int) -> dict[str, object]:
    """The `ask` node's payload entry for its `number`th question."""
    return {
        "id": f"q{number}",
        "question": f"Question {number}?",
        "candidates": [
            {"spec_id": f"spec_{number}", "label": f"reading {number}"},
            {"spec_id": "o2", "label": "something else"},
        ],
    }


@pytest.mark.parametrize(
    ("count", "pause_skippable", "question_skippable"),
    [
        pytest.param(1, True, False, id="one-question-dismissed-as-a-whole"),
        pytest.param(2, False, True, id="several-questions-each-left-to-the-agent"),
    ],
)
def test_an_agent_ask_puts_each_question_with_its_own_options(
    count: int, pause_skippable: bool, question_skippable: bool
) -> None:
    # The `ask` node raises a `RequestInput` whose `payload` carries the
    # agent's questions, each with its options as `candidates`, and nothing
    # about a recommendation.
    asked = [_asked(number) for number in range(1, count + 1)]
    translator = _translator()

    (frame,) = translator._interrupt_frames(
        _pause("ask", {"questions": asked}, message="Question 1?")
    )

    assert frame.skippable is pause_skippable
    assert [
        (q.id, q.question, [(o.id, o.label, o.recommended) for o in q.options or ()])
        for q in frame.questions
    ] == [
        (
            entry["id"],
            entry["question"],
            [(c["spec_id"], c["label"], False) for c in entry["candidates"]],
        )
        for entry in asked
    ]
    assert {(q.allow_free_text, q.skippable, q.rationale) for q in frame.questions} == {
        (True, question_skippable, None)
    }
    pending = translator._conversation.pending[frame.interrupt_id]
    assert pending.skippable is pause_skippable
    assert [(q.id, q.options, q.skippable) for q in pending.questions] == [
        (q.id, {o.id: o.label for o in q.options or ()}, q.skippable) for q in frame.questions
    ]


def _plan_payload(**extra: object) -> dict[str, object]:
    """The planner node's `"ok"`-routed payload shape (`harness.graph`'s
    `planner` node), built from `testkit.harness.scripted_plan.scripted_plan`."""
    plan = scripted_plan("kenya life expectancy", spec_id=None)
    return {
        **plan.model_dump(mode="json"),
        "summary": "Kenya life expectancy, 1960-2023.",
        "revision": plan_revision(plan),
        **extra,
    }


def test_a_plan_proposed_ask_without_asks_leaves_them_unset() -> None:
    args = {"payload": _plan_payload()}

    (frame,) = _translator()._interrupt_frames(_card(args["payload"]))

    assert frame.asks is None


_LINE = "Your words name grant equivalents, and no figure in this plan is counted that way."

# What settled a scope choice, as a `/v2` part's active option states it.
_SETTLED_BY = {"explicit": "asked", "carried": "carried", "default": "assumed"}


def _scope_part(dataset_id: str, scope: Mapping[str, Any]) -> dict[str, Any]:
    """The `/v2` part describing `dataset_id`, listing `scope`'s choices as its scope
    alternatives: each option with its availability's code as `reason`, its detail as
    `params` and a partial option's `years`, the active one `settled_by` what settled
    the choice."""
    part = described_part(dataset_id, "US health aid to Africa")
    part["alternatives"] = [
        {
            "relation": "scope",
            "axis": choice["axis"],
            "id": option["option_id"],
            "label": option["label"],
            "active": option["option_id"] == choice["active"],
            "available": option["availability"]["status"] != "unavailable",
        }
        | (
            {"settled_by": _SETTLED_BY[choice["provenance"]]}
            if option["option_id"] == choice["active"]
            else {}
        )
        | ({"reason": code} if (code := option["availability"].get("code")) else {})
        | {"params": dict(option["availability"].get("detail") or {})}
        | (
            {"years": option["availability"]["years"]}
            if option["availability"]["status"] == "partial"
            else {}
        )
        for choice in scope["choices"]
        for option in choice["options"]
    ]
    return part


@pytest.mark.parametrize(
    ("rationale", "line", "reason"),
    [
        pytest.param(None, False, "", id="search-default"),
        pytest.param(
            "Counted this way by default.",
            False,
            "Counted this way by default.",
            id="other-default-reason",
        ),
        pytest.param(_LINE, True, _LINE, id="scope-line"),
    ],
)
def test_a_scope_decision_on_the_card_carries_its_choice_and_every_option(
    rationale: str | None, line: bool, reason: str
) -> None:
    """US health aid to Africa: each scope choice with another option to
    switch to is a card row naming the choice, its active option and every
    option, with why one out of reach is; a planner decision carries none. A row
    Search's default settled leaves off a reason saying only that Search's default
    holds; any other reason, the card's line where the user's words and its option
    part among them (`DecisionScope.line`), shows."""
    plan = scripted_plan("kenya life expectancy", spec_id=None)
    dataset = next(r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement))
    pin = "spec_" + "e" * 32
    scope = switchable_scope()
    grant = scope["choices"][2]["options"][2]
    grant["availability"] = {
        "status": "partial",
        "years": [[2011, 2024]],
        "code": "imputed_coverage",
        "detail": {},
    }
    answer = _scope_part(pin, scope)
    scoped = scope_choice_decisions({pin: PinSource(answer=answer, settled=True)})[pin]
    if rationale is not None:
        basis_row = scoped[2]
        assert basis_row.scope is not None
        scoped = (
            *scoped[:2],
            basis_row.model_copy(
                update={
                    "rationale": rationale,
                    "scope": basis_row.scope.model_copy(update={"line": line}),
                }
            ),
        )
    cited = dataset.model_copy(
        update={
            "decision_ids": (*dataset.decision_ids, *(d.slot for d in scoped)),
            "source_spec_id": pin,
        }
    )
    plan = Plan.model_validate(
        {
            **plan.model_dump(),
            "decisions": [*plan.decisions, *scoped],
            "evidence_requirements": [
                cited if r.id == dataset.id else r for r in plan.evidence_requirements
            ],
        }
    )
    payload = {**plan.model_dump(mode="json"), "revision": plan_revision(plan)}
    translator = _translator()

    (frame,) = translator._interrupt_frames(_card(payload))

    rows = {row.id: row for row in frame.decisions}
    planners = [rows[d.slot] for d in plan.decisions if d.scope is None and d.slot in rows]
    assert planners
    assert all(row.choice_id is row.options is row.active_option_id is None for row in planners)
    sector, region, basis = (rows[d.slot] for d in scoped)
    # The row's id is the requirement pinning the source and the axis, which
    # a switch keeps.
    assert (sector.choice_id, sector.active_option_id, sector.chosen, sector.resolved_by) == (
        f"{dataset.id}:sector",
        "sector:120",
        "health (CRS 120)",
        "user",
    )
    assert sector.reason == "Counted as health (CRS 120)."
    assert (region.active_option_id, region.resolved_by) == ("region:members_only", "user")
    assert basis.options == [
        PlanDecisionOption(
            option_id="measure_basis:gross",
            label="gross disbursements, current USD",
            status="available",
        ),
        PlanDecisionOption(
            option_id="measure_basis:net",
            label="net disbursements",
            status="unavailable",
            reason="it conflicts with another choice",
        ),
        PlanDecisionOption(
            option_id="measure_basis:grant_equivalent",
            label="grant equivalents",
            status="partial",
            reason="imputed multilateral aid covers only some years",
            years=[(2011, 2024)],
        ),
    ]
    # A reason saying only that Search's default holds is left off the card.
    assert (basis.reason, basis.resolved_by) == (reason, "default")
    assert frame.actions == ["approve", "amend", "reject", "switch"]
    assert frame.moved is None
    # What a switch on this card may name: every shown choice, with its
    # active option and each option's status.
    choices = translator._conversation.pending[frame.interrupt_id].choices
    assert set(choices) == {sector.choice_id, region.choice_id, basis.choice_id}
    assert choices[basis.choice_id].active == "measure_basis:gross"
    assert {k: o.status for k, o in choices[basis.choice_id].options.items()} == {
        "measure_basis:gross": "available",
        "measure_basis:net": "unavailable",
        "measure_basis:grant_equivalent": "partial",
    }


def test_a_planner_decision_the_server_cannot_restate_is_a_row_with_no_switch() -> None:
    """Kenya life expectancy with its measure decision fixing the measure, on a plan
    stored with no program: the server cannot restate a pick of it
    (`harness.agents.host.switch_outcome.picked_revision`), and no redraft holds it, so the row
    shows the decision with no switch, as a rationale-only decision does."""
    plan = fixing_measure(scripted_plan("kenya life expectancy", spec_id=None))
    (measure,) = plan.decisions
    rationale = Decision(
        slot="rounding",
        description="How figures are rounded.",
        options=("one decimal", "whole years"),
        chosen="one decimal",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="Life expectancy is reported to one decimal.",
    )
    dataset = next(r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement))
    cited = dataset.model_copy(update={"decision_ids": (*dataset.decision_ids, "rounding")})
    plan = Plan.model_validate(
        {
            **plan.model_dump(),
            "decisions": [measure.model_copy(update={"chosen": measure.options[1]}), rationale],
            "evidence_requirements": [
                cited if r.id == dataset.id else r for r in plan.evidence_requirements
            ],
        }
    )
    payload = {**plan.model_dump(mode="json"), "revision": plan_revision(plan)}
    translator = _translator()

    (frame,) = translator._interrupt_frames(_card(payload))

    rows = {row.id: row for row in frame.decisions}
    switched, plain = rows["measure"], rows["rounding"]
    assert switched.chosen == "healthy life expectancy"
    assert switched.choice_id is switched.options is switched.active_option_id is None
    assert plain.choice_id is plain.options is plain.active_option_id is None
    assert PlanAction.SWITCH not in frame.actions
    assert translator._conversation.pending[frame.interrupt_id].choices == {}


def test_the_row_stating_how_a_pin_is_counted_is_a_row_the_card_can_switch() -> None:
    """The row admission wrote for total ODA to Kenya in the planner entry
    eval's recorded run, gross beside net disbursements, on a plan whose
    dataset pins that source. The card gives it the id
    `"<requirement id>:count"`, each count as an available option by its
    label's id, the chosen one active, and a switch may name it."""
    recorded = json.loads(
        (
            Path(__file__).parents[2] / "fixtures/recorded_plans/aggregate-total-oda-kenya.json"
        ).read_text()
    )
    (counted,) = [
        Decision.model_validate(d)
        for d in recorded["plan"]["decisions"]
        if d["slot"].startswith("source_")
    ]
    assert counted.fixes is not None
    plan = scripted_plan("kenya life expectancy", spec_id=None)
    dataset = next(r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement))
    cited = dataset.model_copy(
        update={
            "decision_ids": (*dataset.decision_ids, counted.slot),
            "source_spec_id": counted.fixes.source_spec_id,
        }
    )
    plan = Plan.model_validate(
        {
            **plan.model_dump(),
            "decisions": [*plan.decisions, counted],
            "evidence_requirements": [
                cited if r.id == dataset.id else r for r in plan.evidence_requirements
            ],
        }
    )
    payload = {**plan.model_dump(mode="json"), "revision": plan_revision(plan)}
    translator = _translator()

    (frame,) = translator._interrupt_frames(_card(payload))

    row = {row.id: row for row in frame.decisions}[counted.slot]
    gross, net = (decision_option_id(label) for label in counted.options)
    assert (row.choice_id, row.active_option_id, row.kind) == (
        f"{dataset.id}:count",
        gross,
        "count",
    )
    assert row.options == [
        PlanDecisionOption(option_id=gross, label="gross disbursements", status="available"),
        PlanDecisionOption(option_id=net, label="net disbursements", status="available"),
    ]
    assert PlanAction.SWITCH in frame.actions
    choices = translator._conversation.pending[frame.interrupt_id].choices
    assert choices[f"{dataset.id}:count"].active == gross


@pytest.mark.parametrize(
    ("fixes", "scope", "kind"),
    [
        (DecisionFixes(window_start=2010), None, "window"),
        (DecisionFixes(entities=(Entity(name="Kenya", role="destination"),)), None, "places"),
        (
            DecisionFixes(),
            DecisionScope(
                choice_id="spec_x:sector",
                axis="sector",
                options=(
                    ScopeOptionState(option_id="sector:120", status="available"),
                    ScopeOptionState(option_id="sector:130", status="available"),
                ),
            ),
            "sector",
        ),
        (DecisionFixes(measure="gross"), None, None),
    ],
    ids=["years", "places", "scope-axis", "other"],
)
def test_a_plan_decision_says_what_it_settles(
    fixes: DecisionFixes, scope: DecisionScope | None, kind: str | None
) -> None:
    decision = Decision(
        slot="d_x",
        description="A choice.",
        options=("a", "b"),
        chosen="a",
        resolved_by=ResolvedBy.USER,
        rationale="The user chose it.",
        fixes=fixes,
        scope=scope,
    )
    plan = scripted_plan("kenya life expectancy", spec_id=None)

    assert details.decision_kind(decision, plan, {}) == kind


def _pricing_part(plan: Plan) -> Plan:
    """`plan` (the scripted Kenya life expectancy plan) as one stating the user's
    current prices for its part in place of its measure decision: a row the card
    offers to switch on a stored plan with no program
    (`harness.agents.host.switch_outcome`)."""
    dataset = next(r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement))
    slot = f"user_prices_{dataset.source_spec_id or SCRIPTED_SPEC}"
    prices = Decision(
        slot=slot,
        description="Which prices the part reads in.",
        options=(CURRENT_PRICES, CONSTANT_PRICES),
        chosen=CURRENT_PRICES,
        resolved_by=ResolvedBy.USER,
        rationale="The user chose them.",
        fixes=DecisionFixes(prices="current"),
    )
    return Plan.model_validate(
        {
            **plan.model_dump(),
            "decisions": [prices],
            "evidence_requirements": [
                r.model_copy(
                    update={"decision_ids": (slot,), "unit": Unit(currency="USD", prices="current")}
                )
                if r.id == dataset.id
                else r.model_copy(update={"decision_ids": ()})
                for r in plan.evidence_requirements
            ],
        }
    )


def test_a_planner_decision_option_keeps_its_id_when_a_replan_reorders_the_options() -> None:
    """The card's cross-revision marks compare option ids: a replan listing
    the measure decision's options in the other order gives each label the
    id it had."""
    plan = _pricing_part(scripted_plan("kenya life expectancy", spec_id=None))
    (measure,) = plan.decisions
    reordered = Plan.model_validate(
        {
            **plan.model_dump(),
            "decisions": [measure.model_copy(update={"options": measure.options[::-1]})],
        }
    )

    def labels_by_id(shown: Plan) -> dict[str, str]:
        payload = {**shown.model_dump(mode="json"), "revision": plan_revision(shown)}
        (frame,) = _translator()._interrupt_frames(_card(payload))
        (row,) = frame.decisions
        return {option.option_id: option.label for option in row.options or ()}

    assert labels_by_id(reordered) == labels_by_id(plan)
    assert len(labels_by_id(plan)) == len(measure.options)


def test_a_rank_decision_on_among_is_a_row_with_no_switch(
    decision: Callable[..., Decision],
) -> None:
    """A rank decision the planner wrote as `among`'s values ("population",
    "named") on a stored plan with no program: the server cannot restate a
    pick of `among` (`harness.agents.host.switch_outcome.picked_revision`), and no redraft holds
    it, so the card shows the row with no switch, and the approval node sends no pick
    of it."""
    plan = donor_rank_plan(decision)
    payload = {**plan.model_dump(mode="json"), "revision": plan_revision(plan)}

    (frame,) = _translator()._interrupt_frames(_card(payload))

    (row,) = frame.decisions
    assert row.choice_id is row.options is row.active_option_id is None
    assert PlanAction.SWITCH not in frame.actions
    assert (
        decision_pick(
            plan,
            choice_id="decision/measure",
            option_id=decision_option_id("named"),
            to_origin={},
            alignments={},
            offered=offered_slots({}, plan),
        )
        is None
    )


def test_a_plan_a_switch_offers_says_what_else_moved_and_a_plain_plan_offers_no_switch() -> None:
    plan = scripted_plan("kenya life expectancy", spec_id=None)
    moved = {
        "choice_id": "spec_" + "e" * 32 + ":region",
        "from_label": "Africa incl. regional buckets",
        "to_label": "Africa's countries only",
        "reason": "Regional buckets apply only to a summed region.",
    }
    payload = {**plan.model_dump(mode="json"), "revision": plan_revision(plan), "moved": [moved]}
    translator = _translator()

    (frame,) = translator._interrupt_frames(_card(payload))

    assert frame.moved is not None
    assert [entry.model_dump() for entry in frame.moved] == [moved]
    assert frame.actions == ["approve", "amend", "reject"]
    assert translator._conversation.pending[frame.interrupt_id].choices == {}


def test_a_plan_offered_again_after_a_failed_switch_names_the_option_and_why() -> None:
    """The `switch` node's payload for a switch that did not apply: the card
    carries `switch_failed` so the site shows the note on the row the user
    switched, and no chat message repeats it."""
    plan = scripted_plan("kenya life expectancy", spec_id=None)
    note = (
        "Official development assistance would then count different providers' spending "
        "from health aid."
    )
    failed = {
        "choice_id": "spec_" + "e" * 32 + ":flow_scope",
        "option_id": "flow_scope:inclusive",
        "code": "operation_unsupported",
        "reason": note,
        "retryable": False,
    }
    payload = {
        **plan.model_dump(mode="json"),
        "revision": plan_revision(plan),
        "switch_failed": failed,
    }

    (frame,) = _translator()._interrupt_frames(_card(payload))

    assert frame.switch_failed is not None
    assert frame.switch_failed.model_dump() == failed
    assert frame.version == plan.version


def test_a_plan_card_states_the_decisions_that_qualify_its_answer_as_caveats() -> None:
    """Each decision the plan marks as a caveat (`Decision.caveat`) gives its
    reason on the card, before Approve, in plan order and once each; any
    other decision gives none."""
    plan = scripted_plan("kenya life expectancy", spec_id=None)
    differ = "The question asks for the inputs as their datasets count them."
    whole = "Denominator: the total over every sector from the CRS, the same dataset."

    def noted(slot: str, rationale: str, caveat: str | None) -> Decision:
        return Decision.model_validate(
            {
                "slot": slot,
                "description": "d",
                "options": ["a", "b"],
                "chosen": "a",
                "resolved_by": "planner_default",
                "rationale": rationale,
                "caveat": caveat,
            }
        )

    added = [
        noted("inputs_differ", differ, "providers_differ"),
        noted("other", "Not a caveat.", None),
        noted("whole", whole, "derived_whole"),
        # A second calculation stating the same sentence adds nothing.
        noted("inputs_differ_again", differ, "providers_differ"),
    ]
    dataset = next(r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement))
    cited = dataset.model_copy(
        update={"decision_ids": (*dataset.decision_ids, *(d.slot for d in added))}
    )
    plan = Plan.model_validate(
        {
            **plan.model_dump(),
            "decisions": [*plan.decisions, *added],
            "evidence_requirements": [
                cited if r.id == dataset.id else r for r in plan.evidence_requirements
            ],
        }
    )
    payload = {**plan.model_dump(mode="json"), "revision": plan_revision(plan)}
    translator = _translator()

    (frame,) = translator._interrupt_frames(_card(payload))

    assert frame.caveats == [differ, whole]


def _us_health_share(**updates: Any) -> Plan:
    """The recorded US health share of US ODA in 2023 (`_recorded_plan`), each
    field of `updates` set on it."""
    plan = recorded_plan("long")
    return Plan.model_validate({**plan.model_dump(), **updates})


def _card_of(plan: Plan) -> PlanProposed:
    (frame,) = _translator()._interrupt_frames(
        _card({**plan.model_dump(mode="json"), "revision": None})
    )
    return frame


def test_a_caveat_reaches_the_card_only_as_a_caveat() -> None:
    """The US health share whose inputs count different providers: the decision
    saying so is listed under the card's caveats and is no row of its choices,
    and every decision a requirement on the card cites is one of its rows."""
    plan = _us_health_share()
    differ = Decision(
        slot="providers_differ_health_share",
        description="Whether the inputs count the same providers' spending.",
        options=("each input as its dataset counts it", "every input on one provider scope"),
        chosen="each input as its dataset counts it",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="The inputs count different providers' spending.",
        caveat="providers_differ",
    )
    plan = _us_health_share(
        decisions=[*plan.decisions, differ],
        evidence_requirements=[
            r.model_copy(update={"decision_ids": (*r.decision_ids, differ.slot)})
            if r.id == "health_share"
            else r
            for r in plan.evidence_requirements
        ],
    )

    card = _card_of(plan)

    assert card.caveats == [differ.rationale]
    rows = {row.id for row in card.decisions}
    assert differ.slot not in rows
    cited = {slot for requirement in card.requirements or () for slot in requirement.decision_ids}
    assert cited and cited <= rows


_EUR = UnitCurrency(
    code="EUR",
    name="euros",
    prices=[UnitPrices.CURRENT, UnitPrices.CONSTANT],
    base_years=[{"from": 2015, "to": 2023}],
)
_USD = _EUR.model_copy(update={"code": "USD", "name": "US dollars"})
_XOF = UnitCurrency(code="XOF", name="CFA francs", prices=[UnitPrices.CURRENT])
_KES = UnitCurrency(code="KES", name="Kenyan shillings", prices=[UnitPrices.CURRENT])


@pytest.mark.parametrize(
    ("start", "options", "currencies"),
    [
        pytest.param(
            UnitChoice(currency="EUR", prices=UnitPrices.CONSTANT, base_year=2020),
            [
                ("EUR-constant-2020", "Constant 2020 euros"),
                ("EUR-current", "Current euros"),
            ],
            [_USD, _EUR, _XOF],
            id="both-bases",
        ),
        pytest.param(
            UnitChoice(currency="XOF", prices=UnitPrices.CURRENT),
            [
                ("XOF-current", "Current CFA francs"),
                ("USD-current", "Current US dollars"),
                ("USD-constant-2023", "Constant 2023 US dollars"),
            ],
            [_USD, _EUR, _XOF],
            id="start-in-one-basis",
        ),
        pytest.param(
            UnitChoice(currency="XOF", prices=UnitPrices.CURRENT),
            [("XOF-current", "Current CFA francs")],
            [_XOF, _KES],
            id="no-currency-in-both-bases",
        ),
    ],
)
def test_a_unit_question_s_row_offers_its_unit_and_the_whole_units_beside_it(
    start: UnitChoice, options: list[tuple[str, str]], currencies: list[UnitCurrency]
) -> None:
    """The row stating a unit question's whole unit carries the offer the
    approve pause sets beside the plan, starting on the unit the parts are in,
    and switches: a client that renders no unit picker gets the whole units of
    the start's currency, the start active, or the start first and then both
    bases of a currency serving both. With no currency serving both, the
    start is the one whole unit, and the row still switches, to any other
    unit its offer holds. The row's choice and alternatives read as its
    options. A part's own whole-unit prices row, with no offer, still
    offers no switch."""
    plan = _us_health_share()
    dataset = next(r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement))
    row = Decision(
        slot=unit_slot(dataset.id),
        description="Which prices the figures are in.",
        options=("constant 2020 prices in EUR", "current prices"),
        chosen="constant 2020 prices in EUR",
        resolved_by=ResolvedBy.USER,
        rationale="The user chose constant 2020 prices in EUR.",
        fixes=DecisionFixes(prices="constant"),
    )
    own = row.model_copy(update={"slot": prices_slot(dataset.id)})
    plan = _us_health_share(
        decisions=[*plan.decisions, row, own],
        evidence_requirements=[
            r.model_copy(
                update={
                    "decision_ids": (*r.decision_ids, row.slot, own.slot),
                    "unit": Unit(currency="EUR", prices="constant", base_year=2020),
                }
            )
            if r.id == dataset.id
            else r
            for r in plan.evidence_requirements
        ],
    )
    offer = UnitOffer(currencies=currencies, presets=[c.code for c in currencies[:2]], start=start)
    translator = _translator()

    state: dict[str, Any] = {}
    save_card_unit_offers(state, "rev-1", {row.slot: offer})

    (card,) = translator._interrupt_frames(
        _card({**plan.model_dump(mode="json"), "revision": "rev-1"}, state=state)
    )

    rows = {decision.id: decision for decision in card.decisions}
    unit_row = rows[row.slot]
    assert (unit_row.unit, unit_row.choice_id, unit_row.active_option_id) == (
        offer,
        decision_choice_id(row),
        options[0][0],
    )
    assert [(o.option_id, o.label, o.status) for o in unit_row.options or ()] == [
        (option_id, label, "available") for option_id, label in options
    ]
    assert (unit_row.chosen, unit_row.alternatives) == (
        options[0][1],
        [label for _, label in options],
    )
    assert (rows[own.slot].choice_id, rows[own.slot].unit) == (None, None)
    assert (unit_row.kind, rows[own.slot].kind) == ("unit", "unit")
    assert PlanAction.SWITCH in card.actions
    (pending,) = translator._conversation.pending.values()
    assert set(pending.choices[decision_choice_id(row)].options) == {o for o, _ in options}


def test_a_planner_decisions_options_one_label_would_read_alike_reach_the_card_apart() -> None:
    """The US health share with a planner decision whose two alternatives open
    with one sector option id: each, and the chosen one, reads that option's
    label with the planner's words after it, since the label alone would read
    alike; the alternative no other reads alike with reads as written."""
    plan = _us_health_share()
    sector = "health incl. population and reproductive health (CRS 120 + 130)"
    which = Decision(
        slot="health_sector_side",
        description="Which side the health sectors count on.",
        options=(
            "sector:120+130 health for the numerator",
            "sector:120+130 health for the total",
            "every sector",
        ),
        chosen="sector:120+130 health for the total",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="The user asked for the health share.",
    )
    plan = _us_health_share(
        decisions=[*plan.decisions, which],
        evidence_requirements=[
            r.model_copy(update={"decision_ids": (*r.decision_ids, which.slot)})
            if r.id == "health_share"
            else r
            for r in plan.evidence_requirements
        ],
    )

    row = next(row for row in _card_of(plan).decisions if row.id == which.slot)

    assert (row.alternatives, row.chosen) == (
        [f"{sector} health for the numerator", f"{sector} health for the total", "every sector"],
        f"{sector} health for the total",
    )


def test_two_choices_on_one_axis_each_name_the_input_they_govern() -> None:
    """The US health share with the total's basis choice offering other options
    than the health figures' one, as after a switch of the health figures to a
    source served on gross alone: the card keeps a Basis row for each, and each
    row names its input in the card's words. A choice alone on its axis keeps
    its short name."""
    plan = _us_health_share()
    total_basis = "scope_measure_basis_spec_a85874f71d3d96e35c368b9454e051ca"

    def narrowed(decision: Decision) -> Decision:
        assert decision.scope is not None
        states = tuple(
            state
            if state.option_id == "measure_basis:gross"
            else state.model_copy(update={"status": "unavailable", "code": "basis_not_published"})
            for state in decision.scope.options
        )
        return decision.model_copy(
            update={"scope": decision.scope.model_copy(update={"options": states})}
        )

    plan = _us_health_share(
        decisions=[narrowed(d) if d.slot == total_basis else d for d in plan.decisions]
    )

    card = _card_of(plan)

    assert sorted(row.question for row in card.decisions if row.choice_id is not None) == [
        "Basis: health",
        "Basis: official development assistance",
        "Sector",
    ]


def test_a_reason_opening_with_an_option_id_reads_its_own_decisions_label() -> None:
    """The US health share whose two basis choices offer one option id under
    different labels, the total's reason opening with that id. The total's row
    reads the label its own decision gives that id."""
    plan = _us_health_share()
    total_basis = "scope_measure_basis_spec_a85874f71d3d96e35c368b9454e051ca"
    reason = " because the user asked for net flows"

    def relabelled(decision: Decision) -> Decision:
        return decision.model_copy(
            update={
                "options": tuple(f"total's {label}" for label in decision.options),
                "chosen": f"total's {decision.chosen}",
                "rationale": f"measure_basis:net{reason}",
            }
        )

    plan = _us_health_share(
        decisions=[relabelled(d) if d.slot == total_basis else d for d in plan.decisions]
    )

    reasons = {row.id: row.reason for row in _card_of(plan).decisions}

    assert reasons[total_basis] == f"total's net disbursements, current USD{reason}"


def test_an_approved_plan_states_the_card_the_user_saw() -> None:
    """Title, summary, step labels, caveats and, for each switchable choice,
    scope choice or planner decision, its `choice_id`, short name and the
    option it holds; a choice holding another label than before the turn's
    first switch of it says what it held, one switched back says nothing, and
    a decision without a choice id is no choice."""

    def scope(choice_id: str, question: str, held: str) -> PlanDecision:
        return PlanDecision(
            id=f"d_{question}",
            question=question,
            chosen=held,
            reason="because",
            resolved_by="user",
            choice_id=choice_id,
            active_option_id=f"{choice_id}:held",
            options=[
                PlanDecisionOption(option_id=f"{choice_id}:held", label=held, status="available"),
                PlanDecisionOption(option_id=f"{choice_id}:other", label="x", status="available"),
            ],
        )

    def planner(slot: str, question: str, held: str, other: str) -> PlanDecision:
        # The row the card gives a switchable planner decision, as `choice_members` builds it.
        decision = Decision(
            slot=slot,
            description=question,
            options=(held, other),
            chosen=held,
            resolved_by="planner_default",
            rationale="because",
            fixes={"window_start": 2015},
        )
        return PlanDecision(
            id=f"d_{slot}",
            question=question,
            chosen=held,
            reason="because",
            resolved_by="default",
            choice_id=decision_choice_id(decision),
            active_option_id=decision_option_id(held),
            options=[
                PlanDecisionOption(
                    option_id=decision_option_id(label), label=label, status="available"
                )
                for label in (held, other)
            ],
        )

    caveat = "The share's two sides count different providers' spending, as asked."
    card = PlanProposed(
        event="plan.proposed",
        seq=3,
        interrupt_id="int_1",
        plan_version_id="plan_1",
        version=2,
        title="Research plan",
        summary="Gross aid to Kenya, 2020 to 2024.",
        steps=[
            PlanStep(id="s1", label="Fetch aid", description="detail"),
            PlanStep(id="s2", label="Sum it", gives_answer=True),
        ],
        actions=[PlanAction.APPROVE],
        decisions=[
            scope("c_basis", "Basis", "gross disbursements").model_copy(
                update={"step_ids": ["s1", "s2"]}
            ),
            scope("c_region", "Region", "Africa's countries only"),
            planner("window", "Window", "since 2020", "since 2015").model_copy(
                update={"step_ids": ["s2"]}
            ),
            PlanDecision(
                id="d_plan", question="Chart", chosen="line", reason="r", resolved_by="default"
            ),
        ],
        revision="rev_1",
        caveats=[caveat],
    )

    frame = plan_approved(
        card,
        seq=9,
        baseline={
            "c_basis": "gross disbursements",
            "c_region": "Africa incl. regional buckets",
            "decision/window": "since 2015",
        },
    )

    assert frame.model_dump(mode="json", exclude_none=True) == {
        "event": "plan.approved",
        "seq": 9,
        "plan_version_id": "plan_1",
        "version": 2,
        "revision": "rev_1",
        "title": "Research plan",
        "summary": "Gross aid to Kenya, 2020 to 2024.",
        "steps": [
            {"id": "s1", "label": "Fetch aid"},
            {"id": "s2", "label": "Sum it", "gives_answer": True},
        ],
        "choices": [
            {
                "choice_id": "c_basis",
                "question": "Basis",
                "chosen": "gross disbursements",
                "step_ids": ["s1", "s2"],
            },
            {
                "choice_id": "c_region",
                "question": "Region",
                "chosen": "Africa's countries only",
                "changed_from": "Africa incl. regional buckets",
            },
            {
                "choice_id": "decision/window",
                "question": "Window",
                "chosen": "since 2020",
                "changed_from": "since 2015",
                "step_ids": ["s2"],
            },
        ],
        "caveats": [caveat],
    }


def test_a_plan_proposed_card_shows_each_ask_with_its_steps_or_why_it_is_declined() -> None:
    """An answered ask names its step, a declined one its reason, one answered
    in part both, and one the user's amendment removed says so as its reason."""
    plan = scripted_plan("kenya life expectancy", spec_id=None)
    final = plan.evidence_requirements[-1]
    assert plan.translation is not None
    (step_id,) = [op.id for op in plan.translation.operations if op.requirement_id == final.id]
    asks = [
        "life expectancy in Kenya each period",
        "a ranking of East African countries",
        "life expectancy in Kenya and its rank",
        "life expectancy in Uganda",
    ]
    payload = _plan_payload(
        asks=asks,
        answered=[{"ask": 0, "outputs": [final.id]}, {"ask": 2, "outputs": [final.id]}],
        declined=[
            {"ask": asks[1], "code": "unsupported_ask", "ask_ref": 1},
            {"ask": "its rank", "code": "unsupported_ask", "ask_ref": 2},
        ],
        dropped_asks=[3],
    )

    kept = {DECLINE_REASONS_STATE_KEY: {"2": "timed_out"}}

    (frame,) = _translator()._interrupt_frames(_card(payload, state=pause_state(kept)))

    assert frame.asks is not None
    answered, declined, in_part, dropped = frame.asks
    reason = DECLINE_REASONS[UnsupportedOperation.UNSUPPORTED_ASK]
    timed_out = decline_reason(UnsupportedOperation.UNSUPPORTED_ASK, "timed_out")
    assert answered == PlanAsk(ask=asks[0], answered_by=[step_id])
    assert step_id in {step.id for step in frame.steps}
    assert declined == PlanAsk(ask=asks[1], declined=reason)
    assert in_part == PlanAsk(
        ask=asks[2], answered_by=[step_id], declined=timed_out, not_computed="its rank"
    )
    assert dropped == PlanAsk(ask=asks[3], declined=DROPPED_REASON)


def test_a_regressed_version_is_logged_and_does_not_move_latest_backwards(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Versions only rise within a turn once the amend/replan guard lands;
    a version-1 approve arriving after the conversation has already seen
    version 3 is the case that guard is meant to prevent, exercised here
    directly against `_interrupt_frames`."""
    conversation = ConversationState(conversation_id="c1")
    translator = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_dummy_executor, store=unconnected_store()),
    )
    (first,) = translator._interrupt_frames(_card(_plan_payload(version=1)))
    translator._interrupt_frames(_card(_plan_payload(version=2)))
    translator._interrupt_frames(_card(_plan_payload(version=3)))

    with caplog.at_level(logging.ERROR, logger="harness.studio.translate.pauses"):
        (regressed,) = translator._interrupt_frames(_card(_plan_payload(version=1)))

    assert any("regress" in record.message.lower() for record in caplog.records)
    assert conversation.latest_plan_version == 3
    assert regressed.event == "plan.proposed"
    assert regressed.plan_version_id != first.plan_version_id


def test_a_second_plan_call_in_one_turn_starts_a_new_plan_lineage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A new `plan` call drafts a plan for another question. Its card has an
    id of its own, supersedes nothing, and its first amendment does not get
    the id the first call's version 2 was given. The turn's first card does not say it
    starts a plan."""
    conversation = ConversationState(conversation_id="c1")
    translator = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_dummy_executor, store=unconnected_store()),
    )
    first = translator._interrupt_frames(_card(_plan_payload(version=1, new_plan=True)))[-1]
    amended = translator._interrupt_frames(_card(_plan_payload(version=2)))[-1]
    conversation.turn.choice_baseline = {_PICKED_ROW: "the DAC total"}

    with caplog.at_level(logging.ERROR, logger="harness.studio.translate.pauses"):
        (second,) = translator._interrupt_frames(_card(_plan_payload(version=1, new_plan=True)))
        second_versioned, second_amended = translator._interrupt_frames(
            _card(_plan_payload(version=2))
        )

    assert caplog.records == []
    assert (second.event, second.new_plan) == ("plan.proposed", True)
    # The turn's first card has no earlier lineage to part from.
    assert first.new_plan is None
    assert amended.new_plan is None
    assert second.plan_version_id not in {first.plan_version_id, amended.plan_version_id}
    assert second_amended.plan_version_id not in {
        first.plan_version_id,
        amended.plan_version_id,
        second.plan_version_id,
    }
    assert second_versioned.event == "plan.versioned"
    assert second_versioned.supersedes == second.plan_version_id
    assert conversation.turn.choice_baseline == {}
    # The second plan holds another label for the same choice id. The first plan's
    # switch left no baseline for it to differ from.
    labels = ("the DAC total", "the top 10 donors")
    card = second_amended.model_copy(
        update={
            "decisions": [
                PlanDecision(
                    id="d_donors",
                    question="Donors",
                    chosen=labels[1],
                    reason="The user picked it.",
                    resolved_by="user",
                    choice_id=_PICKED_ROW,
                    active_option_id=decision_option_id(labels[1]),
                    options=[
                        PlanDecisionOption(
                            option_id=decision_option_id(label), label=label, status="available"
                        )
                        for label in labels
                    ],
                )
            ]
        }
    )
    approved = plan_approved(card, seq=9, baseline=conversation.turn.choice_baseline)
    assert [choice.changed_from for choice in approved.choices] == [None]


@pytest.mark.parametrize("unreadable_version", [1, 2])
def test_a_restarted_plan_opens_a_new_line_of_plan_versions(
    unreadable_version: int, caplog: pytest.LogCaptureFixture
) -> None:
    """The planner drafts from the start over a plan it could not read, and
    flags the draft: its version 1 is no regression and no re-offer of the
    version 1 already shown. It supersedes the last card shown under an id of
    its own, and an amendment of it supersedes it in turn."""
    conversation = ConversationState(conversation_id="c1")
    translator = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_dummy_executor, store=unconnected_store()),
    )
    shown = [
        translator._interrupt_frames(_card(_plan_payload(version=version)))[-1]
        for version in range(1, unreadable_version + 1)
    ]
    shown_ids = {card.plan_version_id for card in shown}

    with caplog.at_level(logging.ERROR, logger="harness.studio.translate.pauses"):
        versioned, redraft = translator._interrupt_frames(
            _card(_plan_payload(version=1, restarted=True))
        )
        amended_versioned, amended = translator._interrupt_frames(_card(_plan_payload(version=2)))

    assert caplog.records == []
    assert (redraft.event, redraft.version) == ("plan.proposed", 1)
    assert redraft.plan_version_id not in shown_ids
    assert (versioned.event, versioned.version) == ("plan.versioned", 1)
    assert versioned.plan_version_id == redraft.plan_version_id
    assert versioned.supersedes == shown[-1].plan_version_id
    assert (amended.event, amended.version) == ("plan.proposed", 2)
    assert amended.plan_version_id not in shown_ids | {redraft.plan_version_id}
    assert amended_versioned.event == "plan.versioned"
    assert amended_versioned.plan_version_id == amended.plan_version_id
    assert amended_versioned.supersedes == redraft.plan_version_id
    assert conversation.plan_version_ids == {
        1: redraft.plan_version_id,
        2: amended.plan_version_id,
    }


class _UnreachableSurface:
    """A `ToolSurface` the `harness.studio.translate.recording.RecordingSurface` these tests build
    never calls."""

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


def _progress(
    step_id: str,
    *,
    tool: str = "get_data",
    verb: str | None = None,
    message: str | None = None,
    position: Any = None,
    count: Any = None,
    description: Any = None,
    gives_answer: Any = None,
) -> StepProgress:
    """A plan step's progress report as `harness.graph.nodes.execute` emits it, its step
    computing `verb`, by default `tool`."""
    return StepProgress(
        step_id=step_id,
        tool=tool,
        verb=verb or tool,
        message=message,
        position=position,
        count=count,
        description=description,
        gives_answer=gives_answer,
    )


def _progress_event(step_id: str, message: str) -> StepProgress:
    """A plan step's report of `message`."""
    return _progress(step_id, message=message)


def _settled(
    step_id: str,
    *,
    tool: str = "get_data",
    verb: str | None = None,
    failure: dict[str, Any] | None = None,
    result: ToolCallResult | None = None,
    duration_ms: int | None = None,
) -> StepSettled:
    """Plan step `step_id`'s ending as `harness.graph.nodes.execute` emits it once
    its run is over: complete, or failed with `failure`'s terms or with
    `result`, its own call to `tool` the tool refused. A complete step's
    `result` is its call's answer."""
    return StepSettled(
        step_id=step_id,
        tool=tool,
        verb=verb or tool,
        complete=failure is None and (result is None or not result.is_error),
        failure=failure,
        called=None if result is None else tool,
        result=result,
        duration_ms=duration_ms,
    )


def _step_answer(summary: str) -> ToolCallResult:
    """A `get_data` answer whose one-line summary is `summary`: a version of no rows,
    cited to `summary`."""
    facts = version_facts(
        dataset="spec_" + "1" * 32,
        version="cv_" + "1" * 32,
        rows=0,
        citation=[{"source": summary}],
    )
    return ToolCallResult(is_error=False, structured_content=version_result(facts), text="d")


def _refused_call(code: str, retry_mode: str, fix: dict[str, Any] | None = None) -> ToolCallResult:
    """A call the tool refused with `code`, `retry_mode` and `fix`."""
    return ToolCallResult(
        is_error=True,
        structured_content={"code": code, "retry_mode": retry_mode, "fix": fix, "message": "m"},
        text="m",
    )


def _surface_record(step_id: str, result: dict[str, Any]) -> ExecutorRecord:
    return ExecutorRecord(
        tool="get_data", args={}, result=result, duration_ms=1, conversation="c1", step_id=step_id
    )


def _progress_translator(
    card_steps: dict[str, str] | None = None,
) -> tuple[Translator, RecordingSurface]:
    """A translator whose conversation showed plan version 1 as `plan_a`, a
    card whose steps `card_steps` maps each workflow step to, by default
    one for each step these tests run."""
    current_conversation_id.set("c1")
    surface_recorder = RecordingSurface(_UnreachableSurface())
    surface_recorder.set_step_labels(
        "c1",
        card_steps=card_steps
        if card_steps is not None
        else {step: step for step in ("debt", "pop", "s2")},
    )
    conversation = ConversationState(conversation_id="c1")
    conversation.plan_version_ids = {1: "plan_a"}
    conversation.latest_plan_version = 1
    translator = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_dummy_executor, store=unconnected_store()),
        surface_recorder=surface_recorder,
    )
    return translator, surface_recorder


async def test_a_step_keeps_one_wire_id_from_its_first_report_to_its_final_frame() -> None:
    """Studio keeps one Activity line per `step_id`, so a step's running
    reports and the frame its ending closes it with land on the one line its
    first report opened, once, whatever attempts the executor retried; a
    concurrent step gets a line of its own."""
    translator, _ = _progress_translator()

    (first,) = await translated(
        translator, _progress_event("debt", "Preparing the dataset (queued, 3s)")
    )
    (other,) = await translated(
        translator, _progress_event("pop", "Preparing the dataset (queued, 1s)")
    )
    (later,) = await translated(
        translator, _progress_event("debt", "Retrying in 7s (attempt 2 of 3)")
    )
    final = [
        *await translated(translator, _settled("debt", result=_step_answer("done"))),
        *await translated(translator, _settled("pop", result=_step_answer("done"))),
    ]

    assert [(f.status, f.detail) for f in (first, other, later)] == [
        (StepStatus.RUNNING, "Preparing the dataset (queued, 3s)"),
        (StepStatus.RUNNING, "Preparing the dataset (queued, 1s)"),
        (StepStatus.RUNNING, "Retrying in 7s (attempt 2 of 3)"),
    ]
    assert first.step_id == later.step_id != other.step_id
    assert first.label == final[0].label == "Fetching data"
    assert [(f.step_id, f.status, f.detail, f.plan_step_id) for f in final] == [
        (first.step_id, StepStatus.COMPLETE, "done", "debt"),
        (other.step_id, StepStatus.COMPLETE, "done", "pop"),
    ]
    assert [f.plan_step_id for f in (first, other, later)] == ["debt", "pop", "debt"]
    # A replan can reuse step ids, so each line names its plan's version too.
    assert {f.plan_version_id for f in (first, other, later, *final)} == {"plan_a"}


@pytest.mark.parametrize(
    ("card_steps", "labels", "named"),
    [
        ({"debt": "debt", "debt_history": "debt"}, {}, ["debt", "debt", None]),
        ({}, {"debt": "Fetch debt"}, ["debt", None, None]),
    ],
    ids=["card-steps", "labels-only"],
)
async def test_an_activity_line_names_the_card_step_its_plan_step_runs_for(
    card_steps: dict[str, str], labels: dict[str, str], named: list[str | None]
) -> None:
    """A rolling copy's line names the card step it copies, and a step the card
    shows in no row names none, so every line names a step the card holds. A
    plan stored before its card steps were kept names the steps it holds labels
    for, the card's own, and a copy none."""
    translator, surface_recorder = _progress_translator(card_steps)
    surface_recorder.set_step_labels("c1", labels, card_steps)

    lines = [
        line
        for step in ("debt", "debt_history", "whole_sum")
        for line in await translated(translator, _progress_event(step, "Preparing the dataset"))
    ]

    assert [line.plan_step_id for line in lines] == named
    assert [line.plan_version_id for line in lines] == [
        None if step is None else "plan_a" for step in named
    ]


async def test_a_plan_stored_without_card_steps_links_its_copies_to_no_step() -> None:
    """A pending plan stored by a release that keeps no card steps loads with an
    empty map. Resumed from it, a line of a step the card shows names that step,
    and a rolling copy's line names none."""
    entry = {
        "adk_id": "adk_1",
        "kind": "plan",
        "step_order": ["debt_history", "debt"],
        "step_labels": {"debt": "Fetch debt"},
    }
    pending = serialize._deserialize_pending({"int_1": entry})["int_1"]
    assert pending.card_steps == {}
    translator, surface_recorder = _progress_translator()
    surface_recorder.set_step_labels("c1", pending.step_labels, pending.card_steps)

    lines = [
        line
        for step in ("debt", "debt_history")
        for line in await translated(translator, _progress_event(step, "Preparing the dataset"))
    ]

    assert [line.plan_step_id for line in lines] == ["debt", None]


@pytest.mark.parametrize(
    ("reported", "ended"),
    [
        (True, NodeDone("execute", "replan", {"refusal": {}, "plan_version": 1})),
        (False, NodeDone("seed", "ok", {})),
    ],
    ids=["a-replan", "a-run-the-seed-carried-on"],
)
async def test_a_replan_run_in_the_same_segment_opens_new_lines_for_its_steps(
    reported: bool, ended: NodeDone
) -> None:
    """A replan's plan, or the turn's own plan after `seed` carried an earlier
    run on, may reuse the step ids of the run before it. Once that run hands
    back, its lines are closed and the next plan's steps open lines of their
    own."""
    translator, _ = _progress_translator()

    opened = (
        await translated(translator, _progress_event("s2", "Preparing the dataset (queued, 3s)"))
        if reported
        else []
    )
    handed_back = [
        *await translated(
            translator,
            _settled("s2", failure={"code": "service_unavailable", "retry_mode": "do_not_retry"}),
        ),
        *await translated(translator, ended),
    ]
    (second,) = await translated(
        translator, _progress_event("s2", "Preparing the dataset (queued, 1s)")
    )

    first = (opened or handed_back)[0]
    assert [(f.step_id, f.status) for f in handed_back] == [(first.step_id, StepStatus.FAILED)]
    assert second.step_id != first.step_id
    assert second.status is StepStatus.RUNNING


@pytest.mark.parametrize(
    ("output", "detail"),
    [
        (
            {"frame_refs": [], "run": {"status": "unfinished", "code": "ledger_unavailable"}},
            classed_sentence("ledger_unavailable", "do_not_retry"),
        ),
        ({"frame_refs": []}, failure_sentence(None, "do_not_retry")),
    ],
    ids=["ledger-unavailable", "no-code"],
)
async def test_a_started_step_with_no_record_closes_as_failed_at_the_runs_hand_back(
    output: dict[str, Any], detail: str
) -> None:
    """A step whose start opened its line but whose run recorded nothing for
    it, as when the ledger could not record the call, closes as failed when
    the execute node hands back, worded by the code the hand-back states. A
    step the run reported finished closes complete on its ending and gets
    no second frame."""
    translator, _ = _progress_translator()
    (done,) = await translated(
        translator, _progress_event("debt", "Preparing the dataset (queued, 3s)")
    )
    (lost,) = await translated(
        translator, _progress_event("pop", "Preparing the dataset (queued, 1s)")
    )
    frames = [
        *await translated(translator, _settled("debt", result=_step_answer("done"))),
        *await translated(translator, NodeDone("execute", "ok", output)),
    ]

    steps = [f for f in frames if f.tool is not None]
    assert [(f.step_id, f.status, f.detail, f.plan_step_id, f.plan_version_id) for f in steps] == [
        (done.step_id, StepStatus.COMPLETE, "done", "debt", "plan_a"),
        (lost.step_id, StepStatus.FAILED, detail, "pop", "plan_a"),
    ]
    # The agent's own status lines run no plan step.
    assert [(f.plan_step_id, f.plan_version_id) for f in frames if f.tool is None] == [
        (None, None)
    ] * (len(frames) - len(steps))
    assert steps[1].label == lost.label
    assert steps[1].duration_ms is not None
    assert is_user_sentence(steps[1].detail)


async def test_a_stopped_runs_hand_back_with_every_line_closed_words_no_sentence(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stopped run's hand-back states its `failed_step` and no `run`. Once the
    refused step's ending closed its line, the hand-back closes nothing and words
    no code-less sentence, which would log as a code missing from the tables."""
    translator, _ = _progress_translator()
    await translated(translator, _progress_event("share", "Working out the share"))
    stop = {"code": "derived_dataset_unavailable", "retry_mode": "do_not_retry"}
    (closed,) = await translated(translator, _settled("share", failure=stop))

    with caplog.at_level(logging.WARNING, logger="harness.cards.plan_card.sentences"):
        frames = await translated(
            translator,
            NodeDone("execute", "ok", {"frame_refs": [], "failed_step": stop}),
        )

    assert closed.detail == failure_sentence(stop["code"], stop["retry_mode"])
    assert [f for f in frames if f.tool is not None] == []
    assert caplog.records == []


_KENYA_SOURCE = "life expectancy at birth in Kenya, 1960 to 2023."
_LONG_SOURCE = (
    "Official development assistance from every DAC member to every recipient in "
    "sub-Saharan Africa, net disbursements in constant 2022 USD, 2000 to 2023."
)


_LONG_MESSAGE = "Preparing dataset " * 10
_LONG_WORD = "Supercalifragilistic" * 8


@pytest.mark.parametrize(
    ("place", "message", "detail"),
    [
        (
            {"position": 1, "count": 3, "description": _KENYA_SOURCE},
            None,
            "step 1 of 3 \u00b7 life expectancy at birth in Kenya, 1960 to 2023",
        ),
        (
            {"position": 1, "count": 3, "description": _KENYA_SOURCE},
            "Retrying in 7s (attempt 2 of 3)",
            "Retrying in 7s (attempt 2 of 3) \u00b7 step 1 of 3",
        ),
        (
            {"position": 2, "count": 3, "description": _LONG_SOURCE},
            "Preparing the dataset (in progress, 12s)",
            "Preparing the dataset (in progress, 12s) \u00b7 step 2 of 3",
        ),
        (
            {"position": 2, "count": 3, "description": _LONG_SOURCE},
            None,
            "step 2 of 3 \u00b7 Official development assistance from every DAC member to every "
            "recipient in sub-Saharan Africa\u2026",
        ),
        (
            {
                "position": 2,
                "count": 2,
                "description": (
                    "The average of life expectancy at birth, grouped by year. "
                    "Result: one figure per year, 1960-2023."
                ),
            },
            None,
            "step 2 of 2 \u00b7 The average of life expectancy at birth, grouped by year. "
            "Result: one figure per year, 1960-2023",
        ),
        (
            {"position": 1, "count": 3, "description": _KENYA_SOURCE},
            "Result received; checking it",
            "step 1 of 3 \u00b7 life expectancy at birth in Kenya, 1960 to 2023",
        ),
        (
            {"position": None, "count": None, "description": None},
            "Result received; checking it",
            "Result received; checking it",
        ),
        ({"position": 2, "count": 3, "description": 7}, None, "step 2 of 3"),
        (
            {"position": 2, "count": 3, "description": _KENYA_SOURCE},
            "  ",
            "step 2 of 3 \u00b7 " + _KENYA_SOURCE.removesuffix("."),
        ),
        ({"position": None, "count": None, "description": None}, "Reading", "Reading"),
        ({"position": "1", "count": 3, "description": _KENYA_SOURCE}, "Reading", "Reading"),
        ({"position": 4, "count": 3, "description": _KENYA_SOURCE}, None, None),
        ({"position": True, "count": 3, "description": _KENYA_SOURCE}, None, None),
        (
            {"position": 1, "count": 3, "description": _KENYA_SOURCE},
            _LONG_MESSAGE,
            "Preparing dataset " * 4 + "Preparing dataset\u2026 \u00b7 step 1 of 3",
        ),
        (
            {"position": None, "count": None, "description": None},
            _LONG_MESSAGE,
            "Preparing dataset " * 5 + "Preparing dataset\u2026",
        ),
        (
            {"position": 2, "count": 3, "description": _LONG_WORD},
            None,
            f"step 2 of 3 \u00b7 {_LONG_WORD[:95]}\u2026",
        ),
    ],
    ids=[
        "start",
        "retry",
        "preparing",
        "long-source",
        "exactly-the-cap",
        "result-received",
        "result-received-off-the-card",
        "no-description",
        "blank-message",
        "off-the-card",
        "position-a-string",
        "position-past-count",
        "position-a-bool",
        "long-message",
        "long-message-off-the-card",
        "one-long-word",
    ],
)
async def test_a_plan_step_running_line_leads_with_its_place_and_then_says_what_it_does(
    place: dict[str, Any], message: str | None, detail: str | None
) -> None:
    """Every running frame of a plan step leads with the step's place on the
    card, then carries the report's message or, with none, the card row's
    description, within 110 characters whatever their length. A place of the
    wrong shape counts as absent; on a step with a place, so does the
    message that says only that the call returned."""
    translator, _ = _progress_translator()

    (frame,) = await translated(translator, _progress("debt", message=message, **place))

    assert frame.status is StepStatus.RUNNING
    assert frame.detail == detail
    assert frame.detail is None or len(frame.detail) <= 110


_RANKED = {"outcome": "ok", "rows": 10, "ranked_before_limit": 54}
_LABELS = {"debt": "Fetch debt owed to China", "rank": "Rank the 54 creditors by debt owed"}
_LONG_LABEL = (
    "Fetch official development assistance from every DAC member to every recipient in "
    "sub-Saharan Africa, 2000 to 2023"
)


@pytest.mark.parametrize(
    ("answering", "labels", "ranked", "detail"),
    [
        ({"rank": True}, _LABELS, _RANKED, "Rank the 54 creditors by debt owed"),
        ({"debt": True}, _LABELS, _RANKED, "Fetch debt owed to China"),
        (
            {"debt": True},
            {"debt": _LONG_LABEL},
            _RANKED,
            "Fetch official development assistance from every DAC member to every recipient "
            "in sub-Saharan Africa, 2000 to\u2026",
        ),
        ({"rank": True}, {}, _RANKED, None),
        ({}, _LABELS, _RANKED, None),
        ({"rank": "yes"}, _LABELS, _RANKED, None),
        (
            {"rank": True},
            _LABELS,
            {"outcome": "refusal", "refusal": {"code": "service_unavailable", "message": "m"}},
            None,
        ),
    ],
    ids=[
        "ranking",
        "retrieval",
        "long-label",
        "no-plan-label",
        "no-answer-step",
        "gives-answer-a-string",
        "answer-refused",
    ],
)
async def test_reading_the_plans_results_names_the_step_that_gives_the_answer(
    answering: dict[str, object],
    labels: dict[str, str],
    ranked: dict[str, Any],
    detail: str | None,
) -> None:
    """The line the agent reads a plan's frames under carries the plan's
    label for the one step that gives the answer, as that step's own line
    does, and nothing when no step does, the plan names it no label, or that
    step failed, within 110 characters."""
    translator, surface_recorder = _progress_translator()
    surface_recorder.set_step_labels("c1", labels)
    for step_id in ("debt", "rank"):
        await translated(
            translator,
            _progress(
                step_id,
                tool="get_data" if step_id == "debt" else "rank",
                gives_answer=answering.get(step_id, False),
            ),
        )
    refusal = ranked.get("refusal")
    await translated(translator, _settled("debt", result=_step_answer("14 observations")))
    await translated(translator, _settled("rank", tool="rank", failure=refusal))

    frames = await translated(translator, NodeDone("execute", "ok", {"frame_refs": []}))

    (line,) = [f for f in frames if f.tool is None]
    assert (line.label, line.status, line.detail) == (
        "Reading the plan's results",
        StepStatus.RUNNING,
        detail,
    )
    assert len(line.detail or "") <= 110


@pytest.mark.parametrize(
    ("failure", "detail"),
    [
        pytest.param(None, _LABELS["rank"], id="a-retry-that-succeeded"),
        pytest.param(
            {"code": "source_drift", "retry_mode": "do_not_retry"},
            None,
            id="refused-after-its-call",
        ),
    ],
)
async def test_the_answer_steps_ending_decides_the_reading_lines_detail(
    failure: dict[str, Any] | None, detail: str | None
) -> None:
    """A step can leave a failed attempt then the retry that succeeded, or a
    call that succeeded and a check the run refused afterwards. Its ending
    decides, so the label shows after a recovered retry and stays off a step
    the run failed."""
    translator, surface_recorder = _progress_translator()
    surface_recorder.set_step_labels("c1", _LABELS)
    await translated(translator, _progress("rank", tool="rank", gives_answer=True))
    answered = ToolCallResult(is_error=False, structured_content=_RANKED, text="d")

    (step,) = await translated(
        translator,
        _settled("rank", tool="rank", failure=failure, result=None if failure else answered),
    )
    frames = await translated(translator, NodeDone("execute", "ok", {"frame_refs": []}))

    (line,) = [f for f in frames if f.tool is None]
    assert step.status is (StepStatus.COMPLETE if failure is None else StepStatus.FAILED)
    assert (line.label, line.detail) == ("Reading the plan's results", detail)


async def test_a_stream_behind_the_run_shows_each_steps_latest_report_once() -> None:
    """A run can report faster than the stream sends. A report waiting for
    the stream gives way to a later one of the same step, so the stream
    shows where each step is now, and a step's line keeps its place."""
    translator, _ = _progress_translator()
    relay = Relay(translator)
    for step_id, message in (
        ("debt", "Preparing the dataset (queued, 1s)"),
        ("pop", "Preparing the dataset (queued, 1s)"),
        ("debt", "Preparing the dataset (queued, 2s)"),
        ("debt", "Retrying in 7s (attempt 2 of 3)"),
    ):
        relay.emit(_progress_event(step_id, message))
    segment = asyncio.get_running_loop().create_future()
    segment.set_result(None)

    frames = [frame async for frame in relay.frames(segment)]

    assert [(f.status, f.detail) for f in frames] == [
        (StepStatus.RUNNING, "Retrying in 7s (attempt 2 of 3)"),
        (StepStatus.RUNNING, "Preparing the dataset (queued, 1s)"),
    ]


async def test_relay_collapses_many_reports_from_one_step_while_blocked() -> None:
    """A step that reports many times before the stream reads any of them
    leaves only its latest report waiting, so a fast run never grows the
    stream's queue past one report per step."""
    translator, _ = _progress_translator()
    relay = Relay(translator)
    for tick in range(50):
        relay.emit(_progress_event("only-step", f"tick {tick}"))
    segment = asyncio.get_running_loop().create_future()
    segment.set_result(None)

    frames = [frame async for frame in relay.frames(segment)]

    assert [(f.status, f.detail) for f in frames] == [(StepStatus.RUNNING, "tick 49")]


class _HoldsGetData(ScriptedSurface):
    """`ScriptedSurface`, whose `get_data` sends no report of its own and
    answers only once `release` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if op == "get_data":
            await self.release.wait()
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


async def test_a_plan_step_opens_its_running_line_before_its_call_answers(
    pg_engine: AsyncEngine,
) -> None:
    """The surface sends no report and answers only once the test has seen
    the step's running frame, so that frame can come only from the start
    the executor reports before the call. It gives the step's place on the
    card first, then the card row's description."""
    surface = _HoldsGetData()
    models = scripted_models(
        orchestrator=[reply(plan_call("kenya life expectancy")), reply(text_part("Charted."))]
    )
    nodes = plan_nodes(
        scripted_orchestrator(),
        models,
        run_ledger=InMemoryRunLedger(),
        tool_surface=surface,
        executor=describes,
    )
    driver = TurnDriver(pg_engine, graph=opening_graph(nodes))
    card = (await driver.turn("kenya life expectancy")).pause
    translator = Translator(
        conversation=ConversationState(conversation_id="s"),
        recorder=RecordingExecutor(_dummy_executor, store=unconnected_store()),
    )
    relay = Relay(translator)
    driver.observe = relay.emit
    held: list[Any] = []

    run = asyncio.create_task(driver.answer(approve_answer(card.payload["revision"]), to=card))
    async with asyncio.timeout(10):
        async for frame in relay.frames(run):
            if frame.event == "activity.step" and frame.tool and not surface.release.is_set():
                held.append(frame)
                surface.release.set()
    await run

    assert [(frame.tool, frame.status, frame.detail) for frame in held] == [
        (
            "get_data",
            StepStatus.RUNNING,
            "step 1 of 2 \u00b7 life expectancy at birth in Kenya, 1960 to 2023",
        )
    ]


def _record_call(translator: Translator, step_id: str) -> None:
    """Record a call outside the plan's steps, with an Activity line of its
    own, as the executor's recorder takes it."""
    translator._recorder.record_step(
        tool="get_data", args={}, result={"outcome": "ok", "summary": "done"}, step_id=step_id
    )


async def test_a_stream_behind_the_run_shows_each_call_where_it_happened() -> None:
    """Each event takes the calls recorded before it as the segment emits
    it, so a call recorded after an event is shown after that event's own
    frames, however far the stream falls behind."""
    translator, _surface_recorder = _progress_translator()
    relay = Relay(translator)
    _record_call(translator, "first")
    relay.emit(NodeDone("approve", "approved", {"v": 1}))
    _record_call(translator, "second")
    relay.emit(NodeDone("execute", "ok", {"frame_refs": []}))
    segment = asyncio.get_running_loop().create_future()
    segment.set_result(None)

    frames = [frame async for frame in relay.frames(segment)]

    assert [(f.label, f.status) for f in frames] == [
        ("Fetching data", StepStatus.COMPLETE),
        ("Starting the plan", StepStatus.RUNNING),
        ("Starting the plan", StepStatus.COMPLETE),
        ("Fetching data", StepStatus.COMPLETE),
        ("Reading the plan's results", StepStatus.RUNNING),
    ]


def test_a_drain_that_empties_the_queue_keeps_the_counts_the_queued_events_hold() -> None:
    """Every event's mark counts from the first record appended, so a
    drain that takes every record leaves the counts where they were: the
    record appended next is the second, and an event marked before it
    takes nothing."""
    records = _Records()
    records.append(_surface_record("debt", {"outcome": "ok"}))
    assert [record.step_id for record in records.take("c1", 1)] == ["debt"]

    records.append(_surface_record("pop", {"outcome": "ok"}))

    assert records.count("c1") == 2
    assert records.take("c1", 1) == []
    assert [record.step_id for record in records.take("c1", 2)] == ["pop"]


def test_the_end_of_a_segment_s_stream_owner_drops_the_conversation_s_counts() -> None:
    """Once the owner ends, no event of its segment is left to drain, so
    the recorders drop the conversation's records and counts, and keep
    another conversation's. The segment has ended, so a call made under it
    afterwards is dropped."""
    translator, surface_recorder = _progress_translator()
    recorder = translator._recorder
    for conversation in ("c1", "c2"):
        current_conversation_id.set(conversation)
        recorder.record_step(tool="get_data", args={}, result={"outcome": "ok"}, step_id="s")
        surface_recorder._records.append(
            ExecutorRecord(
                tool="get_data", args={}, result={}, duration_ms=1, conversation=conversation
            )
        )
    current_conversation_id.set("c1")
    recorder.drain("c1", 1)
    runner = cast(Any, SimpleNamespace(recorder=recorder, surface_recorder=surface_recorder))

    _close_work(ConversationState(conversation_id="c1"), asyncio.Event(), runner)
    # A call the ended segment left running records nothing once it ends.
    recorder.record_step(tool="get_data", args={}, result={"outcome": "ok"}, step_id="late")

    for records in (recorder._records, surface_recorder._records):
        assert (records.count("c1"), records.count("c2")) == (0, 1)
        assert "c1" not in {*records._appended, *records._taken}
        assert [record.conversation for record in records.items] == ["c2"]


async def test_a_call_recorded_after_a_drain_shows_after_the_events_marked_before_it() -> None:
    """The stream's owner drains the first event's call before the segment
    records its next one, and the second event, marked before that call,
    still shows its own frames first."""
    translator, surface_recorder = _progress_translator()
    marks = EventRecords(translator._recorder, surface_recorder)
    _record_call(translator, "first")
    approved = marks.recorded(NodeDone("approve", "approved", {"v": 1}))
    executed = marks.recorded(NodeDone("execute", "ok", {"frame_refs": []}))

    frames = await translator.translate_recorded(*approved)
    _record_call(translator, "second")
    answered = marks.recorded(NodeDone("answer", "done", {}))
    for event in (executed, answered):
        frames.extend(await translator.translate_recorded(*event))

    assert [(f.label, f.status) for f in frames] == [
        ("Fetching data", StepStatus.COMPLETE),
        ("Starting the plan", StepStatus.RUNNING),
        ("Starting the plan", StepStatus.COMPLETE),
        ("Reading the plan's results", StepStatus.RUNNING),
        ("Fetching data", StepStatus.COMPLETE),
    ]


async def test_the_stream_sends_each_event_as_the_segment_emits_it() -> None:
    """An event's frames go out while the segment still runs, and the
    stream ends once the segment is done and every event it emitted is
    sent."""
    translator, _ = _progress_translator()
    relay = Relay(translator)
    release = asyncio.Event()

    async def segment() -> None:
        relay.emit(_progress_event("debt", "Preparing the dataset (queued, 1s)"))
        await release.wait()
        relay.emit(_progress_event("pop", "Preparing the dataset (queued, 1s)"))

    task = asyncio.create_task(segment())
    stream = relay.frames(task)

    first = await asyncio.wait_for(anext(stream), timeout=5)
    release.set()
    rest = [frame async for frame in stream]

    assert not task.cancelled()
    assert [(f.tool, f.detail) for f in (first, *rest)] == [
        ("get_data", "Preparing the dataset (queued, 1s)"),
        ("get_data", "Preparing the dataset (queued, 1s)"),
    ]
    assert first.step_id != rest[0].step_id


async def test_a_failed_turn_ends_on_the_sentence_of_its_fault() -> None:
    """The turn loop reports a node that raised as the turn's failure, and
    the stream ends on its error frame, read as `harness.studio.translate.fatal.stream_fatal` reads
    it."""
    translator = _translator()
    fault = ResolverError("search refused", refusal={"code": "rate_limited"})

    (frame,) = await translated(translator, TurnFailed(node="orchestrate", error=fault))

    expected = stream_fatal(ConversationState(conversation_id="c1"), fault)
    assert frame.event == "error"
    assert frame.error == expected.error


_OPS_FRAME = {"spec_id": "ops_" + "a" * 32, "content_version": "ocv_" + "b" * 32}


@pytest.mark.parametrize(
    ("tool", "args", "label"),
    [
        ("compare", {"right_frame_ref": _OPS_FRAME, "operation": "sum"}, "Adding values"),
        ("compare", {"right_frame_ref": _OPS_FRAME, "operation": "difference"}, "Comparing"),
        (
            "share_of",
            {"denominator_frame_ref": _OPS_FRAME, "operation": "quotient"},
            "Dividing values",
        ),
        ("share_of", {"denominator_frame_ref": _OPS_FRAME}, "Calculating shares"),
    ],
    ids=["compare-sum", "compare-difference", "share_of-quotient", "share_of-share"],
)
async def test_a_step_the_plan_names_no_label_for_is_labelled_by_the_verb_it_computes(
    tool: str, args: dict[str, Any], label: str
) -> None:
    """The Activity fallback names what the step computes, read off its
    arguments (`step_verb`, as `harness.graph.answer.settled_steps` reads
    them): a `compare` adding its sides reads "Adding values"."""
    translator, _ = _progress_translator()
    arguments = {"frame_ref": _OPS_FRAME, **args}
    answered = ToolCallResult(is_error=False, structured_content={"rows": 1}, text="d")

    (final,) = await translated(
        translator,
        _settled("debt", tool=tool, verb=step_verb(tool, arguments), result=answered),
    )

    assert (final.label, final.tool) == (label, tool)


_SUM_ARGS = {"frame_ref": _OPS_FRAME, "right_frame_ref": _OPS_FRAME, "operation": "sum"}


_TRANSPORT = classed_sentence("transport_failed", "do_not_retry")
_OVER_CEILING = _refused_call("over_ceiling", "correct_and_retry", {"max_rows": 10})
_OVER_CEILING_SENTENCE = failure_sentence("over_ceiling", "correct_and_retry", {"max_rows": 10})


@pytest.mark.parametrize(
    ("opened", "settled", "expected"),
    [
        pytest.param(
            "get_data",
            _settled("debt", result=_step_answer("done"), duration_ms=1),
            (StepStatus.COMPLETE, "Fetching data", "done", 1),
            id="complete-on-its-own-call",
        ),
        pytest.param(
            "get_data",
            _settled("debt", result=_OVER_CEILING, duration_ms=3),
            (StepStatus.FAILED, "Fetching data", _OVER_CEILING_SENTENCE, 3),
            id="refused-by-its-own-call",
        ),
        pytest.param(
            "get_data",
            _settled(
                "debt",
                failure={"code": "empty_answer", "retry_mode": "do_not_retry", "fix": None},
                duration_ms=1,
            ),
            (
                StepStatus.FAILED,
                "Fetching data",
                classed_sentence("empty_answer", "do_not_retry"),
                1,
            ),
            id="refused-after-its-call-answered",
        ),
        pytest.param(
            "compare",
            _settled(
                "debt",
                tool="compare",
                verb="sum_of",
                failure={"code": "transport_failed", "retry_mode": "do_not_retry", "fix": None},
                duration_ms=200,
            ),
            (StepStatus.FAILED, "Adding values", _TRANSPORT, 200),
            id="cut-off-mid-call",
        ),
        pytest.param(
            "get_data",
            _settled("debt", failure={"code": "transport_failed", "retry_mode": "do_not_retry"}),
            (StepStatus.FAILED, "Fetching data", _TRANSPORT, None),
            id="an-ending-only-the-outcome-states",
        ),
        pytest.param(
            None,
            _settled(
                "debt",
                failure={"code": "surface_changed", "retry_mode": "do_not_retry"},
                duration_ms=0,
            ),
            (
                StepStatus.FAILED,
                "Fetching data",
                classed_sentence("surface_changed", "do_not_retry"),
                0,
            ),
            id="stopped-before-its-call",
        ),
        pytest.param(
            None,
            _settled("debt", result=_step_answer("done"), duration_ms=1),
            (StepStatus.COMPLETE, "Fetching data", "done", 1),
            id="carried-on-with-no-progress",
        ),
        pytest.param(None, _settled("debt"), None, id="finished-in-an-earlier-drive"),
    ],
)
async def test_a_plan_steps_line_closes_once_on_its_ending(
    opened: str | None,
    settled: StepSettled,
    expected: tuple[StepStatus, str, str, int | None] | None,
) -> None:
    """A plan step's ending closes its line once, on the wire id and label
    the line opened with, timed by the ending, else from the line's opening,
    else 0. A complete line states its call's answer, and a failed one its
    own call's refusal or the ending's terms. A step with neither a line nor
    an answer sends nothing for a complete ending."""
    translator, _ = _progress_translator()
    running = (
        await translated(
            translator,
            _progress("debt", tool=opened, verb="sum_of" if opened == "compare" else None),
        )
        if opened is not None
        else []
    )

    frames = await translated(translator, settled)

    if expected is None:
        assert frames == []
        return
    (final,) = frames
    status, label, detail, duration_ms = expected
    assert (final.status, final.label, final.detail, final.plan_step_id) == (
        status,
        label,
        detail,
        "debt",
    )
    assert is_user_sentence(final.detail) or status is StepStatus.COMPLETE
    if duration_ms is None:
        assert final.duration_ms is not None
    else:
        assert final.duration_ms == duration_ms
    if running:
        assert final.step_id == running[0].step_id
        assert final.label == running[0].label


async def test_a_run_that_raises_closes_each_open_line_failed_with_the_turns_error() -> None:
    """A run that raises gives no ending for a step whose own call raised.
    The finished step closes complete and the refused one with its tool's
    refusal on their endings, and each line still open closes failed with
    the sentence of the turn's error, before it."""
    translator, _ = _progress_translator()
    (done,) = await translated(translator, _progress_event("debt", "Preparing the dataset"))
    (refused,) = await translated(translator, _progress_event("pop", "Preparing the dataset"))
    (cut,) = await translated(translator, _progress_event("s2", "Preparing the dataset"))
    settled = [
        *await translated(translator, _settled("debt", result=_step_answer("done"))),
        *await translated(translator, _settled("pop", result=_OVER_CEILING)),
    ]

    *closing, fatal = await translated(
        translator, TurnFailed(node="execute", error=RunAbandonedError("run_x"))
    )

    assert [(f.step_id, f.status, f.detail) for f in settled] == [
        (done.step_id, StepStatus.COMPLETE, "done"),
        (refused.step_id, StepStatus.FAILED, _OVER_CEILING_SENTENCE),
    ]
    assert [(f.step_id, f.status, f.detail) for f in closing] == [
        (cut.step_id, StepStatus.FAILED, fatal.error.detail)
    ]
    assert fatal.event == "error"


@pytest.mark.parametrize(
    ("ending", "detail"),
    [
        pytest.param(
            _settled("debt", result=_OVER_CEILING), _OVER_CEILING_SENTENCE, id="its-tools-refusal"
        ),
        pytest.param(
            None, classed_sentence("ledger_unavailable", "do_not_retry"), id="the-runs-code"
        ),
    ],
)
async def test_a_line_the_ledger_fault_leaves_open_states_its_own_calls_refusal(
    ending: StepSettled | None, detail: str
) -> None:
    """A ledger fault hands the run back with no outcome. A step the run
    recorded refused closes on its ending with its tool's refusal, terms and
    fix, before the hand-back; a step with no ending closes there with the
    run's code."""
    translator, _ = _progress_translator()
    (running,) = await translated(translator, _progress_event("debt", "Preparing the dataset"))

    frames = [
        *(await translated(translator, ending) if ending is not None else []),
        *await translated(
            translator,
            NodeDone(
                "execute",
                "ok",
                {"frame_refs": [], "run": {"status": "unfinished", "code": "ledger_unavailable"}},
            ),
        ),
    ]

    (closed,) = [f for f in frames if f.tool is not None]
    assert (closed.step_id, closed.status, closed.detail) == (
        running.step_id,
        StepStatus.FAILED,
        detail,
    )


async def test_two_runs_a_seed_carries_on_with_a_shared_step_id_keep_their_own_lines() -> None:
    """`seed` carries on two runs whose plans both name `step_1` and
    `step_2`. The first run's `step_1` closes a line on its answer. The
    second run's `step_2`, complete with no call this drive, sends nothing,
    and its `step_1` opens a line of its own stating its own answer."""
    translator, _ = _progress_translator()
    (first,) = await translated(
        translator, replace(_settled("step_1", result=_step_answer("a")), run_id="run_1")
    )

    skipped = await translated(translator, replace(_settled("step_2"), run_id="run_2"))
    (second,) = await translated(
        translator, replace(_settled("step_1", result=_step_answer("b")), run_id="run_2")
    )

    assert skipped == []
    assert (first.detail, second.detail) == ("a", "b")
    assert second.step_id != first.step_id


class _HangingSurface(_UnreachableSurface):
    """A `ToolSurface` whose call never returns, until cancelled."""

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


async def _cancel_mid_call(surface_recorder: RecordingSurface, *, step_id: str) -> None:
    """Start `step_id`'s call through `surface_recorder`, then cancel it
    before it returns, as a step budget, a Stop or a disconnect does."""

    async def call() -> None:
        current_step_id.set(step_id)
        await surface_recorder.call_tool(op="get_data", arguments={})

    task = asyncio.create_task(call())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_call_abandoned_mid_flight_leaves_nothing_once_its_segment_drains() -> None:
    """A Stop or a disconnect cancels the call and ends the segment, whose
    `finally` drains the recorder. Nothing of the abandoned call is left for
    a later segment to report."""
    surface_recorder = RecordingSurface(_HangingSurface())
    current_conversation_id.set("c1")

    await _cancel_mid_call(surface_recorder, step_id="debt")

    assert surface_recorder.drain("c1") == []


@pytest.mark.parametrize(
    ("step_id", "detail"),
    [
        (
            "seeds",
            "The datasets from Search could not be used, so the answer starts from your question",
        ),
        ("seed-1", "This Search result was left out"),
    ],
)
async def test_a_failed_seed_step_says_in_plain_words_what_happened_to_the_datasets(
    step_id: str, detail: str
) -> None:
    """A seed is taken before the agent runs, so its step is where the user
    learns a dataset they brought was not used; its refusal stays off the wire."""
    current_conversation_id.set("c1")
    translator = _translator()
    refusal = {"code": "seed_duplicate", "message": "seed 1 names the dataset seed 0 names"}
    translator._recorder.record_step(
        tool=SEED_STEP_TOOL,
        args={"seed": 1},
        result={"outcome": "refusal", "refusal": refusal},
        step_id=step_id,
    )

    (frame,) = await translator._drain_recorder()

    assert (frame.status, frame.detail) == (StepStatus.FAILED, detail)


# --- the recorder's components ------------------------------------------------


def _written_component(
    component_id: str = "cmp_test0001",
    *,
    revision: int = 1,
    title: str = "Life expectancy in Nigeria",
    labels: tuple[str, ...] = ("Nigeria",),
) -> dict[str, Any]:
    """A platform-shaped `write_component` result: the wire fields of
    `component.created` minus event/seq, one `FactSeries` per label."""
    series = [{"id": label.lower(), "label": label, "point_count": 64} for label in labels]
    return {
        "component_id": component_id,
        "revision": revision,
        "type": "line_chart",
        "catalog_version": "2026.8.0",
        "min_catalog_version": "2026.8.0",
        "payload": resolved_revision(
            "line_chart", component_id=component_id, revision=revision, title=title
        ),
        "fact_summary": {
            "component_id": component_id,
            "revision": revision,
            "series": series,
            "attribution": {
                "label": "WDI · 1 indicator(s)",
                "source_count": 1,
                "indicator_count": 1,
            },
            "window": {"start": "1960", "end": "2023"},
        },
        "provenance": {
            "inputs": [{"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "1" * 32}],
            "sources": [{"id": "src_test", "name": "Test source", "licence": "CC BY 4.0"}],
            "freshness": {
                "data_through": "2023",
                "last_refreshed": "2026-06-30",
                "partial_period": False,
            },
            "warnings": [],
            "generated_at": "2026-01-01T00:00:00Z",
            "citation": "Test source (2026).",
        },
    }


# --- `_component_frames`: the one place validation, landing and framing meet --


async def _component_frames_of(
    translator: Translator,
    component: dict[str, Any],
    *,
    land: bool,
    write_token: str | None = None,
    card_lineage: CardLineage | None = None,
) -> list[Any]:
    """`Translator._component_frames` for a component that passed the wire contract."""
    return await translator._component_frames(
        component,
        land=land,
        created=component_created(component, step_id="s1"),
        write_token=write_token,
        card_lineage=card_lineage,
    )


async def test_component_frames_lands_and_appends(pg_engine: AsyncEngine) -> None:
    """`land=True`: an append, which also streams both frames, and a turn line naming the
    plan step the card draws."""
    current_conversation_id.set("c1")
    store, conversation = await _stored_conversation(pg_engine)
    translator = Translator(
        conversation=conversation, recorder=RecordingExecutor(_dummy_executor, store=store)
    )
    await store.mutate_composition(
        "principal",
        "c1",
        lambda manifest, _components: next_manifest(None, [], actor=CompositionActor.MODEL),
    )

    landing = ExecutorRecord(
        tool="write_component",
        args={"intent": {}},
        result={"outcome": "ok", "component": _written_component("cmp_two")},
        duration_ms=1,
        conversation="c1",
        land=True,
        plan_step=PlanStepRef("rev_a", "sum"),
    )
    frames = await translator._record_frames([landing])

    events = [f.event for f in frames if f.event != "activity.step"]
    assert events == ["component.created", "composition.updated"]
    (card,) = translator._conversation.turn.components
    assert (card["action"], card["plan_step"]) == ("created", ["rev_a", "sum"])


async def test_a_step_that_removes_a_card_and_draws_one_streams_each_write_s_own_manifest(
    pg_engine: AsyncEngine,
) -> None:
    """`remove_cards` writes the composition as its tool runs and a drawn
    card lands when its record drains, so one model step holding both calls
    writes twice. Each `composition.updated` carries the manifest its own
    write produced, and revisions rise along the stream."""
    current_conversation_id.set("c1")
    drawn = _written_component("cmp_new")

    async def executor(*, tool: str, args: dict[str, object], on_progress=None) -> dict[str, Any]:
        del tool, args, on_progress
        return {"outcome": "ok", "component": drawn}

    store, conversation = await _stored_conversation(pg_engine)
    for held in ("cmp_01", "cmp_02"):
        await store.mutate_composition(
            "principal",
            "c1",
            _on_canvas(
                conversation,
                lambda held=held: land_component(conversation, _written_component(held)),
            ),
        )
    start = conversation.composition.revision
    recorder = RecordingExecutor(executor, store=store)
    translator = Translator(conversation=conversation, recorder=recorder)
    calls = {"remove_cards": {"removed": ["cmp_01"]}, "make_charts": {"charts": [{"title": "t"}]}}

    await store.mutate_composition(
        "principal",
        "c1",
        _on_canvas(conversation, lambda: remove_cards(conversation, ["cmp_01"], all_cards=False)),
    )
    await recorder(tool="write_component", args={})
    recorder.land_component(drawn)
    frames = [
        *await translated(
            translator,
            ModelResponded(
                parts=tuple(
                    types.Part(function_call=types.FunctionCall(id=name, name=name, args={}))
                    for name in calls
                )
            ),
        ),
        *await translated(
            translator,
            ToolsAnswered(
                answers=tuple(
                    types.FunctionResponse(id=name, name=name, response=answer)
                    for name, answer in calls.items()
                ),
                state={},
            ),
        ),
    ]

    updates = [f.manifest for f in frames if getattr(f, "event", None) == "composition.updated"]
    assert [manifest.revision for manifest in updates] == [start + 1, start + 2]
    assert [[block.component_id for block in manifest.blocks] for manifest in updates] == [
        ["cmp_02"],
        ["cmp_02", "cmp_new"],
    ]
    assert conversation.composition == updates[-1]
    # The removal's manifest leads the drained card, and the card's own
    # manifest follows it. The `remove_cards` step closes after both, with
    # the other responses of its event.
    order = [
        f.event if f.event != "activity.step" else f"{f.tool}:{f.status.value}"
        for f in frames
        if f.event != "activity.step"
        or (f.tool == "remove_cards" and f.status is StepStatus.COMPLETE)
    ]
    assert order == [
        "composition.updated",
        "component.created",
        "composition.updated",
        "remove_cards:complete",
    ]


def _call(tool: str, args: Mapping[str, Any] | None = None) -> ModelResponded:
    """A model response making one call of `tool`, under the id `tool`."""
    return ModelResponded(
        parts=(types.Part(function_call=types.FunctionCall(id=tool, name=tool, args=args or {})),)
    )


_DRAWING = _call("make_charts", {"charts": [{"frame": "f", "type": "stat_card", "title": "Aid"}]})


async def _held_removal(engine: AsyncEngine) -> tuple[StudioStore, Translator, list[Any]]:
    """A translator for a request with `hold_removals` whose agent removed
    `cmp_01` of two cards, and the frames up to the answer of that removal,
    which hold its canvas update."""
    current_conversation_id.set("c1")
    store, conversation = await _stored_conversation(engine)
    for held in ("cmp_01", "cmp_02"):
        await store.mutate_composition(
            "principal",
            "c1",
            _on_canvas(
                conversation,
                lambda held=held: land_component(conversation, _written_component(held)),
            ),
        )
    translator = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_dummy_executor, store=store),
        hold_removals=True,
    )
    frames = await translated(translator, _call("remove_cards"))
    await store.mutate_composition(
        "principal",
        "c1",
        _on_canvas(conversation, lambda: remove_cards(conversation, ["cmp_01"], all_cards=False)),
    )
    answer = types.FunctionResponse(
        id="remove_cards", name="remove_cards", response={"removed": ["cmp_01"]}
    )
    frames += await translated(translator, ToolsAnswered(answers=(answer,), state={}))
    return store, translator, frames


@pytest.mark.parametrize("ending", ["draws", "draws-none", "answers", "done", "pause", "error"])
async def test_a_removal_shows_beside_the_next_drawing_line_or_as_the_segment_ends(
    pg_engine: AsyncEngine, ending: str
) -> None:
    """The canvas update of a removal waits through the removal's answer, so
    the removed cards stay on screen until the cards replacing them are
    announced. It goes out right after the next response's `make_charts`
    line that announces a card. A `make_charts` call that announces none,
    and a response that only answers in text, streamed delta by delta,
    leave the update held. When the segment ends with it held, on
    `done`, a pause or a failure, the translator gives it, once, to the
    stream's owner to send before the ending frame (`release_removal`,
    which the work's `owed` hands over)."""
    _, translator, held = await _held_removal(pg_engine)
    match ending:
        case "draws":
            frames = await translated(translator, _DRAWING)
        case "draws-none":
            frames = await translated(translator, _call("make_charts", {"charts": []}))
        case "answers":
            frames = [
                *await translated(translator, TextDelta("Do")),
                *await translated(translator, TextDelta("ne.")),
                *await translated(translator, ModelResponded(parts=(types.Part(text="Done."),))),
            ]
        case "done":
            frames = await translator.finish()
        case "pause":
            frames = await translated(translator, _pause("ask", {"questions": [_asked(1)]}))
        case _:
            frames = await translated(
                translator, TurnFailed(node="orchestrate", error=RuntimeError("boom"))
            )
    owed = translator.release_removal()

    assert "composition.updated" not in [f.event for f in held]
    events = [
        f"{f.tool}:{f.status.value}" if f.event == "activity.step" else f.event for f in frames
    ]
    sent = [f.manifest for f in [*frames, *owed] if f.event == "composition.updated"]
    assert [[b.component_id for b in manifest.blocks] for manifest in sent] == [["cmp_02"]]
    assert translator.release_removal() == []
    texts = [f.text for f in frames if f.event == "message.delta"]
    match ending:
        case "draws":
            shown = events.index("composition.updated")
            assert events[shown - 1] == "make_charts:running"
        case "answers":
            # Each delta is its own frame, sent as it streams, and the update
            # waits for the segment's end.
            assert texts == ["Do", "ne."]
            assert "composition.updated" not in events
        case _:
            assert "composition.updated" not in events


def _responding(*calls: tuple[str, str]) -> ModelResponded:
    """A model response making each `(id, tool)` call."""
    return ModelResponded(
        parts=tuple(
            types.Part(function_call=types.FunctionCall(id=call_id, name=tool, args={}))
            for call_id, tool in calls
        )
    )


def _answering(*calls: tuple[str, str]) -> ToolsAnswered:
    return ToolsAnswered(
        answers=tuple(
            types.FunctionResponse(id=call_id, name=tool, response={"ok": True})
            for call_id, tool in calls
        ),
        state={},
    )


@pytest.mark.parametrize(
    ("again", "draws"),
    [(False, True), (False, False), (True, True)],
    ids=["draws-two-responses-on", "never-draws", "two-removals-then-draws"],
)
async def test_a_held_removal_waits_through_responses_that_draw_nothing(
    pg_engine: AsyncEngine, again: bool, draws: bool
) -> None:
    """With `hold_removals`, a turn removes a card and searches in one
    response, reads and fetches in the next, removing the other card too
    when `again`, then draws or answers in text. A response that draws
    nothing releases nothing: one update goes out right after the drawing
    line, carrying every removal so far, or, when nothing is drawn, as the
    segment ends (`release_removal`)."""
    current_conversation_id.set("c1")
    store, conversation = await _stored_conversation(pg_engine)
    for held in ("cmp_01", "cmp_02"):
        await store.mutate_composition(
            "principal",
            "c1",
            _on_canvas(
                conversation,
                lambda held=held: land_component(conversation, _written_component(held)),
            ),
        )
    translator = Translator(
        conversation=conversation,
        recorder=RecordingExecutor(_dummy_executor, store=store),
        hold_removals=True,
    )

    async def remove(card: str) -> None:
        await store.mutate_composition(
            "principal",
            "c1",
            _on_canvas(conversation, lambda: remove_cards(conversation, [card], all_cards=False)),
        )

    first = (("r1", "remove_cards"), ("s1", "search"))
    frames = await translated(translator, _responding(*first))
    await remove("cmp_01")
    frames += await translated(translator, _answering(*first))
    second = (("f1", "fetch"), *((("r2", "remove_cards"),) if again else ()))
    frames += await translated(translator, _responding(*second))
    if again:
        await remove("cmp_02")
    frames += await translated(translator, _answering(*second))
    frames += await translated(
        translator,
        _DRAWING if draws else ModelResponded(parts=(types.Part(text="Done."),)),
    )
    owed = translator.release_removal()

    events = [
        f"{f.tool}:{f.status.value}" if f.event == "activity.step" else f.event for f in frames
    ]
    sent = [f.manifest for f in [*frames, *owed] if f.event == "composition.updated"]
    assert [[b.component_id for b in m.blocks] for m in sent] == [[] if again else ["cmp_02"]]
    if draws:
        shown = events.index("composition.updated")
        assert events[shown - 1] == "make_charts:running"
    else:
        assert "composition.updated" not in events


@pytest.mark.parametrize("hold", [True, False], ids=["held", "unheld"])
async def test_a_held_removal_stays_owed_when_the_replacing_cards_write_raises(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, hold: bool
) -> None:
    """A card landing in the drain that would release a held removal writes
    the canvas after the removal's update is built. A write that raises, as
    on a lost lease or database connection, discards that drain's frames, so
    the update is owed when the stream settles (`release_removal`). On a
    stream without `hold_removals` the drain that took the removal raises
    the same way, and the removal stays marked on the conversation, so the
    next stream of the turn reports it at its first drain."""
    if hold:
        store, translator, _ = await _held_removal(pg_engine)
    else:
        current_conversation_id.set("c1")
        store, conversation = await _stored_conversation(pg_engine)
        for held in ("cmp_01", "cmp_02"):
            await store.mutate_composition(
                "principal",
                "c1",
                _on_canvas(
                    conversation,
                    lambda held=held: land_component(conversation, _written_component(held)),
                ),
            )
        await store.mutate_composition(
            "principal",
            "c1",
            _on_canvas(
                conversation, lambda: remove_cards(conversation, ["cmp_01"], all_cards=False)
            ),
        )
        translator = Translator(
            conversation=conversation, recorder=RecordingExecutor(_dummy_executor, store=store)
        )

    async def lost(*args: object, **kwargs: object) -> list[Any]:
        raise ConnectionError("the database connection dropped")

    monkeypatch.setattr(translator, "_component_frames", lost)
    landing = ExecutorRecord(
        tool="write_component",
        args={"intent": {}},
        result={"outcome": "ok", "component": _written_component("cmp_03")},
        duration_ms=1,
        conversation="c1",
        land=True,
    )

    with pytest.raises(ConnectionError):
        await translator._record_frames([landing])
    if hold:
        owed = translator.release_removal()
    else:
        assert translator.release_removal() == []
        following = Translator(
            conversation=translator._conversation,
            recorder=RecordingExecutor(_dummy_executor, store=store),
        )
        owed = [f for f in await following._record_frames([]) if f.event == "composition.updated"]

    assert [[b.component_id for b in f.manifest.blocks] for f in owed] == [["cmp_02"]]


@pytest.mark.parametrize("kind", [["stat_card"], {"type": "stat_card"}], ids=["list", "object"])
async def test_a_chart_type_that_is_not_a_string_announces_no_card(kind: object) -> None:
    """The `make_charts` line announces the cards its call asks for before
    the tool validates the model's arguments. An entry whose type is not a
    string is left out, raising nothing, so the tool's validation answers
    the model, and the entry beside it is announced under its own index."""
    charts = [
        {"frame": "f", "type": kind, "title": "Aid"},
        {"frame": "f", "type": "stat_card", "title": "Aid (2)"},
    ]

    frames = await translated(_translator(), _call("make_charts", {"charts": charts}))

    (line,) = [f for f in frames if f.event == "activity.step" and f.tool == "make_charts"]
    assert [(c.placeholder_id.rsplit(".", 1)[1], c.title) for c in line.coming or ()] == [
        ("1", "Aid (2)")
    ]


async def test_a_held_removal_shows_a_canvas_edit_made_while_it_was_held(
    pg_engine: AsyncEngine,
) -> None:
    """A `/composition` edit committed while the removal's update is held,
    here a pin, is on the update that goes out: never undone on screen."""
    store, translator, _ = await _held_removal(pg_engine)

    def pin(manifest: CompositionManifest | None, _components: object) -> CompositionManifest:
        assert manifest is not None
        blocks = [block.model_copy(update={"pinned": True}) for block in manifest.blocks]
        return next_manifest(manifest, blocks, actor=CompositionActor.USER)

    pinned = await store.mutate_composition("principal", "c1", pin)
    assert isinstance(pinned, CompositionManifest)
    frames = await translated(translator, _DRAWING)

    (update,) = [f.manifest for f in frames if f.event == "composition.updated"]
    assert update.revision == pinned.revision
    assert [(b.component_id, b.pinned) for b in update.blocks] == [("cmp_02", True)]


async def test_component_frames_land_true_holds_when_auto_add_is_off(
    pg_engine: AsyncEngine,
) -> None:
    """`land=True` against a conversation with `auto_add` off resolves to
    `harness.turn.conversation.state.land_component`'s `"held"`: no block for
    `composition.updated` to report. The held card's digest entry and the
    write token its create returned are stored at once, with no block."""
    current_conversation_id.set("c1")
    store, conversation = await _stored_conversation(pg_engine)
    translator = Translator(
        conversation=conversation, recorder=RecordingExecutor(_dummy_executor, store=store)
    )
    conversation.auto_add = False

    frames = await _component_frames_of(
        translator, _written_component("cmp_two"), land=True, write_token="token-two"
    )

    events = [getattr(f, "event", None) for f in frames]
    assert events == ["component.created"]
    stored = await StudioStore(pg_engine).load("principal", "c1")
    assert stored is not None
    assert stored.composition is None
    assert stored.components["cmp_two"] == conversation.components["cmp_two"]
    assert stored.write_tokens == {"cmp_two": "token-two"}


@pytest.mark.parametrize("auto_add", [True, False], ids=["landed", "held"])
async def test_component_frames_store_a_cards_lineage_only_when_it_lands_on_the_canvas(
    pg_engine: AsyncEngine, auto_add: bool
) -> None:
    """A card that lands commits its frame lineage with its block; a held
    card, which writes no block, stores none."""
    current_conversation_id.set("c1")
    store, conversation = await _stored_conversation(pg_engine)
    translator = Translator(
        conversation=conversation, recorder=RecordingExecutor(_dummy_executor, store=store)
    )
    conversation.auto_add = auto_add
    lineage = CardLineage(
        component_id="cmp_two",
        frame=("ops_f", "ocv_f"),
        lineage=(ProvenanceInput("spec_a", "cv_a", {"citation": {"text": "a"}}),),
        stat_var_count=1,
    )

    await _component_frames_of(
        translator, _written_component("cmp_two"), land=True, card_lineage=lineage
    )

    stored = await store.card_lineage("principal", "c1", component_id="cmp_two")
    assert stored == (lineage if auto_add else None)


async def test_component_frames_land_false_emits_only_component_created() -> None:
    """`land=False` marks a write `make_charts` did not stamp to land. It
    skips `harness.turn.conversation.state.land_component` entirely. The component
    streams, no block lands for it, and the canvas is untouched."""
    current_conversation_id.set("c1")
    translator = _translator()
    before = translator._conversation.composition

    frames = await _component_frames_of(translator, _written_component("cmp_two"), land=False)

    events = [getattr(f, "event", None) for f in frames]
    assert events == ["component.created"]
    assert translator._conversation.composition is before
    assert translator._conversation.turn.components == []


# --- `RecordingExecutor.land_component`: stamps the record, decides nothing -


def test_land_component_stamps_land_on_the_matching_record() -> None:
    """`land_component` only stamps the record whose result carries this
    exact component object (found by identity) -- it never resolves a
    conversation and never mutates a canvas; `_component_frames`, draining
    later, is what does the real work from what it stamps."""
    recorder = RecordingExecutor(_dummy_executor, store=unconnected_store())
    component = _written_component("cmp_two", labels=("Nigeria", "Guatemala"))
    recorder._records.append(
        ExecutorRecord(
            tool="write_component",
            args={"intent": {}},
            result={"outcome": "ok", "component": component},
            duration_ms=1,
            conversation="c1",
        )
    )

    recorder.land_component(component, plan_step=PlanStepRef("rev_a", "sum"), part="spec_a")

    [record] = recorder._records.items
    assert (record.land, record.plan_step, record.part) == (
        True,
        PlanStepRef("rev_a", "sum"),
        "spec_a",
    )


def test_land_component_is_a_silent_no_op_with_no_matching_record() -> None:
    """A component with no matching record (this capability called
    directly, not through `__call__` first) leaves nothing to stamp and
    raises nothing."""
    recorder = RecordingExecutor(_dummy_executor, store=unconnected_store())

    recorder.land_component(_written_component("cmp_two"))


async def test_a_card_on_a_plan_steps_frame_names_the_plan_and_the_step() -> None:
    """A card names the plan step `make_charts` read off its frame's
    registration and the wire id of the approved plan of that step's
    revision, from a translator on another instance too. A frame a replan
    carried forward names the earlier plan it ran in. A card on a frame of
    no plan step names neither, and so does one whose plan the turn approved
    no card of, as a frame registered in an earlier turn has."""
    current_conversation_id.set("c1")
    conversation = ConversationState(conversation_id="c1")
    for seq, (plan_version_id, version) in enumerate((("plan_a", 1), ("plan_b", 2))):
        conversation.record_approved(
            PlanApproved(
                event="plan.approved",
                seq=seq,
                plan_version_id=plan_version_id,
                version=version,
                revision=f"rev_{version}",
                title="ODA to Kenya",
                steps=[],
                choices=[],
            )
        )
    reloaded = ConversationState(conversation_id="c1")
    serialize.apply_delta(reloaded, serialize.serialize_durable(conversation))
    recorder = RecordingExecutor(_dummy_executor, store=unconnected_store())
    translator = Translator(conversation=reloaded, recorder=recorder)
    ref = {"spec_id": "spec_total", "content_version": "cv_1"}
    for name, step in (
        ("total", PlanStepRef("rev_2", "sum")),
        ("carried", PlanStepRef("rev_1", "sum")),
        ("fetched", None),
        ("earlier_turn", PlanStepRef("rev_gone", "sum")),
    ):
        recorder._records.append(
            ExecutorRecord(
                tool="write_component",
                args={"intent": {"type": "line_chart", "frame_ref": ref}},
                result={"outcome": "ok", "component": _written_component(f"cmp_{name}")},
                duration_ms=1,
                conversation="c1",
                plan_step=step,
            )
        )

    frames = await translator._drain_recorder()

    created = {
        f.component_id: f.created_from.model_dump(exclude_none=True, exclude={"step_id"})
        for f in frames
        if f.event == "component.created"
    }
    assert created == {
        "cmp_total": {"plan_version_id": "plan_b", "plan_step_id": "sum"},
        "cmp_carried": {"plan_version_id": "plan_a", "plan_step_id": "sum"},
        "cmp_fetched": {},
        "cmp_earlier_turn": {},
    }


# --- `RecordingExecutor.__call__`: write tokens --------------------------


def _returning(result: dict[str, object]) -> Any:
    async def _executor(
        *, tool: str, args: dict[str, object], on_progress: ProgressCallback | None = None
    ) -> dict[str, object]:
        del tool, args, on_progress
        return dict(result)

    return _executor


async def test_a_create_that_returns_no_write_token_is_logged_at_error_level(
    caplog: pytest.LogCaptureFixture, pg_engine: AsyncEngine
) -> None:
    """That card is rebuilt as a new card on its next edit, so the missing
    token is a defect an operator must see, once per create."""
    store = StudioStore(pg_engine)
    current_conversation_key.set(("alice", "c1"))
    current_conversation_id.set("alice/c1")
    await store.create("alice", "c1")
    component = _written_component("cmp_tokenless")
    recorder = RecordingExecutor(_returning({"outcome": "ok", "component": component}), store=store)

    with caplog.at_level(logging.ERROR, logger="harness.studio.translate.recording"):
        await recorder(tool="write_component", args={"intent": {"title": "x"}})

    errors = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "cmp_tokenless" in errors[0].getMessage()
    assert "alice/c1" in errors[0].getMessage()


async def test_a_v2_create_logs_no_error_for_its_missing_write_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A `/v2` component has no write token and is revised in place without one."""
    component = _written_component("comp_01M6GWWZ42CJ68FDEDEY0VGK0Z")
    recorder = RecordingExecutor(
        _returning({"outcome": "ok", "component": component}), store=unconnected_store()
    )

    with caplog.at_level(logging.ERROR, logger="harness.studio.translate.recording"):
        await recorder(tool="write_component", args={"intent": {"title": "x"}})

    assert not [record for record in caplog.records if record.levelno == logging.ERROR]


async def test_a_revise_returning_no_write_token_logs_nothing(
    caplog: pytest.LogCaptureFixture, pg_engine: AsyncEngine
) -> None:
    """Only a create is issued a token; a revise's reply never carries one."""
    store = StudioStore(pg_engine)
    current_conversation_key.set(("alice", "c1"))
    await store.create("alice", "c1")
    recorder = RecordingExecutor(
        _returning({"outcome": "ok", "component": _written_component("cmp_one", revision=2)}),
        store=store,
    )

    with caplog.at_level(logging.ERROR, logger="harness.studio.translate.recording"):
        await recorder(
            tool="write_component",
            args={"intent": {"title": "x"}, "component_id": "cmp_one", "write_token": "cmw_x"},
        )

    assert not [record for record in caplog.records if record.levelno == logging.ERROR]


async def test_the_record_of_a_revise_leaves_the_write_token_out(
    pg_engine: AsyncEngine,
) -> None:
    store = StudioStore(pg_engine)
    current_conversation_key.set(("alice", "c1"))
    current_conversation_id.set("alice/c1")
    await store.create("alice", "c1")
    recorder = RecordingExecutor(
        _returning({"outcome": "ok", "component": _written_component("cmp_one", revision=2)}),
        store=store,
    )
    args = {"intent": {"title": "x"}, "component_id": "cmp_one", "write_token": "cmw_secret"}

    await recorder(tool="write_component", args=args)

    [record] = recorder.drain("alice/c1")
    assert record.args == {"intent": {"title": "x"}, "component_id": "cmp_one"}
    assert args["write_token"] == "cmw_secret"


# --- `_drain_recorder`: performs the landing `land_component` only stamped -


# --- a refused write never reaches `_component_frames` -----------------------


async def test_a_refused_write_never_reaches_component_frames() -> None:
    """A refusal carries no `component`, so `_drain_recorder` never calls
    `_component_frames` for it -- no `component.created` goes out, and the
    canvas is untouched."""
    current_conversation_id.set("c1")
    translator = _translator()
    before = translator._conversation.composition

    translator._recorder._records.append(
        ExecutorRecord(
            tool="write_component",
            args={"intent": {}},
            result={
                "outcome": "refusal",
                "refusal": {"code": "constraint_violation", "message": "no commensurable unit"},
            },
            duration_ms=1,
            conversation="c1",
        )
    )
    frames = await translator._drain_recorder()

    assert translator._conversation.composition is before
    assert not any(getattr(f, "event", None) == "component.created" for f in frames)
    activity = [f for f in frames if f.event == "activity.step"]
    assert activity and activity[0].status == StepStatus.FAILED


async def test_a_checked_plan_listing_a_whole_first_is_named_by_its_part() -> None:
    """An amendment can list a share's whole before its part. The whole states no
    entities of its own (`whole_of`), so the checking line names the part's data."""
    translator = _translator()
    scripted = scripted_plan("kenya life expectancy", spec_id=None)
    part = next(r for r in scripted.evidence_requirements if isinstance(r, DatasetRequirement))
    whole = DatasetRequirement(
        id="whole",
        decision_ids=part.decision_ids,
        measure="total life expectancy",
        period=part.period,
        whole_of=WholeOf(part=part.id, axis="flow_scope"),
    )
    share = ShareOfRequirement(
        id="share",
        decision_ids=part.decision_ids,
        numerator=RequirementSide(input_id=part.id),
        denominator=RequirementSide(input_id=whole.id),
    )
    plan = Plan(
        question="q", decisions=scripted.decisions, evidence_requirements=(whole, part, share)
    )

    await translated(translator, PlannerStarted(revising=False))
    await translated(translator, _planner_call("propose_plan", question="q"))
    checked = await translated(
        translator,
        _planner_answer(
            "propose_plan",
            {"outcome": "ok", "translation": {"outcome": "ok"}},
            **{PLAN_STATE_KEY: plan.model_dump_json()},
        ),
    )

    assert [f.detail for f in checked] == ["life expectancy at birth for Kenya and 1 more"]


# --- the recorded action survives into the conversation digest ---------------


def _planner_call(name: str, **args: Any) -> PlannerResponse:
    """A planner model response making one call of `name` with `args`."""
    return PlannerResponse(
        parts=(types.Part(function_call=types.FunctionCall(name=name, args=args)),)
    )


def _status_lines(frames: list[Any]) -> list[tuple[str, str, StepStatus]]:
    return [(f.step_id, f.label, f.status) for f in frames]


async def test_each_planner_call_becomes_a_status_line_as_it_happens() -> None:
    """The planner's function-call events arrive as the model finishes a
    call, so each one opens its line then, and completes the line before it.
    `propose_plan` translates the plan before it answers, so its call opens
    the checking line and its response completes that line: the duration
    covers the translation. The completing frame's `detail` names the data of
    the plan the proposal recorded."""
    translator = _translator()
    scripted = scripted_plan("kenya life expectancy", spec_id=None)
    dataset = next(r for r in scripted.evidence_requirements if isinstance(r, DatasetRequirement))
    second = dataset.model_copy(update={"id": "second", "measure": "health spending"})
    plan = Plan(
        question="q",
        decisions=scripted.decisions,
        evidence_requirements=(dataset, second),
    )

    working = await translated(translator, PlannerStarted(revising=False))
    checking = await translated(translator, _planner_call("propose_plan", question="q"))
    checked = await translated(
        translator,
        _planner_answer(
            "propose_plan",
            {"outcome": "ok", "translation": {"outcome": "ok"}},
            **{PLAN_STATE_KEY: plan.model_dump_json()},
        ),
    )
    done = await translated(translator, NodeDone("planner", "ok", {"version": 1}))

    assert _status_lines(working) == [("s0", "Working on a plan", StepStatus.RUNNING)]
    assert _status_lines(checking) == [
        ("s0", "Working on a plan", StepStatus.COMPLETE),
        ("s2", "Checking the plan against the data", StepStatus.RUNNING),
    ]
    assert _status_lines(checked) == [
        ("s2", "Checking the plan against the data", StepStatus.COMPLETE)
    ]
    # A compiled proposal declares the plan ready itself, so no line follows the check.
    assert _status_lines(done) == []
    assert [f.detail for f in checked] == ["life expectancy at birth for Kenya and 1 more"]
    # Studio shows a line as done only once a frame carries `duration_ms`.
    completed = [f for f in checking + checked if f.status is StepStatus.COMPLETE]
    assert all(f.duration_ms is not None for f in completed)
    assert all(f.duration_ms is None for f in working + checking if f.status is StepStatus.RUNNING)


async def test_the_checking_line_is_open_before_the_proposal_is_answered() -> None:
    """Translation runs inside the `propose_plan` call, so the line has to be
    on the wire when the call event arrives, not when the response does; a
    line opened on the response would cover none of the translation."""
    translator = _translator()

    opened = await translated(translator, _planner_call("propose_plan", question="q"))

    assert _status_lines(opened) == [
        ("s0", "Checking the plan against the data", StepStatus.RUNNING)
    ]
    assert await translated(translator, _planner_call("propose_plan", amends_version=1)) == []


@pytest.mark.parametrize("recorded", ["none", "no_datasets"])
async def test_an_accepted_proposal_without_a_translation_still_closes_its_line(
    recorded: str,
) -> None:
    """An accepted proposal whose answer carries no `translation` opens nothing and
    ends the call's line. A response that carries no plan, or a plan with no dataset,
    leaves the closing frame without a `detail`."""
    state = (
        {PLAN_STATE_KEY: Plan(question="q").model_dump_json()} if recorded == "no_datasets" else {}
    )
    translator = _translator()
    await translated(translator, _planner_call("propose_plan", question="q"))

    frames = await translated(
        translator, _planner_answer("propose_plan", {"outcome": "ok"}, **state)
    )

    assert _status_lines(frames) == [
        ("s0", "Checking the plan against the data", StepStatus.COMPLETE)
    ]
    assert frames[0].detail is None


async def test_a_planner_call_other_than_a_proposing_one_adds_no_line() -> None:
    translator = _translator()

    assert await translated(translator, _planner_call("reject_plan")) == []
    assert await translated(translator, _planner_call("get_skill", skill_id="oda-measures")) == []


@pytest.mark.parametrize(
    ("response", "after"),
    [
        (
            _planner_call("propose_plan", question="q"),
            [
                ("s0", "Working on a plan", StepStatus.COMPLETE, None),
                ("s3", "Checking the plan against the data", StepStatus.RUNNING, None),
            ],
        ),
        (
            PlannerResponse(parts=(types.Part(text="weighing the plan", thought=True),)),
            [("s0", "Working on a plan", StepStatus.RUNNING, "")],
        ),
    ],
    ids=["plan call", "no call"],
)
async def test_a_planner_switch_to_the_fallback_model_notes_the_planners_line_until_it_answers(
    response: PlannerResponse, after: list[tuple[str, str, StepStatus, str | None]]
) -> None:
    """The planner's line notes the switch to the fallback model until the
    fallback model's response arrives, which opens its call's line or gives
    the planner's line its own detail back."""
    translator = _translator()
    await translated(translator, PlannerStarted(revising=False))

    noted = await translated(translator, ModelSwitched(model="gemini-3.8-flash", waited_s=10.0))
    answered = await translated(translator, response)

    assert [(f.label, f.status, f.detail) for f in noted] == [
        ("Working on a plan", StepStatus.RUNNING, MODEL_SWITCH_NOTE)
    ]
    assert [(f.step_id, f.label, f.status, f.detail) for f in answered] == after


async def test_a_planner_switch_line_opened_with_no_line_running_ends_on_the_planners_response() -> (
    None
):
    translator = _translator()

    await translated(translator, ModelSwitched(model="gemini-3.8-flash", waited_s=10.0))
    answered = await translated(
        translator, PlannerResponse(parts=(types.Part(text="weighing", thought=True),))
    )

    assert [(f.label, f.status) for f in answered] == [(MODEL_SWITCH_LABEL, StepStatus.COMPLETE)]


def _orchestrator_call(call_id: str, name: str, **args: Any) -> ModelResponded:
    """An agent model response making one call `call_id` of `name` with `args`."""
    return ModelResponded(
        parts=(types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args)),)
    )


def _orchestrator_answer(call_id: str, name: str, response: dict[str, Any]) -> ToolsAnswered:
    """The answer `response` of the agent's call `call_id` of `name`."""
    return ToolsAnswered(
        answers=(types.FunctionResponse(id=call_id, name=name, response=response),), state={}
    )


_FIRST_PAGE = {"skill_id": "oda-measures"}
_FILE = {"skill_id": "oda-measures", "path": "references/grant.md"}
_NULL_PATH = {"skill_id": "oda-measures", "path": None}
_SKILL_REFUSED = {
    "error": "no such file",
    "code": "skill_resource_not_found",
    "retry_mode": "correct_and_retry",
}


async def _skill_read(
    translator: Translator, call_id: str, args: dict[str, Any], answer: Any
) -> list:
    """The frames a `get_skill` call and its answer make."""
    frames = await translated(translator, _orchestrator_call(call_id, "get_skill", **args))
    return [
        *frames,
        *await translated(translator, _orchestrator_answer(call_id, "get_skill", answer)),
    ]


def _failed_lines(frames: list[Any]) -> list[Any]:
    return [f for f in frames if getattr(f, "status", None) == StepStatus.FAILED]


@pytest.mark.parametrize("args", [_FIRST_PAGE, _FILE], ids=["first-page", "file"])
async def test_a_skill_read_that_succeeds_shows_no_line(args: dict[str, Any]) -> None:
    translator = _translator()

    frames = await _skill_read(translator, "c1", args, {"skill": "text"})

    assert [f for f in frames if hasattr(f, "step_id")] == []
    assert _failed_lines(await translator.finish()) == []


async def test_a_skill_file_read_that_fails_for_good_shows_a_failed_line() -> None:
    translator = _translator()
    answer = {"error": "down", "code": "tool_not_configured", "retry_mode": "do_not_retry"}

    frames = await _skill_read(translator, "c1", _FILE, answer)

    (failed,) = _failed_lines(frames)
    assert failed.tool == "get_skill"


@pytest.mark.parametrize(
    ("refused", "later", "settled"),
    [
        (_FILE, _FILE, True),
        (_FIRST_PAGE, _FIRST_PAGE, True),
        (_FILE, _FIRST_PAGE, False),
        (_FIRST_PAGE, _FILE, False),
        (_FILE, _NULL_PATH, False),
        (_NULL_PATH, _FIRST_PAGE, True),
    ],
    ids=[
        "file-then-file",
        "page-then-page",
        "file-then-page",
        "page-then-file",
        "file-then-null-path",
        "null-path-then-page",
    ],
)
async def test_a_refused_skill_read_is_settled_only_by_a_read_of_its_own_kind(
    refused: dict[str, Any], later: dict[str, Any], settled: bool
) -> None:
    """A file read and a first-page read were two tools, and a later success of one
    did not settle the other's refusal."""
    translator = _translator()
    frames = await _skill_read(translator, "c1", refused, _SKILL_REFUSED)
    frames += await _skill_read(translator, "c2", later, {"skill": "text"})
    frames += await translator.finish()

    assert bool(_failed_lines(frames)) is not settled


async def test_a_replan_shows_revising_the_plan() -> None:
    """The planner node starts a revising draft on an amendment or a replan."""
    frames = await translated(_translator(), PlannerStarted(revising=True))

    assert _status_lines(frames) == [("s0", "Revising the plan", StepStatus.RUNNING)]


@pytest.mark.parametrize("revising", [True, False], ids=["replan-or-amendment", "draft"])
async def test_a_planner_draft_drops_the_labels_the_turns_switches_kept(revising: bool) -> None:
    """Whatever routes the turn to the planner, an amendment or the execute
    node's replan included, it drafts the plan again, possibly under the same
    requirement ids the choice ids are built from, so no earlier card's labels
    describe the new plan's choices."""
    translator = _translator()
    translator._conversation.turn.choice_baseline = {"aid:sector": "health (CRS 120)"}

    await translated(translator, PlannerStarted(revising=revising))

    assert translator._conversation.turn.choice_baseline == {}


_PICKED_ROW = "decision/donor_scope"


@pytest.mark.parametrize(
    ("ending", "kept"),
    [
        pytest.param(None, {"aid:sector", _PICKED_ROW}, id="raised"),
        pytest.param("pending_refusal", {"aid:sector", _PICKED_ROW}, id="stopped-or-refused"),
        pytest.param("ok", {_PICKED_ROW}, id="landed"),
    ],
)
async def test_a_pick_replan_drops_the_scope_labels_the_turns_switches_kept_only_once_it_lands(
    ending: str | None, kept: set[str]
) -> None:
    """A replan for a pick on the card that raises, is stopped or is refused
    leaves the plan unchanged, so an earlier switch's label still names what
    the approved plan changed. A plan the replan drafts drops the scope
    choices' labels, whose ids it may reuse, and keeps the planner decision
    rows', named by slot."""
    translator = _translator()
    baseline = {"aid:sector": "health (CRS 120)", _PICKED_ROW: "the DAC total"}
    translator._conversation.turn.choice_baseline = dict(baseline)

    await translated(translator, PlannerStarted(revising=True, pick=True))
    if ending is not None:
        await translated(translator, NodeDone("planner", ending, {"version": 2}))

    assert translator._conversation.turn.choice_baseline == {
        choice_id: label for choice_id, label in baseline.items() if choice_id in kept
    }


async def test_an_approved_plan_a_pick_replan_drafted_names_the_label_the_pick_was_made_from() -> (
    None
):
    """The user picks the top 10 donors on a card showing the DAC total, the
    replan lands, and the user approves it: the switched row says what it
    held before."""
    translator = _translator()
    translator._conversation.turn.choice_baseline = {_PICKED_ROW: "the DAC total"}
    await translated(translator, PlannerStarted(revising=True, pick=True))
    await translated(translator, NodeDone("planner", "ok", {"version": 2}))
    labels = ("the DAC total", "the top 10 donors")
    card = PlanProposed(
        event="plan.proposed",
        seq=3,
        interrupt_id="int_1",
        plan_version_id="plan_1",
        version=2,
        title="Research plan",
        summary="The top 10 donors to Kenya.",
        steps=[PlanStep(id="s1", label="Rank donors", gives_answer=True)],
        actions=[PlanAction.APPROVE],
        decisions=[
            PlanDecision(
                id="d_donors",
                question="Donors",
                chosen=labels[1],
                reason="The user picked it.",
                resolved_by="user",
                choice_id=_PICKED_ROW,
                active_option_id=decision_option_id(labels[1]),
                options=[
                    PlanDecisionOption(
                        option_id=decision_option_id(label), label=label, status="available"
                    )
                    for label in labels
                ],
            )
        ],
        revision="rev_2",
    )

    frame = plan_approved(card, seq=9, baseline=translator._conversation.turn.choice_baseline)

    assert [choice.changed_from for choice in frame.choices] == ["the DAC total"]


async def test_the_planner_starting_a_first_draft_opens_working_on_a_plan() -> None:
    """Whatever routes the turn to the planner, the line opens as the
    planner node starts its draft."""
    frames = await translated(_translator(), PlannerStarted(revising=False))

    assert _status_lines(frames) == [("s0", "Working on a plan", StepStatus.RUNNING)]


async def test_a_pause_completes_the_running_line_before_its_card() -> None:
    translator = _translator()
    await translated(translator, _planner_call("propose_plan", question="q"))
    ask = _planner_ask({"message": "Which source?", "candidates": []})

    frames = await translated(translator, ask)

    assert [f.event for f in frames] == ["activity.step", "elicitation.request"]
    assert frames[0].status is StepStatus.COMPLETE
    assert await translator.finish() == []


def _planner_ask(args: dict[str, Any]) -> Paused:
    """The pause the graph's planner node makes on the planner's ask with the
    call arguments `args` (`harness.graph.nodes.planning.planner_ask_pause`)."""
    pause = planner_ask_pause({"call_id": "ask-1", "args": args})
    return _pause(pause.kind, pause.payload, message=pause.message)


async def test_a_question_after_a_draft_that_named_no_drop_is_asked_as_is() -> None:
    translator = _translator()
    await translated(translator, PlannerStarted(revising=False))

    (*_, asked) = await translated(translator, _planner_ask({"message": "Which donors?"}))

    assert asked.questions[0].question == "Which donors?"


async def test_the_segment_end_completes_a_line_still_running() -> None:
    translator = _translator()
    await translated(translator, _planner_call("propose_plan", question="q"))

    frames = await translator.finish()

    assert (frames[0].label, frames[0].status) == (
        "Checking the plan against the data",
        StepStatus.COMPLETE,
    )


async def test_a_planner_call_becomes_its_line_while_the_draft_is_still_running() -> None:
    """The served planner, run as the graph's planner node runs it, with
    its model held after its first call. The adapter emits the call and its
    answers while the draft is still waiting, so their lines reach the wire
    before the draft ends."""
    paused = asyncio.Event()
    release = asyncio.Event()
    adapter = _scripted_adapter(
        ScriptedGenai(
            [
                _replied([(PLAN_NAME, _UNREAD_PROGRAM)]),
                held_until(reply(text_part("done")), paused=paused, release=release),
                reply(text_part("done")),
            ]
        )
    )

    harness = PlannerHarness()
    task = asyncio.create_task(harness.run(adapter, question="kenya debt", readings=[]))
    await asyncio.wait_for(paused.wait(), timeout=10)
    translator = _translator()
    frames = [
        frame for event in list(harness.emitted) for frame in await translated(translator, event)
    ]
    mid_draft = _status_lines(frames)
    release.set()
    await task

    # The question-only proposal is refused, so its response swaps the line.
    assert mid_draft == [
        ("s0", "Checking the plan against the data", StepStatus.RUNNING),
        ("s0", "Checking the plan against the data", StepStatus.COMPLETE),
        ("s2", "Reworking the draft", StepStatus.RUNNING),
    ]


# A planner ask with options it wrote itself, where a refusal's action carries `{"id", "label"}` pairs.
_AUTHORED_OPTIONS_ASK = {
    "message": "Should the figures be in constant 2024 US dollars or current US dollars?",
    "candidates": [],
    "options": [
        {"id": "constant_2024_usd", "label": "Use constant 2024 US dollars"},
        {"id": "current_usd", "label": "Use current US dollars"},
    ],
    "recommended_spec_id": None,
    "rationale": None,
}
# A program that reads a spec no reading holds, which the server refuses.
_UNREAD_PROGRAM = {"steps": [{"id": "x", "op": "read", "spec": "spec_" + "0" * 32}]}


def _central_africa_referral() -> Referral:
    """A pending `entity_name_ambiguous` referral, under which the ask tool
    refuses candidates that are not the reading's picks (`_entity_ask_unbound`),
    a refusal that reads session state."""
    return Referral(
        kind=ReferralKind.ENTITY_NAME_AMBIGUOUS,
        reason="r",
        requirement_id="oda",
        ambiguous_entities=(
            AmbiguousEntityReading(
                text="Central Africa",
                candidates=(
                    EntityCandidate(ref="region/AU_CentralAfrica", label="AU"),
                    EntityCandidate(ref="region/WB_CentralAfrica", label="WB"),
                ),
                entity=EntityKey(name="Central Africa", role="recipient"),
            ),
        ),
        repair=ENTITY_CHOICE_REPAIR,
    )


_SOURCE_ASK = {
    "message": "Which source did you mean?",
    "candidates": [
        {"spec_id": "spec_a", "label": "reading A"},
        {"spec_id": "spec_b", "label": "reading B"},
    ],
    "options": [],
    "recommended_spec_id": None,
    "rationale": None,
}


def _scripted_adapter(scripted: ScriptedGenai) -> PlannerAdapter:
    """The served planner over an empty fixture surface, its model answered by `scripted`."""
    return served_planner(scripted)


def _ask_call(args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The `ask_user` call that puts the ask `args` states (the arguments the tool
    records and the pause carries) to the user: a candidate offered under its
    `spec_id`, a fixed option under its label alone."""
    options = [
        *({"spec_id": c["spec_id"], "label": c["label"]} for c in args.get("candidates") or []),
        *({"label": o["label"]} for o in args.get("options") or []),
    ]
    return ASK_USER_NAME, {"questions": [{"question": args["message"], "options": options}]}


# Call ids for `_replied`, unique across the module's scripts.
_CALL_IDS = itertools.count(1)


def _replied(calls: Sequence[tuple[str, dict[str, Any]]]) -> Reply:
    """A model response of one function call per `(tool, args)` pair, each with
    a call id of its own."""
    return reply(*(call_part(name, args, id=f"call-{next(_CALL_IDS)}") for name, args in calls))


async def _asked_through_the_adapter(
    ask: dict[str, Any] | None,
    state: dict[str, Any],
    *,
    beside: Sequence[tuple[str, dict[str, Any]]] = (),
    then: Sequence[list[tuple[str, dict[str, Any]]]] = (),
    returned: list[Any] | None = None,
    answer: dict[str, Any] | None = None,
    records: list[AgentRecord] | None = None,
) -> tuple[Translator, list[Any], ScriptedGenai]:
    """`ask`, with the calls `beside` it, as the planner's first model
    response in a run of the served planner, and each of `then` as a later
    response, every event through the translator, then the segment's end.
    The node pauses on an accepted ask as the graph's planner node does
    (`harness.graph.nodes.planning.planner_ask_pause`), and otherwise finishes on
    what the adapter returned. `returned`, given, gets the plan or refusal
    the planner node outputs, and stays empty while the run waits on an ask.
    With `answer`, a segment paused on the planner's question resumes with
    it the way Studio's `/interrupt` route resumes one, through a translator
    of its own over the same conversation, and the frames of both segments
    come back with the second translator. `records`, given, gets the turn's
    transcript as the run left it."""
    calls = [*([_ask_call(ask)] if ask is not None else []), *beside]
    # A response with no call is answered once with the instruction to call a tool.
    done = [reply(text_part("done")), reply(text_part("done"))]
    llm = ScriptedGenai([*(_replied(step) for step in (calls, *then)), *done])
    adapter = _scripted_adapter(llm)
    harness = PlannerHarness(state)
    translator = _translator()
    frames: list[Any] = []
    answering: dict[str, Any] | None = None
    while True:
        seen = len(harness.emitted)
        result = await harness.run(adapter, answer=answering, question="uk oda", readings=[])
        events: list[Any] = harness.emitted[seen:]
        if harness.pause is not None:
            asked = harness.pause
            events.append(
                Paused(
                    kind=PLANNER_ASK_PAUSE,
                    interrupt_id=asked.interrupt_id,
                    round=asked.round,
                    payload=asked.payload,
                    message=str(asked.payload["message"]),
                )
            )
        else:
            assert result is not None
            if returned is not None:
                returned.append(result)
            events.append(NodeDone("planner", "ok" if "plan" in result else "refused", result))
        for event in events:
            frames.extend(await translated(translator, event))
        frames.extend(await translator.finish())
        if answer is None or not translator.paused:
            break
        answering, answer = answer, None
        translator = Translator(
            conversation=translator._conversation, recorder=translator._recorder
        )
    if records is not None:
        records.extend(await harness.records())
    return translator, frames, llm


@pytest.mark.parametrize(
    ("ask", "state"),
    [
        (_AUTHORED_OPTIONS_ASK, {}),
        (
            _SOURCE_ASK,
            {REFERRAL_STATE_KEY: _central_africa_referral().model_dump_json()},
        ),
    ],
    ids=["authored-options", "candidates-no-reading-offers"],
)
async def test_an_ask_the_planner_s_tool_refuses_asks_nothing_and_the_run_goes_on(
    ask: dict[str, Any], state: dict[str, Any]
) -> None:
    """The tool refuses the planner's ask, on its arguments or on the
    session's pending referral, with an ordinary response, so the run
    carries on with the refusal in the model's next request and the planner
    node returns. Studio asks nothing and does not pause."""
    returned: list[Any] = []
    translator, frames, llm = await _asked_through_the_adapter(ask, state, returned=returned)

    assert [f.event for f in frames if f.event == "elicitation.request"] == []
    assert translator.paused is False
    assert len(llm.requests) == 3
    assert len(returned) == 1
    assert [_problem_codes(a) for a in _ask_answers(llm.requests[1])] == [
        [ProblemCode.INVALID_ARGUMENTS.value]
    ]


async def test_an_ask_the_planner_s_tool_accepts_pauses_on_its_question() -> None:
    """The segment ends on the ask, which asks the call's own question, and
    the planner node waits on it."""
    returned: list[Any] = []
    translator, frames, llm = await _asked_through_the_adapter(_SOURCE_ASK, {}, returned=returned)

    assert len(llm.requests) == 1
    assert returned == []
    assert translator.paused is True
    assert frames[-1].event == "elicitation.request"
    assert [f.event for f in frames].count("elicitation.request") == 1
    assert "done" not in [f.event for f in frames]
    (question,) = frames[-1].questions
    assert question == planner_question(_SOURCE_ASK)
    (pending,) = translator._conversation.pending.values()
    assert pending.questions[0].options == {"spec_a": "reading A", "spec_b": "reading B"}


# The answer Studio's `/interrupt` route resumes with for a pick of `spec_b`.
_PICKED_B = {"answers": {"q1": {"kind": "option", "spec_id": "spec_b"}}}


async def test_an_answer_resumes_the_planner_with_the_user_s_pick_and_asks_nothing_more() -> None:
    """The user's answer runs the planner again with the question and the
    pick in its brief. The resumed segment asks nothing again, the planner
    node returns, and the session pairs the ask with the answer, as the
    planner's readers of what the user picked walk it."""
    returned: list[Any] = []
    records: list[AgentRecord] = []
    translator, frames, llm = await _asked_through_the_adapter(
        _SOURCE_ASK, {}, answer=_PICKED_B, returned=returned, records=records
    )

    assert len(llm.requests) == 3
    resumed = llm.requests[1]
    brief = "".join(
        part.text or "" for content in resumed.content_list for part in content.parts or []
    )
    assert f'You asked: "{_SOURCE_ASK["message"]}"\nThe user answered: reading B' in brief
    assert _ask_answers(resumed) == []
    assert len(returned) == 1
    assert [f.event for f in frames].count("elicitation.request") == 1
    assert translator.paused is False
    asks = [
        (step.kind, step.args, dict(step.body))
        for step in session_steps(records)
        if step.kind in ("call", "answer")
    ]
    assert asks == [("call", _SOURCE_ASK, {}), ("answer", _SOURCE_ASK, {"result": _PICKED_B})]


async def test_an_ask_made_beside_another_call_loses_none_of_that_call_s_activity() -> None:
    """The planner answers `plan`, made beside an ask the tool accepts, and
    the planner's run stops paused on the ask. Studio shows `plan`'s
    lines as it does with no ask beside it, then asks the question."""
    proposal = [(PLAN_NAME, _UNREAD_PROGRAM)]
    translator, frames, llm = await _asked_through_the_adapter(_SOURCE_ASK, {}, beside=proposal)
    _, alone, _ = await _asked_through_the_adapter(None, {}, beside=proposal)

    assert len(llm.requests) == 1
    assert translator.paused is True
    assert frames[-1].event == "elicitation.request"
    assert frames[-1].questions == [planner_question(_SOURCE_ASK)]
    steps = [(f.label, f.status) for f in frames if f.event == "activity.step"]
    # The run alone goes on to the model's next response, which the ask ends.
    through = [(f.label, f.status) for f in alone if f.event == "activity.step"]
    assert steps == through[: len(steps)]
    assert ("Checking the plan against the data", StepStatus.COMPLETE) in steps


# A valid ask other than `_SOURCE_ASK`, which the tool accepts when no other ask waits.
_FREE_TEXT_ASK = {
    "message": "Which years should the series cover?",
    "candidates": [],
    "options": [],
    "recommended_spec_id": None,
    "rationale": None,
}


def _problem_codes(answer: dict[str, Any]) -> list[str]:
    """The codes of the problems the planner's tool answered `answer` with."""
    return [problem["code"] for problem in answer["problems"]]


def _ask_answers(request: Request) -> list[dict[str, Any]]:
    """The answers to the planner's asks a model request carries, in order."""
    return [
        part.function_response.response or {}
        for content in request.content_list
        for part in content.parts or []
        if part.function_response is not None and part.function_response.name == ASK_USER_NAME
    ]


async def test_a_second_ask_in_the_same_response_is_refused() -> None:
    """The first ask of a model response ends the run, so an ask made after it in
    the same response is not run, valid as it is. The run pauses on the first, the
    only question Studio asks, and the answer resumes it to the end."""
    sibling = [_ask_call(_FREE_TEXT_ASK)]
    returned: list[Any] = []
    records: list[AgentRecord] = []
    translator, frames, llm = await _asked_through_the_adapter(
        _SOURCE_ASK, {}, beside=sibling, answer=_PICKED_B, returned=returned, records=records
    )

    assert len(llm.requests) == 3
    answers = [
        answer["response"] or {}
        for answer in planner_answers(records)
        if answer["name"] == ASK_USER_NAME
    ]
    assert [a.get("status", a["outcome"]) for a in answers] == ["asked", NOT_RUN]
    (asked,) = [f for f in frames if f.event == "elicitation.request"]
    assert asked.questions == [planner_question(_SOURCE_ASK)]
    assert len(returned) == 1
    assert translator.paused is False


async def test_an_ask_after_a_refused_ask_pauses_on_its_question() -> None:
    """A refused ask has its answer, so it waits for nothing, and a valid ask
    in a later response is accepted."""
    translator, frames, llm = await _asked_through_the_adapter(
        _AUTHORED_OPTIONS_ASK, {}, then=[[_ask_call(_FREE_TEXT_ASK)]]
    )

    assert len(llm.requests) == 2
    assert translator.paused is True
    (asked,) = [f for f in frames if f.event == "elicitation.request"]
    assert asked.questions == [planner_question(_FREE_TEXT_ASK)]


def _timed_out(tool: str) -> Exception:
    """The exception `harness.studio.clients.resolver._raise_call_tool_error` raises for a call
    past its timeout."""
    exc = TimeoutError(f"{tool} timed out")
    exc.timeout_tool = tool  # type: ignore[attr-defined]
    exc.timeout_key = f"{tool}:{{}}"  # type: ignore[attr-defined]
    return exc


@pytest.mark.parametrize(
    ("raised", "error", "retry", "code"),
    [
        (
            [
                PlannerAdapterError(
                    "This plan still needs translating and compiling into a workflow before "
                    "it can execute. Propose it again to have it translated."
                )
            ],
            "capability_unavailable",
            "do_not_retry",
            "internal_error",
        ),
        (
            [
                ResolverError(
                    "search refused",
                    refusal={
                        "code": "rate_limited",
                        "retry_mode": "retry_after_delay",
                        "fix": {"detail": "resolve_parts over quota for spec_ab12"},
                    },
                )
            ],
            "rate_limited",
            "retry_after_delay",
            "rate_limited",
        ),
        # A code the wire grammar has no member for keeps its own sentence.
        (
            [ResolverError("gone", refusal={"code": "surface_changed"})],
            "transient_unavailable",
            "retry_after_delay",
            "surface_changed",
        ),
        # A bug is a fault of the system, which the same turn meets again.
        ([RuntimeError("boom")], "capability_unavailable", "do_not_retry", "internal_error"),
        # A fault a later turn may not meet reads as `raised`, to retry.
        (
            [httpx2.ConnectError("refused")],
            "transient_unavailable",
            "retry_after_delay",
            HarnessCode.RAISED,
        ),
        (
            [_timed_out("get_data")],
            "transient_unavailable",
            "retry_after_delay",
            "transient_unavailable",
        ),
        # The same call timing out again is advised not to retry.
        (
            [_timed_out("get_data"), _timed_out("get_data")],
            "transient_unavailable",
            "do_not_retry",
            "transient_unavailable",
        ),
        # A card write that timed out may have been stored.
        (
            [_timed_out("write_component")],
            "transient_unavailable",
            "do_not_retry",
            HarnessCode.WRITE_UNCONFIRMED,
        ),
    ],
    ids=[
        "planner-adapter",
        "refusal",
        "code-off-the-wire",
        "bare-exception",
        "transient-exception",
        "timeout",
        "timeout-repeated",
        "write-timeout",
    ],
)
def test_a_stream_fatal_error_reads_as_the_sentence_of_its_code(
    raised: list[Exception], error: str, retry: str, code: str | None
) -> None:
    """The `error` frame's detail is the chat reply. It states the sentence of
    the failure's code under the frame's retry mode, and nothing written for
    the model, no tool name and no trace id."""
    conversation = ConversationState(conversation_id="c1")
    conversation.begin_turn()

    *_, frame = [stream_fatal(conversation, exc) for exc in raised]

    assert (frame.error.error.value, frame.error.retry.value) == (error, retry)
    assert frame.error.detail == classed_sentence(code, retry)
    assert is_user_sentence(frame.error.detail)
    assert conversation.trace_id not in frame.error.detail
    assert "Propose it again" not in frame.error.detail


class _SearchPart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


def _invalid_search_part() -> ValidationError:
    """The pydantic error of a model-written search part with a field it may not state."""
    try:
        _SearchPart.model_validate({"text": "aid", "role": "to"})
    except ValidationError as exc:
        return exc
    raise AssertionError("the part validated")


def _http_status_error(status: int) -> httpx2.HTTPStatusError:
    """The error httpx2 raises for an answer of `status`."""
    request = httpx2.Request("GET", "https://search.example/resolve")
    return httpx2.HTTPStatusError(
        f"{status}", request=request, response=httpx2.Response(status, request=request)
    )


def _raised_from(exc: BaseException, cause: BaseException) -> BaseException:
    exc.__cause__ = cause
    return exc


def _wrapped_by_sqlalchemy(error: Exception, *, invalidated: bool) -> BaseException:
    """`error`, raised by asyncpg under a statement, as SQLAlchemy's asyncpg
    dialect raises it: translated to the dialect's DB-API class, raised from
    `error`, then wrapped in a `sqlalchemy.exc.DBAPIError` raised from that,
    `connection_invalidated` when the dialect reads it as a disconnect."""
    dbapi = AsyncAdapt_asyncpg_dbapi(asyncpg)
    translate = dbapi._asyncpg_error_translate
    dbapi_class = next(translate[cls] for cls in type(error).__mro__ if cls in translate)
    translated = _raised_from(dbapi_class(f"{type(error)}: {error}"), error)
    wrapped = sa_exc.DBAPIError.instance(
        "SELECT 1", None, translated, dbapi.Error, connection_invalidated=invalidated
    )
    return _raised_from(wrapped, translated)


def _raised_while_handling(exc: BaseException, handled: BaseException) -> BaseException:
    """`exc` raised inside an `except` block for `handled`, with no `from`."""
    try:
        try:
            raise handled
        except type(handled):
            raise exc  # noqa: B904
    except type(exc) as raised:
        return raised


@pytest.mark.parametrize(
    ("exc", "transient"),
    [
        # Exceptions that ended a streamed turn.
        (_invalid_search_part(), False),
        (KeyError("id"), False),
        (genai_errors.ClientError(400, {"error": {"status": "INVALID_ARGUMENT"}}), False),
        (genai_errors.ServerError(503, {"error": {"status": "UNAVAILABLE"}}), True),
        (
            # Pydantic AI raises a model's 429 from the google-genai error.
            _raised_from(
                ModelHTTPError(429, "gemini-test"),
                genai_errors.ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}}),
            ),
            True,
        ),
        (aiohttp.ClientPayloadError("Not enough data to satisfy transfer length header"), True),
        (ConnectionError("unexpected connection_lost() call"), True),
        (_raised_from(RunAbandonedError("run_1"), httpx2.ReadError("reset")), True),
        # Their neighbours in the same clients.
        (aiohttp.ClientResponseError(None, (), status=403), False),
        (aiohttp.ClientResponseError(None, (), status=503), True),
        (_http_status_error(503), True),
        (_http_status_error(429), True),
        (_http_status_error(404), False),
        (asyncpg.TooManyConnectionsError("sorry, too many clients already"), True),
        (asyncpg.ConnectionDoesNotExistError("connection was closed"), True),
        (sa_exc.TimeoutError("QueuePool limit of size 2 overflow 10 reached"), True),
        (
            _wrapped_by_sqlalchemy(
                asyncpg.InterfaceError("connection is closed"), invalidated=True
            ),
            True,
        ),
        (
            _wrapped_by_sqlalchemy(
                asyncpg.ConnectionDoesNotExistError("connection was closed"), invalidated=False
            ),
            True,
        ),
        (
            _wrapped_by_sqlalchemy(
                asyncpg.UndefinedTableError('relation "sessions" does not exist'),
                invalidated=False,
            ),
            False,
        ),
        (asyncpg.AdminShutdownError("terminating connection due to administrator command"), True),
        (asyncpg.CrashShutdownError("terminating connection due to crash of another"), True),
        (asyncpg.CannotConnectNowError("the database system is starting up"), True),
        (
            asyncpg.IdleSessionTimeoutError("terminating connection due to idle-session timeout"),
            True,
        ),
        (MCPError(code=CONNECTION_CLOSED, message="Connection closed"), True),
        (MCPError(code=INTERNAL_ERROR, message="Internal error"), False),
        (
            _raised_from(
                RuntimeError("Server session was closed unexpectedly"), anyio.ClosedResourceError()
            ),
            True,
        ),
        # fastmcp's session-ended `RuntimeError`, unwrapped: a path that calls the
        # client outside `harness.pipeline.surface.tool_surface` and `harness.studio.clients.executor` raises it bare.
        (RuntimeError("Session task completed unexpectedly"), True),
        (ToolSurfaceUnavailableError("could not call 'search'", retryable=True), True),
        (ToolSurfaceUnavailableError("no server named 'x' is covered", retryable=False), False),
        (
            _raised_from(
                ToolSurfaceUnavailableError("could not call", retryable=False), TimeoutError()
            ),
            False,
        ),
        (NoTimeLeftError("'search' was not called: the planner entry has no time left"), True),
        (ssl.SSLCertVerificationError("certificate verify failed"), False),
        (ssl.SSLError("handshake failure"), True),
        (
            _raised_from(
                httpx2.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]"),
                ssl.SSLCertVerificationError("certificate verify failed"),
            ),
            False,
        ),
        (
            _raised_from(
                aiohttp.ClientConnectorCertificateError(
                    ConnectionKey("dev.example.org", 443, True, True, None, None, None),
                    ssl.SSLCertVerificationError("certificate verify failed"),
                ),
                ssl.SSLCertVerificationError("certificate verify failed"),
            ),
            False,
        ),
        (
            _raised_from(
                httpx2.ConnectError("[SSL: handshake failure]"), ssl.SSLError("handshake failure")
            ),
            True,
        ),
        (_raised_while_handling(TimeoutError("slow"), ssl.SSLCertVerificationError("c")), True),
        (anyio.BrokenResourceError(), True),
        (RuntimeError("Event loop is closed"), False),
        (
            ExceptionGroup(
                "unhandled errors in a TaskGroup",
                [httpx2.ConnectError("refused"), ExceptionGroup("inner", [TimeoutError()])],
            ),
            True,
        ),
        (
            ExceptionGroup(
                "unhandled errors in a TaskGroup", [httpx2.ConnectError("refused"), KeyError("id")]
            ),
            False,
        ),
        (
            google_auth_errors.TransportError(
                "Failed to retrieve http://metadata.google.internal/computeMetadata/v1/"
                "instance/service-accounts/default/token from the Google Compute Engine "
                "metadata service."
            ),
            True,
        ),
        (
            _raised_from(
                google_auth_errors.RefreshError("metadata service unavailable"),
                google_auth_errors.TransportError("metadata service unavailable"),
            ),
            True,
        ),
        (
            google_auth_errors.RefreshError(
                "invalid_grant: Bad Request", {"error": "invalid_grant"}, retryable=False
            ),
            False,
        ),
        (_raised_while_handling(KeyError("id"), TimeoutError("slow")), False),
        # An `OSError` or aiohttp error that is no link fault is a bug.
        (FileNotFoundError("charts/missing.json"), False),
        (aiohttp.InvalidURL("not a url"), False),
    ],
    ids=[
        "validation-error",
        "key-error",
        "model-bad-request",
        "model-server-error",
        "model-rate-limited",
        "aiohttp-payload-error",
        "postgres-connection-lost",
        "run-abandoned-on-read-error",
        "aiohttp-client-status",
        "aiohttp-server-status",
        "httpx-server-status",
        "httpx-rate-limited",
        "httpx-not-found",
        "postgres-too-many-connections",
        "asyncpg-connection-gone",
        "session-pool-timeout",
        "sqlalchemy-connection-invalidated",
        "sqlalchemy-wrapping-a-connection-error",
        "sqlalchemy-sql-error",
        "postgres-admin-shutdown",
        "postgres-crash-shutdown",
        "postgres-starting-up",
        "postgres-idle-session-timeout",
        "mcp-connection-closed",
        "mcp-server-error",
        "fastmcp-session-closed",
        "fastmcp-session-ended",
        "surface-unavailable-retryable",
        "surface-unavailable-not-retryable",
        "surface-unavailable-final-over-a-timeout",
        "planner-entry-out-of-time",
        "tls-certificate-failed-verification",
        "tls-other-error",
        "httpx-connect-error-over-a-failed-certificate",
        "aiohttp-certificate-error",
        "httpx-connect-error-over-another-tls-error",
        "timeout-raised-while-handling-a-failed-certificate",
        "anyio-broken-stream",
        "runtime-error",
        "group-of-link-faults",
        "group-with-a-bug",
        "google-auth-transport-error",
        "google-auth-refresh-on-transport-error",
        "google-auth-refresh-refused",
        "bug-while-handling-a-timeout",
        "file-not-found",
        "aiohttp-invalid-url",
    ],
)
def test_a_stream_fatal_error_is_retried_only_for_a_fault_a_later_turn_may_not_meet(
    exc: Exception, transient: bool
) -> None:
    conversation = ConversationState(conversation_id="c1")
    conversation.begin_turn()

    frame = stream_fatal(conversation, exc)

    expected = (
        ("transient_unavailable", "retry_after_delay", HarnessCode.RAISED)
        if transient
        else ("capability_unavailable", "do_not_retry", "internal_error")
    )
    error, retry, code = expected
    assert (frame.error.error.value, frame.error.retry.value) == (error, retry)
    assert frame.error.detail == classed_sentence(code, retry)


def test_only_a_card_write_that_timed_out_is_unconfirmed() -> None:
    """A write that was sent may have been stored, so its timeout carries a
    code of its own. Any other tool's timeout, a repeated one included, is
    transient."""
    conversation = ConversationState(conversation_id="c1")
    conversation.begin_turn()

    write = _timeout_refusal(conversation, tool="write_component", key="w")
    fetches = [_timeout_refusal(conversation, tool="get_data", key="g") for _ in range(2)]

    assert (write["code"], write["retry_mode"]) == (
        HarnessCode.WRITE_UNCONFIRMED,
        "do_not_retry",
    )
    assert [(fetch["code"], fetch["retry_mode"]) for fetch in fetches] == [
        ("transient_unavailable", "retry_after_delay"),
        ("transient_unavailable", "do_not_retry"),
    ]
    frames = [
        stream_fatal(conversation, _timed_out(tool)) for tool in ("write_component", "search")
    ]
    assert frames[0].error.detail != frames[1].error.detail


def _planner_answer(name: str, response: dict[str, Any], **state: Any) -> PlannerAnswers:
    """A planner tool's answer, with the state the tool wrote."""
    return PlannerAnswers(
        answers=(types.FunctionResponse(name=name, response=response),), state=state
    )


_REFUSED_DRAFT = {
    "outcome": "invalid_input",
    "code": "invalid_plan",
    "message": "Invalid plan data: evidence_requirements.2.filter.predicates.0: Input tag",
}


async def test_a_refused_proposal_reads_reworking_the_draft_until_the_next_call() -> None:
    """A refused `propose_plan` ran no translation, so its response swaps the
    checking line for "Reworking the draft", which runs while the planner
    redrafts. The refusal's code shows in plain words and its message, which
    names plan fields, never reaches the wire."""
    translator = _translator()
    await translated(translator, _planner_call("propose_plan", question="q"))

    refused = await translated(translator, _planner_answer("propose_plan", _REFUSED_DRAFT))
    retry = await translated(translator, _planner_call("propose_plan", question="q"))
    accepted = await translated(
        translator,
        _planner_answer("propose_plan", {"outcome": "ok", "translation": {"outcome": "ok"}}),
    )

    assert _status_lines(refused) == [
        ("s0", "Checking the plan against the data", StepStatus.COMPLETE),
        ("s2", "Reworking the draft", StepStatus.RUNNING),
    ]
    assert refused[1].detail == "a step didn't fit the plan's rules"
    assert _status_lines(retry) == [
        ("s2", "Reworking the draft", StepStatus.COMPLETE),
        ("s4", "Checking the plan against the data", StepStatus.RUNNING),
    ]
    assert _status_lines(accepted) == [
        ("s4", "Checking the plan against the data", StepStatus.COMPLETE)
    ]
    assert not any("evidence_requirements" in (f.detail or "") for f in refused + retry)


@pytest.mark.parametrize(
    ("opening", "detail", "restored"),
    [
        ([PlannerStarted(revising=False)], None, ""),
        (
            [
                _planner_call("propose_plan", question="q"),
                _planner_answer("propose_plan", _REFUSED_DRAFT),
            ],
            "a step didn't fit the plan's rules",
            "a step didn't fit the plan's rules",
        ),
    ],
    ids=["working-on-a-plan", "reworking-the-draft"],
)
async def test_a_planner_skill_read_notes_itself_on_the_planners_line(
    opening: list[Any], detail: str | None, restored: str
) -> None:
    """The planner's skill read opens no line of its own. The line it runs under
    says it reads a method note until the read is answered, then shows its own
    detail. The skill's id stays off the wire."""
    translator = _translator()
    opened = [frame for event in opening for frame in await translated(translator, event)]
    line = opened[-1]

    reading = await translated(translator, _planner_call("get_skill", skill_id="oda-measures"))
    answered = await translated(translator, _planner_answer("get_skill", {"text": "notes"}))

    assert (line.status, line.detail) == (StepStatus.RUNNING, detail)
    assert [(f.step_id, f.label, f.status, f.detail) for f in reading + answered] == [
        (line.step_id, line.label, StepStatus.RUNNING, "reading a method note"),
        (line.step_id, line.label, StepStatus.RUNNING, restored),
    ]
    assert "oda-measures" not in str([f.model_dump() for f in reading + answered])


_REPEATED_WRITE = {"outcome": "invalid_input", "code": "plan_write_repeated", "message": "m"}


def _planner_event(role: str, *parts: types.Part) -> PlannerResponse | PlannerAnswers:
    """One planner event of `parts`: a response's calls (`model`) or their answers (`user`)."""
    if role == "model":
        return PlannerResponse(parts=parts)
    answers = tuple(part.function_response for part in parts if part.function_response)
    return PlannerAnswers(answers=answers, state={})


@pytest.mark.parametrize(
    ("first", "first_answer", "lines"),
    [
        (
            "propose_plan",
            {"outcome": "ok", "translation": {"outcome": "ok"}},
            [
                ("s0", "Checking the plan against the data", StepStatus.RUNNING),
                ("s0", "Checking the plan against the data", StepStatus.COMPLETE),
            ],
        ),
        ("reject_plan", {"outcome": "ok", "status": "rejected"}, []),
    ],
    ids=["after-an-accepted-proposal", "after-a-rejection"],
)
async def test_a_proposal_refused_beside_an_earlier_plan_write_opens_no_line(
    first: str, first_answer: dict[str, Any], lines: list[tuple[str, str, StepStatus]]
) -> None:
    """A response calls a plan write and then `propose_plan`, which is refused for
    following it (`plan_write_repeated`). Only the first write's call opens a line:
    an accepted proposal's checking line, which its answer completes, and none for a
    rejection. The refused proposal opens no line of its own and leaves none running."""
    translator = _translator()
    calls = _planner_event(
        "model",
        types.Part(function_call=types.FunctionCall(name=first, args={})),
        types.Part(function_call=types.FunctionCall(name="propose_plan", args={"question": "q"})),
    )
    answers = _planner_event(
        "user",
        *(
            types.Part(function_response=types.FunctionResponse(name=name, response=response))
            for name, response in ((first, first_answer), ("propose_plan", _REPEATED_WRITE))
        ),
    )

    frames = await translated(translator, calls) + await translated(translator, answers)

    assert _status_lines(frames) == lines


async def test_a_refusal_with_an_unlisted_code_reworks_the_draft_without_a_reason() -> None:
    translator = _translator()

    frames = await translated(
        translator, _planner_answer("propose_plan", {"outcome": "refused", "code": "x"})
    )

    assert _status_lines(frames) == [("s0", "Reworking the draft", StepStatus.RUNNING)]
    assert frames[0].detail is None


async def test_an_approved_plan_shows_starting_the_plan_until_its_first_step() -> None:
    """The executor takes seconds to start after an approval; the line
    covers that, and completes before the first step's frame takes its seq."""
    translator = _translator()

    approved = await translated(translator, NodeDone("approve", "approved", {"v": 1}))
    first_step = await translated(translator, _progress_event("fetch_1", "Reading the data"))

    assert _status_lines(approved) == [("s0", "Starting the plan", StepStatus.RUNNING)]
    assert [(f.step_id, f.label, f.status) for f in first_step] == [
        ("s0", "Starting the plan", StepStatus.COMPLETE),
        ("s2", "Fetching data", StepStatus.RUNNING),
    ]
    assert first_step[0].seq < first_step[1].seq


async def test_starting_the_plan_completes_before_a_step_that_reported_no_progress() -> None:
    translator, _ = _progress_translator()
    await translated(translator, NodeDone("approve", "approved", {"v": 1}))
    frames = await translated(translator, _settled("fetch_1", result=_step_answer("done")))

    assert [(f.label, f.status) for f in frames] == [
        ("Starting the plan", StepStatus.COMPLETE),
        ("Fetching data", StepStatus.COMPLETE),
    ]


async def test_an_amendment_does_not_start_the_plan() -> None:
    frames = await translated(_translator(), NodeDone("approve", "amend", {"plan": {}}))

    assert frames == []


async def test_a_new_planner_run_after_a_refused_one_starts_its_own_line() -> None:
    """A planner run that ended on a refusal leaves "Reworking the draft"
    to the next run of the same segment, whose start opens its own line."""
    translator = _translator()
    await translated(translator, _planner_answer("propose_plan", _REFUSED_DRAFT))

    frames = await translated(translator, PlannerStarted(revising=False))

    assert [(f.label, f.status) for f in frames] == [
        ("Reworking the draft", StepStatus.COMPLETE),
        ("Working on a plan", StepStatus.RUNNING),
    ]


async def _answered(
    readings: list[dict[str, Any]],
    *,
    text: str = "The US gave $7.9bn.",
    narrations: Sequence[str] = (),
    cards: bool = False,
    held: Sequence[Sequence[Mapping[str, Any]]] = (),
    specs: Mapping[str, Any] | None = None,
    projection_asked: bool = False,
) -> tuple[Translator, list[Any]]:
    """A translator that closed a turn answering with `readings` and the frames it
    sent. Earlier responses each streamed one of `narrations` beside a call, and with
    `cards` the turn drew a card. Each entry of `held` is a further card the turn
    drew, reading `spec_{n}` and listing those partial and projected runs on its
    freshness. `specs` are the turn's spec blocks, and `projection_asked` whether
    the turn's own words asked about projections. The closing response's `text` is
    streamed after narrations, and is otherwise held as streamed already."""
    current_conversation_id.set("c1")
    translator = _translator()
    translator._conversation.turn.user_message = "total health aid from the US to Africa"
    translator._conversation.turn.readings = readings
    translator._conversation.turn.specs = dict(specs or {})
    translator._conversation.turn.projection_asked = projection_asked
    for number, runs in enumerate(held):
        land_component(
            translator._conversation, _held_card(number, runs), lineage=_held_lineage(number, runs)
        )
    frames: list[Any] = []
    for index, narration in enumerate(narrations):
        frames += translator._agent_text(narration)
        call = types.FunctionCall(id=f"call_{index}", name="make_charts", args={"charts": []})
        translator._agent_response([types.Part(text=narration), types.Part(function_call=call)])
    if cards:
        land_component(
            translator._conversation,
            {
                "component_id": "cmp_1",
                "revision": 1,
                "type": "line_chart",
                "payload": {"component": {"title": {"text": "Aid to Kenya"}}},
            },
        )
    if narrations:
        frames += translator._agent_text(text)
    else:
        translator._final_text += text
    return translator, [*frames, *await translator.finish()]


@pytest.mark.parametrize("noted", [False, True], ids=["line-alone", "notes-and-line"])
async def test_the_answer_closes_with_the_code_text_and_the_next_turns_history_leaves_it_out(
    monkeypatch: pytest.MonkeyPatch, noted: bool
) -> None:
    """The reply and the stored turn keep the loose-match notes and the basis
    line the code appends; the digest a later turn's model reads holds the
    answer alone, so the model has none of that text to restate before the
    code appends its own."""
    note = "The series used for health aid is a close match only."
    monkeypatch.setattr(
        closing_module, "loose_match_notes", lambda *_, **__: [note] if noted else []
    )
    translator, frames = await _answered([fetched_part(example_part())])
    conversation = translator._conversation

    deltas = [frame.text for frame in frames if isinstance(frame, MessageDelta)]
    complete = next(frame for frame in frames if isinstance(frame, MessageComplete))
    digest = conversation.conversation_digest_state()

    notes = f"\n\n{note}" if noted else ""
    assert complete.text == f"The US gave $7.9bn.{notes}\n\n{EXAMPLE_LINE}"
    assert "The US gave $7.9bn." + "".join(deltas) == complete.text
    assert conversation.turn.final_text == complete.text
    stored = conversation.turns[-1]
    assert (stored["assistant"], stored.get("match_notes"), stored["basis_line"]) == (
        "The US gave $7.9bn.",
        note if noted else None,
        EXAMPLE_LINE,
    )
    assert digest is not None
    assert digest["turns"][-1]["assistant"] == "The US gave $7.9bn."
    assert "Counted as" not in json.dumps(digest)
    assert note not in json.dumps(digest)


@pytest.mark.parametrize(
    ("narrations", "text", "shown"),
    [
        pytest.param((), "", "", id="cards-alone"),
        pytest.param(("Let me chart that.",), "", "Let me chart that.", id="narration"),
        pytest.param(("Let me chart that.",), " \n", "Let me chart that.", id="whitespace-closing"),
        pytest.param(
            ("Let me look.", "Charting now."),
            "",
            "Let me look.\n\nCharting now.",
            id="two-narrations",
        ),
    ],
)
async def test_a_turn_its_cards_answer_closes_with_the_notes_line_and_chips(
    monkeypatch: pytest.MonkeyPatch, narrations: tuple[str, ...], text: str, shown: str
) -> None:
    """A turn whose agent closed with no text, or whitespace, after drawing a card is
    answered by the card. It closes with the loose-match notes, the basis line and
    the chips a turn answered in words closes with, and the chips apply. The user is
    shown the text streamed beside its calls, a paragraph each, which a reload shows
    too. A later turn's model reads that the cards answered it, naming them by title."""
    note = "The series used for health aid is a close match only."
    monkeypatch.setattr(closing_module, "loose_match_notes", lambda *_, **__: [note])
    readings = [fetched_part(example_part())]
    _, worded = await _answered(readings)
    translator, frames = await _answered(readings, text=text, narrations=narrations, cards=True)
    conversation = translator._conversation

    complete = next(frame for frame in frames if isinstance(frame, MessageComplete))
    deltas = "".join(frame.text for frame in frames if isinstance(frame, MessageDelta))
    chips = next(frame for frame in frames if isinstance(frame, Suggestions))
    worded_chips = next(frame for frame in worded if isinstance(frame, Suggestions))
    assert complete.text == "\n\n".join(block for block in (shown, note, EXAMPLE_LINE) if block)
    if not text:
        assert deltas == complete.text
    stored = conversation.turns[-1]
    assert (stored.get("match_notes"), stored["basis_line"]) == (note, EXAMPLE_LINE)
    assert "Aid to Kenya" in stored["assistant"]
    assert "cmp_1" not in stored["assistant"]
    assert _closed_turn(len(conversation.turns), conversation).reply == complete.text
    digest = conversation.conversation_digest_state()
    assert digest is not None
    assert digest["turns"][-1]["assistant"] == stored["assistant"]
    assert [chip.option_id for chip in chips.items] == [
        chip.option_id for chip in worded_chips.items
    ]
    (chip, *_) = chips.items
    pick = ApplyChoice(
        choice_id=chip.choice_id, option_id=chip.option_id, turn=chip.turn, spec_id=chip.spec_id
    )
    assert isinstance(_chip_label(conversation, pick), str)


@pytest.mark.parametrize(
    ("drawn", "stated"),
    [
        pytest.param("fetched", ["Kenya"], id="fetched"),
        pytest.param("planned", ["Ghana"], id="planned"),
        pytest.param("scoped", ["Ghana"], id="planned-and-served-under-another-id"),
        pytest.param("unplaced", ["Kenya", "Ghana"], id="data-of-no-part"),
        pytest.param("removed", ["Kenya", "Ghana"], id="card-taken-off"),
        pytest.param(None, ["Kenya", "Ghana"], id="no-card"),
    ],
)
async def test_the_basis_line_speaks_for_the_datasets_the_turns_cards_draw(
    drawn: str | None, stated: list[str]
) -> None:
    """Aid to Kenya and to Ghana were both read, on different counts, and one card is drawn:
    on the fetch of Kenya's, or on a plan's copy of Ghana's (`PlanSource.windowed_from`), which `get_data` may serve
    under a spec_id of its own.
    With no card, or one whose data no part names, the line speaks for both. It names the
    sector the drawn plan step leaves out."""
    bases = {"Kenya": "measure_basis:gross", "Ghana": "measure_basis:net"}
    parts = {
        place: {**example_part(place, measure_basis=basis), "spec_id": f"spec_{place}"}
        for place, basis in bases.items()
    }
    current_conversation_id.set("c1")
    translator = _translator()
    conversation = translator._conversation
    conversation.turn.user_message = "aid to Kenya and Ghana"
    conversation.turn.readings = [fetched_part(part) for part in parts.values()]
    conversation.turn.plans = [
        {
            "revision": "rev_a",
            "sources": [{"spec_id": f"spec_{7:032x}", "windowed_from": "spec_Ghana"}],
            "steps": [],
            "sectors_left_out": {
                "sum": {f"spec_{7:032x}": [{"name": "population", "role": "sector"}]}
            },
        }
    ]
    if drawn is not None:
        number = 7 if drawn == "planned" else 8
        lineage = _held_lineage(number, [])
        if drawn == "scoped":
            [member] = lineage.lineage
            asked_for = replace(member, requested_spec_id=f"spec_{7:032x}")
            lineage = replace(lineage, lineage=(asked_for,))
        land_component(
            conversation,
            _held_card(number, []),
            lineage=lineage,
            part="spec_Kenya" if drawn in ("fetched", "removed") else None,
            plan_step=PlanStepRef("rev_a", "sum") if drawn == "planned" else None,
        )
    if drawn == "removed":
        conversation.composition = None
    translator._final_text += "Aid rose."

    frames = await translator.finish()

    text = next(f for f in frames if isinstance(f, MessageComplete)).text
    label = {"Kenya": "gross disbursements", "Ghana": "net disbursements"}
    assert [place for place in bases if label[place] in text] == stated
    assert ("without population" in text) is (drawn == "planned")
    digest = json.dumps(conversation.conversation_digest_state())
    assert "spec_" not in digest and "rev_a" not in digest


@pytest.mark.parametrize(
    ("ghana", "noted", "described"),
    [
        pytest.param("fetched", False, False, id="only-fetched"),
        pytest.param("charted", True, False, id="chart-refused-or-taken-off"),
        pytest.param("planned", True, False, id="read-by-a-plan"),
        pytest.param("read-back", True, True, id="earlier-card-read-back"),
        pytest.param("read-back-of-a-plan", True, True, id="read-back-of-a-plans-frame"),
        pytest.param("off-canvas", True, False, id="earlier-card-since-taken-off"),
        pytest.param("no-card", True, True, id="no-card"),
    ],
)
async def test_every_closing_line_speaks_for_the_data_the_reply_shows_or_states(
    ghana: str, noted: bool, described: bool
) -> None:
    """Aid to Kenya is drawn, and aid to Ghana, a loose match, was fetched beside it. The
    basis line and the chips take Ghana in where a card on the canvas draws it. Its
    loose-match note stays too where the reply may state its figures with no card: a chart
    of it was asked for, or a plan read it."""
    kenya, other = (
        {
            **example_part(place, measure_basis=basis),
            "spec_id": f"spec_{place}",
            "choice_base": f"spec_{place}",
        }
        for place, basis in (("Kenya", "measure_basis:gross"), ("Ghana", "measure_basis:net"))
    )
    current_conversation_id.set("c1")
    translator = _translator()
    conversation = translator._conversation
    conversation.turn.user_message = "aid to Kenya and Ghana"
    loose = {"departures": [{"code": "closest_match", "text": "This shows Ghana."}]}
    conversation.turn.readings = [fetched_part(kenya), {**fetched_part(other), **loose}]
    if ghana == "planned":
        conversation.turn.plans = [{"sources": [{"spec_id": "spec_Ghana"}], "steps": []}]
    held = _held_card(7, [])
    if ghana.startswith("read-back"):
        land_component(conversation, held, lineage=_held_lineage(7, []), part="spec_Ghana")
        conversation.turn.components = []
    if ghana != "no-card":
        land_component(
            conversation, _held_card(8, []), lineage=_held_lineage(8, []), part="spec_Kenya"
        )
    asked = {"component_id": None, "reads": ["spec_Ghana"]}
    conversation.turn.charted = {
        "charted": [asked],
        "off-canvas": [asked, {**asked, "component_id": held["component_id"]}],
        "read-back": [asked, {**asked, "component_id": held["component_id"]}],
        "read-back-of-a-plan": [{"component_id": held["component_id"], "reads": []}],
    }.get(ghana, [])
    translator._final_text += "Aid rose."

    frames = await translator.finish()

    text = next(f for f in frames if isinstance(f, MessageComplete)).text
    chips = next(f for f in frames if isinstance(f, Suggestions)).items
    assert "gross disbursements" in text
    assert ("is a loose match" in text) is noted
    assert ("net disbursements" in text) is described
    assert ("spec_Ghana" in {chip.choice_id.split(":")[0] for chip in chips}) is described


async def test_an_answer_using_no_part_with_scope_choices_states_no_basis_line() -> None:
    unscoped = fetched_part({**example_part(), "scope_options": None})

    _, frames = await _answered([unscoped])

    assert not any(isinstance(frame, MessageDelta) for frame in frames)
    assert next(f for f in frames if isinstance(f, MessageComplete)).text == "The US gave $7.9bn."


def _held_card(number: int, runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A drawn card reading `spec_{number}` whose freshness lists `runs`."""
    return {
        "component_id": f"cmp_held_{number}",
        "revision": 1,
        "type": "line_chart",
        "payload": {"component": {"title": {"text": f"Card {number}"}}},
        "provenance": {
            "inputs": [{"spec_id": f"spec_{number}", "content_version": "v1"}],
            "freshness": {"held": list(runs)},
        },
    }


# The source each kind of run below comes from: CRS's partly reported years, IDS's
# projections.
_RUN_SOURCES = {"partial": "dfo/crs", "projected": "dfo/ids"}


def _held_version(number: int, runs: Sequence[Mapping[str, Any]], **years: int) -> dict[str, Any]:
    """The version result of `spec_{number}`, whose coverage states `runs`, each a
    `coverage.held_back_runs` entry, over the first and last years `years` gives
    (`from`, `to`), none by default."""
    return version_result(
        version_facts(
            dataset=f"spec_{number:032x}",
            version=f"cv_{number:032x}",
            coverage={"rows": 10, **years, "held_back_runs": list(runs)},
        )
    )


def _ids_run(*, served: bool, end: int = 2030) -> dict[str, Any]:
    """IDS's projections for 2026 to `end`, served or left out."""
    return {
        "start_year": 2026,
        "end_year": end,
        "partial": False,
        "served": served,
        "source": "dfo/ids",
    }


def _held_lineage(number: int, runs: Sequence[Mapping[str, Any]]) -> CardLineage:
    """The lineage of card `number`: one retrieval whose version states `runs`, wire
    `HeldPeriod` dicts, as `coverage.held_back_runs` of the source each kind comes
    from (`_RUN_SOURCES`), with no first or last year, so the card reaches every one."""
    held_back_runs = [
        {
            "start_year": int(run["start"]),
            "end_year": int(run["end"]),
            "partial": run["status"] == "partial",
            "served": run["served"],
            "source": _RUN_SOURCES[run["status"]],
        }
        for run in runs
    ]
    return CardLineage(
        component_id=f"cmp_held_{number}",
        frame=(f"spec_{number}", "v1"),
        lineage=(ProvenanceInput(f"spec_{number}", "v1", _held_version(number, held_back_runs)),),
    )


# CRS 2025 partly reported, drawn by the card.
_PARTIAL_DRAWN = {"status": "partial", "start": "2025", "end": "2025", "served": True}
# CRS 2025 partly reported, left out of the card.
_PARTIAL_LEFT = {**_PARTIAL_DRAWN, "served": False}
# IDS projections for 2026 to 2030, left out of the card.
_PROJECTED_LEFT = {"status": "projected", "start": "2026", "end": "2030", "served": False}
_PROJECTED_DRAWN = {**_PROJECTED_LEFT, "served": True}
# A `/v2` run names no source and no reported share, so the lines name neither.
_PARTIAL_DRAWN_LINE = "2025 is partly reported. The newest complete year is 2024."
_PARTIAL_LEFT_LINE = "2025 is partly reported and is left out of these figures, which end in 2024."
_PROJECTED_LEFT_LINE = (
    "The source also publishes projections for 2026 to 2030, which these figures leave out."
)
_PROJECTED_DRAWN_LINE = (
    "Figures for 2026 to 2030 are the source's projections. The latest reported year is 2025."
)


def _projection_chips(frames: list[Any]) -> list[SuggestionItem]:
    chips = next(frame for frame in frames if isinstance(frame, Suggestions))
    return [chip for chip in chips.items if isinstance(chip, SuggestionItem)]


async def test_a_two_card_turn_says_each_cards_runs_once_and_offers_one_chip() -> None:
    """One card draws CRS's partly reported 2025, two leave IDS's projections
    out. The reply closes with each sentence once, the drawn run first, and
    offers one projection chip ahead of any scope chip. The stored turn keeps
    the line apart from the answer, and the digest a later turn's model reads
    holds no run."""
    translator, frames = await _answered(
        [fetched_part(example_part())],
        held=[[_PARTIAL_DRAWN], [_PROJECTED_LEFT], [_PROJECTED_LEFT]],
    )

    line = f"{_PARTIAL_DRAWN_LINE} {_PROJECTED_LEFT_LINE}"
    complete = next(frame for frame in frames if isinstance(frame, MessageComplete))
    chips = next(frame for frame in frames if isinstance(frame, Suggestions)).items
    assert complete.text.endswith(f"\n\n{line}")
    assert complete.text.count(_PROJECTED_LEFT_LINE) == 1
    assert _projection_chips(frames) == chips[:1]
    stored = translator._conversation.turns[-1]
    assert (stored["assistant"], stored["held_line"]) == ("The US gave $7.9bn.", line)
    assert _closed_turn(1, translator._conversation).reply == complete.text
    digest = json.dumps(translator._conversation.conversation_digest_state())
    assert "partly reported" not in digest
    assert "projections" not in digest


async def test_a_replanned_turn_says_the_runs_of_the_cards_drawn_before_and_after() -> None:
    """A plan run drew a card leaving CRS's 2025 out, the plan was revised, and
    the revised run drew a card of IDS projections. The reply says both cards'
    runs, and a run one card left out is not said where another card drew it."""
    _, frames = await _answered([], held=[[_PARTIAL_LEFT], [_PROJECTED_DRAWN], [_PROJECTED_LEFT]])

    complete = next(frame for frame in frames if isinstance(frame, MessageComplete))
    assert complete.text == (f"The US gave $7.9bn.\n\n{_PROJECTED_DRAWN_LINE} {_PARTIAL_LEFT_LINE}")
    assert _projection_chips(frames) == []


async def test_a_turn_its_cards_answer_says_each_run_whatever_its_narration_says() -> None:
    """The agent narrated a fetch of the IDS projections, the card left them
    out, and the agent closed with no text. The closing line says the
    projections were left out, whatever the narration names."""
    narration = "I'll fetch Kenya's debt service with the IDS projections for 2026 to 2030."
    translator, frames = await _answered(
        [], text="", narrations=[narration], held=[[_PROJECTED_LEFT]]
    )

    complete = next(frame for frame in frames if isinstance(frame, MessageComplete))
    assert complete.text == f"{narration}\n\n{_PROJECTED_LEFT_LINE}"
    assert translator._conversation.turns[-1]["held_line"] == _PROJECTED_LEFT_LINE


def _ids_block() -> dict[str, Any]:
    """The block of `spec_0`, a `/v2` part counting from International Debt Statistics."""
    part = described_part("spec_0", "external debt service paid by Kenya")
    part["names"] = [
        {
            "about": "source:",
            "kind": "source",
            "label": "International Debt Statistics",
            "node": "dataset/IDS",
            "origin": "provider_reported",
        }
    ]
    return spec_block_view(part)


@pytest.mark.parametrize(
    ("specs", "prompt"),
    [
        pytest.param(
            {"spec_0": _ids_block()},
            "Show projected International Debt Statistics for 2026 to 2030",
            id="labelled",
        ),
        pytest.param({}, "Show projections for 2026 to 2030", id="unlabelled"),
    ],
)
async def test_a_card_leaving_projections_out_offers_the_chip_named_by_its_part(
    specs: dict[str, Any], prompt: str
) -> None:
    """The chip names the card's part by the dataset its spec's part counts from,
    and by its label alone where no block names one."""
    _, frames = await _answered([], held=[[_PROJECTED_LEFT]], specs=specs)

    assert _projection_chips(frames) == [
        SuggestionItem(label="Show projections for 2026 to 2030", prompt=prompt)
    ]


async def test_a_turn_that_drew_no_card_says_nothing_of_held_years() -> None:
    """A prose answer whose search left projected and partial years out, on a
    turn whose words asked about projections, draws no card: the reply states
    no held sentence, no "no projections" note and offers no chip."""
    reading = {
        "text": "debt service",
        "status": "definite",
        "spec_id": "spec_0",
        "held_back": [
            {"kind": "projected", "source": "dfo/ids", "start_year": 2026, "end_year": 2030}
        ],
    }

    translator, frames = await _answered([reading], projection_asked=True)

    complete = next(frame for frame in frames if isinstance(frame, MessageComplete))
    assert complete.text == "The US gave $7.9bn."
    assert _projection_chips(frames) == []
    assert "held_line" not in translator._conversation.turns[-1]


@pytest.mark.parametrize(
    ("held", "asked", "noted"),
    [
        pytest.param([[_PARTIAL_DRAWN]], True, True, id="asked-none-held"),
        pytest.param([[]], True, True, id="asked-card-states-nothing"),
        pytest.param([[_PARTIAL_DRAWN]], False, False, id="not-asked-this-turn"),
        pytest.param([[_PARTIAL_DRAWN], [_PROJECTED_LEFT]], True, False, id="one-card-holds-some"),
    ],
)
async def test_the_data_holds_no_projections_only_when_this_turn_asked_and_no_card_holds_any(
    held: list[list[dict[str, Any]]], asked: bool, noted: bool
) -> None:
    """The note follows the turn's own words, not the licence a conversation
    carries, and only when no card the turn drew lists a projected run."""
    _, frames = await _answered([], held=held, projection_asked=asked)

    complete = next(frame for frame in frames if isinstance(frame, MessageComplete))
    assert complete.text.endswith(NO_PROJECTIONS_NOTE) is noted


# An IDS frame serving projections for 2026 to 2030.
_IDS_SERVED = _held_version(0, [_ids_run(served=True)])
# An IDS frame leaving its projections for 2026 to 2030 out.
_IDS_LEFT = _held_version(0, [_ids_run(served=False)])


def _land_drawn(
    conversation: ConversationState,
    number: int,
    *,
    manifest: dict[str, Any],
    window: tuple[str, str],
) -> None:
    """Land card `number`, drawing `window` from a frame whose one retrieval's
    manifest is `manifest`. Its freshness lists the runs cut to the window,
    as `harness.studio.clients.executor` writes them."""
    lineage = CardLineage(
        component_id=f"cmp_held_{number}",
        frame=(f"spec_{number}", "v1"),
        lineage=(ProvenanceInput(f"spec_{number}", "v1", manifest),),
    )
    drawn = {"start": window[0], "end": window[1]}
    component = {
        **_held_card(number, _held_periods(lineage.lineage, drawn=drawn)),
        "fact_summary": {"window": drawn},
    }
    land_component(conversation, component, lineage=lineage)


async def _closed_on(
    cards: Sequence[tuple[dict[str, Any], tuple[str, str]]], *, projection_asked: bool = False
) -> tuple[str, list[SuggestionItem], ConversationState]:
    """The reply, projection chips and conversation of a turn drawing
    `cards`, each a manifest and the window drawn from it."""
    current_conversation_id.set("c1")
    translator = _translator()
    translator._conversation.turn.projection_asked = projection_asked
    for number, (manifest, window) in enumerate(cards):
        _land_drawn(translator._conversation, number, manifest=manifest, window=window)
    translator._final_text = "Debt service rises."
    frames = await translator.finish()
    complete = next(frame for frame in frames if isinstance(frame, MessageComplete))
    return complete.text, _projection_chips(frames), translator._conversation


@pytest.mark.parametrize(
    ("window", "years"),
    [
        pytest.param(("2028", "2030"), ("2026", "2030"), id="drawn-from-inside-the-run"),
        pytest.param(("2020", "2027"), ("2026", "2027"), id="drawn-to-inside-the-run"),
    ],
)
async def test_a_card_drawing_part_of_a_projected_run_names_the_runs_own_reported_year(
    window: tuple[str, str], years: tuple[str, str]
) -> None:
    """A card drawing 2028 to 2030 of IDS's 2026-2030 projections keeps the
    run's first year in the turn record, and the reply names 2025 as the
    latest reported year (2027 is a projection). A card drawing 2020 to
    2027 names the run to 2027, the years it holds. Another card leaving the
    same run out is not said beside it, and offers no chip."""
    text, chips, conversation = await _closed_on(
        [(_IDS_SERVED, window), (_IDS_LEFT, ("2015", "2025"))]
    )

    drawn = conversation.turns[-1]["cards"][0]
    assert [(run["start"], run["end"]) for run in drawn["runs"]] == [years]
    assert text == (
        f"Debt service rises.\n\nFigures for {years[0]} to {years[1]} are the source's"
        " projections. The latest reported year is 2025."
    )
    assert chips == []


# An IDS frame leaving its projections for 2026 to 2028 out, of an indicator
# projected over fewer years.
_IDS_LEFT_TO_2028 = _held_version(0, [_ids_run(served=False, end=2028)])


@pytest.mark.parametrize(
    "cards",
    [
        pytest.param(
            [(_IDS_SERVED, ("2015", "2024")), (_IDS_LEFT, ("2015", "2025"))],
            id="a-served-run-no-card-reaches",
        ),
        pytest.param(
            [(_IDS_LEFT_TO_2028, ("2015", "2025")), (_IDS_LEFT, ("2015", "2025"))],
            id="two-runs-of-one-source",
        ),
    ],
)
async def test_the_projection_chip_offers_the_years_the_closing_line_names(
    cards: list[tuple[dict[str, Any], tuple[str, str]]],
) -> None:
    """A served run a card does not reach puts no projections on the canvas,
    so the run another card left out is said and offered. Two cards leaving
    out runs of one source are said and offered as one run."""
    text, chips, _ = await _closed_on(cards)

    assert text == f"Debt service rises.\n\n{_PROJECTED_LEFT_LINE}"
    assert [chip.label for chip in chips] == ["Show projections for 2026 to 2030"]


async def test_a_run_one_card_drew_and_another_left_out_is_said_once() -> None:
    """Card A draws IDS's projections and card B leaves the same run out. The reply
    states the run once and offers no chip for years already on the canvas."""
    drew = _held_version(0, [_ids_run(served=True)])
    left_out = _held_version(1, [_ids_run(served=False)])

    text, chips, _ = await _closed_on([(drew, ("2015", "2030")), (left_out, ("2015", "2025"))])

    assert text == (
        "Debt service rises.\n\nFigures for 2026 to 2030 are the source's projections."
        " The latest reported year is 2025."
    )
    assert chips == []


@pytest.mark.parametrize(
    ("manifest", "window"),
    [
        pytest.param(_IDS_LEFT, ("2000", "2020"), id="left-out-past-the-window"),
        pytest.param(_IDS_SERVED, ("2024", "2024"), id="served-outside-the-window"),
    ],
)
async def test_a_card_whose_frame_states_projections_never_says_the_data_holds_none(
    manifest: dict[str, Any], window: tuple[str, str]
) -> None:
    """A turn asking about the future draws a card whose window reaches none
    of the projected years its frame states. The card reaches no run, and the
    reply does not say the data holds no projections."""
    text, _, conversation = await _closed_on([(manifest, window)], projection_asked=True)

    assert not any(run["reached"] for run in conversation.turns[-1]["cards"][0]["runs"])
    assert NO_PROJECTIONS_NOTE not in text


async def test_a_turn_asking_about_the_future_names_projections_its_card_stops_short_of() -> None:
    """Over a card ending in 2020 whose frame left IDS's projections out, a
    turn asking about the future is told they exist and offered them; a turn
    that did not ask hears nothing of them."""
    asked, asked_chips, _ = await _closed_on([(_IDS_LEFT, ("2000", "2020"))], projection_asked=True)
    unasked, unasked_chips, _ = await _closed_on([(_IDS_LEFT, ("2000", "2020"))])

    assert asked == f"Debt service rises.\n\n{_PROJECTED_LEFT_LINE}"
    assert [chip.label for chip in asked_chips] == ["Show projections for 2026 to 2030"]
    assert (unasked, unasked_chips) == ("Debt service rises.", [])


async def test_a_table_whose_reads_stop_short_of_a_run_left_out_says_nothing_of_it() -> None:
    """A table states no drawn window, so the card reaches runs against its
    manifest's window. An IDS read of 2000 to 2010 leaving 2026 to 2030 out
    gets no sentence and no chip, while a turn asking about the future is
    still told the projections exist."""
    manifest = _held_version(0, [_ids_run(served=False)], **{"from": 2000, "to": 2010})

    async def closed(*, asked: bool) -> tuple[str, list[SuggestionItem]]:
        current_conversation_id.set("c1")
        translator = _translator()
        translator._conversation.turn.projection_asked = asked
        lineage = CardLineage(
            component_id="cmp_held_0",
            frame=("spec_0", "v1"),
            lineage=(ProvenanceInput("spec_0", "v1", manifest),),
        )
        component = _held_card(0, _held_periods(lineage.lineage, drawn={}))
        land_component(translator._conversation, component, lineage=lineage)
        translator._final_text = "Debt service rises."
        frames = await translator.finish()
        complete = next(frame for frame in frames if isinstance(frame, MessageComplete))
        return complete.text, _projection_chips(frames)

    assert await closed(asked=False) == ("Debt service rises.", [])
    text, chips = await closed(asked=True)
    assert text == f"Debt service rises.\n\n{_PROJECTED_LEFT_LINE}"
    assert [chip.label for chip in chips] == ["Show projections for 2026 to 2030"]


@pytest.mark.parametrize(
    ("held", "asked", "reply"),
    [
        pytest.param(
            [{**_PROJECTED_DRAWN, "start": "2028"}], False, "Debt service rises.", id="cut-run"
        ),
        pytest.param([], True, "Debt service rises.", id="dropped-projected-run"),
    ],
)
async def test_a_card_read_from_no_manifest_states_no_run_and_no_absence(
    held: list[dict[str, Any]], asked: bool, reply: str
) -> None:
    """A card whose lineage is not found lists only runs cut to, or dropped
    by, the window it draws: the reply words no cut run as a whole one, and a
    turn asking about the future does not hear the data holds no
    projections."""
    current_conversation_id.set("c1")
    translator = _translator()
    translator._conversation.turn.projection_asked = asked
    land_component(translator._conversation, _held_card(0, held), lineage=None)
    translator._final_text = "Debt service rises."
    frames = await translator.finish()

    complete = next(frame for frame in frames if isinstance(frame, MessageComplete))
    assert complete.text == reply
    assert _projection_chips(frames) == []


def test_a_recorded_plan_after_a_switch_reaches_the_card_in_the_users_words() -> None:
    """A health share of US aid, switched to net: the card is titled by the
    ask and summed up in one sentence, its step labels name no basis, one
    step gives the answer, each scope choice goes by its short name, a
    default gives no reason, and the planner's slug reads as words."""
    payload = recorded_payload("long_switched_to_net")

    frame = _translator()._interrupt_frames(_card(payload))[-1]

    assert isinstance(frame, PlanProposed)
    assert frame.title == "Health share of US ODA in 2023"
    assert frame.summary is not None
    assert frame.summary.startswith("Net disbursements, current USD, in 2023")
    assert [(step.label, step.gives_answer) for step in frame.steps] == [
        ("Fetch health for United States", False),
        ("Total health", False),
        ("Fetch official development assistance for United States", False),
        ("Total official development assistance", False),
        ("Health as a share of official development assistance", True),
    ]
    assert [(row.question, row.chosen, row.reason) for row in frame.decisions or ()] == [
        (
            "Denominator source for US total ODA to compute the sector share",
            "crs total",
            "Using the CRS total ensures consistent cash-flow accounting between numerator "
            "and denominator, avoiding grant-equivalent vs cash disbursement mismatches and "
            "CRS reporting gaps against DAC1.",
        ),
        ("Sector", "health incl. population and reproductive health (CRS 120 + 130)", ""),
        (
            "Basis",
            "net disbursements, current USD",
            "The user chose net disbursements, current USD on the plan.",
        ),
    ]


@pytest.mark.parametrize(
    ("ask", "by_step"),
    [
        ("Health share of US ODA in 2023, in constant 2020 euros and in current ones", True),
        ("Health share of US ODA in 2023, in Saudi riyals", True),
        ("Health share of US ODA in 2023, in current US dollars", False),
        ("Health share of ODA from euro area countries", False),
        ("Health share of US ODA in 2023", False),
    ],
)
def test_an_ask_naming_other_money_than_served_goes_by_its_step_on_the_card_and_to_the_model(
    ask: str, by_step: bool
) -> None:
    """The plan reads current US dollars, whatever prices the brief's words name. Any other ask
    stands word for word."""
    recorded = recorded_payload("long")
    (answered,) = recorded["answered"]
    other = "And which year had the largest share?"
    payload = {
        **recorded,
        "asks": [ask, other],
        "answered": [answered, {**answered, "ask": 1}],
    }
    label = "Health as a share of official development assistance"

    frame = _translator()._interrupt_frames(_card(payload))[-1]

    assert isinstance(frame, PlanProposed)
    (answering,) = [step for step in frame.steps if step.gives_answer]
    assert answering.label == label
    shown = label if by_step else ask
    assert [frame.title, *(each.ask for each in frame.asks or ())] == [shown, shown, other]
    record = PlanRecord.from_plan(plan_from_payload(payload))
    assert [each.ask for each in record.asks] == [shown, other]


async def test_a_chart_batch_reads_its_cards_sums_together_under_one_deadline(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A drain lands three cards, each of which may rest on a sum whose
    recipe is read before the batch goes out (`read_summed_frame`). The
    reads run together, and the first two finish only once both have started.
    The third never answers, and at the shared deadline its card goes out
    read as resting on no sum, so it offers no change."""
    current_conversation_id.set("c1")
    store, conversation = await _stored_conversation(pg_engine)
    drawn = [_written_component(f"cmp_{index}") for index in range(3)]

    async def executor(*, tool: str, args: dict[str, object], on_progress=None) -> dict[str, Any]:
        del tool, args, on_progress
        return {"outcome": "ok", "component": drawn.pop(0)}

    recorder = RecordingExecutor(executor, store=store)
    translator = Translator(conversation=conversation, recorder=recorder)
    started = 0
    both = asyncio.Event()
    summed = object()

    async def read(lineage: Any) -> Any:
        nonlocal started
        started += 1
        if started > 2:
            await asyncio.Event().wait()
        if started == 2:
            both.set()
        await both.wait()
        return summed

    totals: list[Any] = []

    def changeable(component: Any, lineage: Any, *, total: Any, **kwargs: Any) -> None:
        totals.append(total)

    monkeypatch.setattr(studio_translate_module, "read_summed_frame", read)
    monkeypatch.setattr(studio_translate_module, "SUMMED_READ_DEADLINE_S", 0.2, raising=False)
    monkeypatch.setattr(translator, "_changeable_card", changeable)
    for _ in range(3):
        written = await recorder(tool="write_component", args={})
        recorder.land_component(written["component"])
    answer = types.FunctionResponse(id="m", name="make_charts", response={"charts": []})

    frames = await asyncio.wait_for(
        translated(translator, ToolsAnswered(answers=(answer,), state={})), timeout=3
    )

    assert [f.component_id for f in frames if f.event == "component.created"] == [
        "cmp_0",
        "cmp_1",
        "cmp_2",
    ]
    assert totals == [summed, summed, None]


def test_the_plan_card_span_carries_the_time_its_switches_took_to_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The card reads which rows the server can switch by a dry run of each
    (`harness.agents.host.switch_outcome.offered_slots`), and the plan card's span carries how
    long that took and how many rows it offers."""
    plan = _pricing_part(scripted_plan("kenya life expectancy", spec_id=None))
    payload = {**plan.model_dump(mode="json"), "revision": plan_revision(plan)}
    spans: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        "harness.studio.translate.pauses.record_span",
        lambda name, attributes: spans.append((name, attributes)),
    )

    _translator()._interrupt_frames(_card(payload))

    ((_, attributes),) = [span for span in spans if span[0] == "plan.card"]
    assert attributes["dfo.switches_offered"] == 1
    assert attributes["dfo.switch_dry_run_ms"] >= 0


def test_a_plan_step_that_holds_no_decision_adds_no_choice_members() -> None:
    plan = scripted_plan("kenya life expectancy", spec_id=None)

    assert choice_members(None, plan, str, {}) == {}


async def test_the_seed_nodes_writes_reach_the_turn_before_any_tool_answers() -> None:
    """The blocks the `seed` node wrote reach the turn's records from its own
    event, so a turn whose agent hands off to the planner with its first
    response, which answers no call, still reads the seeded block."""
    block = {"spec_id": "spec_seeded", "resolved": {}}
    translator = _translator()

    frames = await translated(
        translator, SeedWritten(state={ORCHESTRATOR_SPECS_KEY: {"spec_seeded": block}})
    )
    frames += await translated(translator, NodeDone("orchestrate", "plan", {}))

    assert frames == []
    assert translator._conversation.turn.specs == {"spec_seeded": block}
