"""A choice moved on the plan card, and a Stop, on the turn loop.

The `switch` node revises the plan in code for a scope row the user moved,
and offers it back to `approve`; a planner decision's row routes to the
planner, which replans with the pick held. Each runs under the turn's
`StopScope`, so the first Stop ends only the revision or the replan and
the card is offered again, while any other Stop cancels the node and closes
the turn.

The turns run the real nodes over a scripted orchestrator, a fake planner
and data-mcp over a Search stub (`tests.support.graph.plan_turns.plan_nodes`), on
Postgres (`testkit.harness.turn_driver.TurnDriver`). A turn opens with the readings
and blocks an earlier search would have written (`tests.support.graph.graph_turns.given`).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, cast, override

import httpx2
import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from evals.planner_entry import entry, recordings, validate
from fastmcp import Client
from google.genai import types
from harness.agents.host.answers import store_searched_pin_readings
from harness.agents.host.surface import child_executor
from harness.agents.planner.call import PLAN_READ_STATE_KEY, PlannerCall
from harness.agents.planner.session import session_steps
from harness.agents.planner.submit.alignment.pins import (
    SearchedPin,
    save_aligned_pin,
    save_searched_pin,
)
from harness.agents.planner.submit.chain import scope_choice_decisions
from harness.agents.planner.translate.tool import build_translate
from harness.cards.plan_card.display import choice_id, count_choice_id, decision_option_id
from harness.cards.plan_card.sentence_tables import StopCode
from harness.cards.records.text import SearchReading
from harness.graph.nodes import approve as approve_module
from harness.graph.nodes import switch as switch_module
from harness.graph.nodes.approve import offer
from harness.graph.nodes.plan_done import record_plan
from harness.graph.nodes.switch import SCOPE_CHOICE_NOT_APPLIED, SWITCH_CANCELLED, SwitchFailedError
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.contracts import reading_facts
from harness.pipeline.evidence.entities import named_members, resolve_group
from harness.pipeline.execution.entry import execute_approved_plan
from harness.pipeline.execution.ledger import InMemoryRunLedger
from harness.pipeline.execution.outcomes import Accepted
from harness.pipeline.prices import UNIT_ROWS_STATE_KEY
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import (
    FixtureSurface,
    ProgressCallback,
    ProgressReport,
    ToolCallResult,
    ToolSchema,
)
from harness.pipeline.translation.discovery.deadline import RESOLVED_STATE_PREFIX
from harness.pipeline.translation.discovery.discover_source import _PinRecords, _resolve_pin_block
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import Decision, DecisionFixes, ResolvedBy, search_pin_slot
from harness.plan.model.phrasing import CONSTANT_PRICES, CURRENT_PRICES
from harness.plan.model.plan import DecisionPick, authored, plan_revision
from harness.plan.model.plan import Plan as PlannerPlan
from harness.plan.model.requirements import DatasetRequirement, Entity, RankRequirement, Unit
from harness.plan.search.answer import ANSWER_ENTRY_KEY, measure_alternatives, spec_block_view
from harness.plan.search.dataset_definition import CurrencyOption, currency_items
from harness.plan.search.envelope import source_from_spec_block
from harness.plan.search.scope_choices import PLANNER_AXES_BLOCK_KEY
from harness.plan.state.held_plan import decision_pick, load_plan, save_decision_pick, save_plan
from harness.plan.state.plan_slots import (
    DECISION_PICK_STATE_KEY,
    PIN_SOURCES_SLOT,
    WINDOWED_PINS_SLOT,
    AlignedPin,
    PinSource,
    current_recorded_identity,
)
from harness.plan.state.slot import SessionState
from harness.plan.terms.records import Period, RankAmong, RankDirection, Reduction, StatVarReading
from harness.plan.terms.workflow import ReadingSetBy
from harness.settings import Settings
from harness.studio.clients.resolver import McpResolver
from harness.tools.build import build_orchestrator_tools
from harness.tools.call import OrchestratorCall
from harness.turn import transcript
from harness.turn.conversation.state import ConversationState
from harness.turn.events import NodeDone, TurnFailed
from harness.turn.loop import Outcome, stop_turn
from harness.turn.node import Next, NodeCtx
from harness.turn.slots.keys import (
    ORCHESTRATOR_CURRENCIES_KEY,
    ORCHESTRATOR_DEFINITIONS_KEY,
    ORCHESTRATOR_PENDING_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPECS_KEY,
    ORCHESTRATOR_UNIT_READ_KEY,
    ORCHESTRATOR_UNIT_SERVED_KEY,
    ORCHESTRATOR_UNIT_SETTLED_KEY,
    PICK_REPLAN_KEY,
)
from harness.turn.slots.searches import store_search
from harness.turn.slots.units import (
    ServedUnit,
    card_unit_offers,
    spec_price_decision,
    unit_row_offers,
    units_reread,
    user_prices,
)
from harness.turn.store import Cursor, TurnStatus
from harness.wire.units import UnitChoice
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit import identity_v2
from testkit.clock import until
from testkit.harness.data_mcp_definitions import (
    ANSWER_PATH,
    DataMcpDefinitions,
    SearchStub,
    StubDataset,
    described_part,
    problem,
    serving_apis,
)
from testkit.harness.scripted import ScriptedPlannerModel, ScriptedSurface
from testkit.harness.scripted_genai import ScriptedGenai, call_part, reply, text_part
from testkit.harness.scripted_plan import scripted_fetch_series_stats
from testkit.harness.scripted_tools import plan_call, scripted_orchestrator
from testkit.harness.turn_driver import SegmentRun, TurnDriver, numbered_call_ids, scripted_models
from testkit.stub_transport import StubTransport
from testkit.v2_contract import search_answer

from ...support.agents.planner_entry import base_program
from ...support.agents.planner_host import node_ctx, served_planner
from ...support.agents.planner_host import plan_call as minimal_plan
from ...support.agents.route5_wholes import (
    Route5Edits,
    Route5Wholes,
    definition_of,
    described,
)
from ...support.agents.session_events import one_answer, turn_pause, user_answer
from ...support.graph.graph_turns import given, opening_graph
from ...support.graph.orchestrate_ask import (
    AID,
    FK_DEFINITION,
    FK_GROSS,
    FK_NET,
    FK_NET_DEFINITION,
    OTHER,
    OTHER_DEFINITION,
    UnitSearch,
    fk_dataset,
    open_reading,
)
from ...support.graph.plan_cards import (
    SPEC_A,
    ScriptedExecutor,
    _fixture_surface,
    _get_data_manifest,
    _Planner,
    _planner_plan,
    _row_id,
    scoped_plan,
)
from ...support.graph.plan_turns import approve_answer, plan_nodes
from ...support.graph.scope_scenarios import (
    _hashed_scope,
    _switched_answer,
    switch_datasets,
)
from ...support.studio.apply_unit import usd_currency
from ...support.tools.orchestrator_tools import in_unit, over_window

_BRIEF = "kenya debt"


@pytest.fixture
async def real_schemas() -> list[ToolSchema]:
    """The real servers' tool schemas, which `_planner_plan`'s steps are hashed against."""
    return await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()


def _driver(
    engine: AsyncEngine,
    planner: Any,
    *,
    search: SearchStub | None = None,
    tool_surface: Any = None,
    specs: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    handover: types.Part | None = None,
) -> TurnDriver:
    """One instance whose agent hands `_BRIEF`, or the `plan` call `handover`, to `planner`, which drafts the
    card and revises its switches, posting through data-mcp over `search`.
    The turn opens with `specs` and `state` when given, as earlier searches
    would have left them."""
    models = scripted_models(orchestrator=[reply(handover or plan_call(_BRIEF))])
    nodes = plan_nodes(
        scripted_orchestrator(),
        models,
        run_ledger=InMemoryRunLedger(),
        tool_surface=tool_surface if tool_surface is not None else ScriptedSurface(),
        executor=ScriptedExecutor(),
        planner=planner,
        definition_surface=DataMcpDefinitions(search=search) if search is not None else None,
    )
    before = given(specs=specs, state=state) if specs or state else None
    return TurnDriver(engine, graph=opening_graph(nodes, before=before))


def _output_of(run: SegmentRun, node: str) -> Any:
    """What `node` last handed on in `run`."""
    outputs = [e.output for e in run.events if isinstance(e, NodeDone) and e.node == node]
    return outputs[-1] if outputs else None


def _pauses_on_the_card(run: SegmentRun) -> bool:
    return run.outcome is Outcome.PAUSED and run.pause.kind == "approve"


# --- a planner decision's pick ----------------------------------------------------------


_PLANNER_ASK = "planner_ask"


# What a `PlannerModel` answers for a planner run that ended on a question for
# the user, which the `planner` node pauses on.
_ASKED = {"asked": {"call_id": "a1", "args": {"message": "Which years?"}}}


# The row of the prices the user chose for `_planner_plan`'s part, which a stored plan
# with no program states (`harness.pipeline.prices.prices_slot`): a pick of
# the other prices is one the card offers on such a plan, and it reaches the planner
# node (`harness.agents.host.switch_outcome`).
_PRICES_SLOT = f"user_prices_{SPEC_A}"


def _picked_window(plan: PlannerPlan) -> DecisionPick:
    """The pick of a planner decision the card offers to switch
    (`harness.cards.plan_card.display.switchable_decision`): `_pickable_plan`'s prices row switched
    to
    constant prices on `plan`."""
    return DecisionPick.on_card(authored(plan), slot=_PRICES_SLOT, chosen=CONSTANT_PRICES)


_PICK_SWITCH = {
    "choice_id": f"decision/{_PRICES_SLOT}",
    "option_id": decision_option_id(CONSTANT_PRICES),
}
# A drafting key the replan writes, which a replan that does not land puts back.
_DRAFTING_KEY = "planner:replan_scratch"


def _with_prices_row(plan: PlannerPlan, *, picked: bool = False) -> PlannerPlan:
    """`plan` with the user's prices for its part on each dataset it reads: current,
    or constant 2023 prices where the replan `picked` the other option."""
    prices = Decision(
        slot=_PRICES_SLOT,
        description="Which prices the part reads in.",
        options=[CURRENT_PRICES, CONSTANT_PRICES],
        chosen=CONSTANT_PRICES if picked else CURRENT_PRICES,
        resolved_by=ResolvedBy.USER,
        rationale="The user chose them.",
        fixes=DecisionFixes(prices="constant" if picked else "current"),
    )
    unit = (
        Unit(currency="USD", prices="constant", base_year=2023)
        if picked
        else Unit(currency="USD", prices="current")
    )
    return plan.model_copy(
        update={
            "decisions": (*plan.decisions, prices),
            "evidence_requirements": tuple(
                r.model_copy(update={"unit": unit, "decision_ids": (*r.decision_ids, _PRICES_SLOT)})
                if isinstance(r, DatasetRequirement)
                else r
                for r in plan.evidence_requirements
            ),
        }
    )


def _pickable_plan(
    *, schemas: list[ToolSchema], chosen: str = "2015-2024", version: int = 1
) -> PlannerPlan:
    """`_planner_plan` with its window decision fixing the period, and the user's
    prices for its part, so the card offers the prices row. `chosen` is the window's
    option, and its other option stands for the plan a replan of the prices pick
    drafts, in constant prices."""
    plan = _planner_plan(schemas=schemas, version=version)
    (window,) = plan.decisions
    fixed = window.model_copy(
        update={"chosen": chosen, "fixes": DecisionFixes(period=Period(start=2015, end=2024))}
    )
    return _with_prices_row(
        plan.model_copy(update={"decisions": (fixed,)}), picked=chosen != "2015-2024"
    )


class _ReplanPlanner(_Planner):
    """A `PlannerModel` that drafts its first plan outright and, on every
    later call, writes `_DRAFTING_KEY` and the pick it is handed, as
    `PlannerAdapter` records it, notes the snapshot the state holds under
    `PICK_REPLAN_KEY` (`held_snapshot`), waits for `release` when given one,
    and then answers its next scripted result."""

    def __init__(self, plans: list[dict[str, Any]], release: asyncio.Event | None = None) -> None:
        super().__init__(plans)
        self.release = release
        self.replanning = asyncio.Event()
        self.held_snapshot: Any = None

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        if self.calls:
            ctx = kwargs["ctx"]
            self.held_snapshot = ctx.state.get(PICK_REPLAN_KEY)
            ctx.state[_DRAFTING_KEY] = "draft"
            if (pick := kwargs.get("pick")) is not None:
                save_decision_pick(ctx.state, pick)
            self.replanning.set()
            if self.release is not None:
                await self.release.wait()
        return await super().__call__(**kwargs)


async def _carded(driver: TurnDriver) -> SegmentRun:
    """The turn's first segment, paused on the plan card."""
    paused = await driver.turn(_BRIEF)
    assert _pauses_on_the_card(paused), paused.outcome
    return paused


def _answer_switch(switch: Mapping[str, Any]) -> dict[str, Any]:
    return {"approved": None, "switch": dict(switch)}


async def test_a_planner_decisions_pick_replans_with_the_pick_held(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> None:
    """A switch of a planner decision's row routes to the planner, which is
    handed the pick, no amendment, and the plan on record, and offers the
    replanned plan with nothing else moved."""
    plan = _pickable_plan(schemas=real_schemas)
    replanned = _pickable_plan(schemas=real_schemas, chosen="2018-2024", version=2)
    planner = _ReplanPlanner(
        [
            {"plan": plan.model_dump(mode="json"), "summary": {}},
            {"plan": replanned.model_dump(mode="json"), "summary": {}},
        ]
    )
    driver = _driver(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    card = (await _carded(driver)).pause

    run = await driver.answer(_answer_switch(_PICK_SWITCH), to=card)

    assert planner.calls[1]["pick"] == _picked_window(plan)
    assert planner.calls[1]["amendment"] is None
    assert planner.calls[1]["prior_plan"] == plan.model_dump(mode="json")
    offered = _output_of(run, "planner")
    assert offered["revision"] == plan_revision(replanned)
    assert "moved" not in offered
    assert _pauses_on_the_card(run)
    state = run.cursor.state
    assert state[_DRAFTING_KEY] == "draft"
    # The pick belongs to its entry, and only a pause records the snapshot.
    assert decision_pick(cast(SessionState, state)) is None
    assert planner.held_snapshot is None
    assert state.get(PICK_REPLAN_KEY) is None


async def test_a_switch_to_the_option_a_planner_decision_has_offers_the_plan_unchanged(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> None:
    """A switch of a planner decision's row to the option it already has
    does not apply: the planner is not called again, and the card offers the
    plan on record with `switch_failed`, saying the choice is already on it."""
    plan = _pickable_plan(schemas=real_schemas)
    planner = _ReplanPlanner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    driver = _driver(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    card = (await _carded(driver)).pause
    switch = {"choice_id": "decision/window", "option_id": decision_option_id("2015-2024")}

    run = await driver.answer(_answer_switch(switch), to=card)

    assert len(planner.calls) == 1
    offered = _output_of(run, "switch")
    assert offered["revision"] == plan_revision(plan)
    assert offered["switch_failed"]["choice_id"] == "decision/window"
    assert offered["switch_failed"]["reason"] == "That choice is already on the plan."
    assert PlannerPlan.model_validate_json(run.cursor.state["plan"]) == plan


# A pick dump an earlier release wrote: it reads what the card's requirements
# read as one digest and names the decisions to cite, and states no fixes.
_OLD_SHAPE_PICK = {
    "slot": "window",
    "chosen": "2018-2024",
    "origin_reading": "0" * 64,
    "cited": ["window"],
    "kept_requirements": {},
    "kept_decisions": {},
}


async def test_a_pick_this_release_cannot_read_offers_the_plan_unchanged(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The approve payload carries a pick in an earlier release's shape, as
    one written before a deploy. No replan runs: the card offers the plan on
    record with `switch_failed`, asking the user to make the choice again,
    and no pick is left in state."""
    plan = _pickable_plan(schemas=real_schemas)
    planner = _ReplanPlanner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    driver = _driver(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    card = (await _carded(driver)).pause
    monkeypatch.setattr(
        "harness.graph.nodes.approve.decision_pick",
        lambda *_, **__: SimpleNamespace(model_dump=lambda **_: _OLD_SHAPE_PICK),
    )

    run = await driver.answer(_answer_switch(_PICK_SWITCH), to=card)

    assert len(planner.calls) == 1
    offered = _output_of(run, "planner")
    assert offered["revision"] == plan_revision(plan)
    assert offered["switch_failed"] == {
        **_PICK_SWITCH,
        "code": SCOPE_CHOICE_NOT_APPLIED,
        "reason": "That choice could not be applied. Make it again.",
        "retryable": True,
    }
    state = run.cursor.state
    assert PlannerPlan.model_validate_json(state["plan"]) == plan
    assert state.get(DECISION_PICK_STATE_KEY) is None


class _StaleSnapshotPlanner(_ReplanPlanner):
    """`_ReplanPlanner` whose first draft leaves `PICK_REPLAN_KEY` holding a
    snapshot, as a pick replan paused on an ask the user never answered does."""

    def __init__(self, plans: list[dict[str, Any]], stale: dict[str, Any]) -> None:
        super().__init__(plans)
        self.stale = stale

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        if not self.calls:
            kwargs["ctx"].state[PICK_REPLAN_KEY] = self.stale
        return await super().__call__(**kwargs)


async def test_a_pick_this_release_cannot_read_puts_back_no_stale_snapshot(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A snapshot an earlier, unanswered pick replan left under
    `PICK_REPLAN_KEY` belongs to no resume. A fresh entry whose pick cannot
    be read leaves the plan and the drafting state as they stand, so the
    state on record matches the card it offers."""
    plan = _pickable_plan(schemas=real_schemas)
    stale = {
        "plan": _pickable_plan(
            schemas=real_schemas, chosen="2018-2024", version=2
        ).model_dump_json(),
        _DRAFTING_KEY: "stale",
    }
    planner = _StaleSnapshotPlanner([{"plan": plan.model_dump(mode="json"), "summary": {}}], stale)
    driver = _driver(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    carded = await _carded(driver)
    assert carded.cursor.state[PICK_REPLAN_KEY] == stale
    monkeypatch.setattr(
        "harness.graph.nodes.approve.decision_pick",
        lambda *_, **__: SimpleNamespace(model_dump=lambda **_: _OLD_SHAPE_PICK),
    )

    run = await driver.answer(_answer_switch(_PICK_SWITCH), to=carded.pause)

    assert _output_of(run, "planner")["switch_failed"]["code"] == SCOPE_CHOICE_NOT_APPLIED
    state = run.cursor.state
    assert PlannerPlan.model_validate_json(state["plan"]) == plan
    assert state.get(_DRAFTING_KEY) != "stale"
    assert state.get(PICK_REPLAN_KEY) is None


@pytest.mark.parametrize(
    ("code", "final", "reported", "retryable"),
    [
        ("budget_exhausted", False, "budget_exhausted", False),
        (None, False, StopCode.PLAN_NOT_READY.value, False),
        (StopCode.DISCOVERY_UNAVAILABLE.value, True, StopCode.DISCOVERY_UNAVAILABLE.value, True),
    ],
    ids=["coded", "uncoded", "service-unreachable"],
)
async def test_a_refused_pick_replan_offers_the_plan_unchanged_and_puts_its_state_back(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
    code: str | None,
    final: bool,
    reported: str,
    retryable: bool,
) -> None:
    """The planner refuses the replan: the card offers the plan on record
    again with the switch node's `switch_failed`, carrying the refusal's code,
    or the planner's `plan_not_ready` for a refusal stating none, and the
    sentence for the user, and the drafting state is put back. The same pick
    can succeed again only where a scope switch's revision could, whatever
    the refusal's `final` says."""
    plan = _pickable_plan(schemas=real_schemas)
    refused = {
        "text": "The draft budget is spent.",
        "final": final,
        "code": code,
        "reason": "This request has used its budget of 4 plan drafts.",
    }
    planner = _ReplanPlanner(
        [{"plan": plan.model_dump(mode="json"), "summary": {}}, {"refused": refused}]
    )
    driver = _driver(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    card = (await _carded(driver)).pause

    run = await driver.answer(_answer_switch(_PICK_SWITCH), to=card)

    offered = _output_of(run, "planner")
    assert offered["revision"] == plan_revision(plan)
    assert offered["switch_failed"] == {
        **_PICK_SWITCH,
        "code": reported,
        "reason": refused["reason"],
        "retryable": retryable,
    }
    assert _pauses_on_the_card(run)
    assert run.cursor.state.get(_DRAFTING_KEY) is None
    assert PlannerPlan.model_validate_json(run.cursor.state["plan"]) == plan


async def test_a_stopped_pick_replan_offers_the_plan_unchanged_and_puts_its_state_back(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> None:
    """The user stops the replan while the planner drafts: the draft is
    cancelled, and the card offers the plan on record again under
    `switch_cancelled`, as a stopped scope switch does."""
    plan = _pickable_plan(schemas=real_schemas)
    planner = _ReplanPlanner(
        [{"plan": plan.model_dump(mode="json"), "summary": {}}], release=asyncio.Event()
    )
    driver = _driver(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    card = (await _carded(driver)).pause

    resumed = asyncio.ensure_future(driver.answer(_answer_switch(_PICK_SWITCH), to=card))
    await asyncio.wait_for(planner.replanning.wait(), timeout=5)
    assert await driver.stop()
    run = await asyncio.wait_for(resumed, timeout=5)

    offered = _output_of(run, "planner")
    assert offered["revision"] == plan_revision(plan)
    assert offered["switch_failed"]["code"] == SWITCH_CANCELLED
    assert offered["switch_failed"]["retryable"] is True
    assert _pauses_on_the_card(run)
    assert run.cursor.state.get(_DRAFTING_KEY) is None


class _AskingOnPickPlanner(_ReplanPlanner):
    """`_ReplanPlanner` that, on its second call, asks the user a question
    after writing `_DRAFTING_KEY` and the pick, as `PlannerAdapter` records it."""

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        if len(self.calls) == 1:
            kwargs["ctx"].state[_DRAFTING_KEY] = "draft"
            save_decision_pick(kwargs["ctx"].state, kwargs["pick"])
            self.calls.append(kwargs)
            return _ASKED
        return await super().__call__(**kwargs)


async def test_a_planner_ask_during_a_pick_replan_keeps_its_state_and_resumes_with_the_pick(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> None:
    """The planner asks the user a question while replanning for a pick. The
    replan runs as a task so a Stop can reach it, and the ask still pauses
    the turn, with the replan's state kept for the resume, which is handed
    the pick again and offers the replanned plan."""
    plan = _pickable_plan(schemas=real_schemas)
    replanned = _pickable_plan(schemas=real_schemas, chosen="2018-2024", version=2)
    planner = _AskingOnPickPlanner(
        [
            {"plan": plan.model_dump(mode="json"), "summary": {}},
            {"plan": plan.model_dump(mode="json"), "summary": {}},
            {"plan": replanned.model_dump(mode="json"), "summary": {}},
        ]
    )
    driver = _driver(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    card = (await _carded(driver)).pause

    paused = await driver.answer(_answer_switch(_PICK_SWITCH), to=card)
    assert paused.pause.kind == _PLANNER_ASK
    assert paused.cursor.state[_DRAFTING_KEY] == "draft"

    run = await driver.answer({"answer": "2018"}, to=paused.pause)

    assert planner.calls[2]["pick"] == _picked_window(plan)
    assert _output_of(run, "planner")["revision"] == plan_revision(replanned)
    assert _pauses_on_the_card(run)


@pytest.mark.parametrize("ending", ["refused", "stopped"])
async def test_a_pick_replan_failing_after_an_ask_puts_back_the_state_from_before_the_pick(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema], ending: str
) -> None:
    """The planner asks a question while replanning for a pick, and the
    resumed replan is refused or the user stops it. The card offers the plan
    unchanged with `switch_failed`, and the state is as it stood before the
    pick, with no drafting state, no pick for a later revision of the plan
    to hold, and no record of the replan."""
    plan = _pickable_plan(schemas=real_schemas)
    refused = {"text": "No plan.", "final": False, "code": "plan_not_ready", "reason": "No plan."}
    planner = _AskingOnPickPlanner(
        [
            {"plan": plan.model_dump(mode="json"), "summary": {}},
            {"plan": plan.model_dump(mode="json"), "summary": {}},
            {"refused": refused},
        ],
        release=asyncio.Event() if ending == "stopped" else None,
    )
    driver = _driver(pg_engine, planner, tool_surface=_fixture_surface(real_schemas))
    card = (await _carded(driver)).pause
    paused = await driver.answer(_answer_switch(_PICK_SWITCH), to=card)
    assert paused.pause.kind == _PLANNER_ASK
    assert paused.cursor.state[PICK_REPLAN_KEY] is not None

    resumed = asyncio.ensure_future(driver.answer({"answer": "2018"}, to=paused.pause))
    if ending == "stopped":
        await asyncio.wait_for(planner.replanning.wait(), timeout=5)
        assert await driver.stop()
    run = await asyncio.wait_for(resumed, timeout=5)

    offered = _output_of(run, "planner")
    assert offered["revision"] == plan_revision(plan)
    assert offered["switch_failed"]["code"] == (
        SWITCH_CANCELLED if ending == "stopped" else "plan_not_ready"
    )
    assert _pauses_on_the_card(run)
    state = run.cursor.state
    assert PlannerPlan.model_validate_json(state["plan"]) == plan
    assert state.get(_DRAFTING_KEY) is None
    assert decision_pick(cast(SessionState, state)) is None
    assert state.get(PICK_REPLAN_KEY) is None


# --- a Stop outside a switch ---------------------------------------------------------------


class _StallingPlanner:
    """A `PlannerModel` that blocks mid-draft until released, recording
    whether its own task was cancelled and what it wrote to the turn's
    state: a turn stopped mid-draft must leave the draft gone and nothing it
    wrote after the Stop."""

    def __init__(self, *, ready: asyncio.Event, release: asyncio.Event) -> None:
        self._ready = ready
        self._release = release
        self.task: asyncio.Task[Any] | None = None
        self.state: dict[str, Any] | None = None

    async def __call__(self, *, ctx: Any, **_kwargs: Any) -> dict[str, Any]:
        self.task = asyncio.current_task()
        self.state = ctx.state
        self.state["planner_writes"] = [*self.state.get("planner_writes", []), "before"]
        self._ready.set()
        await self._release.wait()
        self.state["planner_writes"] = [*self.state.get("planner_writes", []), "after"]
        return {"plan": {}, "summary": {}}


async def test_a_turn_closed_mid_draft_cancels_the_planner_and_writes_no_state_after(
    pg_engine: AsyncEngine,
) -> None:
    """A Stop while the planner drafts, outside any switch, cancels the
    `planner` node and closes the turn `cancelled`. The draft must not
    survive: it is a live model and tool round trip that would otherwise
    keep running, and keep writing state, after the turn has closed."""
    ready, release = asyncio.Event(), asyncio.Event()
    planner = _StallingPlanner(ready=ready, release=release)
    driver = _driver(pg_engine, planner)

    running = asyncio.ensure_future(driver.turn(_BRIEF))
    await asyncio.wait_for(ready.wait(), timeout=5)
    assert planner.task is not None and not planner.task.done(), "the draft must be in flight"
    assert await driver.stop()
    run = await asyncio.wait_for(running, timeout=5)

    # If the draft survived the close it is still blocked on `release`;
    # release it and let it finish, so a late write shows up if one lands.
    release.set()
    await asyncio.sleep(0.05)

    assert run.outcome is Outcome.CANCELLED
    assert planner.task.cancelled(), "a turn closed mid-draft must cancel the draft, not orphan it"
    assert planner.state is not None
    assert planner.state.get("planner_writes") == ["before"], (
        "no draft write may land after the close"
    )
    assert "planner_writes" not in run.cursor.state


class _ReportsThenWaits(ScriptedSurface):
    """`ScriptedSurface`, whose `get_data` sends one progress report and then
    waits for `release` before answering, standing in for data-mcp polling
    a background apis operation."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.waiting: asyncio.Task[Any] | None = None
        self.cancelled = False

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, Any],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if op == "get_data":
            assert on_progress is not None
            on_progress(ProgressReport(progress=3, message="Preparing the dataset"))
            self.waiting = asyncio.current_task()
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


async def test_stopping_a_turn_mid_step_cancels_the_run_and_leaves_no_task_behind(
    pg_engine: AsyncEngine,
) -> None:
    """A Stop while an approved plan's step waits on its call cancels the
    `execute` node, and the plan's run, a task of its own, with it."""
    surface = _ReportsThenWaits()
    driver = _driver(pg_engine, ScriptedPlannerModel(), tool_surface=surface)
    card = (await _carded(driver)).pause

    running = asyncio.ensure_future(
        driver.answer(approve_answer(card.payload["revision"]), to=card)
    )
    await until(lambda: surface.waiting is not None, tick=0.005)
    assert await driver.stop()
    run = await asyncio.wait_for(running, timeout=5)

    assert run.outcome is Outcome.CANCELLED
    assert surface.waiting is not None and surface.waiting.done()
    assert surface.cancelled


# --- the switch node: a scope choice moved on the plan card, in code ----------


class _RevisingPlanner(_Planner):
    """A `PlannerModel` drafting `plans` and answering each revision with `revised`."""

    def __init__(self, plans: list[dict[str, Any]], revised: dict[str, Any]) -> None:
        super().__init__(plans)
        self._revised = revised
        self.revisions: list[dict[str, Any]] = []

    async def revise(self, **kwargs: Any) -> dict[str, Any]:
        self.revisions.append(kwargs)
        kwargs["ctx"].state["planner:rounds"] = 1
        return self._revised


# The dataset `_StoppedPlanner`'s revision searches for an input it pinned none for.
_SEARCHED_PIN = "spec_" + "7" * 32


class _StoppedPlanner(_RevisingPlanner):
    """A `_RevisingPlanner` whose revision the user stops while it runs: it writes
    drafting state, searches a dataset for an input it pinned none for and stores
    its reading (`store_searched_pin_readings`), as a revision of a share does,
    takes the Stop on the turn's open `StopScope` as the loop does, and waits to
    be cancelled."""

    async def revise(self, **kwargs: Any) -> dict[str, Any]:
        self.revisions.append(kwargs)
        ctx = kwargs["ctx"]
        ctx.state["planner:rounds"] = 1
        block = {"spec_id": _SEARCHED_PIN, "resolved": {"scope_choices": None}}
        save_searched_pin(
            cast(SessionState, ctx.state),
            SearchedPin(
                requirement_key="total",
                status="definite",
                spec_id=_SEARCHED_PIN,
                digest={
                    "part_digests": [
                        {
                            "variable": "US total ODA",
                            "status": "definite",
                            "spec_id": _SEARCHED_PIN,
                            "spec_block": block,
                        }
                    ]
                },
                asked_roles=("donor",),
            ),
        )
        store_searched_pin_readings(cast(SessionState, ctx.state))
        assert _SEARCHED_PIN in [r["spec_id"] for r in ctx.state[ORCHESTRATOR_SEARCHES_KEY]]
        assert ctx.stop.take("stop_1"), "the revision runs under the turn's open stop scope"
        return await self._stopped()

    async def _stopped(self) -> dict[str, Any]:
        """What the revision does once the Stop is taken: waits to be cancelled."""
        # Cancelled at once; the bound fails the test, not the suite, if not.
        await asyncio.sleep(5)
        raise AssertionError("a stopped revision is cancelled")


class _FinishingStoppedPlanner(_StoppedPlanner):
    """A `_StoppedPlanner` whose revision finishes in the step the Stop comes in,
    so the switch's wait sees both done."""

    async def _stopped(self) -> dict[str, Any]:
        return self._revised


class _Switch(NamedTuple):
    """A switch answered on the card (`_switch`): the instance, the planner, the
    plan, the scope and the segment the answer ran."""

    driver: TurnDriver
    planner: _RevisingPlanner
    plan: PlannerPlan
    scope: dict[str, Any]
    run: SegmentRun


async def _switch(
    engine: AsyncEngine,
    real_schemas: list[ToolSchema],
    search: SearchStub,
    revised: dict[str, Any] | None = None,
    *,
    option_id: str = "sector:120+130",
    aligned: bool = False,
    entity_groups: dict[str, Any] | None = None,
    stored_unreadable: bool = False,
    stored_groups: list[dict[str, Any]] | None = None,
    planner_type: type[_RevisingPlanner] = _RevisingPlanner,
    earlier_whole: AlignedPin | None = None,
    named: Mapping[str, Any] | None = None,
) -> _Switch:
    """A turn paused on a plan pinning the compiled US health aid source, its
    reading stored (marked as one the planner compiled to align a basis when
    `aligned`, as one whose sets were not readable when `stored_unreadable`,
    and as one resolved with `stored_groups` when given) beside its block
    naming `entity_groups` when given, with the `named` keys besides (its
    resolved parties and the rows its search bound) when given, held as the whole `earlier_whole` an
    earlier plan compiled from its part when given, then answered with a
    switch to `option_id`, by default its sector to CRS 120 and 130, through
    `search`."""
    scope = _hashed_scope()
    pin = scope["compiled"]["spec_id"]
    plan = scoped_plan(pin, scope, schemas=real_schemas)
    planner = planner_type(
        [{"plan": plan.model_dump(mode="json"), "summary": {}}],
        revised or {"refused": {"text": "unused"}},
    )
    reading = SearchReading.from_part(
        {
            "variable": "health aid",
            "status": "definite",
            "spec_id": pin,
            "scope": scope,
            "planner_axes": ["measure_basis"] if aligned else [],
            "entity_groups": stored_groups or [],
            "entity_groups_unreadable": stored_unreadable,
        }
    )
    state: dict[str, Any] = {ORCHESTRATOR_SEARCHES_KEY: [reading.model_dump(mode="json")]}
    if earlier_whole is not None:
        save_aligned_pin(
            cast(SessionState, state),
            earlier_whole.model_copy(update={"spec_id": pin}),
            warnings=(),
        )
    specs = (
        {
            pin: {
                "spec_id": pin,
                **(named or {}),
                "resolved": {
                    "scope_choices": scope,
                    "entity_groups": entity_groups,
                    **(named or {}).get("resolved", {}),
                },
            }
        }
        if entity_groups is not None
        else None
    )
    driver = _driver(engine, planner, search=search, specs=specs, state=state)
    card = (await _carded(driver)).pause
    choice_id = _row_id(plan, option_id.split(":", maxsplit=1)[0])
    async with serving_apis(search):
        run = await driver.answer(
            _answer_switch({"choice_id": choice_id, "option_id": option_id}), to=card
        )
    return _Switch(driver, planner, plan, scope, run)


@pytest.mark.parametrize("basis_row", [True, False], ids=["basis-row", "no-basis-row"])
async def test_a_switch_compiles_through_search_repins_the_plan_and_says_what_moved(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema], basis_row: bool
) -> None:
    """The switch node posts the option's ready edit on route 5, describes the
    dataset route 5 stores on route 4, re-pins the plan to it with
    no planner call, stores the new reading, and offers the revised plan
    with the basis the switch moved, under the id its row has, or would have
    on a plan showing no basis row."""
    scope = _hashed_scope()
    new_pin, envelope = _switched_answer(scope)
    revised = scoped_plan(
        new_pin,
        envelope["parts"][0]["spec"]["resolved"]["scope_choices"],
        schemas=real_schemas,
        version=2,
    )
    if not basis_row:
        basis = {d.slot for d in revised.decisions if d.scope and d.scope.axis == "measure_basis"}
        revised = PlannerPlan.model_validate(
            {
                **revised.model_dump(),
                "decisions": [d for d in revised.decisions if d.slot not in basis],
                "evidence_requirements": [
                    r.model_copy(
                        update={"decision_ids": tuple(i for i in r.decision_ids if i not in basis)}
                    )
                    for r in revised.evidence_requirements
                ],
            }
        )
    search = SearchStub(switch_datasets(scope))

    switched = await _switch(
        pg_engine, real_schemas, search, {"plan": revised.model_dump(mode="json"), "summary": {}}
    )

    planner, plan, run = switched.planner, switched.plan, switched.run
    assert len(planner.calls) == 1  # the first draft; the switch drafts nothing
    assert search.edited() == [
        {"base": scope["compiled"]["spec_id"], "options": ["sector:120+130"]}
    ]
    assert search.described() == [scope["compiled"]["spec_id"], new_pin]
    (revision,) = planner.revisions
    assert revision["inherits"] == {new_pin: scope["compiled"]["spec_id"]}
    assert [r["source_spec_id"] for r in revision["evidence_requirements"]] == [new_pin]
    assert PlannerPlan.model_validate(revision["prior_plan"]) == plan
    state = run.cursor.state
    assert new_pin in state["planner:pin_sources"]
    assert PlannerPlan.model_validate_json(state["plan"]) == revised
    stored = SearchReading.model_validate(state[ORCHESTRATOR_SEARCHES_KEY][-1])
    assert (stored.text, stored.spec_id) == ("health aid", new_pin)
    sector = stored.scope_options.axis("sector") if stored.scope_options else None
    assert sector is not None and sector.active is not None
    assert sector.active.id == "sector:120+130"
    assert _pauses_on_the_card(run)
    offered = _output_of(run, "switch")
    assert offered["revision"] == plan_revision(revised)
    assert offered["moved"] == [
        {
            "choice_id": _row_id(revised, "measure_basis"),
            "from_label": "gross disbursements, current USD",
            "to_label": "grant equivalents",
            "reason": "It conflicts with another choice.",
        }
    ]


async def test_a_switch_on_a_pin_an_earlier_plan_declared_a_whole_is_applied(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> None:
    """The switched source was compiled for an earlier plan as a whole with its
    sector left open, and the plan now pins it as a plain requirement with no
    `whole_of`: it is no whole, so the user's pick of one sector is posted to
    Search and the revised plan offered."""
    scope = _hashed_scope()
    new_pin, envelope = _switched_answer(scope)
    revised = scoped_plan(
        new_pin,
        envelope["parts"][0]["spec"]["resolved"]["scope_choices"],
        schemas=real_schemas,
        version=2,
    )
    search = SearchStub(switch_datasets(scope))
    part = "spec_" + "4" * 32
    whole = AlignedPin(origin=part, option_ids=(), spec_id="", digest={}, whole_axis="flow_scope")

    switched = await _switch(
        pg_engine,
        real_schemas,
        search,
        {"plan": revised.model_dump(mode="json"), "summary": {}},
        earlier_whole=whole,
    )

    assert len(search.edited()) == 1
    assert len(switched.planner.revisions) == 1
    offered = _output_of(switched.run, "switch")
    assert "switch_failed" not in offered
    assert offered["revision"] == plan_revision(revised)


# The DAC's members as the donors of a part Search read from "DAC countries", and the
# row its search bound: the set's published total and each member.
_DAC_DONORS = {
    "entities": [
        {"role": "origin", "label": "Germany", "ref": "country/DEU"},
        {"role": "origin", "label": "France", "ref": "country/FRA"},
    ],
    "entity_groups": {
        "origin": {"label": "OECD Development Assistance Committee", "group_id": "groups/OECD.DAC"}
    },
}
_DAC_ROW = {
    "identity": "DAC countries",
    "text": "DAC countries",
    "refs": ["DACCountriesTotal", "country/DEU", "country/FRA"],
}
_DAC_COUNTRIES = Entity(name="DAC countries", role="donor", members=True)
# The group node a `/v2` part reading "DAC countries" as its members names.
_DAC_GROUP = "DACCountries"


def _dac_member_names(part: dict[str, Any]) -> None:
    """Put the DAC's members in place of `part`'s providers, as a `/v2` part names
    a group it reads as its members: the words on the group's node, and each member
    stating the group it stands for (`member_of`)."""
    part["names"] = [
        {
            "kind": "provider",
            "label": "DAC countries",
            "node": _DAC_GROUP,
            "origin": "asked",
            "about": "origin:",
        },
        *(
            {
                "kind": "provider",
                "label": label,
                "node": node,
                "origin": "asked",
                "member_of": _DAC_GROUP,
            }
            for label, node in (("Germany", "country/DEU"), ("France", "country/FRA"))
        ),
        *(name for name in part.get("names") or () if name.get("kind") != "provider"),
    ]


async def test_a_switch_on_a_group_card_keeps_the_rows_its_search_bound(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> None:
    """The card's part was read from "DAC countries", which Search bound to the
    set's published total and its members. The switch posts the option's edit,
    and route 4 describes the stored dataset reading the same members, each naming
    the group it stands for. The switched block the pin source and the stored
    reading hold keeps the row, so a requirement naming "DAC countries" on the
    switched pin names the set."""
    scope = _hashed_scope()
    new_pin, envelope = _switched_answer(scope)
    base, switched_dataset = switch_datasets(scope)
    _dac_member_names(switched_dataset.part)
    search = SearchStub((base, switched_dataset))
    revised = scoped_plan(
        new_pin,
        envelope["parts"][0]["spec"]["resolved"]["scope_choices"],
        schemas=real_schemas,
        version=2,
    )

    switched = await _switch(
        pg_engine,
        real_schemas,
        search,
        {"plan": revised.model_dump(mode="json"), "summary": {}},
        entity_groups=_DAC_DONORS["entity_groups"],
        named={"resolved": _DAC_DONORS, "_bound_refs": [_DAC_ROW]},
    )

    state = switched.run.cursor.state
    held = PIN_SOURCES_SLOT.read(cast(SessionState, state))[new_pin].spec_block(new_pin)
    stored = state[ORCHESTRATOR_SPECS_KEY][new_pin]
    for block in (held, stored):
        assert block is not None
        group = resolve_group(_DAC_COUNTRIES, source_from_spec_block(block))
        assert group is not None
        assert group.ref == _DAC_GROUP


@pytest.mark.parametrize(
    ("option_id", "kept"),
    [("sector:120+130", True), ("measure_basis:grant_equivalent", False)],
    ids=["another-axis", "the-basis"],
)
async def test_a_switch_keeps_the_planners_basis_mark_unless_it_switches_the_basis(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema], option_id: str, kept: bool
) -> None:
    """A reading the planner compiled to align a basis keeps that mark, on the
    new reading, its stored block and its pin's block, through a switch of its
    sector, since its basis entry is still the planner's, and the revised card
    states that basis as the planner's; a switch of the basis is the user's,
    drops the mark, and the card states that basis as the user's."""
    scope = _hashed_scope()
    new_pin, envelope = _switched_answer(scope)
    answered = envelope["parts"][0]["spec"]["resolved"]["scope_choices"]
    basis = answered["choices"][2]
    basis["provenance"] = "explicit"
    answered["entries"].append(
        {
            "axis": "measure_basis",
            "option_id": basis["active"],
            "provenance": "explicit",
            "origin": {"kind": "choice", "choice_id": basis["id"]},
        }
    )
    revised = scoped_plan(
        new_pin,
        envelope["parts"][0]["spec"]["resolved"]["scope_choices"],
        schemas=real_schemas,
        version=2,
    )
    base, switched = switch_datasets(scope)
    # Route 5 stores the basis's edit as the dataset the sector's edit stores, grant
    # equivalents of health aid.
    basis_edit = {"base": scope["compiled"]["spec_id"], "options": [option_id]}
    search = SearchStub([base, replace(switched, made_by=(*switched.made_by, basis_edit))])

    switched = await _switch(
        pg_engine,
        real_schemas,
        search,
        {"plan": revised.model_dump(mode="json"), "summary": {}},
        option_id=option_id,
        aligned=True,
    )

    state = switched.run.cursor.state
    specs = await switched.driver.turns.specs(switched.run.cursor)
    stored = SearchReading.model_validate(state[ORCHESTRATOR_SEARCHES_KEY][-1])
    marked = ["measure_basis"] if kept else []
    assert (stored.spec_id, list(stored.planner_axes)) == (new_pin, marked)
    assert specs[new_pin].get(PLANNER_AXES_BLOCK_KEY, []) == marked
    pinned = state["planner:pin_sources"][new_pin]["block"]
    assert pinned.get(PLANNER_AXES_BLOCK_KEY, []) == marked
    card = scope_choice_decisions({new_pin: PinSource(block=pinned, settled=True)}).get(new_pin, ())
    assert [
        d.resolved_by for d in card if d.scope is not None and d.scope.axis == "measure_basis"
    ] == ([ResolvedBy.PLANNER_DEFAULT] if kept else [ResolvedBy.USER])


@pytest.mark.parametrize(
    ("refused_by", "code", "retryable"),
    [
        ("search", "requested_option_unavailable", False),
        ("search", "upstream_unavailable", True),
        ("search", "rate_limited", True),
        ("revision", "operation_unsupported", False),
        ("revision", "discovery_unavailable", True),
        ("revision", "surface_unavailable", True),
    ],
    ids=[
        "search",
        "search-transient",
        "search-rate-limited",
        "revision",
        "revision-transient",
        "revision-surface",
    ],
)
async def test_a_switch_that_cannot_apply_offers_the_plan_unchanged_with_why(
    pg_engine: AsyncEngine,
    real_schemas: list[ToolSchema],
    refused_by: str,
    code: str,
    retryable: bool,
) -> None:
    """Search refusing the switch (`requested_option_unavailable`), or the
    revision failing, offers the same plan again with the failed switch, its
    code, one sentence saying why and whether asking again can succeed, which
    a Search that could not answer "just now" can,
    leaves the readings as they were and the planner's drafting state as it
    found it. A revision's refusal gives the reason its own
    (`harness.cards.plan_card.sentence_tables.refusal_reason`); only one Search could not answer
    in time can succeed later. The part Search answered stays in the turn's
    resolve store, which holds whatever the switch's outcome."""
    scope = _hashed_scope()
    base, switched = switch_datasets(scope)
    # Route 5 refuses the sector's edit at once, or answers it as a dfo-apis that could
    # not answer just now does.
    search = (
        SearchStub(
            [base],
            edits=lambda body: problem(
                429 if code == "rate_limited" else 503 if retryable else 422,
                code,
                "retry" if retryable else "fix",
                "Scope option sector:120+130 cannot apply to this dataset.",
            ),
        )
        if refused_by == "search"
        else SearchStub([base, switched])
    )

    why = "Official development assistance would then count different providers' spending."
    refused = {
        "refused": {
            "text": "This cannot be calculated as planned, so nothing was recorded.",
            "reason": why,
            "final": False,
            "code": code,
        }
    }

    switched = await _switch(pg_engine, real_schemas, search, refused)

    planner, plan, run = switched.planner, switched.plan, switched.run
    assert len(planner.calls) == 1
    assert len(planner.revisions) == (0 if refused_by == "search" else 1)
    offered = _output_of(run, "switch")
    assert offered["revision"] == plan_revision(plan)
    assert "refusal_note" not in offered
    assert offered["switch_failed"] == {
        "choice_id": _row_id(plan, "sector"),
        "option_id": "sector:120+130",
        "code": code,
        "reason": f"Search {'could not' if retryable else 'cannot'} count health (CRS 120) "
        "and population and reproductive health (CRS 130) "
        f"{'just now' if retryable else 'for this source'}."
        if refused_by == "search"
        else why,
        "retryable": retryable,
    }
    state = run.cursor.state
    assert PlannerPlan.model_validate_json(state["plan"]) == plan
    assert [r["spec_id"] for r in state[ORCHESTRATOR_SEARCHES_KEY]] == [
        switched.scope["compiled"]["spec_id"]
    ]
    # The fake planner drafted with no pin sources or rounds of its own.
    assert state.get("planner:rounds") is None
    assert state.get("planner:pin_sources") is None
    resolved = [
        value for key, value in state.items() if key.startswith(RESOLVED_STATE_PREFIX) and value
    ]
    # Route 4's description of the part, read for the option's edit, is kept either way.
    assert len(resolved) == 1
    assert _pauses_on_the_card(run)


@pytest.mark.parametrize(
    "planner_type",
    [_StoppedPlanner, _FinishingStoppedPlanner],
    ids=["revision-cancelled", "revision-finishes-with-the-stop"],
)
async def test_a_switch_the_user_stops_offers_the_plan_unchanged_to_answer_again(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema], planner_type: type[_StoppedPlanner]
) -> None:
    """A Stop while the revision runs cancels it and offers the plan
    unchanged under `switch_cancelled`, which asking again can get past, on a
    live pause, with the drafting state, the plan, the readings and the
    blocks the revision wrote put back, a searched input's reading among
    them. A revision that finishes in the same step as the Stop ends stopped
    too."""
    scope = _hashed_scope()
    new_pin, envelope = _switched_answer(scope)
    revised = scoped_plan(
        new_pin,
        envelope["parts"][0]["spec"]["resolved"]["scope_choices"],
        schemas=real_schemas,
        version=2,
    )

    switched = await _switch(
        pg_engine,
        real_schemas,
        SearchStub(switch_datasets(scope)),
        {"plan": revised.model_dump(mode="json"), "summary": {}},
        planner_type=planner_type,
    )

    planner, plan, run = switched.planner, switched.plan, switched.run
    assert len(planner.revisions) == 1
    offered = _output_of(run, "switch")
    assert offered["revision"] == plan_revision(plan)
    assert offered["switch_failed"] == {
        "choice_id": _row_id(plan, "sector"),
        "option_id": "sector:120+130",
        "code": SWITCH_CANCELLED,
        "reason": "You stopped this change, so the plan is as it was.",
        "retryable": True,
    }
    state = run.cursor.state
    assert PlannerPlan.model_validate_json(state["plan"]) == plan
    assert [r["spec_id"] for r in state[ORCHESTRATOR_SEARCHES_KEY]] == [
        scope["compiled"]["spec_id"]
    ]
    assert state.get("planner:rounds") is None
    assert _SEARCHED_PIN not in await switched.driver.turns.specs(run.cursor)
    assert _pauses_on_the_card(run)


class _BrokenPlanner(_RevisingPlanner):
    """A `_RevisingPlanner` whose revision writes drafting state and a searched
    reading, then raises an error of its own with no Stop."""

    async def revise(self, **kwargs: Any) -> dict[str, Any]:
        self.revisions.append(kwargs)
        ctx = kwargs["ctx"]
        ctx.state["planner:rounds"] = 1
        ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [
            *ctx.state[ORCHESTRATOR_SEARCHES_KEY],
            {"spec_id": _SEARCHED_PIN},
        ]
        raise RuntimeError("revision broke")


async def test_a_switch_whose_revision_raises_puts_the_state_back_and_raises(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> None:
    """A revision ending on an error other than `SwitchFailedError` closes the
    turn failed at `switch` on that error, and nothing the revision wrote is
    stored: the drafting state, the plan and the readings are as the card's
    pause left them for the next turn."""
    scope = _hashed_scope()
    new_pin, envelope = _switched_answer(scope)
    revised = scoped_plan(
        new_pin,
        envelope["parts"][0]["spec"]["resolved"]["scope_choices"],
        schemas=real_schemas,
        version=2,
    )

    switched = await _switch(
        pg_engine,
        real_schemas,
        SearchStub(switch_datasets(scope)),
        {"plan": revised.model_dump(mode="json"), "summary": {}},
        planner_type=_BrokenPlanner,
    )

    run = switched.run
    assert run.outcome is Outcome.FAILED
    failed = run.events[-1]
    assert isinstance(failed, TurnFailed) and failed.node == "switch"
    assert str(failed.error) == "revision broke"
    state = run.cursor.state
    assert [r["spec_id"] for r in state[ORCHESTRATOR_SEARCHES_KEY]] == [
        scope["compiled"]["spec_id"]
    ]
    assert state.get("planner:rounds") is None
    assert PlannerPlan.model_validate_json(state["plan"]) == switched.plan


def _unwinding_revision(
    unwinding: asyncio.Event, *, error: type[BaseException], linger: float = 0
) -> Callable[[], Awaitable[dict[str, Any]]]:
    """A revision that waits until cancelled, then sets `unwinding`, waits
    `linger` seconds and raises `error` as its cleanup ends."""

    async def revision() -> dict[str, Any]:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            unwinding.set()
            await asyncio.sleep(linger)
            raise error from None
        raise AssertionError("unreachable")

    return revision


_UNWIND_ERRORS = pytest.mark.parametrize(
    "error", [asyncio.CancelledError, RuntimeError], ids=["clean-cancel", "cleanup-raises"]
)


@_UNWIND_ERRORS
async def test_a_stopped_revision_ends_the_switch_as_stopped_however_it_unwinds(
    error: type[BaseException],
) -> None:
    """A Stop cancels the revision, whose cleanup ends cleanly or raises an error of
    its own: either way the user stopped the switch, so it ends under
    `switch_cancelled`, which the `switch` node answers by putting the plan back."""
    ctx = node_ctx()
    unwinding = asyncio.Event()
    revision = _unwinding_revision(unwinding, error=error)
    switch = asyncio.ensure_future(switch_module.unless_stopped(ctx, revision()))
    await asyncio.sleep(0)
    assert ctx.stop.take("stop_1")

    with pytest.raises(SwitchFailedError) as stopped:
        await asyncio.wait_for(switch, timeout=5)
    assert stopped.value.code == SWITCH_CANCELLED
    assert not ctx.stop.armed


async def test_no_stop_is_taken_once_the_revision_has_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The revision finishes first, and a Stop arrives while the switch
    awaits its cleanup: the scope has closed, so the Stop is not taken (it
    is the turn's), and the switch applies its revision."""
    ctx = node_ctx()
    real_wait = asyncio.wait
    taken: list[bool] = []

    async def stop_during_cleanup(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("return_when") is None:
            # The cleanup's wait on what the race left unfinished.
            taken.append(ctx.stop.take("stop_1"))
        return await real_wait(*args, **kwargs)

    monkeypatch.setattr(switch_module.asyncio, "wait", stop_during_cleanup)

    async def revision() -> dict[str, Any]:
        return {"revised": True}

    revised = await asyncio.wait_for(switch_module.unless_stopped(ctx, revision()), timeout=5)

    assert taken == [False]
    assert revised == {"revised": True}


async def test_a_replan_that_asked_in_the_same_wait_as_the_stop_stays_paused() -> None:
    """A pick's replan ends on the planner's question to the user as the Stop
    lands. The question is the user's to answer, so `harness.graph.nodes.switch.unless_stopped`
    answers
    it for the planner node to pause on, and no `switch_failed` follows."""
    ctx = node_ctx()

    async def replan() -> dict[str, Any]:
        assert ctx.stop.take("stop_1")
        return _ASKED

    answered = await asyncio.wait_for(switch_module.unless_stopped(ctx, replan()), timeout=5)

    assert answered == _ASKED


@_UNWIND_ERRORS
async def test_a_switch_cancelled_while_its_stopped_revision_unwinds_stays_cancelled(
    error: type[BaseException],
) -> None:
    """A Stop cancels the revision, and the switch itself is cancelled while the
    revision's own cleanup still runs, which then ends cleanly or raises: the
    switch ends cancelled, and offers no plan as if only the Stop had ended it."""
    ctx = node_ctx()
    unwinding = asyncio.Event()
    revision = _unwinding_revision(unwinding, error=error, linger=5)

    switch = asyncio.ensure_future(switch_module.unless_stopped(ctx, revision()))
    await asyncio.sleep(0)
    assert ctx.stop.take("stop_1")
    await asyncio.wait_for(unwinding.wait(), timeout=5)
    switch.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(switch, timeout=5)


class _HeldRevision(_RevisingPlanner):
    """A `_RevisingPlanner` whose revision signals `revising` and then waits
    to be cancelled."""

    def __init__(self, plans: list[dict[str, Any]], revised: dict[str, Any]) -> None:
        super().__init__(plans, revised)
        self.revising = asyncio.Event()

    async def revise(self, **kwargs: Any) -> dict[str, Any]:
        self.revisions.append(kwargs)
        kwargs["ctx"].state["planner:rounds"] = 1
        self.revising.set()
        await asyncio.sleep(5)
        raise AssertionError("a stopped revision is cancelled")


async def test_the_first_stop_ends_only_the_switch_and_a_stop_while_paused_ends_the_turn(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> None:
    """A Stop posted while the switch's revision runs reaches it through the
    conversation's Stop request: it ends the revision only, the turn pauses on
    the plan card again with `switch_cancelled` and the state as it stood,
    and the segment acts on that request once. A second Stop finds the turn paused and no live
    segment, and closes it `cancelled`."""
    scope = _hashed_scope()
    pin = scope["compiled"]["spec_id"]
    plan = scoped_plan(pin, scope, schemas=real_schemas)
    planner = _HeldRevision([{"plan": plan.model_dump(mode="json"), "summary": {}}], {})
    reading = SearchReading.from_part(
        {"variable": "health aid", "status": "definite", "spec_id": pin, "scope": scope}
    )
    search = SearchStub(switch_datasets(scope))
    driver = _driver(
        pg_engine,
        planner,
        search=search,
        state={ORCHESTRATOR_SEARCHES_KEY: [reading.model_dump(mode="json")]},
    )
    card = (await _carded(driver)).pause
    switch = {"choice_id": _row_id(plan, "sector"), "option_id": "sector:120+130"}

    async with serving_apis(search):
        resumed = asyncio.ensure_future(driver.answer(_answer_switch(switch), to=card))
        await asyncio.wait_for(planner.revising.wait(), timeout=5)
        assert await driver.stop()
        run = await asyncio.wait_for(resumed, timeout=5)

    assert _pauses_on_the_card(run)
    assert run.pause.interrupt_id != card.interrupt_id
    assert _output_of(run, "switch")["switch_failed"]["code"] == SWITCH_CANCELLED
    assert run.cursor.state.get("planner:rounds") is None
    assert PlannerPlan.model_validate_json(run.cursor.state["plan"]) == plan

    assert not await driver.stop()
    segment_id = await driver._claim()
    try:
        stopped = await stop_turn(driver.turns, await driver.open_cursor(), segment_id=segment_id)
    finally:
        await driver.studio.drop_lease(driver.principal, driver.conversation_id, segment_id)

    assert stopped.status is TurnStatus.CANCELLED
    assert await driver.turns.open_cursor(driver.principal, driver.conversation_id) is None


# The source the planner wrote on the deployed plan's numerator, in the
# question's words, and the provenance Search states for the composite of
# bilateral and imputed multilateral aid the user switched it to.
_STATED_SOURCE = "OECD Creditor Reporting System (CRS)"
_INCLUSIVE_PROVENANCE = {
    "ref": "provenance/CRSAndONEImputedMultilateralSectors",
    "label": "CRS and ONE Imputed Multilateral Sectors",
}


class _RecordedFixtures(FixtureSurface):
    """A `FixtureSurface` recording each call's tool and arguments in `calls`."""

    def __init__(
        self, *, schemas: list[ToolSchema], responses: Mapping[str, ToolCallResult]
    ) -> None:
        super().__init__(schemas=schemas, responses=responses)
        self.calls: list[tuple[str, Mapping[str, object]]] = []

    @override
    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        self.calls.append((op, arguments))
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


class _TranslatingPlanner(_Planner):
    """A `PlannerModel` drafting `plans` and revising through the real
    the served planner's `revise`: the proposal chain, the
    translation's discovery and the compile, over `schemas`, answering
    `responses`, with no model."""

    def __init__(
        self,
        plans: list[dict[str, Any]],
        *,
        schemas: list[ToolSchema],
        responses: Mapping[str, ToolCallResult] | None = None,
    ) -> None:
        super().__init__(plans)
        self.surface = _RecordedFixtures(schemas=schemas, responses=responses or {})
        self._adapter = served_planner(ScriptedGenai([]), surface=self.surface)

    async def revise(self, **kwargs: Any) -> dict[str, Any]:
        return await self._adapter.revise(**kwargs)


class _SwitchedOff(NamedTuple):
    """A switch off a stated source (`_switch_off_a_stated_source`): the segment
    the switch ran, the planner that revised, the pin Search answered and the
    copy of it over the plan's years."""

    run: SegmentRun
    planner: _TranslatingPlanner
    new_pin: str
    copy_pin: str


def _windowed_copies(
    held: Mapping[str, StubDataset],
) -> Callable[[Mapping[str, Any]], StubDataset | None]:
    """Route 5's answer to an edit setting the window (`{kind, from, to}`) of a dataset
    `held` names, by id: the dataset's part over that window, stored under an id hashing
    the body."""

    def edit(body: Mapping[str, Any]) -> StubDataset | None:
        window = (body.get("set") or {}).get("window")
        base = held.get(str(body.get("base")))
        if set(body.get("set") or {}) != {"window"} or base is None:
            return None
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        stored = f"spec_{digest[:32]}"
        part = copy.deepcopy(dict(base.part))
        part["dataset"] = {"id": stored, "href": f"/v2/datasets/{stored}"}
        part["coverage"] |= {"from": window["from"], "to": window.get("to", part["coverage"]["to"])}
        definition = {**base.definition, "window": dict(window)}
        return StubDataset(part=part, definition=definition, made_by=(dict(body),))

    return edit


async def _switch_off_a_stated_source(
    engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> _SwitchedOff:
    """The deployed failure: the planner stated the CRS as the health
    numerator's source, and the user switched it to bilateral plus imputed
    multilateral, a dataset Search names otherwise and holds from 1995. The
    switch posts the option's edit on route 5, which stores the dataset over every
    year it holds, and the plan pins it. Admission has route 5 copy the pin over the
    years the plan reads (`_windowed_copies`), and the translation reads the copy
    from its block."""
    scope = _hashed_scope()
    pin = scope["compiled"]["spec_id"]
    new_pin, _ = _switched_answer(scope)
    base, switched = switch_datasets(scope)
    part = copy.deepcopy(dict(switched.part))
    part["coverage"] |= {"from": 1995, "to": 2024, "rows": 30}
    part["names"] = [
        {
            "kind": "recipient",
            "label": "Kenya",
            "node": "country/KEN",
            "origin": "asked",
            "about": "destination:",
        },
        {
            "kind": "source",
            "label": _INCLUSIVE_PROVENANCE["label"],
            "node": _INCLUSIVE_PROVENANCE["ref"],
            "origin": "served",
        },
    ]
    switched = replace(switched, part=part)
    scoped = scoped_plan(pin, scope, schemas=real_schemas)
    plan = PlannerPlan.model_validate(
        {
            **scoped.model_dump(),
            "asks": [_BRIEF],
            "answered": [{"ask": 0, "outputs": ["spending"]}],
            "translation": None,
            "workflow": None,
            "evidence_requirements": [
                r.model_copy(update={"source": _STATED_SOURCE})
                for r in scoped.evidence_requirements
                if isinstance(r, DatasetRequirement)
            ],
        }
    )
    planner = _TranslatingPlanner(
        [{"plan": plan.model_dump(mode="json"), "summary": {}}], schemas=real_schemas
    )
    reading = SearchReading.from_part(
        {"variable": "health aid", "status": "definite", "spec_id": pin, "scope": scope}
    )
    search = SearchStub((base, switched), edits=_windowed_copies({new_pin: switched}))
    driver = _driver(
        engine,
        planner,
        search=search,
        state={ORCHESTRATOR_SEARCHES_KEY: [reading.model_dump(mode="json")]},
    )
    card = (await _carded(driver)).pause
    async with serving_apis(search):
        run = await driver.answer(
            _answer_switch({"choice_id": _row_id(plan, "sector"), "option_id": "sector:120+130"}),
            to=card,
        )
    windowed = WINDOWED_PINS_SLOT.read(cast(SessionState, run.cursor.state))
    copy_pin = next(
        (spec_id for spec_id, held in windowed.items() if held.windowed_from == new_pin), ""
    )
    return _SwitchedOff(run, planner, new_pin, copy_pin)


async def test_a_switch_moves_a_requirement_off_the_source_it_stated_and_the_plan_runs(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> None:
    """A switch off a stated source (`_switch_off_a_stated_source`) drops the
    stated source with the pin it left, so the translation takes the new pin
    with no search, the plan compiles, and its run accepts what the new
    dataset returns. The translation reads the copy route 5 made over the plan's
    years from its block, and calls no tool."""
    run, planner, _, copy_pin = await _switch_off_a_stated_source(pg_engine, real_schemas)

    assert copy_pin
    assert planner.surface.calls == []
    offered = _output_of(run, "switch")
    assert "switch_failed" not in offered, offered.get("switch_failed")
    revised = PlannerPlan.model_validate_json(run.cursor.state["plan"])
    (dataset,) = [r for r in revised.evidence_requirements if isinstance(r, DatasetRequirement)]
    assert (dataset.source_spec_id, dataset.source) == (copy_pin, None)
    assert revised.workflow is not None
    assert [step.args.get("spec_id") for step in revised.workflow.steps] == [copy_pin]
    approved = PlannerPlan.model_validate(
        revised.model_dump()
        | {
            "status": "approved",
            "approved_revision": plan_revision(revised),
            "approved_at": datetime.now(UTC),
        }
    )
    manifest = _get_data_manifest(spec_id=copy_pin)
    manifest["version"] |= {
        "citation": [{"source": _INCLUSIVE_PROVENANCE["label"]}],
        "trace": {"sources": [{"source": _INCLUSIVE_PROVENANCE["ref"]}]},
    }
    fetched = ToolCallResult(is_error=False, structured_content=manifest, text="fetched")

    _, outcome = await execute_approved_plan(
        approved,
        surface=_fixture_surface(real_schemas, get_data_result=fetched),
        fetch_series_stats=scripted_fetch_series_stats,
    )

    assert isinstance(outcome, Accepted), outcome


_REGION_SWITCH = json.loads(
    (
        Path(__file__).parents[2] / "fixtures" / "graph" / "region_switch_france_health_africa.json"
    ).read_text()
)
_MEMBERS_ONLY, _WITH_RESIDUALS = "region:members_only", "region:members_and_residuals"


class _RegionSwitched(NamedTuple):
    """France's health aid to Africa, its region switched (`_switch_the_region`): the
    segment the switch ran and the dataset the option stored."""

    run: SegmentRun
    stored: str


async def _switch_the_region(
    engine: AsyncEngine, real_schemas: list[ToolSchema], *, name: str
) -> _RegionSwitched:
    """A card pinning France's health aid to Africa's 54 countries
    (`region_switch_france_health_africa.json`), its recipient named `name`, switched to
    Africa with the amounts no country is named for. The revision runs the served
    planner's chain, discovery and compile."""
    asked, switched = (
        StubDataset(
            part=one["part"], definition=one["definition"], made_by=tuple(one.get("made_by", ()))
        )
        for one in _REGION_SWITCH["datasets"]
    )
    digest = answer_digest(
        {"parts": [asked.part]},
        skill_descriptions={},
        request_parts=_REGION_SWITCH["search"]["parts"],
        definitions={asked.id: asked.definition},
    )
    state: dict[str, Any] = {}
    store_search(cast(SessionState, state), digest)
    (summary,) = digest["part_digests"]
    pinned = PinSource(block=summary["spec_block"], answer=asked.part, settled=True)
    scoped = scope_choice_decisions({asked.id: pinned})[asked.id]
    base = scoped_plan(asked.id, _hashed_scope(), schemas=real_schemas)
    (dataset,) = [r for r in base.evidence_requirements if isinstance(r, DatasetRequirement)]
    dataset = dataset.model_copy(
        update={
            "measure": "health aid",
            "entities": (
                Entity(name="France", role="donor"),
                Entity(name=name, role="recipient", members=True),
            ),
            "period": Period(start=2018, end=2022),
            "decision_ids": tuple(d.slot for d in scoped),
        }
    )
    plan = PlannerPlan.model_validate(
        {
            **base.model_dump(),
            "asks": [_BRIEF],
            "answered": [{"ask": 0, "outputs": [dataset.id]}],
            "decisions": scoped,
            "translation": None,
            "workflow": None,
            "evidence_requirements": [dataset],
        }
    )
    planner = _TranslatingPlanner(
        [{"plan": plan.model_dump(mode="json"), "summary": {}}], schemas=real_schemas
    )
    search = SearchStub((asked, switched), edits=_windowed_copies({switched.id: switched}))
    driver = _driver(engine, planner, search=search, state=state)
    card = (await _carded(driver)).pause
    async with serving_apis(search):
        run = await driver.answer(
            _answer_switch({"choice_id": _row_id(plan, "region"), "option_id": _WITH_RESIDUALS}),
            to=card,
        )
    return _RegionSwitched(run, switched.id)


@pytest.mark.parametrize("name", ["the 54 countries in Africa", "Africa"])
async def test_a_region_switch_reads_the_named_region_as_what_the_option_counts(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema], name: str
) -> None:
    """A plan naming Africa by the card's label for its 54 countries, or by the user's
    word, switches to Africa with its unallocated amounts. dfo-apis describes the stored
    dataset by its 61 recipients alone, and the revised requirement's Africa is those."""
    switched = await _switch_the_region(pg_engine, real_schemas, name=name)

    offered = _output_of(switched.run, "switch")
    assert "switch_failed" not in offered, offered.get("switch_failed")
    revised = PlannerPlan.model_validate_json(switched.run.cursor.state["plan"])
    (dataset,) = [r for r in revised.evidence_requirements if isinstance(r, DatasetRequirement)]
    assert dataset.source_spec_id == switched.stored
    assert revised.workflow is not None
    (source,) = revised.workflow.sources
    # Neither the plan nor its source counts the 54 countries the option added to.
    assert [one.name for one in dataset.entities] == ["France", "Africa"]
    assert [group.label for group in source.groups] == ["Africa"]
    stored = _REGION_SWITCH["datasets"][1]["definition"]["roles"]["recipient"]
    for africa in (name, "the 54 countries in Africa", "Africa"):
        entity = Entity(name=africa, role="recipient", members=True)
        assert sorted(one.ref for one in named_members(entity, source)) == sorted(stored)


def test_a_switch_moving_no_recipient_renames_neither_of_two_sets_on_that_side() -> None:
    """A recorded flow to Africa and to developing countries, switched on another axis,
    keeps each requirement on the set it names."""
    recorded = (
        Path(__file__).parents[4]
        / "data-mcp/tests/fixtures-v2"
        / "share_of--share-g7-africa-of-g7-developing-inclusive--recording.searches_1_envelope.json"
    )
    block = spec_block_view(json.loads(recorded.read_text())["parts"][0])

    assert switch_module._relabelled(block, block) == {}


async def test_a_later_period_amendment_reads_the_switched_dataset_over_every_year_it_holds(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> None:
    """After a switch off a stated source (`_switch_off_a_stated_source`), the
    stored reading is of the switched dataset, the planner's block for it
    states the years Search holds it for, from 1995, and the plan's copy over
    its own years is held as a copy of that dataset. A later amendment of the period
    reads the dataset whole and copies it over the new years."""
    run, _, new_pin, copy_pin = await _switch_off_a_stated_source(pg_engine, real_schemas)

    state = run.cursor.state
    shown = state["planner:pin_sources"][new_pin]["block"]
    assert shown["resolved"]["coverage"]["window"]["start_year"] == 1995
    stored = SearchReading.model_validate(state[ORCHESTRATOR_SEARCHES_KEY][-1])
    assert stored.spec_id == new_pin
    assert WINDOWED_PINS_SLOT.read(cast(SessionState, state))[copy_pin].windowed_from == new_pin


# --- a switch onto a family the mint adds by a declared composite ----------------


def _recipient_open(block: dict[str, Any], identity: dict[str, Any]) -> dict[str, Any]:
    """`identity` with its recipient left open, and `block` reading it under the
    spec_id it hashes to: Kenya cut from the entities the block resolves, and the
    recipient side counted at 140 parties (`role_axis_facts`), a count this test
    sets, not a recorded one."""
    identity = copy.deepcopy(identity)
    del identity["entities"]["destination"]
    identity["open_roles"] = ["destination"]
    spec_id = spec_id_for(canonicalize(identity))
    block = copy.deepcopy(block)
    block["spec_id"] = spec_id
    block["definition"] |= {"spec_id": spec_id, "identity": identity}
    resolved = block["resolved"]
    resolved["entities"] = [e for e in resolved["entities"] if e["role"] != "destination"]
    resolved["role_axis_facts"] = [
        {"role": "destination", "member_count": 140, "members_available": True}
    ]
    return block


def _dac2a_provider_blocks() -> tuple[dict[str, Any], dict[str, Any]]:
    """US net ODA to every recipient in 2019 on DAC2a, as the bilateral block the
    card shows and the inclusive block Search answers its provider switch with.

    Both are read from the block dfo-apis serves for the inclusive answer
    (`tests/fixtures/agents/dac2a_inclusive_spec_block.json`), its recipient left open
    (`_recipient_open`). The bilateral block is its bilateral component: the
    composite's first component identity, one StatVar served, no composite flag,
    the provider row on bilateral flows as the user's words chose. The inclusive
    block is the composite compiled from that base."""
    recorded = json.loads(
        (
            Path(__file__).parents[2] / "fixtures" / "agents" / "dac2a_inclusive_spec_block.json"
        ).read_text()
    )
    scope = recorded["resolved"]["scope_choices"]
    bilateral_component, _ = scope["compiled"]["components"]
    bilateral = _recipient_open(recorded, bilateral_component["identity"])
    inclusive = _recipient_open(recorded, recorded["definition"]["identity"])
    base = {**scope["base"], "spec_id": bilateral["spec_id"]}
    base["identity"] = bilateral["definition"]["identity"]

    shown = bilateral["resolved"]
    shown["facets"]["provenance"] = {"ref": "provenance/OECDDAC2A", "label": "OECD DAC2a"}
    shown["stat_vars"] = {
        **{k: v for k, v in shown["stat_vars"].items() if k != "sums_components"},
        "member_count": 1,
        "served_count": 1,
    }
    shown_scope = shown["scope_choices"]
    shown_scope |= {
        "id": base["spec_id"],
        "base": base,
        "entries": [],
        "compiled": {"spec_id": base["spec_id"], "identity": base["identity"], "components": []},
    }
    for choice in shown_scope["choices"]:
        choice["id"] = f"{base['spec_id']}:{choice['axis']}"
        if choice["axis"] == "flow_scope":
            choice["active"] = "flow_scope:bilateral"
    switched_scope = inclusive["resolved"]["scope_choices"]
    switched_scope |= {
        "id": base["spec_id"],
        "base": base,
        "compiled": {
            **switched_scope["compiled"],
            "spec_id": inclusive["spec_id"],
            "identity": inclusive["definition"]["identity"],
        },
    }
    for choice in switched_scope["choices"]:
        choice["id"] = f"{base['spec_id']}:{choice['axis']}"
    return bilateral, inclusive


class _ProviderSwitched(NamedTuple):
    """A US net ODA ranking on DAC2a's bilateral flows switched on the card to
    bilateral plus imputed multilateral (`_provider_switched`): the node context
    the switch ran in, and the inclusive block Search answered with."""

    ctx: NodeCtx[Any]
    inclusive: dict[str, Any]


async def _provider_switched(real_schemas: list[ToolSchema]) -> _ProviderSwitched:
    """A card ranking the recipients of US net ODA in 2019 on DAC2a's bilateral
    flows, its reading stored, switched to bilateral plus imputed multilateral
    (`_dac2a_provider_blocks`) through the real revision."""
    bilateral, inclusive = _dac2a_provider_blocks()
    pin = bilateral["spec_id"]
    # The card's pin is the `/v2` part route 4 describes the bilateral dataset with.
    shown = described(bilateral)
    source = PinSource(block=spec_block_view(shown), answer=shown, settled=True)
    scoped = scope_choice_decisions({pin: source})[pin]
    measure = Decision(
        slot="measure",
        description="Which measure answers the question.",
        options=["DAC2a net ODA", "another source"],
        chosen="DAC2a net ODA",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="DAC2a reports ODA by donor and recipient.",
    )
    every = Decision(
        slot="every_recipient",
        description="Whether to rank every recipient or named ones.",
        options=["every recipient", "named recipients"],
        chosen="every recipient",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="The question asks which recipients received the most.",
        fixes=DecisionFixes(among=RankAmong.POPULATION),
    )
    oda = DatasetRequirement(
        id="oda",
        decision_ids=["measure", *(d.slot for d in scoped)],
        measure="US net ODA",
        entities=[Entity(name="United States", role="donor")],
        across=("recipient",),
        period=Period(start=2019, end=2019),
        source_spec_id=pin,
    )
    top = RankRequirement(
        id="top",
        decision_ids=["measure", "every_recipient"],
        input_id="oda",
        direction=RankDirection.HIGHEST_FIRST,
        among=RankAmong.POPULATION,
        axis="recipient",
        reduction=Reduction.SUM,
        limit=10,
    )
    plan = PlannerPlan(
        question="Which countries received the most US net ODA in 2019?",
        answer_mode=AnswerMode.COMPUTED,
        decisions=[measure, every, *scoped],
        evidence_requirements=[oda, top],
        version=1,
    )
    ctx = node_ctx()
    state = cast(SessionState, ctx.state)
    PIN_SOURCES_SLOT.write(state, {pin: source})
    reading = SearchReading.from_part(
        {
            "variable": "US net ODA",
            "status": "definite",
            "spec_id": pin,
            **reading_facts(spec_block_view(shown)),
            "asked_roles": ["donor"],
        }
    )
    ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [reading.model_dump(mode="json")]
    # dfo-apis holds the bilateral dataset, whose part lists the inclusive provider with
    # its ready edit, and the inclusive dataset that edit stores.
    held = StubDataset(part=shown, definition=definition_of(bilateral))
    edit = {"base": pin, "options": ["flow_scope:inclusive"]}
    # The mint adds the lines of the two StatVars it serves (`sums_components`).
    inclusive_part = {
        **described(inclusive),
        "warnings": [{"code": "sums_components", "severity": "info"}],
    }
    switched = StubDataset(
        part=inclusive_part, definition=definition_of(inclusive), made_by=(edit,)
    )
    search = SearchStub(
        [held, switched],
        edits=_windowed_copies({switched.id: switched}),
        imports={pin: held},
    )
    planner = _TranslatingPlanner(
        [],
        schemas=real_schemas,
        responses={
            "resolve_definition": ToolCallResult(
                is_error=False, meta={SEARCH_ANSWER_META_KEY: {"parts": [held.part]}}
            )
        },
    )
    (row,) = [d for d in plan.decisions if d.scope is not None and d.scope.axis == "flow_scope"]

    async with serving_apis(search):
        await switch_module._switched_plan(
            ctx,
            plan,
            choice_id=choice_id(plan, row),
            option_id="flow_scope:inclusive",
            planner=cast(Any, planner),
            surface=planner.surface,
        )
    return _ProviderSwitched(ctx, inclusive)


async def test_a_ranking_switched_to_dac2a_s_inclusive_scope_compiles_its_sum(
    real_schemas: list[ToolSchema],
) -> None:
    """The deployed failure: a card ranking the recipients of US net ODA in 2019 on
    DAC2a's bilateral flows, switched to bilateral plus imputed multilateral. The
    inclusive answer binds every slot and serves two StatVars, the lines the mint
    adds (`sums_components`), and the plan states no reading. The revision
    re-pins the ranking's dataset and compiles: the rule reads the family summed,
    so the rank reads one measure."""
    ctx, inclusive = await _provider_switched(real_schemas)

    revised = PlannerPlan.model_validate_json(ctx.state["plan"])
    assert revised.workflow is not None
    (source,) = revised.workflow.sources
    assert source.spec_id == inclusive["spec_id"]
    assert (source.stat_var_reading, source.stat_var_reading_set_by) == (
        StatVarReading.SUM,
        ReadingSetBy.RULE,
    )
    fetch = next(step for step in revised.workflow.steps if step.tool.name == "get_data")
    assert fetch.args["stat_vars"] == "sum"


async def test_a_search_after_a_provider_switch_posts_the_switched_provider_to_search(
    monkeypatch: pytest.MonkeyPatch, real_schemas: list[ToolSchema]
) -> None:
    """A parsed search the orchestrator makes after a card switched to bilateral
    plus imputed multilateral posts that provider to Search as a carried entry,
    through data-mcp's own `search` with its settings left as deployed, so the
    search keeps the user's pick and does not fall back to bilateral flows."""
    monkeypatch.delenv("SEARCH_SENDS_CONVERSATION_CONTEXT", raising=False)
    ctx, inclusive = await _provider_switched(real_schemas)
    # Route 4 answers the search with the inclusive dataset the switch stored.
    answered = search_answer({**described(inclusive), "index": 0})
    posted: list[dict[str, Any]] = []

    def search_api(request: httpx2.Request) -> httpx2.Response:
        posted.append(json.loads(request.content))
        return httpx2.Response(200, json=answered)

    client_holder.set_client(
        UpstreamClient(
            settings=DataMcpSettings(),
            transport=StubTransport(search_api, apis=DataMcpSettings().dfo_apis_url),
        )
    )
    try:
        # A session held open runs data-mcp's lifespan; the resolver calls it in process.
        async with Client(data_mcp):
            resolver = McpResolver(settings=Settings())
            tools = {
                tool.__name__: tool
                for tool in build_orchestrator_tools(
                    resolver=resolver, executor=cast(Any, SimpleNamespace())
                )
            }
            await tools["search"](
                OrchestratorCall(state=cast(SessionState, ctx.state), turn_id="turn-1"),
                [{"variable": "US net ODA"}],
            )
    finally:
        client_holder.set_client(None)

    (body,) = posted
    provider = [e for e in body["context"]["carried_entries"] if e["axis"] == "flow_scope"]
    # A `/v2` part's choice ids name the dataset it describes: the one the switch stored.
    base = inclusive["spec_id"]
    assert provider == [
        {
            "axis": "flow_scope",
            "option_id": "flow_scope:inclusive",
            "provenance": "carried",
            "origin": {"kind": "choice", "choice_id": f"{base}:flow_scope"},
        }
    ]


# --- a switch after a planner entry that asked the user -----------------------------------

# An ISO time a turn records as it runs (a reading's `observed_at`, a resolve's time).
_RECORDED_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|\+00:00)")


# The date the orchestrator's opening states, which is the day the test runs.
_TODAY = re.compile(r"Today's date \(UTC\): \d{4}-\d\d-\d\d")

# The wire id the loop mints for a pause.
_INTERRUPT_ID = re.compile(r"int_[0-9a-f]+")
# The id Pydantic AI gives each run of the orchestrator, in its stored history.
_RUN_ID = re.compile(r'"run_id": "[0-9a-f-]{36}"')


def _stable(value: Any) -> Any:
    """`value` as JSON, each time recorded in it put as `<time>`, the
    opening's date as `<today>`, each orchestrator run id as `<run>` and
    each pause's wire id as `<interrupt N>`, numbered in the order it first
    appears."""
    text = _RUN_ID.sub('"run_id": "<run>"', json.dumps(value, default=str))
    text = _RECORDED_TIME.sub("<time>", text)
    text = _TODAY.sub("Today's date (UTC): <today>", text)
    numbered: dict[str, str] = {}
    return json.loads(
        _INTERRUPT_ID.sub(
            lambda found: numbered.setdefault(found[0], f"<interrupt {len(numbered) + 1}>"), text
        )
    )


async def _hold_state(engine: AsyncEngine, cursor: Cursor, state: Mapping[str, Any]) -> None:
    """Store `state` as the paused turn's state, at the cursor's version, as
    an earlier search of the turn would have left it."""
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE turn_cursors SET state = CAST(:state AS json) WHERE id = :id"),
            {"state": json.dumps(dict(state)), "id": cursor.id},
        )


# --- an entry, then a switch of its sector row, in one turn -----------------------------

_SHARE_TASK = "share-kenya-health-of-oda-2024"
# The reading the share's health part searched, whose block offers the sector row.
_HEALTH_SPEC = "spec_17281b51ed6e48cf7a393689c4f0b24e"


class _SectorSwitchedSearch(SearchStub):
    """dfo-apis' `/v2` routes for a switch of the sector of the dataset `block` reads, or
    of a copy route 5 made of it over a window (`copies`, a `Route5Wholes`).

    Route 4 describes either as the `/v2` part its block keeps (`described`), each
    available scope option not active with its ready route 5 edit. Route 5 stores the
    edit picking `option` on either as a dataset of its own: the part with its sector
    on `option`, asked, under a spec_id of its own."""

    def __init__(self, block: Mapping[str, Any], option: str) -> None:
        super().__init__(edits=self._sector_edit)
        self._blocks: dict[str, Mapping[str, Any]] = {block["spec_id"]: block}
        self._option = option
        self.copies: Route5Wholes | None = None
        self.hold(self._dataset(block))

    @override
    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        base = json.loads(request.content).get("base") if request.content else None
        copies = self.copies.wholes if self.copies is not None else {}
        if (
            request.url.path == ANSWER_PATH
            and isinstance(base, str)
            and base not in self.datasets
            and base in copies
        ):
            self._blocks[base] = copies[base]
            self.hold(self._dataset(copies[base]))
        return await super().__call__(request)

    @staticmethod
    def _dataset(
        block: Mapping[str, Any], *, made_by: tuple[dict[str, Any], ...] = ()
    ) -> StubDataset:
        """`block` as route 4 describes it, each available scope option it does not hold
        active with the route 5 edit picking it on the block's dataset."""
        part = described(block)
        for alternative in part["alternatives"]:
            if alternative["available"] and not alternative["active"] and "id" in alternative:
                alternative["edit"] = {"base": block["spec_id"], "options": [alternative["id"]]}
        return StubDataset(part=part, definition=identity_v2.made(), made_by=made_by)

    def _sector_edit(self, body: Mapping[str, Any]) -> StubDataset | None:
        base = self._blocks.get(str(body.get("base")))
        if base is None or body.get("options") != [self._option]:
            return None
        digest = hashlib.sha256(f"{base['spec_id']}|{self._option}".encode()).hexdigest()
        spec_id = f"spec_{digest[:32]}"
        part = copy.deepcopy(dict(base[ANSWER_ENTRY_KEY]))
        part["dataset"] = {"id": spec_id, "href": f"/v2/datasets/{spec_id}"}
        for alternative in part["alternatives"]:
            if alternative.get("axis") != "sector":
                continue
            alternative["active"] = alternative.get("id") == self._option
            alternative.pop("edit", None)
            alternative.pop("settled_by", None)
            if alternative["active"]:
                alternative["settled_by"] = "asked"
        block = {**base, "spec_id": spec_id, ANSWER_ENTRY_KEY: part}
        self._blocks[spec_id] = block
        return self._dataset(block, made_by=(dict(body),))


@asynccontextmanager
async def _serving_copies(search: _SectorSwitchedSearch) -> AsyncIterator[None]:
    """dfo-apis as the process's client while the block runs: route 5's window copies
    and their describes (`search.copies`), and `search` for every other call, the
    switch's options edits (`{base, options}`) among them."""
    assert search.copies is not None
    copies = search.copies

    async def apis(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content) if request.content else {}
        if request.url.path == "/v2/datasets" and "options" in body:
            return await search(request)
        answered = await copies.handle(request)
        if answered.status_code == 404:
            return await search(request)
        return answered

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(apis, apis="http://apis.test"),
            max_attempts=1,
        )
    )
    try:
        yield
    finally:
        await reset_record_lookup()


async def test_a_switch_after_an_entry_revises_the_plan(pg_engine: AsyncEngine) -> None:
    """A turn on the recorded share of Kenya's ODA that goes to health: the planner
    asks which reading the user means, is answered, and drafts the plan from the
    reading they picked; the card then takes a switch of the health part's sector row
    to CRS 120 alone through the real `switch` node, which posts the switch to Search
    and re-pins the part to what Search answers, with no model call. The revised
    plan holds the switched option on the new pin, and the turn's transcript still
    holds the ask and the answer."""
    entry.quiet_logs()
    task = next(task for task in recordings.load_every_task() if task.id == _SHARE_TASK)
    recording = recordings.load_recording(task.recording_id)
    state = await entry.orchestrator_state(task, entry.RecordedResolver(recording["searches"]))
    state.pop(ORCHESTRATOR_PENDING_KEY)
    state.pop("orchestrator:calls")
    block = state[ORCHESTRATOR_SPECS_KEY][_HEALTH_SPEC]
    surface = entry.recorded_surface(recording, schemas=await validate.tool_schemas())
    recorded = surface.translation
    translate_recorded = build_translate(
        surface=recorded,
        resolve_entities=recorded.resolve_entities,
        anchor_read=entry.no_anchor_read,
        describe_nodes=recorded.describe_nodes,
    )
    drafted: list[PlannerPlan] = []

    async def translate(call: PlannerCall) -> dict[str, object]:
        """The recording's translation of the first draft; the revision keeps that
        draft's translation and workflow, for the recording holds no answer to the
        revised pin."""
        if not drafted:
            answer = await translate_recorded(call)
            first = load_plan(call.state)
            assert first is not None
            drafted.append(first)
            return answer
        revised = load_plan(call.state)
        assert revised is not None
        save_plan(
            call.state,
            revised.with_translation(
                translation=drafted[0].translation, workflow=drafted[0].workflow
            ),
        )
        return {"outcome": "ok"}

    ask = call_part(
        "ask_user",
        {
            "questions": [
                {
                    "question": "Which reading did you mean?",
                    "options": [{"spec_id": _HEALTH_SPEC, "label": "health aid"}],
                }
            ]
        },
        id="a1",
    )
    program = await base_program(_SHARE_TASK)
    scripted = ScriptedGenai(
        [reply(ask), reply(minimal_plan(program)), reply(text_part("Planned."))]
    )
    adapter = served_planner(scripted, surface=surface.tools, translate=translate)
    search = _SectorSwitchedSearch(block, "sector:120")
    # Route 5 copies a pinned dataset over the plan's window from the blocks and the
    # definitions the turn holds, and the search double answers the switch of the copy's
    # sector.
    shown = cast(SessionState, {})
    PIN_SOURCES_SLOT.write(
        shown,
        {
            spec_id: PinSource(
                block=held, definition=state[ORCHESTRATOR_DEFINITIONS_KEY][spec_id], settled=True
            )
            for spec_id, held in state[ORCHESTRATOR_SPECS_KEY].items()
        },
    )
    search.copies = Route5Wholes(surface.tools, shown)
    handover = call_part(
        "plan",
        {
            "brief": task.brief,
            "asks": [ask_.model_dump(mode="json") for ask_ in task.asks],
            "left_out": [],
        },
    )
    driver = _driver(pg_engine, adapter, search=search, state=state, handover=handover)
    async with _serving_copies(search):
        with numbered_call_ids():
            asked = await driver.turn(_BRIEF)
            assert asked.pause.kind == _PLANNER_ASK, "the planner's ask pauses the turn"
            carded = await driver.answer(one_answer({"spec_id": _HEALTH_SPEC}), to=asked.pause)
            assert _pauses_on_the_card(carded)
            plan = PlannerPlan.model_validate_json(carded.cursor.state["plan"])
            (row,) = [d for d in plan.decisions if d.slot.startswith("scope_sector_")]
            switch = {"choice_id": choice_id(plan, row), "option_id": "sector:120"}
            switched = await driver.answer(_answer_switch(switch), to=carded.pause)

    offered = _output_of(switched, "switch")
    assert "switch_failed" not in offered, offered.get("switch_failed")
    picked = [body for body in search.edited() if "options" in body]
    assert picked == [{"base": _HEALTH_SPEC, "options": ["sector:120"]}], "the switch's one edit"
    revised = PlannerPlan.model_validate_json(switched.cursor.state["plan"])
    assert revised.version > plan.version
    (sector,) = [d for d in revised.decisions if d.slot.startswith("scope_sector_")]
    assert (sector.chosen, sector.resolved_by) == ("health, CRS 120 alone", ResolvedBy.USER)
    (health,) = [r for r in revised.evidence_requirements if r.id == "health_oda_kenya"]
    (before,) = [r for r in plan.evidence_requirements if r.id == "health_oda_kenya"]
    assert isinstance(health, DatasetRequirement) and isinstance(before, DatasetRequirement)
    assert health.source_spec_id != before.source_spec_id
    records = await driver.records(switched.cursor)
    steps = list(session_steps(records))
    held = [(step.kind, step.call_id) for step in steps if step.call_id == "a1"]
    assert held == [("call", "a1"), ("answer", "a1")]
    (answer,) = [step for step in steps if step.kind == "answer" and step.call_id == "a1"]
    assert answer.body == {"result": one_answer({"spec_id": _HEALTH_SPEC})}


# --- a switch of the row stating how a pin is counted ---------------------------------


# The one `/v2` planner-entry recording whose reference plan holds a count row,
# sum-oda-oof-ethiopia, holds it on a side of a sum: a count switch re-pins that side to
# other datasets, which admission refuses until the user agrees to add them again
# (`combination_unasked`), so no revision reaches translation.
_COUNT_ROW_ON_A_SUM = pytest.mark.xfail(
    strict=True, reason="the only /v2 count row sits on a summed side: combination_unasked"
)


class _Admitted(Exception):  # noqa: N818 -- a stop signal, not a fault
    """Raised by `_admitted_plan`'s translate once the revision's proposal is admitted."""


async def _counted_entry(
    task_id: str = "sum-oda-oof-ethiopia",
) -> tuple[PlannerPlan, dict[str, Any], dict[str, Any]]:
    """The plan admission records for task `task_id` (`evals/src/evals/planner_entry`), its
    reference plan proposed over the task's recording, with the turn's state and the
    recording. For ODA and OOF to Ethiopia, the default, admission wrote the row stating
    how its OOF pin is counted, gross disbursements, beside the net disbursements its
    `/v2` part offers as another measure."""
    task = next(task for task in recordings.load_tasks() if task.id == task_id)
    (payload,) = [p for p in validate.task_payloads(task) if p.label == "reference"]
    recording = recordings.load_recording(task.id)
    run = await validate.accepted_run(task, recording, payload)
    assert run.error is None, run.error
    assert run.plan is not None
    return run.plan, run.state, recording


def _other_count(block: Mapping[str, Any], label: str) -> StubDataset:
    """The dataset of the `label` measure the `/v2` part `block` keeps offers as another
    count of its flow (`measure_alternatives`), as route 4 describes it: the part with
    that dataset's id, `label` as its measure, and the part's own measure offered back
    as the other count."""
    part = copy.deepcopy(dict(block[ANSWER_ENTRY_KEY]))
    (other,) = [a for a in measure_alternatives(part) if a.label == label]
    own = next(name for name in part["names"] if name["kind"] == "measure")
    back = {
        "relation": "measure",
        "axis": other.axis,
        "label": own["label"],
        "dataset": {"id": block["spec_id"], "href": f"/v2/datasets/{block['spec_id']}"},
    }
    own["label"] = label
    part["dataset"] = {"id": other.spec_id, "href": f"/v2/datasets/{other.spec_id}"}
    part["alternatives"] = [
        *(a for a in part["alternatives"] if a.get("relation") != "measure"),
        back,
    ]
    return StubDataset(part=part, definition=identity_v2.made())


@_COUNT_ROW_ON_A_SUM
async def test_a_count_row_switch_repins_the_plan_to_the_other_count_with_no_search() -> None:
    """The card's count row switched from gross to net disbursements re-pins
    the requirement to the net count the pin's `/v2` part offers beside it, posts
    no edit to dfo-apis and only describes that count on route 4, and admission,
    run for real, writes the row on the new pin as the user's choice, under the
    same row id. The same option again, the one the row holds, is refused
    unchanged."""
    plan, state, recording = await _counted_entry()
    (counted,) = [d for d in plan.decisions if d.slot.startswith("source_")]
    row = count_choice_id(plan, counted)
    assert counted.fixes is not None and counted.fixes.source_spec_id is not None
    pin = counted.fixes.source_spec_id
    block = state[ORCHESTRATOR_SPECS_KEY][pin]
    (net,) = [
        alternative.spec_id
        for alternative in measure_alternatives(block[ANSWER_ENTRY_KEY])
        if alternative.axis == "what"
    ]
    admitted: list[PlannerPlan] = []

    async def translate(call: PlannerCall) -> dict[str, object]:
        draft = load_plan(call.state)
        assert draft is not None
        admitted.append(draft)
        raise _Admitted

    surface = entry.RecordedSurface(recording.get("tools") or {})
    adapter = served_planner(ScriptedGenai([]), surface=surface, translate=translate)
    conversation = ConversationState(conversation_id="c1")
    conversation.turn.specs = dict(state[ORCHESTRATOR_SPECS_KEY])
    search = SearchStub((_other_count(block, "net disbursements"),))
    token = current_recorded_identity.set(conversation.recorded_identity)
    try:
        ctx = node_ctx(state=copy.deepcopy(state))
        with pytest.raises(SwitchFailedError) as same:
            await switch_module._switched_plan(
                ctx,
                plan,
                choice_id=row or "",
                option_id=decision_option_id("Gross disbursements"),
                planner=cast(Any, adapter),
                surface=surface,
            )
        with pytest.raises(_Admitted):
            async with serving_apis(search):
                await switch_module._switched_plan(
                    ctx,
                    plan,
                    choice_id=row or "",
                    option_id=decision_option_id("net disbursements"),
                    planner=cast(Any, adapter),
                    surface=surface,
                )
    finally:
        current_recorded_identity.reset(token)

    assert row == "oof:count"
    assert same.value.code == SCOPE_CHOICE_NOT_APPLIED
    assert not any(name == "resolve_definition" for name in surface.misses)
    assert (search.edited(), search.described()) == ([], [net])
    (revised,) = admitted
    (dataset,) = [r for r in revised.evidence_requirements if r.id == "oof"]
    assert isinstance(dataset, DatasetRequirement) and dataset.source_spec_id == net
    (moved,) = [d for d in revised.decisions if d.slot.startswith("source_")]
    assert (moved.chosen, moved.resolved_by) == ("net disbursements", ResolvedBy.USER)
    assert moved.fixes is not None and moved.fixes.source_spec_id == net
    assert count_choice_id(revised, moved) == row


@_COUNT_ROW_ON_A_SUM
async def test_a_revision_landing_records_what_it_read_and_a_failed_switch_puts_it_back() -> None:
    """A count switch's revision, admitted for real, records how many
    transcript records it read as the point the plan on record landed
    (`harness.agents.planner.call.PLAN_READ_STATE_KEY`), so a user's answer before the
    switch reads as older than the plan it revised. A switch that then
    fails puts the point back where it stood, with the plan."""
    plan, state, recording = await _counted_entry()
    (counted,) = [d for d in plan.decisions if d.slot.startswith("source_")]
    row = count_choice_id(plan, counted)
    block = state[ORCHESTRATOR_SPECS_KEY][counted.fixes.source_spec_id if counted.fixes else ""]
    state["plan"] = plan.model_dump_json()
    state[PLAN_READ_STATE_KEY] = 1
    read: list[object] = []

    async def translate(call: PlannerCall) -> dict[str, object]:
        read.append(call.state.get(PLAN_READ_STATE_KEY))
        raise SwitchFailedError("The plan cannot be read.", code="plan_not_ready")

    surface = entry.RecordedSurface(recording.get("tools") or {})
    adapter = served_planner(ScriptedGenai([]), surface=surface, translate=translate)
    conversation = ConversationState(conversation_id="c1")
    conversation.turn.specs = dict(state[ORCHESTRATOR_SPECS_KEY])
    records = [
        transcript.user_message("ODA and OOF to Ethiopia."),
        turn_pause("approve", "int_card", {}),
        user_answer("int_card", {"approved": None}),
    ]
    ctx = node_ctx(state=copy.deepcopy(state), records=records)
    node = switch_module.switch_node(planner=cast(Any, adapter), definition_surface=surface)
    token = current_recorded_identity.set(conversation.recorded_identity)
    try:
        async with serving_apis(SearchStub((_other_count(block, "net disbursements"),))):
            offered = await node.run(
                ctx,
                {
                    "switch": {
                        "choice_id": row,
                        "option_id": decision_option_id("net disbursements"),
                    }
                },
            )
    finally:
        current_recorded_identity.reset(token)

    assert read == [len(records)]
    assert isinstance(offered, Next) and "switch_failed" in offered.output
    assert ctx.state[PLAN_READ_STATE_KEY] == 1


@pytest.mark.xfail(
    strict=True, reason="no /v2 planner-entry recording pins two sources under one count row"
)
async def test_a_count_row_standing_for_two_pins_switches_both() -> None:
    """Germany's share of ODA to Ethiopia pins two sources, each counted as
    gross disbursements beside net, and the card lists their counts as one
    row under one id. Switching that row to net re-pins both requirements to
    the net count Search named beside each pin, so the share's numerator and
    denominator stay counted alike, and admission writes net on both as the
    user's choice, still one row under the same id."""
    plan, state, recording = await _counted_entry("share-germany-of-oda-ethiopia")
    counted = [d for d in plan.decisions if d.slot.startswith("source_")]
    assert len(counted) == 2
    (row,) = {count_choice_id(plan, decision) for decision in counted}
    nets: dict[str, str] = {}
    for decision in counted:
        assert decision.fixes is not None and decision.fixes.source_spec_id is not None
        pin = decision.fixes.source_spec_id
        block = state[ORCHESTRATOR_SPECS_KEY][pin]
        (nets[pin],) = [
            alternative["definition"]["spec_id"]
            for alternative in block["resolved"]["alternative_measures"]
            if alternative["axis"] == "what"
        ]
    admitted: list[PlannerPlan] = []

    async def translate(call: PlannerCall) -> dict[str, object]:
        draft = load_plan(call.state)
        assert draft is not None
        admitted.append(draft)
        raise _Admitted

    surface = entry.RecordedSurface(recording.get("tools") or {})
    adapter = served_planner(ScriptedGenai([]), surface=surface, translate=translate)
    conversation = ConversationState(conversation_id="c1")
    conversation.turn.specs = dict(state[ORCHESTRATOR_SPECS_KEY])
    token = current_recorded_identity.set(conversation.recorded_identity)
    try:
        with pytest.raises(_Admitted):
            await switch_module._switched_plan(
                node_ctx(state=copy.deepcopy(state)),
                plan,
                choice_id=row or "",
                option_id=decision_option_id("net disbursements"),
                planner=cast(Any, adapter),
                surface=surface,
            )
    finally:
        current_recorded_identity.reset(token)

    assert row is not None
    (revised,) = admitted
    stated = {
        r.id: r.source_spec_id
        for r in plan.evidence_requirements
        if isinstance(r, DatasetRequirement)
    }
    assert {
        r.id: r.source_spec_id
        for r in revised.evidence_requirements
        if isinstance(r, DatasetRequirement)
    } == {requirement: nets[pin] for requirement, pin in stated.items()}
    moved = [d for d in revised.decisions if d.slot.startswith("source_")]
    assert [(d.chosen, d.resolved_by) for d in moved] == [
        ("net disbursements", ResolvedBy.USER)
    ] * 2
    assert {count_choice_id(revised, decision) for decision in moved} == {row}


# --- a switch of the row stating a unit question's whole unit -------------------------


_UNIT_SLOT = f"user_unit_{FK_GROSS}"
_UNIT_ROW = f"decision/{_UNIT_SLOT}"
_USD_2023 = {"currency": "USD", "prices": "constant", "base_year": 2023}
_USD = {"currency": "USD", "prices": "current"}
# The constant unit a row in current US dollars offers: route 7's latest base year.
_USD_2025 = {**_USD_2023, "base_year": 2025}
# The datasets Search read the unit question's two parts as when the user answered it
# with constant 2023 US dollars (`in_unit`). Both parts are served in current US
# dollars, so an answer in those reads neither again.
_READ_RECENT, _ = in_unit(FK_DEFINITION, _USD_2023)
_READ_EARLY, _ = in_unit(OTHER_DEFINITION, _USD_2023)
# The net count of the recent part read in constant 2023 US dollars.
_READ_RECENT_NET, _ = in_unit(FK_NET_DEFINITION, _USD_2023)
# The gross count over 2000 to 2004, and its read in constant 2023 US dollars.
_THIRD, _THIRD_DEFINITION = over_window(FK_DEFINITION, (2000, 2004))
_READ_THIRD, _ = in_unit(_THIRD_DEFINITION, _USD_2023)
# A window of the question's measure, 2010-2024, the planner pinned itself from a search
# of its own in constant 2023 US dollars.
_PLANNER_WINDOW, _ = in_unit(over_window(FK_DEFINITION, (2010, 2024))[1], _USD_2023)


def _offering_count(dataset: StubDataset, count: str) -> StubDataset:
    """`dataset`, whose part names gross disbursements its measure, offering the net
    count `count` as another measure."""
    part = copy.deepcopy(dict(dataset.part))
    part["names"].append(
        {"kind": "measure", "label": "gross disbursements", "node": "amount", "origin": "assumed"}
    )
    part["alternatives"].append(
        {
            "relation": "measure",
            "axis": "what",
            "label": "net disbursements",
            "dataset": {"id": count, "href": f"/v2/datasets/{count}"},
        }
    )
    return replace(dataset, part=part)


# Each dataset of aid from France to Kenya a unit row's turn may hold, by id: the
# question's two parts, served in current US dollars, the recent one offering its net
# count, the gross count over 2000 to 2004, and the reads of each in constant 2023 US
# dollars (`fk_dataset`), as `UnitSearch`'s routes describe them.
_UNIT_DATASETS: dict[str, StubDataset] = {
    one.id: one
    for one in (
        _offering_count(fk_dataset(), FK_NET),
        fk_dataset(OTHER_DEFINITION),
        fk_dataset(_THIRD_DEFINITION),
        fk_dataset(FK_DEFINITION, unit=_USD_2023),
        fk_dataset(OTHER_DEFINITION, unit=_USD_2023),
        fk_dataset(FK_NET_DEFINITION, unit=_USD_2023),
        fk_dataset(_THIRD_DEFINITION, unit=_USD_2023),
        fk_dataset(over_window(FK_DEFINITION, (2010, 2024))[1], unit=_USD_2023),
    )
}


def _held(*datasets: str) -> dict[str, Any]:
    """What a turn holds of `datasets`, of `_UNIT_DATASETS`, once a search answered a
    part for each (`UnitSearch.searched`): each part's block, and the definition and
    route 7 currencies dfo-apis stores for its dataset."""
    held = [_UNIT_DATASETS[one] for one in datasets]
    return {
        ORCHESTRATOR_SPECS_KEY: {one.id: spec_block_view(one.part) for one in held},
        ORCHESTRATOR_DEFINITIONS_KEY: {one.id: dict(one.definition) for one in held},
        ORCHESTRATOR_CURRENCIES_KEY: {
            one.id: currency_items(
                tuple(CurrencyOption.model_validate(item) for item in one.currencies)
            )
            for one in held
        },
    }


def _unit_state(
    plan: PlannerPlan,
    *,
    unit: Mapping[str, Any] = _USD_2023,
    parts: tuple[str, ...] = (FK_GROSS, OTHER),
    recent: str = _READ_RECENT,
) -> dict[str, Any]:
    """The state of a turn paused on `plan` after the user answered a unit
    question covering `parts` (aid from France to Kenya since 2018, and the
    same measure over 2010 to 2014) with `unit`: Search read each part in
    constant 2023 US dollars, the recent one as `recent`, its block on record
    as the `ask` node stores it, and served each as it stands in current US
    dollars. The `ask` node recorded each part under the question's lead part."""
    reread = unit != _USD
    reads = dict(zip((FK_GROSS, OTHER), (recent, _READ_EARLY), strict=True))
    fetched = {part: reads[part] if reread else part for part in parts}
    return {
        "plan": plan.model_dump_json(),
        **_held(FK_GROSS, OTHER, *(reads[part] for part in parts if reread)),
        ORCHESTRATOR_SEARCHES_KEY: [
            open_reading(FK_GROSS, text=AID),
            open_reading(OTHER, text=AID, years=(2010, 2014)),
        ],
        ORCHESTRATOR_UNIT_READ_KEY: {part: [reads[part]] for part in parts} if reread else {},
        ORCHESTRATOR_UNIT_SERVED_KEY: {
            part: {
                "spec_id": fetched[part],
                "unit": dict(unit),
                "group": FK_GROSS,
                "chosen": dict(unit),
            }
            for part in parts
        },
        ORCHESTRATOR_UNIT_SETTLED_KEY: sorted({*parts, *fetched.values()}),
    }


def _unit_plan(
    *, slot: str = _UNIT_SLOT, unit: Mapping[str, Any] = _USD_2023, recent: str = _READ_RECENT
) -> PlannerPlan:
    """A plan reading aid from France to Kenya over two windows, each pinned
    to the series its part is fetched as in `unit` (`_unit_state`), the recent
    one as `recent` where read again, which the decision under `slot`, cited
    by both, states."""
    reread = unit != _USD
    words = "constant 2023 prices in USD" if reread else "current prices in USD"
    decision = Decision(
        slot=slot,
        description="Which prices the figures are in.",
        options=(words, "constant prices") if not reread else ("current prices", words),
        chosen=words,
        resolved_by=ResolvedBy.USER,
        rationale=f"The user chose {words}.",
        fixes=DecisionFixes(prices=unit["prices"]),
    )
    return PlannerPlan(
        question=AID,
        decisions=[decision],
        evidence_requirements=[
            DatasetRequirement(
                id=requirement,
                decision_ids=[slot],
                measure=AID,
                entities=[Entity(name="Kenya", role="recipient")],
                period=period,
                source_spec_id=read if reread else part,
                unit=Unit(**unit),
            )
            for requirement, period, part, read in (
                ("recent", Period(start=2018, end=2022), FK_GROSS, recent),
                ("early", Period(start=2010, end=2014), OTHER, _READ_EARLY),
            )
        ],
        version=1,
    )


@pytest.mark.parametrize(
    "held", [None, _USD, _USD_2023], ids=["undecided", "other-unit-held", "same-unit-held"]
)
@pytest.mark.parametrize("prefix", ["user_unit_", "user_prices_"])
def test_a_recorded_plan_decides_the_prices_its_user_row_holds_in_its_unit(
    prefix: str, held: Mapping[str, Any] | None, real_schemas: list[ToolSchema]
) -> None:
    """A plan whose prices or unit row holds the user's choice is recorded:
    the part the row names and the series the requirement citing it moved
    to are the user's decision, in the unit the requirement states, which
    replaces an earlier pick of another unit. A series no such row moved
    stays undecided."""
    slot = f"{prefix}{FK_GROSS}"
    base = _planner_plan(schemas=real_schemas)
    cited = next(r for r in base.evidence_requirements if isinstance(r, DatasetRequirement))
    plan = PlannerPlan.model_validate(
        {
            **base.model_dump(),
            "decisions": [*base.decisions, _unit_plan(slot=slot).decisions[0]],
            "evidence_requirements": [
                r.model_copy(
                    update={
                        "source_spec_id": _READ_RECENT,
                        "unit": Unit(**_USD_2023),
                        "decision_ids": (*r.decision_ids, slot),
                    }
                )
                if r is cited
                else r
                for r in base.evidence_requirements
            ],
        }
    )
    state: dict[str, Any] = {}
    if held is not None:
        user_prices(state, [FK_GROSS], held)

    record_plan(state, plan)

    def decision(spec_id: str) -> tuple[str | None, Any]:
        held_one = spec_price_decision(state, spec_id) or {}
        return held_one.get("source"), held_one.get("unit")

    assert [decision(spec) for spec in (FK_GROSS, _READ_RECENT, _READ_EARLY)] == [
        ("user", _USD_2023),
        ("user", _USD_2023),
        (None, None),
    ]


@pytest.mark.parametrize(
    ("fixed", "block", "decided"),
    [
        (True, False, [_USD_2023, None]),
        (False, True, [_USD_2023, _USD_2023]),
        (False, False, [None, None]),
    ],
    ids=["row-fixes-the-unit", "pin-block-served-in-it", "unit-unreadable"],
)
def test_a_recorded_plan_stating_no_unit_decides_the_row_s_or_the_pin_s_unit(
    fixed: bool, block: bool, decided: list[Any], real_schemas: list[ToolSchema]
) -> None:
    """A plan's prices row holds the user's choice, and no requirement
    citing it states a unit. A row fixing constant 2023 US dollars that only
    the total over the dataset cites, which states no unit, decides its part
    in them. A row fixing no unit, cited
    by a requirement pinned to the series in constant 2023 US dollars,
    decides the part and the series in the unit the series' block is served
    in; with that block not on record, nothing is decided."""
    slot = f"user_prices_{FK_GROSS}"
    base = _planner_plan(schemas=real_schemas)
    cited = next(
        r for r in base.evidence_requirements if isinstance(r, DatasetRequirement) is not fixed
    )
    fixes = DecisionFixes(prices="constant", unit=Unit(**_USD_2023)) if fixed else None
    row = _unit_plan(slot=slot).decisions[0].model_copy(update={"fixes": fixes})
    plan = PlannerPlan.model_validate(
        {
            **base.model_dump(),
            "decisions": [*base.decisions, row.model_dump()],
            "evidence_requirements": [
                r.model_copy(
                    update={"decision_ids": (*r.decision_ids, slot)}
                    | ({} if fixed else {"source_spec_id": _READ_RECENT, "unit": None})
                )
                if r is cited
                else r
                for r in base.evidence_requirements
            ],
        }
    )
    state: dict[str, Any] = _held(_READ_RECENT) if block else {}

    record_plan(state, plan)

    assert [
        (spec_price_decision(state, spec) or {}).get("unit") for spec in (FK_GROSS, _READ_RECENT)
    ] == decided


class _UnitRevisingPlanner(_Planner):
    """A `PlannerModel` drafting `plans` and answering each revision with the
    prior plan, each requirement it is handed in place of the one by its id,
    and each user decision on prices those requirements cite fixing the
    prices they state, as admission writes it again."""

    def __init__(self, plans: list[dict[str, Any]] | None = None) -> None:
        super().__init__(plans or [])
        self.revisions: list[dict[str, Any]] = []

    async def revise(self, **kwargs: Any) -> dict[str, Any]:
        self.revisions.append(kwargs)
        prior = kwargs["prior_plan"]
        handed = {r["id"]: r for r in kwargs["evidence_requirements"]}
        prices = {r["unit"]["prices"] for r in handed.values() if r.get("unit")}
        cited = {slot for r in handed.values() for slot in r.get("decision_ids") or ()}
        revised = {
            **prior,
            "version": prior["version"] + 1,
            "decisions": [
                {**d, "fixes": {**d["fixes"], "prices": next(iter(prices))}}
                if d["slot"].startswith("user_") and d["slot"] in cited and len(prices) == 1
                else d
                for d in prior["decisions"]
            ],
            "evidence_requirements": [
                handed.get(r["id"], r) for r in prior["evidence_requirements"]
            ],
        }
        return {"plan": revised, "summary": {}}


def _refusing_early_window(*, for_now: bool = False) -> UnitSearch:
    """`UnitSearch` refusing, as Search refuses an option it does not serve, the part
    read over 2010 to 2014 alone, or, `for_now`, as a Search that could not answer just
    now refuses it."""
    refusal: dict[str, object] = (
        {"code": "upstream_unavailable", "retry_mode": "retry_after_delay"}
        if for_now
        else {"code": "requested_option_unavailable"}
    )
    search = UnitSearch(refusal=refusal)
    search.refuses = _stores_early
    return search


async def _switch_unit(
    state: dict[str, Any], switch: Mapping[str, Any], search: UnitSearch
) -> tuple[dict[str, Any], _UnitRevisingPlanner]:
    """What the `switch` node offers for `switch` on a turn holding `state`,
    re-reading through `search`, and the planner that revised."""
    planner = _UnitRevisingPlanner()
    _hold_blocks(search, state)
    node = switch_module.switch_node(planner=cast(Any, planner), definition_surface=search)
    done = await node.run(node_ctx(state=state), {"switch": dict(switch)})
    assert isinstance(done, Next) and done.label == "offer"
    return done.output, planner


def _hold_blocks(search: UnitSearch, state: Mapping[str, Any]) -> None:
    """Hold, on `search`'s `/v2` routes, the dataset of each block on record in `state`
    that they do not hold yet, as `_UNIT_DATASETS` states it."""
    for spec_id in state.get(ORCHESTRATOR_SPECS_KEY) or {}:
        if spec_id not in search.search.datasets and spec_id in _UNIT_DATASETS:
            search.hold(_UNIT_DATASETS[spec_id])


def _requested_units(search: UnitSearch) -> list[dict[str, Any]]:
    """The unit each route 5 edit `search` was posted sets."""
    return [posted["set"]["unit"] for posted in search.edits]


def _is_early(posted: Mapping[str, Any]) -> bool:
    """Whether the route 5 edit `posted` stores the part read over 2010 to 2014."""
    return posted["base"] in (OTHER, _READ_EARLY)


def _stores_early(definition: Mapping[str, Any]) -> bool:
    """Whether `definition`, one route 5 would store, keeps 2010 to 2014."""
    return definition.get("window") == OTHER_DEFINITION["window"]


@pytest.mark.parametrize(
    ("start", "switch", "unit"),
    [
        (
            _USD_2023,
            {"option_id": "USD-constant-2015", "unit": {**_USD_2023, "base_year": 2015}},
            {**_USD_2023, "base_year": 2015},
        ),
        (_USD, {"option_id": "USD-constant-2025"}, _USD_2025),
        (_USD_2023, {"option_id": "USD-current", "unit": _USD}, _USD),
    ],
    ids=["unit-picked", "option-only", "back-to-the-served-unit"],
)
async def test_a_unit_row_switch_reads_every_part_in_the_unit_and_states_it(
    start: dict[str, Any], switch: dict[str, Any], unit: dict[str, Any]
) -> None:
    """The unit row of a question covering two windows of one measure is
    switched: from constant 2023 to constant 2015 US dollars; by a client
    naming one of the row's whole units by its option id alone, from current
    to constant 2025 US dollars; and back to current US dollars. Search is
    asked once for each series the plan pins, from that series' own block,
    in the unit, and each requirement citing the row is re-pinned to its own
    series' read and states the unit, in one revision inheriting from the
    series each left and holding the row to the unit. The answer's records
    of what each part was fetched as stand."""
    plan = _unit_plan(unit=start)
    state = _unit_state(plan, unit=start)
    served = copy.deepcopy(state[ORCHESTRATOR_UNIT_SERVED_KEY])
    pins = {r.id: r.source_spec_id for r in plan.evidence_requirements}
    search = UnitSearch()

    offered, planner = await _switch_unit(state, {"choice_id": _UNIT_ROW, **switch}, search)

    assert "switch_failed" not in offered, offered.get("switch_failed")
    assert _requested_units(search) == [unit, unit]
    new = {_is_early(posted): search.stored_as(posted) for posted in search.edits}
    (revision,) = planner.revisions
    stated = Unit(**unit)
    assert {
        r["id"]: (r["source_spec_id"], Unit(**r["unit"])) for r in revision["evidence_requirements"]
    } == {"recent": (new[False], stated), "early": (new[True], stated)}
    assert revision["inherits"] == {new[False]: pins["recent"], new[True]: pins["early"]}
    assert revision["units"] == {_UNIT_SLOT: stated}
    assert state[ORCHESTRATOR_UNIT_SERVED_KEY] == served
    assert offered["revision"] != plan_revision(plan)
    # The unit picked is the user's decision on each series the row pins or read.
    assert all(
        (spec_price_decision(state, pin) or {}).get("source") == "user"
        for pin in [*pins.values(), *new.values()]
        if pin
    )


def _dac_donors(spec_id: str) -> dict[str, Any]:
    """The block of the part `_UNIT_DATASETS` holds for `spec_id`, naming the DAC's
    members as its providers in place of France (`_dac_member_names`)."""
    part = copy.deepcopy(dict(_UNIT_DATASETS[spec_id].part))
    _dac_member_names(part)
    return spec_block_view(part)


class _DacUnitSearch(UnitSearch):
    """`UnitSearch` storing each unit edit as a dataset that reads the DAC's members as
    its providers (`_dac_member_names`)."""

    @override
    def __call__(self, body: Mapping[str, Any]) -> StubDataset | Mapping[str, Any] | None:
        stored = super().__call__(body)
        if isinstance(stored, StubDataset):
            _dac_member_names(cast(dict[str, Any], stored.part))
        return stored


async def test_a_unit_row_switch_on_a_group_card_keeps_the_rows_its_search_bound() -> None:
    """Each part the unit row covers was read from "DAC countries", which Search bound
    to the set's published total and its members. The switch reads each in constant
    2025 US dollars with no words, and Search answers the same parties. The block of
    each series read, as the reading stores it and as the pin source holds it, keeps
    the row, so a requirement naming "DAC countries" on the re-pinned series names
    the set."""
    plan = _unit_plan(unit=_USD)
    state = _unit_state(plan, unit=_USD)
    specs = state[ORCHESTRATOR_SPECS_KEY]
    for pin in (FK_GROSS, OTHER):
        specs[pin] = {**_dac_donors(pin), "_bound_refs": [_DAC_ROW]}

    offered, planner = await _switch_unit(
        state, {"choice_id": _UNIT_ROW, "option_id": "USD-constant-2025"}, _DacUnitSearch()
    )

    assert "switch_failed" not in offered, offered.get("switch_failed")
    (revision,) = planner.revisions
    read = [r["source_spec_id"] for r in revision["evidence_requirements"]]
    assert len(read) == 2
    held = PIN_SOURCES_SLOT.read(cast(SessionState, state))
    for spec_id in read:
        for block in (held[spec_id].spec_block(spec_id), state[ORCHESTRATOR_SPECS_KEY][spec_id]):
            assert block is not None
            group = resolve_group(_DAC_COUNTRIES, source_from_spec_block(block))
            assert group is not None
            assert group.ref == _DAC_GROUP


@pytest.mark.parametrize("unit_sent", [True, False], ids=["unit-picked", "option-only"])
async def test_a_unit_row_switch_one_part_cannot_be_read_in_leaves_every_part_as_it_was(
    unit_sent: bool,
) -> None:
    """The row is in current US dollars, and Search reads the recent window
    in constant 2025 US dollars but refuses the early one. The switch fails
    whole: the plan is offered unchanged with the refusal, which asking again
    cannot escape, nothing is revised, and the readings, blocks and settled
    series on record are those of the unit it was in."""
    plan = _unit_plan(unit=_USD)
    state = _unit_state(plan, unit=_USD)
    before = copy.deepcopy(state)
    search = _refusing_early_window()
    switch = {"choice_id": _UNIT_ROW, "option_id": "USD-constant-2025"}

    offered, planner = await _switch_unit(
        state, {**switch, **({"unit": _USD_2025} if unit_sent else {})}, search
    )

    assert sorted(map(_is_early, search.edits)) == [False, True]
    assert _requested_units(search) == [_USD_2025, _USD_2025]
    assert offered["switch_failed"]["code"] == "requested_option_unavailable"
    assert offered["switch_failed"]["retryable"] is False
    assert offered["revision"] == plan_revision(plan)
    assert planner.revisions == []
    # The definitions and currencies held by dataset id keep each one held before,
    # beside those of the datasets route 5 stored.
    held = (ORCHESTRATOR_DEFINITIONS_KEY, ORCHESTRATOR_CURRENCIES_KEY)
    assert {key: state.get(key) for key in before if key not in held} == {
        key: value for key, value in before.items() if key not in held
    }
    for key in held:
        assert {one: state[key][one] for one in before[key]} == before[key]


class _StoppedUnitRevisingPlanner(_UnitRevisingPlanner):
    """A `_UnitRevisingPlanner` whose revision finishes in the step the user's
    Stop comes in, which it takes on the turn's open `StopScope`."""

    async def revise(self, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["ctx"].stop.take("stop_1"), "the revision runs under the open stop scope"
        return await super().revise(**kwargs)


@pytest.mark.parametrize(
    "early",
    ["read", "refused", "refused-for-now", "no-block", "stopped"],
    ids=lambda early: early,
)
async def test_a_unit_row_switch_reads_a_window_the_plan_left_out_in_the_unit(
    early: str,
) -> None:
    """The unit question covered two windows, and the plan reads the recent
    one alone, its row having absorbed only that window. A switch of the
    row to constant 2015 US dollars asks Search for the early window's
    series in that unit beside the recent pin, and records the early
    window's read once the revision lands, so a later plan adding the
    window is pinned to it. The row offers what its pins convert into, so
    when Search refuses the early window, or no block on record states its
    series, the switch lands all the same and records nothing for it. A
    Search that could not answer for the early window just now fails the
    switch, which asking again can escape, so no passing fault leaves the
    window off the row. A switch the user stops records nothing."""
    plan = _unit_plan()
    plan = plan.model_copy(
        update={
            "evidence_requirements": tuple(
                r for r in plan.evidence_requirements if r.id == "recent"
            )
        }
    )
    state = _unit_state(plan)
    state[UNIT_ROWS_STATE_KEY] = {_UNIT_SLOT: {FK_GROSS: ["recent"]}}
    if early == "no-block":
        del state[ORCHESTRATOR_SPECS_KEY][_READ_EARLY]
    search = (
        _refusing_early_window(for_now=early == "refused-for-now")
        if early.startswith("refused")
        else UnitSearch()
    )
    _hold_blocks(search, state)
    unit = {**_USD_2023, "base_year": 2015}
    planner = _StoppedUnitRevisingPlanner() if early == "stopped" else _UnitRevisingPlanner()
    node = switch_module.switch_node(planner=cast(Any, planner), definition_surface=search)

    done = await node.run(
        node_ctx(state=state),
        {
            "switch": {
                "choice_id": _UNIT_ROW,
                "option_id": "USD-constant-2015",
                "unit": unit,
            }
        },
    )

    assert isinstance(done, Next) and done.label == "offer"
    offered = done.output
    # data-mcp asks again, within the call, after a refusal the same edit may escape.
    asked = list({json.dumps(posted, sort_keys=True): posted for posted in search.edits}.values())
    assert sorted(map(_is_early, asked)) == ([False] if early == "no-block" else [False, True])
    assert _requested_units(search) == [unit] * len(search.edits)
    if early == "stopped":
        assert offered["switch_failed"]["code"] == SWITCH_CANCELLED
        assert units_reread(state) == {}
        return
    if early == "refused-for-now":
        assert offered["switch_failed"]["retryable"] is True
        assert planner.revisions == []
        assert units_reread(state) == {}
        return
    assert "switch_failed" not in offered, offered.get("switch_failed")
    (revision,) = planner.revisions
    assert [r["id"] for r in revision["evidence_requirements"]] == ["recent"]
    if early != "read":
        assert units_reread(state) == {}
        return
    read = next(search.stored_as(posted) for posted in search.edits if _is_early(posted))
    assert units_reread(state) == {OTHER: ServedUnit(spec_id=read, unit=Unit(**unit))}


@pytest.mark.parametrize(
    ("switch", "code"),
    [
        (
            {"option_id": "USD-constant-1950", "unit": {**_USD_2023, "base_year": 1950}},
            "requested_option_unavailable",
        ),
        (
            {"option_id": "USD-current", "unit": {**_USD_2023, "base_year": 2015}},
            "requested_option_unavailable",
        ),
        ({"option_id": "EUR-current"}, "requested_option_unavailable"),
        ({"option_id": "USD-constant-2023", "unit": _USD_2023}, SCOPE_CHOICE_NOT_APPLIED),
        ({"option_id": "USD-constant-2023"}, SCOPE_CHOICE_NOT_APPLIED),
    ],
    ids=[
        "outside-the-offer",
        "option-names-another-unit",
        "option-unlisted",
        "unit-held",
        "option-held",
    ],
)
async def test_a_unit_row_switch_to_a_unit_the_row_does_not_offer_asks_search_nothing(
    switch: dict[str, Any], code: str
) -> None:
    """A base year outside the offer, a unit `option_id` does not name, an
    option the row does not list, and the unit the row holds are refused
    with nothing asked of Search and the plan offered unchanged."""
    plan = _unit_plan()
    search = UnitSearch()

    offered, planner = await _switch_unit(
        _unit_state(plan), {"choice_id": _UNIT_ROW, **switch}, search
    )

    assert (offered["switch_failed"]["code"], offered["switch_failed"]["retryable"]) == (
        code,
        False,
    )
    assert search.edits == []
    assert planner.revisions == []
    assert offered["revision"] == plan_revision(plan)


def _units_apart(plan: PlannerPlan) -> PlannerPlan:
    """`plan` with its early window stating constant 2015 US dollars, so the
    requirements citing its unit row state no one unit."""
    recent, early = plan.evidence_requirements
    return plan.model_copy(
        update={
            "evidence_requirements": (
                recent,
                early.model_copy(update={"unit": Unit(**{**_USD_2023, "base_year": 2015})}),
            )
        }
    )


@pytest.mark.parametrize(
    ("plan_of", "dropped"),
    [(_units_apart, None), (lambda plan: plan, _READ_EARLY)],
    ids=["units-apart", "no-block"],
)
async def test_a_unit_row_the_plan_does_not_hold_to_one_series_unit_is_not_switched(
    plan_of: Callable[[PlannerPlan], PlannerPlan], dropped: str | None
) -> None:
    """The requirements citing the row state different units, or one pins a
    series no block on record states, so the row offers no unit: its switch
    is refused for good with nothing asked of Search."""
    plan = plan_of(_unit_plan())
    state = _unit_state(plan)
    if dropped is not None:
        del state[ORCHESTRATOR_SPECS_KEY][dropped]
    search = UnitSearch()

    offered, planner = await _switch_unit(
        state, {"choice_id": _UNIT_ROW, "option_id": "USD-current"}, search
    )

    assert offered["switch_failed"]["code"] == SCOPE_CHOICE_NOT_APPLIED
    assert offered["switch_failed"]["retryable"] is False
    assert search.edits == []
    assert planner.revisions == []


async def test_a_unit_row_switch_moves_only_the_requirements_citing_it() -> None:
    """A unit question led by the recent window covers three windows of one
    measure. The user chose constant 2023 US dollars; Search refused the
    lead window, which the agent fetches in current US dollars under a
    prices row of its own, and read the 2010 to 2014 and 2000 to 2004
    windows in the unit chosen, which the unit row states. The row starts
    on the unit chosen and offers what those two windows convert into. A
    switch to constant 2015 US dollars re-reads those two windows alone and
    re-pins the two requirements citing the row; the lead window is neither
    asked of Search nor re-pinned."""
    usd_2015 = {**_USD_2023, "base_year": 2015}
    own = f"user_prices_{FK_GROSS}"
    row = _unit_plan().decisions[0]
    requirement = _unit_plan().evidence_requirements[0]
    plan = PlannerPlan(
        question=AID,
        decisions=[
            row,
            row.model_copy(
                update={
                    "slot": own,
                    "options": ("current prices in USD", "constant prices"),
                    "chosen": "current prices in USD",
                    "rationale": "The user chose current prices in USD.",
                    "fixes": DecisionFixes(prices="current"),
                }
            ),
        ],
        evidence_requirements=[
            requirement.model_copy(
                update={
                    "id": rid,
                    "decision_ids": (slot,),
                    "period": period,
                    "source_spec_id": pin,
                    "unit": Unit(**unit),
                }
            )
            for rid, slot, period, pin, unit in (
                ("recent", own, Period(start=2018, end=2022), FK_GROSS, _USD),
                ("early", _UNIT_SLOT, Period(start=2010, end=2014), _READ_EARLY, _USD_2023),
                ("earliest", _UNIT_SLOT, Period(start=2000, end=2004), _READ_THIRD, _USD_2023),
            )
        ],
        version=1,
    )
    state: dict[str, Any] = {
        "plan": plan.model_dump_json(),
        **_held(FK_GROSS, OTHER, _THIRD, _READ_EARLY, _READ_THIRD),
        ORCHESTRATOR_SEARCHES_KEY: [
            open_reading(FK_GROSS, text=AID),
            open_reading(OTHER, text=AID, years=(2010, 2014)),
            open_reading(_THIRD, text=AID, years=(2000, 2004)),
        ],
        ORCHESTRATOR_UNIT_SETTLED_KEY: sorted({FK_GROSS, OTHER, _THIRD, _READ_EARLY, _READ_THIRD}),
    }
    offers = unit_row_offers(cast(Any, state), plan)
    assert list(offers) == [_UNIT_SLOT]
    assert offers[_UNIT_SLOT].start == UnitChoice.model_validate(_USD_2023)
    search = UnitSearch()

    offered, planner = await _switch_unit(
        state,
        {"choice_id": _UNIT_ROW, "option_id": "USD-constant-2015", "unit": usd_2015},
        search,
    )

    assert "switch_failed" not in offered, offered.get("switch_failed")
    windows = sorted(
        search.search.datasets[posted["base"]].part["coverage"]["from"] for posted in search.edits
    )
    assert windows == [2000, 2010]
    assert _requested_units(search) == [usd_2015, usd_2015]
    (revision,) = planner.revisions
    assert {r["id"]: Unit(**r["unit"]) for r in revision["evidence_requirements"]} == {
        "early": Unit(**usd_2015),
        "earliest": Unit(**usd_2015),
    }


def test_a_unit_row_offers_what_the_series_it_pins_convert_into() -> None:
    """The row's one requirement pins the series Search read in constant
    2023 US dollars, which route 7 converts into constant US dollars up to
    base year 2020 alone. The row offers that range, not the part's."""
    base = _unit_plan()
    plan = base.model_copy(update={"evidence_requirements": base.evidence_requirements[:1]})
    state = _unit_state(plan, parts=(FK_GROSS,))
    (usd,) = state[ORCHESTRATOR_CURRENCIES_KEY][_READ_RECENT]
    usd["constant"] |= {"base_years": [{"from": 2000, "to": 2020}], "base_year": 2020}
    plan_with_2020 = plan.model_copy(
        update={
            "evidence_requirements": tuple(
                r.model_copy(update={"unit": Unit(**{**_USD_2023, "base_year": 2020})})
                for r in plan.evidence_requirements
            )
        }
    )

    (currency,) = unit_row_offers(cast(Any, state), plan_with_2020)[_UNIT_SLOT].currencies

    assert (currency.code, currency.base_years[-1].last) == ("USD", 2020)


async def test_a_unit_row_switch_after_a_count_switch_reads_the_count_switched_to() -> None:
    """The user chose constant 2023 US dollars, and Search re-read the part
    in them, offering its net count beside it. The card's count row switches
    the requirement to that net count, with no search. A switch of the unit
    row to current US dollars then reads the net count's definition in them
    and keeps the requirement on the net count: route 5 stores the net count's own
    dataset in them."""
    base = _unit_plan()
    pin = search_pin_slot(_READ_RECENT)
    counted = Decision(
        slot=pin,
        description="How the flow is counted.",
        options=("gross disbursements", "net disbursements"),
        chosen="gross disbursements",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="Search's default.",
        fixes=DecisionFixes(source_spec_id=_READ_RECENT),
    )
    (recent, _) = base.evidence_requirements
    plan = base.model_copy(
        update={
            "decisions": (*base.decisions, counted),
            "evidence_requirements": (
                recent.model_copy(update={"decision_ids": (*recent.decision_ids, pin)}),
            ),
        }
    )
    state = _unit_state(plan, parts=(FK_GROSS,))
    # The net count the read names beside it is served in the read's unit.
    read = _offering_count(_UNIT_DATASETS[_READ_RECENT], _READ_RECENT_NET)
    state[ORCHESTRATOR_SPECS_KEY][_READ_RECENT] = spec_block_view(read.part)
    search = UnitSearch()
    search.hold(read)
    search.hold(_UNIT_DATASETS[_READ_RECENT_NET])
    _hold_blocks(search, state)
    node = switch_module.switch_node(
        planner=cast(Any, _UnitRevisingPlanner()), definition_surface=search
    )

    count_row = count_choice_id(plan, counted)
    assert count_row is not None
    by_count = await node.run(
        node_ctx(state=state),
        {
            "switch": {
                "choice_id": count_row,
                "option_id": decision_option_id("net disbursements"),
            }
        },
    )
    assert isinstance(by_count, Next)
    assert "switch_failed" not in by_count.output, by_count.output.get("switch_failed")
    assert search.edits == []
    by_unit = await node.run(
        node_ctx(state=state),
        {"switch": {"choice_id": _UNIT_ROW, "option_id": "USD-current", "unit": _USD}},
    )

    assert isinstance(by_unit, Next)
    assert "switch_failed" not in by_unit.output, by_unit.output.get("switch_failed")
    (posted,) = search.edits
    assert posted == {"base": _READ_RECENT_NET, "set": {"unit": _USD}}
    revised = PlannerPlan.model_validate_json(state["plan"])
    (requirement,) = revised.evidence_requirements
    assert isinstance(requirement, DatasetRequirement)
    assert (requirement.source_spec_id, requirement.unit) == (
        search.stored_as(posted),
        Unit(**_USD),
    )


def _unit_scoped_plan(pin: str, scope: dict[str, Any], *, schemas: list[ToolSchema]) -> PlannerPlan:
    """`scoped_plan` with a unit row in current US dollars, which its dataset cites."""
    scoped = scoped_plan(pin, scope, schemas=schemas)
    row = Decision(
        slot=f"user_unit_{pin}",
        description="Which prices the figures are in.",
        options=("current prices in USD", "constant prices"),
        chosen="current prices in USD",
        resolved_by=ResolvedBy.USER,
        rationale="The user chose current prices in USD.",
        fixes=DecisionFixes(prices="current"),
    )
    return scoped.model_copy(
        update={
            "decisions": (*scoped.decisions, row),
            "evidence_requirements": tuple(
                r.model_copy(
                    update={"decision_ids": (*r.decision_ids, row.slot), "unit": Unit(**_USD)}
                )
                if isinstance(r, DatasetRequirement)
                else r
                for r in scoped.evidence_requirements
            ),
        }
    )


def _unit_scoped_state(plan: PlannerPlan, scope: dict[str, Any], pin: str) -> dict[str, Any]:
    """The state of a turn paused on `plan`, whose one dataset pins `pin`,
    US health aid to Africa read with `scope` in current US dollars, which
    the user's unit answer chose."""
    reading = SearchReading.from_part(
        {"variable": "health aid", "status": "definite", "spec_id": pin, "scope": scope}
    )
    block = {
        "spec_id": pin,
        "definition": {
            "schema_version": 1,
            "spec_id": pin,
            "identity": scope["compiled"]["identity"],
        },
        "resolved": {"scope_choices": scope},
    }
    return {
        "plan": plan.model_dump_json(),
        ORCHESTRATOR_SPECS_KEY: {pin: block},
        ORCHESTRATOR_SEARCHES_KEY: [reading.model_dump(mode="json")],
        ORCHESTRATOR_UNIT_SERVED_KEY: {
            pin: {"spec_id": pin, "unit": _USD, "group": pin, "chosen": _USD}
        },
        ORCHESTRATOR_UNIT_SETTLED_KEY: [pin],
    }


def _in_usd(part: Mapping[str, Any], constant_years: tuple[int, int]) -> dict[str, Any]:
    """`part` served in current US dollars, listing constant US dollars at the first
    and last of `constant_years` on its unit axis, each with its ready route 5 edit."""
    dataset = part["dataset"]["id"]
    served = copy.deepcopy(dict(part))
    served["names"] = [
        {"kind": "unit", "label": "US dollars", "node": "CurrencyUSD", "origin": "asked"}
    ]
    served["alternatives"] = [
        *served.get("alternatives", ()),
        {
            "relation": "scope",
            "axis": "unit",
            "label": "Current US dollars",
            "active": True,
            "available": True,
            "params": {"unit": {"currency": "USD", "prices": "current", "noun": "US dollars"}},
        },
        *(
            {
                "relation": "scope",
                "axis": "unit",
                "label": f"Constant {year} US dollars",
                "active": False,
                "available": True,
                "edit": {"base": dataset, "set": {"unit": unit}},
                "params": {"unit": {**unit, "noun": "US dollars"}},
            }
            for year in constant_years
            for unit in ({"currency": "USD", "prices": "constant", "base_year": year},)
        ),
    ]
    return served


class _ScopeUnitSearch(Route5Edits):
    """data-mcp's `resolve_definition` run in process (`DataMcpDefinitions`) over
    dfo-apis' `/v2` routes (`SearchStub`), whose route 5 answers each edit as
    `Route5Edits` does.

    `edits` holds each route 5 body posted, in order, and `stored_as` gives the id
    route 5 stored one under."""

    def __init__(self) -> None:
        super().__init__()
        self._stored: dict[str, str] = {}
        self._surface = DataMcpDefinitions(search=self.search)

    @property
    def edits(self) -> list[dict[str, Any]]:
        """Each route 5 body posted, in order."""
        return self.search.edited()

    def stored_as(self, body: Mapping[str, Any]) -> str:
        """The id route 5 stored the edit `body` under."""
        return self._stored[json.dumps(body, sort_keys=True)]

    @override
    def __call__(self, body: Mapping[str, Any]) -> StubDataset | Mapping[str, Any] | None:
        stored = super().__call__(body)
        if isinstance(stored, StubDataset):
            self._stored[json.dumps(body, sort_keys=True)] = stored.id
        return stored

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        return await self._surface.call_tool(op=op, arguments=arguments, on_progress=on_progress)


def _scope_unit_search(
    scope: dict[str, Any], *, constant_years: tuple[int, int] = (2000, 2023), net: str = ""
) -> _ScopeUnitSearch:
    """`_ScopeUnitSearch` holding the datasets of `scope` and its sector switch
    (`switch_datasets`): the switched dataset in US dollars (`_in_usd`), and, with
    `net`, the net count beside its own as a dataset of its own, also in US dollars, each
    converting to US dollars over `constant_years` on route 7 (`usd_currency`)."""
    search = _ScopeUnitSearch()
    base, switched = switch_datasets(scope)
    part = _in_usd(switched.part, constant_years)
    if net:
        part["names"].append(
            {"kind": "measure", "label": "gross disbursements", "node": "Aid", "origin": "served"}
        )
        part["alternatives"].append(
            {
                "relation": "measure",
                "axis": "what",
                "label": "net disbursements",
                "dataset": {"id": net, "href": f"/v2/datasets/{net}"},
            }
        )
        held = _in_usd(described_part(net, "US net health aid to Africa"), constant_years)
        search.search.hold(
            StubDataset(
                part=held,
                definition=identity_v2.made(),
                currencies=(usd_currency(net, constant_years),),
            )
        )
    search.search.hold(base)
    search.search.hold(
        replace(switched, part=part, currencies=(usd_currency(switched.id, constant_years),))
    )
    return search


async def test_a_unit_row_switch_after_a_scope_switch_keeps_the_scope_switched_to(
    real_schemas: list[ToolSchema],
) -> None:
    """The user's unit answer holds US health aid to Africa in current US
    dollars. The card's sector row switches it to CRS 120 and 130 through
    route 5. A switch of the unit row to constant 2023 US dollars then posts
    the ready edit the switched dataset lists for that unit, so the scope switched
    to stands, re-pins the requirement to the dataset route 5 stores, and holds that
    dataset's part as the pin's source, which the revision's discovery reads."""
    scope = _hashed_scope()
    pin = scope["compiled"]["spec_id"]
    plan = _unit_scoped_plan(pin, scope, schemas=real_schemas)
    row = f"user_unit_{pin}"
    new_pin, _ = _switched_answer(scope)
    search = _scope_unit_search(scope)
    state = _unit_scoped_state(plan, scope, pin)
    node = switch_module.switch_node(
        planner=cast(Any, _UnitRevisingPlanner()), definition_surface=search
    )

    async with serving_apis(search.search):
        by_scope = await node.run(
            node_ctx(state=state),
            {"switch": {"choice_id": _row_id(plan, "sector"), "option_id": "sector:120+130"}},
        )
        assert isinstance(by_scope, Next)
        assert "switch_failed" not in by_scope.output, by_scope.output.get("switch_failed")
        by_unit = await node.run(
            node_ctx(state=state),
            {
                "switch": {
                    "choice_id": f"decision/{row}",
                    "option_id": "USD-constant-2023",
                    "unit": _USD_2023,
                }
            },
        )

    assert isinstance(by_unit, Next)
    assert "switch_failed" not in by_unit.output, by_unit.output.get("switch_failed")
    in_unit = {"base": new_pin, "set": {"unit": _USD_2023}}
    assert search.edits == [{"base": pin, "options": ["sector:120+130"]}, in_unit]
    read_spec = search.stored_as(in_unit)
    revised = PlannerPlan.model_validate_json(state["plan"])
    (dataset,) = [r for r in revised.evidence_requirements if isinstance(r, DatasetRequirement)]
    assert (dataset.source_spec_id, dataset.unit) == (read_spec, Unit(**_USD_2023))
    # The revision's discovery reads the re-pinned dataset from the block
    # held for it, as it reads the sector switch's.
    held = _resolve_pin_block(_PinRecords(cast(Any, state)), plan=revised, requirement=dataset)
    assert held is not None and held[0]["spec_id"] == read_spec


async def test_a_unit_row_switch_after_a_scope_and_a_count_switch_keeps_both(
    real_schemas: list[ToolSchema],
) -> None:
    """The user's unit answer holds US health aid to Africa in current US
    dollars. The card's sector row switches it to CRS 120 and 130 through
    route 5, and its count row then to the net count the switched dataset lists
    beside its own, a dataset of its own holding the sector switched to. A switch
    of the unit row to constant 2023 US dollars stores the net count in that unit
    through route 5, so both switches stand, and re-pins the requirement to the
    dataset route 5 stores."""
    scope = _hashed_scope()
    pin = scope["compiled"]["spec_id"]
    plan = _unit_scoped_plan(pin, scope, schemas=real_schemas)
    row = f"user_unit_{pin}"
    new_pin, _ = _switched_answer(scope)
    net = "spec_" + "7" * 32
    search = _scope_unit_search(scope, net=net)
    state = _unit_scoped_state(plan, scope, pin)
    node = switch_module.switch_node(
        planner=cast(Any, _UnitRevisingPlanner()), definition_surface=search
    )
    async with serving_apis(search.search):
        by_scope = await node.run(
            node_ctx(state=state),
            {"switch": {"choice_id": _row_id(plan, "sector"), "option_id": "sector:120+130"}},
        )
        assert isinstance(by_scope, Next)
        assert "switch_failed" not in by_scope.output, by_scope.output.get("switch_failed")
        switched = SearchReading.model_validate(state[ORCHESTRATOR_SEARCHES_KEY][-1])
        assert switched.spec_id == new_pin
        # The count row admission writes for the switched pin.
        scoped = PlannerPlan.model_validate_json(state["plan"])
        count_slot = search_pin_slot(new_pin)
        counted = Decision(
            slot=count_slot,
            description="How the flow is counted.",
            options=("gross disbursements", "net disbursements"),
            chosen="gross disbursements",
            resolved_by=ResolvedBy.PLANNER_DEFAULT,
            rationale="Search's default.",
            fixes=DecisionFixes(source_spec_id=new_pin),
        )
        scoped = scoped.model_copy(
            update={
                "decisions": (*scoped.decisions, counted),
                "evidence_requirements": tuple(
                    r.model_copy(update={"decision_ids": (*r.decision_ids, count_slot)})
                    if isinstance(r, DatasetRequirement)
                    else r
                    for r in scoped.evidence_requirements
                ),
            }
        )
        state["plan"] = scoped.model_dump_json()
        count_row = count_choice_id(scoped, counted)
        assert count_row is not None
        by_count = await node.run(
            node_ctx(state=state),
            {
                "switch": {
                    "choice_id": count_row,
                    "option_id": decision_option_id("net disbursements"),
                }
            },
        )
        assert isinstance(by_count, Next)
        assert "switch_failed" not in by_count.output, by_count.output.get("switch_failed")
        counted_plan = PlannerPlan.model_validate_json(state["plan"])
        (dataset,) = [
            r for r in counted_plan.evidence_requirements if isinstance(r, DatasetRequirement)
        ]
        assert dataset.source_spec_id == net

        by_unit = await node.run(
            node_ctx(state=state),
            {
                "switch": {
                    "choice_id": f"decision/{row}",
                    "option_id": "USD-constant-2023",
                    "unit": _USD_2023,
                }
            },
        )

    assert isinstance(by_unit, Next)
    assert "switch_failed" not in by_unit.output, by_unit.output.get("switch_failed")
    in_unit = {"base": net, "set": {"unit": _USD_2023}}
    assert search.edits[-1] == in_unit
    revised = PlannerPlan.model_validate_json(state["plan"])
    (moved,) = [r for r in revised.evidence_requirements if isinstance(r, DatasetRequirement)]
    assert (moved.source_spec_id, moved.unit) == (search.stored_as(in_unit), Unit(**_USD_2023))


# The keys beside the plan in an `approve` pause's payload that a release
# reading no unit rows takes out before reading the rest as a plan.
_OLDER_CARD_KEYS = (
    "summary",
    "revision",
    "refusal_note",
    "restarted",
    "new_plan",
    "moved",
    "switch_failed",
)


async def test_a_unit_row_offers_what_the_series_a_scope_switch_read_converts_into(
    real_schemas: list[ToolSchema],
) -> None:
    """The user's unit answer holds US health aid to Africa in current US
    dollars, and the card's sector row switches it to CRS 120 and 130, whose
    dataset lists constant US dollars up to base year 2020 alone on its unit axis.
    The card offered with the switched plan offers that range on the unit row,
    starting on the unit the plan states, beside a pause that holds the
    plan card alone."""
    scope = _hashed_scope()
    pin = scope["compiled"]["spec_id"]
    plan = _unit_scoped_plan(pin, scope, schemas=real_schemas)
    row = f"user_unit_{pin}"
    search = _scope_unit_search(scope, constant_years=(2000, 2020))
    state = _unit_scoped_state(plan, scope, pin)
    node = switch_module.switch_node(
        planner=cast(Any, _UnitRevisingPlanner()), definition_surface=search
    )
    ctx = node_ctx(state=state)

    async with serving_apis(search.search):
        by_scope = await node.run(
            ctx,
            {"switch": {"choice_id": _row_id(plan, "sector"), "option_id": "sector:120+130"}},
        )
    assert isinstance(by_scope, Next)
    assert "switch_failed" not in by_scope.output, by_scope.output.get("switch_failed")
    card = offer(ctx, by_scope.output, early_mints=None)

    unit = card_unit_offers(ctx.state, card.payload["revision"])[row].model_dump(mode="json")
    (currency,) = unit["currencies"]
    assert (currency["code"], currency["base_years"][-1]["to"]) == ("USD", 2020)
    assert unit["start"] == {**_USD, "base_year": None}
    # The stored pause is the plan card alone, which a release reading no
    # unit rows still reads back as a plan.
    PlannerPlan.model_validate(
        {key: value for key, value in card.payload.items() if key not in _OLDER_CARD_KEYS}
    )


def test_a_card_whose_unit_offers_cannot_be_built_pauses_with_no_unit_picker(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The plan card's unit row offers a switch. When building that offer
    raises, the card still pauses for approval, unchanged, with no offer
    recorded beside it, so its unit row shows no picker, and the error is
    logged with the card's revision."""
    plan = _unit_plan()
    payload = {**plan.model_dump(mode="json"), "revision": plan_revision(plan)}
    shown = node_ctx(state=_unit_state(plan))
    offer(shown, payload, early_mints=None)
    assert card_unit_offers(shown.state, payload["revision"])

    def unreadable(*args: object, **kwargs: object) -> dict[str, object]:
        raise ValueError("a unit conversion entry this release does not read")

    monkeypatch.setattr(approve_module, "unit_row_offers", unreadable)
    ctx = node_ctx(state=_unit_state(plan))
    with caplog.at_level(logging.ERROR, logger=approve_module.__name__):
        card = offer(ctx, payload, early_mints=None)

    assert (card.kind, card.payload) == ("approve", payload)
    assert card_unit_offers(ctx.state, payload["revision"]) == {}
    assert any(payload["revision"] in record.getMessage() for record in caplog.records)


async def test_a_unit_row_switch_reads_the_count_picked_beside_the_unit_again() -> None:
    """The user picked the net count beside the unit answer, so Search read
    the net count in the part's place, and the plan pins that read. A switch
    of the unit stores the net count's read in the new unit through route 5, not
    the gross part."""
    base = _unit_plan(recent=_READ_RECENT_NET)
    plan = base.model_copy(update={"evidence_requirements": base.evidence_requirements[:1]})
    state = _unit_state(plan, parts=(FK_GROSS,), recent=_READ_RECENT_NET)
    search = UnitSearch()

    offered, _ = await _switch_unit(
        state, {"choice_id": _UNIT_ROW, "option_id": "USD-current"}, search
    )

    assert "switch_failed" not in offered
    assert search.edits == [{"base": _READ_RECENT_NET, "set": {"unit": _USD}}]


async def test_an_old_cards_whole_unit_prices_row_is_refused_and_the_card_still_approves(
    pg_engine: AsyncEngine, real_schemas: list[ToolSchema]
) -> None:
    """A plan card stored before unit questions had a row of their own
    states a part's whole unit under the part's prices slot. A switch of
    that row is refused for good with nothing asked of Search, the plan is
    offered unchanged, and approving it goes on."""
    slot = f"user_prices_{FK_GROSS}"
    base = _planner_plan(schemas=real_schemas)
    unit_row = _unit_plan(slot=slot).decisions[0]
    plan = PlannerPlan.model_validate(
        {
            **base.model_dump(),
            "decisions": [*base.decisions, unit_row],
            "evidence_requirements": [
                r.model_copy(
                    update={
                        "source_spec_id": _READ_RECENT,
                        "unit": Unit(**_USD_2023),
                        "decision_ids": (*r.decision_ids, slot),
                    }
                )
                if isinstance(r, DatasetRequirement)
                else r
                for r in base.evidence_requirements
            ],
        }
    )
    search = UnitSearch()
    planner = _UnitRevisingPlanner([{"plan": plan.model_dump(mode="json"), "summary": {}}])
    models = scripted_models(orchestrator=[reply(plan_call(_BRIEF))])
    nodes = plan_nodes(
        scripted_orchestrator(),
        models,
        run_ledger=InMemoryRunLedger(),
        tool_surface=ScriptedSurface(),
        executor=ScriptedExecutor(),
        planner=planner,
        definition_surface=search,
    )
    state = {k: v for k, v in _unit_state(plan, parts=(FK_GROSS,)).items() if k != "plan"}
    driver = TurnDriver(
        pg_engine,
        graph=opening_graph(
            nodes, before=given(specs=state.pop(ORCHESTRATOR_SPECS_KEY), state=state)
        ),
    )
    card = (await _carded(driver)).pause

    run = await driver.answer(
        _answer_switch({"choice_id": f"decision/{slot}", "option_id": "USD-current"}), to=card
    )

    offered = _output_of(run, "switch")
    assert offered["switch_failed"]["code"] == SCOPE_CHOICE_NOT_APPLIED
    assert offered["switch_failed"]["retryable"] is False
    assert offered["revision"] == plan_revision(plan)
    assert search.edits == []
    assert planner.revisions == []
    assert _pauses_on_the_card(run)

    approved = await driver.answer(approve_answer(run.pause.payload["revision"]), to=run.pause)

    assert _output_of(approved, "approve") is not None
    assert approved.outcome is not Outcome.FAILED


@pytest.mark.parametrize("on_record", [True, False], ids=["block-on-record", "no-block"])
async def test_a_unit_row_switch_reads_a_window_the_planner_pinned_itself(
    on_record: bool,
) -> None:
    """Besides the question's two windows, the plan reads the measure over
    2010-2024 from a series the planner pinned itself, in constant 2023 US
    dollars, which the user's answer holds too. A switch to current US
    dollars reads that window from its own block as it reads the question's
    windows, and re-pins each requirement to its own series' read. A window
    whose series is not on record refuses the switch for good before Search
    is asked."""
    base = _unit_plan()
    (recent, early) = base.evidence_requirements
    assert isinstance(recent, DatasetRequirement)
    plan = base.model_copy(
        update={
            "evidence_requirements": (
                recent,
                early,
                recent.model_copy(
                    update={
                        "id": "series",
                        "period": Period(start=2010, end=2024),
                        "source_spec_id": _PLANNER_WINDOW,
                    }
                ),
            )
        }
    )
    state = _unit_state(plan)
    if on_record:
        for key, held in _held(_PLANNER_WINDOW).items():
            state[key] |= held
    search = UnitSearch()

    offered, planner = await _switch_unit(
        state, {"choice_id": _UNIT_ROW, "option_id": "USD-current", "unit": _USD}, search
    )

    if not on_record:
        assert offered["switch_failed"]["code"] == SCOPE_CHOICE_NOT_APPLIED
        assert offered["switch_failed"]["retryable"] is False
        assert (search.edits, planner.revisions) == ([], [])
        return
    assert "switch_failed" not in offered, offered.get("switch_failed")
    by_base = {posted["base"]: search.stored_as(posted) for posted in search.edits}
    assert _requested_units(search) == [_USD] * 3
    (revision,) = planner.revisions
    assert {
        r["id"]: (r["source_spec_id"], Unit(**r["unit"])) for r in revision["evidence_requirements"]
    } == {
        "recent": (by_base[_READ_RECENT], Unit(**_USD)),
        "early": (by_base[_READ_EARLY], Unit(**_USD)),
        "series": (by_base[_PLANNER_WINDOW], Unit(**_USD)),
    }
