"""An aligned input's compile across a Studio turn close, and a plan paused on an aligned input.

Turn 1 compares the US total with France's multilateral ODA. Alignment moves the
total onto DAC1's multilateral row, which Search answers under the spec_id it gives
US multilateral ODA. Turn 2, a fresh planner session after the turn closes, reads
US multilateral ODA as a share of the total, pinning that spec_id directly.
"""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.materialisation.frame_ref import FrameRef
from data_mcp.server import mcp as data_mcp
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.host.surface import child_executor
from harness.agents.planner.reads import reading_pins
from harness.agents.planner.translate.tool import Translate, build_translate
from harness.cards.records.chips import basis_line
from harness.cards.records.plan import PlanRecord
from harness.cards.records.text import SearchReading, loose_match_notes
from harness.graph.nodes.execute import record_served_scopes
from harness.graph.nodes.plan_done import record_plan
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.execution.outcomes import Accepted, EvidenceRecord
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import (
    ToolCallResult,
    ToolSurface,
    ToolSurfaceUnavailableError,
)
from harness.pipeline.translation.mechanical import build_translation
from harness.plan.model.decisions import ResolvedBy
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.answer import source_of_answer
from harness.plan.search.scope_choices import planner_axes
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    PIN_SOURCES_SLOT,
    PLAN_STATE_KEY,
    WINDOWED_PINS_SLOT,
    current_earlier_blocks,
    current_recorded_identity,
    dataset_window,
    period_window,
)
from harness.plan.terms.records import Period
from harness.plan.terms.workflow import SelectedSource
from harness.turn.conversation.state import ConversationState
from harness.turn.slots.keys import (
    APPROVE_PAUSE,
    ORCHESTRATOR_BRIEF_KEY,
    ORCHESTRATOR_PLAN_RECORDS_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPECS_KEY,
)
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.scripted_genai import ScriptedGenai, reply, text_part

from ..support.agents.basis_alignment import WholeCompiles, us_2023_block
from ..support.agents.planner_agent import (
    _US_MULTILATERAL,
    _US_TOTAL,
    DecisionFactory,
    _another_part,
    _dac_countries,
    _FakeToolContext,
    _french_dac1,
    _over_period,
    _share,
    _us_2023,
)
from ..support.agents.planner_aligned import _multilateral_compiles
from ..support.agents.planner_host import PlannerHarness, plan_call, served_planner
from ..support.agents.planner_tools import PROPOSE_PLAN, call_planner_tool, planner_tools
from ..support.agents.route5_wholes import definition_of, described, held_part, route5_wholes
from ..support.graph.graph_runs import (
    ManifestSurface,
    output_of,
    plan_runner,
    resume,
    start_graph,
)
from ..support.graph.plan_cards import _Planner
from ..support.graph.plan_turns import approve_answer

# A program read of a published group total lowers to a requirement naming no party.
_TOTAL_PARTY_UNBOUND = pytest.mark.xfail(
    strict=True,
    reason="total_party_unbound: a /v2 part names a published group total (DAC countries, "
    "G7) with total_of, which plan.search.answer._entities leaves out of "
    "SelectedSource.entities as the contract's Name.total_of says, and "
    "agents.planner.draft.model._source_parties states a group's party only beside an "
    "entity of its role, so a program read of the total lowers to a dataset requirement "
    "naming no entity and propose_plan refuses it invalid_plan",
)


_FRANCE = _french_dac1(_US_MULTILATERAL)
_MULTILATERAL = _US_MULTILATERAL["spec_id"]
_TOTAL = _US_TOTAL["spec_id"]
_US = "United States of America"
_MCP = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)


def _searched(block: dict[str, Any], words: str) -> dict[str, Any]:
    """The turn's search reading of the dataset of `block` under `words`, over 2019, as
    `search` stores it: the digest of the `/v2` part describing it (`described`)."""
    part = {**described(block), "question": words}
    (summary,) = answer_digest({"parts": [part]}, skill_descriptions={})["part_digests"]
    return SearchReading.from_part(
        {
            **summary,
            "asked_roles": ["donor"],
            "window": {"start": 2019, "end": 2019, "source": "requested"},
        }
    ).model_dump(mode="json")


def _spec(block: dict[str, Any]) -> dict[str, Any]:
    """The block a search holds for the dataset of `block`: the spec block view of the
    `/v2` part describing it (`held_part`)."""
    return held_part(block).block


def _read(step_id: str, block: dict[str, Any], *, period: Period | None = None) -> dict[str, Any]:
    """The program step `step_id` reading `block`, over 2019 or `period`."""
    window = period or Period(start=2019, end=2019)
    return {
        "id": step_id,
        "op": "read",
        "spec": block["spec_id"],
        "from": str(window.start),
        "to": str(window.end),
    }


async def _not_translated(call: Any) -> dict[str, object]:
    """A translation that leaves the plan admission recorded as it is, which is what
    these tests read."""
    return {"outcome": "invalid_input", "message": "not translated here"}


def _adapter(
    surface: ToolSurface, *steps: dict[str, Any], translate: Translate = _not_translated
) -> PlannerAdapter:
    """The served planner over `surface`, its model drafting the program of `steps`
    and then ending on text."""
    scripted = ScriptedGenai(
        [
            reply(plan_call({"steps": list(steps)})),
            reply(text_part("done")),
            reply(text_part("done")),
        ]
    )
    return served_planner(scripted, surface=surface, translate=translate)


def _through_route5(
    surface: Any, adapter: PlannerAdapter, *, stored: tuple[dict[str, Any], ...] = ()
) -> Any:
    """`adapter` run, as the `planner` node calls it, with route 5 served from
    `surface` for the parts the turn's state holds (`route5_wholes`) and for the
    datasets of `stored`, blocks of datasets an earlier turn searched, which dfo-apis
    stores whatever the turn holds."""

    async def run(*, ctx: Any, **kwargs: Any) -> Any:
        async with route5_wholes(surface, ctx.state) as served:
            for block in stored:
                served.wholes[block["spec_id"]] = block
                served.definitions[block["spec_id"]] = definition_of(block)
            return await adapter(ctx=ctx, **kwargs)

    return run


def _proposal(question: str, decision: DecisionFactory, *requirements: Any) -> dict[str, Any]:
    """The arguments of a `propose_plan` call stating `requirements`, as the planner
    model sends them."""
    return {
        "question": question,
        "answer_mode": "computed",
        "decisions": [decision().model_dump(mode="json", exclude={"fixes"})],
        "evidence_requirements": [r.model_dump(mode="json") for r in requirements],
    }


def _source(block: dict[str, Any]) -> SelectedSource:
    """The source of the dataset of `block`, read from the `/v2` part describing it with
    the definition route 6 stores for it."""
    part = described(block)
    return source_of_answer(part, definition=definition_of(block))


async def _compiled(plan: Plan, blocks: dict[str, dict[str, Any]]) -> Plan:
    """`plan` translated and compiled against data-mcp's and analysis-mcp's schemas,
    each input read from the block of its pin in `blocks`, awaiting approval."""
    pins = {
        r.id: r.source_spec_id
        for r in plan.evidence_requirements
        if isinstance(r, DatasetRequirement) and r.source_spec_id is not None
    }
    discovered = {rid: _source(blocks[pin]) for rid, pin in pins.items()}
    translation = build_translation(plan, {rid: s.spec_id for rid, s in discovered.items()})
    compiled = compile_plan(
        plan=plan,
        translation=translation,
        schemas={tool.name: tool for tool in await _MCP.list_tools()},
        discovered=discovered,
    )
    assert compiled.workflow is not None, compiled.issues
    return plan.with_translation(translation=translation, workflow=compiled.workflow)


_COMPARISON = "How does US ODA compare with France's multilateral ODA?"


async def _turn_one(
    decision: DecisionFactory, *, us: dict[str, Any] | None = None
) -> tuple[dict[str, Any], Plan]:
    """Run turn 1, which compares the US total, read as `us` (its reading under
    "US ODA" by default), with France's multilateral ODA and so aligns the total
    onto US multilateral ODA's spec_id. Returns the turn's state and its plan,
    compiled."""
    surface = _multilateral_compiles()
    searched = [
        us or _searched(_US_TOTAL, "US ODA"),
        _searched(_FRANCE, "France's multilateral ODA"),
    ]
    turn_one = PlannerHarness(
        {
            ORCHESTRATOR_BRIEF_KEY: _COMPARISON,
            ORCHESTRATOR_SEARCHES_KEY: searched,
            ORCHESTRATOR_SPECS_KEY: {_TOTAL: _spec(_US_TOTAL), _FRANCE["spec_id"]: _spec(_FRANCE)},
        }
    )
    adapter = _through_route5(
        surface,
        _adapter(
            cast(ToolSurface, surface),
            _read("second", _US_TOTAL),
            _read("other", _FRANCE),
            {"id": "gap", "op": "compare", "of": "second", "with": "other", "how": "difference"},
        ),
    )
    await turn_one.run(adapter, question=_COMPARISON, readings=searched)
    state = await turn_one.state()
    compared = load_plan(state)
    assert compared is not None
    assert {
        r.id: r.source_spec_id
        for r in compared.evidence_requirements
        if isinstance(r, DatasetRequirement)
    } == {"second": _MULTILATERAL, "other": _FRANCE["spec_id"]}
    recorded = await _compiled(
        compared, {_MULTILATERAL: _US_MULTILATERAL, _FRANCE["spec_id"]: _FRANCE}
    )
    return state, recorded


async def _turn_one_conversation(decision: DecisionFactory) -> ConversationState:
    """Run turn 1 (`_turn_one`), record its plan, whose compile source carries the
    count of the total moved onto it (`PlanSource.aligned_basis`), and close it as
    the Studio does. Returns the conversation, with the closed turn's blocks set as
    the earlier blocks (`current_earlier_blocks`)."""
    state, recorded = await _turn_one(decision)
    conversation = ConversationState(conversation_id="conv_aligned")
    conversation.turn.user_message = _COMPARISON
    conversation.turn.readings = list(state[ORCHESTRATOR_SEARCHES_KEY])
    conversation.turn.specs = dict(state[ORCHESTRATOR_SPECS_KEY])
    record_plan(state, recorded)
    conversation.turn.plans = list(state[ORCHESTRATOR_PLAN_RECORDS_KEY])
    (aligned,) = [
        source
        for source in PlanRecord.model_validate(conversation.turn.plans[0]).sources
        if source.spec_id == _MULTILATERAL
    ]
    assert aligned.aligned_basis is not None
    conversation.close_turn(final_text="The US gave more.")
    current_earlier_blocks.set(conversation.earlier_blocks)
    return conversation


async def _turn_one_closed(decision: DecisionFactory) -> dict[str, Any]:
    """The ledger turn 2 opens with, after turn 1 closes (`_turn_one_conversation`)."""
    prior = (await _turn_one_conversation(decision)).prior_ledger_state()
    assert prior is not None
    return prior


@_TOTAL_PARTY_UNBOUND
async def test_an_aligned_inputs_loose_stated_series_keeps_its_note(
    decision: DecisionFactory,
) -> None:
    """Search answered "US ODA" with the US total only as its closest match, and
    alignment moved the total onto the multilateral row. The plan retrieves the
    compile alone, yet the answer still tells the user the series their words got
    is a loose match: the compile moved only the provider."""
    us = _searched(_US_TOTAL, "US ODA")
    us["departures"] = [{"code": "closest_match", "text": "You asked for X. This shows Y."}]
    state, recorded = await _turn_one(decision, us=us)
    record_plan(state, recorded)

    (note,) = loose_match_notes(
        state[ORCHESTRATOR_SEARCHES_KEY],
        specs=state[ORCHESTRATOR_SPECS_KEY],
        plans=state[ORCHESTRATOR_PLAN_RECORDS_KEY],
    )
    assert note.startswith('The closest series to "US ODA" is a loose match')


@_TOTAL_PARTY_UNBOUND
async def test_an_aligned_input_is_counted_on_its_compiles_basis(
    decision: DecisionFactory,
) -> None:
    """The total's own reading counts DAC1's total, and alignment moved it onto the
    multilateral row. Read with France's part left out, the basis line states the
    total's count on the provider of the compile the plan retrieved, core
    contributions, where its own reading holds bilateral plus core contributions."""
    state, recorded = await _turn_one(decision)
    record_plan(state, recorded)
    (us,) = [r for r in state[ORCHESTRATOR_SEARCHES_KEY] if r["spec_id"] == _TOTAL]

    line = basis_line(
        [us], specs=state[ORCHESTRATOR_SPECS_KEY], plans=state[ORCHESTRATOR_PLAN_RECORDS_KEY]
    )

    assert (
        line
        == "Counted as: gross disbursements, current USD · core contributions to multilaterals."
    )


@_TOTAL_PARTY_UNBOUND
async def test_an_aligned_inputs_count_states_how_its_compile_was_served(
    decision: DecisionFactory,
) -> None:
    """The plan's retrieval of the compile the total was moved onto was served as
    the OECD headline, net to 2017 and grant equivalents from 2018. No reading holds
    the compile, yet the basis line states the served count in place of the
    compile's gross option, as it does for a reading's retrieval."""
    state, recorded = await _turn_one(decision)
    frame = FrameRef(spec_id=_MULTILATERAL, content_version="cv_" + "1" * 32)
    outcome = Accepted(
        revision="rev",
        evidence=(
            EvidenceRecord(
                requirement_id="second",
                step_id="second_op",
                frame_ref=frame,
                spec_id=_MULTILATERAL,
                stat_vars=(),
                window=None,
                gaps=(),
                citation="DAC1",
            ),
        ),
        steps=(),
        results={},
    )
    identity = _US_MULTILATERAL["resolved"]["scope_choices"]["compiled"]["identity"]
    manifest = {
        "definition": {"schema_version": 1, "spec_id": _MULTILATERAL, "identity": identity},
        "coverage": {"window": {"start_year": 2015, "end_year": 2024}},
        "trace": {
            "components": [
                {"role": role, "periods": spans, "dropped_years": [], "rows": 10, "zero_rows": 0}
                for role, spans in (
                    ("headline_net", [[2015, 2017]]),
                    ("headline_ge", [[2018, 2024]]),
                )
            ]
        },
    }
    record_served_scopes(state, cast(Any, ManifestSurface(frame, manifest)), outcome)
    record_plan(state, recorded)
    (us,) = [r for r in state[ORCHESTRATOR_SEARCHES_KEY] if r["spec_id"] == _TOTAL]

    line = basis_line(
        [us], specs=state[ORCHESTRATOR_SPECS_KEY], plans=state[ORCHESTRATOR_PLAN_RECORDS_KEY]
    )

    assert line == (
        "Counted as: net to 2017, grant equivalents from 2018 · "
        "core contributions to multilaterals."
    )


@_TOTAL_PARTY_UNBOUND
async def test_a_turn_two_direct_pin_of_a_turn_one_compile_reads_no_planner_marks(
    decision: DecisionFactory,
) -> None:
    """Turn 1 aligns the US total onto US multilateral ODA's spec_id, and the Studio
    closes the turn. Turn 2, a fresh planner session, pins that spec_id directly as
    the numerator of a share of the total. The direct pin reads no block and no
    planner marks, since the planner settled nothing of it, though turn 1's plan
    record holds how the compile counted the total. The share keeps the total on its
    own pin, so it does not divide one series by itself."""
    prior = await _turn_one_closed(decision)
    surface = cast(ToolSurface, _multilateral_compiles())
    ctx = _FakeToolContext()
    ctx.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = prior
    # The planner is shown both pins as the entry opens.
    PIN_SOURCES_SLOT.write(
        ctx.state,
        reading_pins.pin_sources(
            ctx.state, reading_pins.HeldReadings.from_state(ctx.state), [_MULTILATERAL, _TOTAL]
        ),
    )
    share = "What share of US ODA goes to multilaterals?"
    proposed = await call_planner_tool(
        planner_tools(surface=surface)[PROPOSE_PLAN],
        tool_context=ctx,
        **_proposal(
            share,
            decision,
            _dac_countries("first", _US_MULTILATERAL),
            _dac_countries("second", _US_TOTAL),
            _share("first", "second"),
        ),
    )
    assert proposed["outcome"] == "ok", proposed
    state = ctx.state

    plan = load_plan(state)
    assert plan is not None
    assert {
        r.id: r.source_spec_id
        for r in plan.evidence_requirements
        if isinstance(r, DatasetRequirement)
    } == {"first": _MULTILATERAL, "second": _TOTAL}
    (reading,) = [
        SearchReading.model_validate(r) for r in prior["readings"] if r["spec_id"] == _MULTILATERAL
    ]
    assert reading.planner_axes == ()
    direct = PIN_SOURCES_SLOT.read(state)[_MULTILATERAL]
    assert direct.spec_block(_MULTILATERAL) is None
    assert planner_axes(direct.spec_block(_MULTILATERAL)) == frozenset()


@_TOTAL_PARTY_UNBOUND
async def test_a_turn_two_restatement_of_the_comparison_moves_the_total_again(
    decision: DecisionFactory, caplog: pytest.LogCaptureFixture
) -> None:
    """Turn 1 aligns the US total onto US multilateral ODA's spec_id. Turn 2 asks for
    the same comparison over 2020. Each turn opens a fresh planner session with no
    plan on record, so the planner restates both inputs on the sources it reads: the
    total on its own pin, whose block turn 1 kept as the pin alignment moved. Alignment
    moves it onto the multilateral row again, and the card's provider row for it is
    the planner's, keyed by the total's id. Both inputs pin the datasets route 5 stores
    for the edits setting their windows to 2020, which the translator reads from route
    5's describe of each, so turn 2 makes one call to Search, the compile, and its
    translation completes."""
    conversation = await _turn_one_conversation(decision)
    prior = conversation.prior_ledger_state()
    assert prior is not None
    year = Period(start=2020, end=2020)
    surface = _multilateral_compiles(translates=True)
    question = "And in 2020?"
    turn_two = PlannerHarness(
        {ORCHESTRATOR_BRIEF_KEY: question, ORCHESTRATOR_PRIOR_LEDGER_KEY: prior}
    )
    adapter = _through_route5(
        surface,
        _adapter(
            cast(ToolSurface, surface),
            _read("second", _US_TOTAL, period=year),
            _read("other", _FRANCE, period=year),
            {"id": "gap", "op": "compare", "of": "second", "with": "other", "how": "difference"},
            translate=build_translate(surface=cast(ToolSurface, surface)),
        ),
        stored=(_US_TOTAL, _FRANCE),
    )
    # The Studio runs each segment with the conversation's record of identities
    # (`harness.studio.routes.segment.set_turn_context`), which holds turn 1's compile.
    token = current_recorded_identity.set(conversation.recorded_identity)
    caplog.clear()
    try:
        await turn_two.run(adapter, question=question, readings=prior["readings"])
    finally:
        current_recorded_identity.reset(token)
    state = await turn_two.state()

    plan = load_plan(state)
    assert plan is not None
    pins = {
        r.id: r.source_spec_id
        for r in plan.evidence_requirements
        if isinstance(r, DatasetRequirement)
    }
    assert pins["other"] == _over_period(_FRANCE, year)
    copies = WINDOWED_PINS_SLOT.read(state)
    moved = copies[pins["second"] or ""]
    assert moved.windowed_from == _MULTILATERAL
    assert moved.identity["window"] == dataset_window(period_window(year))
    (compile_call,) = surface.calls
    assert compile_call["spec_id"] == _TOTAL
    assert list(compile_call["scope_options"])[-1:] == ["provider:multilateral"]
    assert plan.translation is not None and plan.workflow is not None
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
    provider = [
        (d.slot, d.resolved_by)
        for d in plan.decisions
        if d.slot in plan.requirement("second").decision_ids
        and d.scope is not None
        and d.scope.axis == "provider"
    ]
    assert provider == [("scope_provider_of_second", ResolvedBy.PLANNER_DEFAULT)]


async def test_a_declared_wholes_dataset_reaches_a_later_turn_under_the_wholes_own_words(
    decision: DecisionFactory,
) -> None:
    """Turn 1 reads US aid to health as a share of US total ODA, declared the health
    part over every provider, so admission compiles the whole from the part. The
    compile is no reading of turn 1: it reaches turn 2's ledger as a source the
    translator found, under the words the whole's own requirement states, never
    the part's, and the conversation digest names it by its source."""
    ctx = _FakeToolContext()
    health = us_2023_block("health")
    whole = us_2023_block("health_inclusive")
    PIN_SOURCES_SLOT.write(ctx.state, {health["spec_id"]: held_part(health)})
    result = await _us_2023(
        functools.partial(
            call_planner_tool,
            planner_tools(surface=cast(ToolSurface, WholeCompiles()))[PROPOSE_PLAN],
        ),
        ctx,
        decision(),
        part="health",
        whole=None,
        declared=True,
    )
    assert result["outcome"] == "ok", result
    plan = load_plan(ctx.state)
    assert plan is not None
    # The recorded whole states no coverage window and names the donor as the
    # graph labels it; the compile needs a window and the part's name.
    covered = json.loads(json.dumps(whole).replace(_US, "United States"))
    covered["resolved"].setdefault("coverage", {})["window"] = {
        "start_year": 2023,
        "end_year": 2023,
    }
    recorded = await _compiled(plan, {health["spec_id"]: health, whole["spec_id"]: covered})

    conversation = ConversationState(conversation_id="conv_whole")
    conversation.turn.user_message = plan.question
    conversation.turn.readings = [_searched(health, "US aid to health")]
    conversation.turn.specs = {health["spec_id"]: _spec(health)}
    conversation.turn.plans = [
        PlanRecord.from_plan(recorded, searched=[health["spec_id"]]).model_dump(mode="json")
    ]
    conversation.close_turn(final_text="About a tenth.")

    prior = conversation.prior_ledger_state()
    assert prior is not None
    (reading,) = [
        SearchReading.model_validate(r)
        for r in prior["readings"]
        if r["spec_id"] == whole["spec_id"]
    ]
    assert (reading.text, reading.origin) == ("US total ODA", "translator")
    digest = conversation.conversation_digest_state()
    assert digest is not None
    (line,) = digest["turns"][-1]["plans"]
    assert whole["spec_id"] in line
    assert "US aid to health" not in line


# The France block `fixtures/graph/aligned_total_plan_stored.json` was recorded against.
_STORED_FRANCE = _another_part(_US_MULTILATERAL)


async def test_a_paused_plan_stored_before_the_change_approves_on_its_revision(
    pg_engine: AsyncEngine,
) -> None:
    """`fixtures/graph/aligned_total_plan_stored.json` holds the session state the comparison
    above leaves, stored before a requirement recorded what alignment did: the plan,
    its total moved onto the multilateral row, and that compile held as an aligned
    pin. The plan loads under the revision it was stored with, and, paused on its
    card, approves under the revision the card shows."""
    recorded = json.loads(
        (
            Path(__file__).parents[1] / "fixtures" / "graph" / "aligned_total_plan_stored.json"
        ).read_text()
    )
    stored = {
        **recorded["state"],
        PLAN_STATE_KEY: json.dumps(recorded["state"][PLAN_STATE_KEY]),
    }
    plan = load_plan(stored)
    assert plan is not None
    assert plan_revision(plan) == recorded["revision"]
    paused = await _compiled(
        plan,
        {_MULTILATERAL: _US_MULTILATERAL, _STORED_FRANCE["spec_id"]: _STORED_FRANCE},
    )
    planner = _Planner([{"plan": paused.model_dump(mode="json"), "summary": {}}])
    surface = _Unreachable()
    runner, _ = plan_runner(pg_engine, planner, tool_surface=surface)
    events = await start_graph(runner)
    offered = output_of(events, "planner")
    assert offered["revision"] == plan_revision(paused)

    await resume(runner, APPROVE_PAUSE, approve_answer(offered["revision"]))

    assert ("get_data", _MULTILATERAL) in surface.calls


class _Unreachable:
    """A tool surface whose servers cannot be reached, recording each call as its tool
    name and the spec_id it reads."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    async def list_tools(self) -> list[Any]:
        return await _MCP.list_tools()

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        self.calls.append((op, arguments.get("spec_id")))
        raise ToolSurfaceUnavailableError(f"{op} unreachable", retryable=True)
