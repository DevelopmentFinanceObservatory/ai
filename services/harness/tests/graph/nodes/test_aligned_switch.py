"""A plan-card switch of a plan whose average alignment moved from net onto the total's gross pin.

Both inputs read one spec_id, each under its basis row, and a switch moves only the input its row is
for.
"""

from __future__ import annotations

import functools
import json
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from harness.agents.planner.submit.pins import statement
from harness.cards.plan_card.display import choice_id, shown_decisions
from harness.cards.records.text import SearchReading
from harness.graph.nodes import switch as switch_module
from harness.graph.nodes.switch import SwitchFailedError
from harness.pipeline.answer_digest import answer_digest
from harness.pipeline.evidence.check import check_evidence
from harness.pipeline.evidence.entities import RetrievalEvidence
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSurface
from harness.pipeline.translation.discovery.discover_source import build_discover_source
from harness.plan.checks.references import AnswerMode
from harness.plan.model.asks import AskBreakdown
from harness.plan.model.decisions import Decision, ResolvedBy
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AskAnswer,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    RequirementSide,
    ShareOfRequirement,
    WholeOf,
)
from harness.plan.search.scope_choices import option_axis
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    ALIGNED_PIN_WARNINGS_STATE_KEY,
    ALIGNMENTS_SLOT,
    ASK_BREAKDOWNS_STATE_KEY,
    ASKS_STATE_KEY,
    PIN_SOURCES_SLOT,
    PIN_VERDICTS_STATE_KEY,
    WINDOWED_PINS_SLOT,
    aligned_pins,
    dataset_window,
    period_window,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import held_sources
from harness.plan.terms.records import EvidenceIssueCode, Period, Reduction
from harness.turn.slots.keys import ORCHESTRATOR_SEARCHES_KEY
from testkit import v2_contract
from testkit.harness.scripted_genai import ScriptedGenai
from testkit.stub_transport import StubTransport

from ...support.agents.basis_alignment import (
    HEALTH,
    TOTAL,
    TOTAL_BILATERAL,
    TOTAL_GROSS,
    TOTAL_GROSS_BILATERAL,
    WholeCompiles,
    basis_block,
    provider_block,
    searched_answer,
    us_2023_block,
)
from ...support.agents.decision_drafts import drafts
from ...support.agents.planner_agent import (
    _COMPARE,
    DecisionFactory,
    _difference,
    _FakeToolContext,
    _reduced,
)
from ...support.agents.planner_aligned import (
    _GROSS,
    _NET,
    _gross_compiles,
    _left_on_net,
    gross_and_net_average_parts,
)
from ...support.agents.planner_host import node_ctx, served_planner
from ...support.agents.planner_tools import PROPOSE_PLAN, call_planner_tool, planner_tools
from ...support.agents.route5_wholes import (
    Route5Wholes,
    compiled_answer,
    dataset_id,
    definition_of,
    described,
    held_part,
)

_GRANT_EQUIVALENT = f"spec_{'9' * 32}"


def _show_parts(ctx: _FakeToolContext, *blocks: Mapping[str, Any]) -> None:
    PIN_SOURCES_SLOT.write(ctx.state, {block["spec_id"]: held_part(block) for block in blocks})


type _Compile = Callable[[str, tuple[str, ...]], Mapping[str, Any] | None]


class _Route5:
    def __init__(self, compile: _Compile, surface: Any, state: SessionState) -> None:
        self.compile = compile
        self.served = Route5Wholes(surface, state)
        self.edits: list[dict[str, Any]] = []

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content) if request.content else {}
        if request.url.path != "/v2/datasets" or "options" not in body:
            return await self.served.handle(request)
        self.edits.append(body)
        block = self.compile(str(body["base"]), tuple(body["options"]))
        if block is None:
            return v2_contract.problem_response("requested_option_unavailable")
        copied = json.loads(json.dumps(block))
        self.served.wholes[copied["spec_id"]] = copied
        self.served.definitions[copied["spec_id"]] = definition_of(copied)
        return v2_contract.dataset_created(copied["spec_id"])


@asynccontextmanager
async def _serving(compile: _Compile, surface: Any, state: SessionState) -> AsyncIterator[_Route5]:
    route5 = _Route5(compile, surface, state)
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(route5.handle, apis="http://apis.test"),
            max_attempts=1,
        )
    )
    try:
        yield route5
    finally:
        await reset_record_lookup()


def _counted_on_grant_equivalents() -> dict[str, Any]:
    text = json.dumps(_GROSS).replace(_GROSS["spec_id"], _GRANT_EQUIVALENT)
    block = json.loads(text)
    scope = block["resolved"]["scope_choices"]
    (basis,) = [c for c in scope["choices"] if c["axis"] == "measure_basis"]
    basis["active"], basis["provenance"] = "measure_basis:grant_equivalent", "explicit"
    scope["entries"] = [
        {
            "axis": "measure_basis",
            "option_id": "measure_basis:grant_equivalent",
            "provenance": "explicit",
            "origin": {"kind": "choice", "choice_id": basis["id"]},
        }
    ]
    return block


def _counted_net() -> dict[str, Any]:
    block = _left_on_net()
    scope = block["resolved"]["scope_choices"]
    (basis,) = [c for c in scope["choices"] if c["axis"] == "measure_basis"]
    basis["provenance"] = "explicit"
    scope["entries"] = [
        *scope["entries"],
        {
            "axis": "measure_basis",
            "option_id": "measure_basis:net",
            "provenance": "explicit",
            "origin": {"kind": "choice", "choice_id": basis["id"]},
        },
    ]
    return block


class _Resubmits:
    def __init__(self) -> None:
        self.posted: list[str] = []
        self.definitions: dict[str, dict[str, Any]] = {}

    def _blocks(self) -> dict[str, dict[str, Any]]:
        return {
            "measure_basis:gross": _GROSS,
            "measure_basis:grant_equivalent": _counted_on_grant_equivalents(),
            "measure_basis:net": _counted_net(),
        }

    def compile(self, base: str, options: tuple[str, ...]) -> dict[str, Any]:
        del base
        option = options[-1]
        self.posted.append(option)
        return json.loads(json.dumps(self._blocks()[option]))

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        if op != "resolve_definition":
            return ToolCallResult(is_error=True, structured_content={"code": "unreachable"})
        options = tuple(arguments.get("scope_options") or ())
        if options:
            block = self.compile(arguments["spec_id"], options)
        else:
            held = {b["spec_id"]: b for b in (*self._blocks().values(), _left_on_net())}
            block = json.loads(json.dumps(held[arguments["spec_id"]]))
        return compiled_answer(block, self.definitions, options=options)


class _RevisingPlanner:
    def __init__(self, surface: ToolSurface) -> None:
        self._adapter = served_planner(ScriptedGenai([]), surface=surface)
        self.revisions: list[dict[str, Any]] = []
        self.admitted: list[Plan] = []

    async def revise(self, **kwargs: Any) -> dict[str, Any]:
        self.revisions.append(kwargs)
        revised = await self._adapter.revise(**kwargs)
        plan = load_plan(kwargs["ctx"].state)
        assert plan is not None
        self.admitted.append(plan)
        return revised


def _searched(block: Mapping[str, Any]) -> dict[str, Any]:
    part = {**described(block), "question": "US total ODA"}
    (summary,) = answer_digest({"parts": [part]}, skill_descriptions={})["part_digests"]
    return SearchReading.from_part({**summary, "asked_roles": ["donor"]}).model_dump(mode="json")


async def _aligned_plan(decision: DecisionFactory) -> tuple[_FakeToolContext, Plan]:
    ctx = _FakeToolContext()
    plan = await gross_and_net_average_parts(ctx, decision)
    ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [_searched(_GROSS), _searched(_left_on_net())]
    return ctx, plan


def _basis_row(plan: Plan, requirement_id: str) -> Decision:
    (row,) = [
        d
        for d in plan.decisions
        if d.slot in plan.requirement(requirement_id).decision_ids
        and d.scope is not None
        and d.scope.axis == "measure_basis"
    ]
    return row


async def _switch(
    ctx: _FakeToolContext, plan: Plan, row: Decision, option_id: str
) -> tuple[_RevisingPlanner, _Route5]:
    surface = _Resubmits()
    planner = _RevisingPlanner(cast(ToolSurface, surface))
    # The revision's translation has no Search to discover through, so the switch ends refused, and
    # these tests read what admission recorded.
    async with _serving(surface.compile, surface, ctx.state) as route5:
        with suppress(SwitchFailedError):
            await switch_module._switched_plan(
                node_ctx(state=ctx.state),
                plan,
                choice_id=choice_id(plan, row),
                option_id=option_id,
                planner=cast(Any, planner),
                surface=cast(ToolSurface, surface),
            )
    return planner, route5


@pytest.mark.parametrize(
    ("row", "realigned"), [("first", True), ("second", False)], ids=["users-row", "aligned-row"]
)
async def test_a_switch_moves_only_the_requirements_its_row_is_for(
    decision: DecisionFactory, row: str, *, realigned: bool
) -> None:
    """Where the total's row is switched, the average, whose basis is still the planner's, is
    aligned to it by a second edit.
    """
    ctx, plan = await _aligned_plan(decision)

    planner, route5 = await _switch(
        ctx, plan, _basis_row(plan, row), "measure_basis:grant_equivalent"
    )

    switched = {"base": _GROSS["spec_id"], "options": ["measure_basis:grant_equivalent"]}
    aligned = {"base": _NET, "options": ["measure_basis:grant_equivalent"]}
    assert route5.edits == ([switched, aligned] if realigned else [switched])
    (revision,) = planner.revisions
    assert [r["id"] for r in revision["evidence_requirements"]] == [row]
    assert [r["source_spec_id"] for r in revision["evidence_requirements"]] == [_GRANT_EQUIVALENT]
    (admitted,) = planner.admitted
    assert {
        r.id: r.source_spec_id
        for r in admitted.evidence_requirements
        if isinstance(r, DatasetRequirement)
    } == (
        {"first": _GRANT_EQUIVALENT, "second": _GRANT_EQUIVALENT}
        if realigned
        else {"first": _GROSS["spec_id"], "second": _GRANT_EQUIVALENT}
    )


async def test_a_switch_of_the_aligned_row_makes_the_input_the_users_own(
    decision: DecisionFactory,
) -> None:
    """The comparison keeps the contrast the user chose, so the total stays on gross."""
    ctx, plan = await _aligned_plan(decision)

    planner, _ = await _switch(
        ctx, plan, _basis_row(plan, "second"), "measure_basis:grant_equivalent"
    )

    (admitted,) = planner.admitted
    assert admitted.version > plan.version
    pins = {
        r.id: r.source_spec_id
        for r in admitted.evidence_requirements
        if isinstance(r, DatasetRequirement)
    }
    assert pins == {"first": _GROSS["spec_id"], "second": _GRANT_EQUIVALENT}
    rows = {
        rid: (_basis_row(admitted, rid).resolved_by, _basis_row(admitted, rid).chosen)
        for rid in ("first", "second")
    }
    assert {rid: resolved_by for rid, (resolved_by, _) in rows.items()} == {
        "first": ResolvedBy.USER,
        "second": ResolvedBy.USER,
    }
    assert rows["first"][1] != rows["second"][1]
    shown = {d.slot for d in shown_decisions(admitted)}
    assert {_basis_row(admitted, rid).slot for rid in ("first", "second")} <= shown


async def test_a_switch_of_the_aligned_row_back_to_its_own_basis_keeps_the_input_there(
    decision: DecisionFactory,
) -> None:
    """The user's pick states net for the average, so alignment does not move it again."""
    ctx, plan = await _aligned_plan(decision)

    planner, _ = await _switch(ctx, plan, _basis_row(plan, "second"), "measure_basis:net")

    (admitted,) = planner.admitted
    pins = {
        r.id: r.source_spec_id
        for r in admitted.evidence_requirements
        if isinstance(r, DatasetRequirement)
    }
    assert pins == {"first": _GROSS["spec_id"], "second": _NET}
    assert "second" not in ALIGNMENTS_SLOT.read(ctx.state)
    row = _basis_row(admitted, "second")
    assert row.resolved_by is ResolvedBy.USER
    assert row.chosen != _basis_row(admitted, "first").chosen


async def test_a_switch_of_the_aligned_row_holds_when_another_input_pins_its_stated_source(
    decision: DecisionFactory,
) -> None:
    """The plan also reads the net average on its own. The switch posts from the net reading and
    re-pins the aligned average alone.
    """
    ctx = _FakeToolContext()
    window = dataset_window(period_window(Period(start=2023, end=2023)))
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            block["spec_id"]: held_part(
                block, definition={**definition_of(block), "window": window}
            )
            for block in (_GROSS, _left_on_net())
        },
    )
    question = (
        "How does US gross ODA in 2023 compare with its average, and what was the net average?"
    )
    ctx.state[ASKS_STATE_KEY] = [question]

    def dataset(requirement_id: str, pin: str) -> DatasetRequirement:
        return DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure="US total ODA",
            entities=[Entity(name="United States of America", role="donor")],
            period=Period(start=2023, end=2023),
            source_spec_id=pin,
        )

    result = await call_planner_tool(
        planner_tools(surface=cast(ToolSurface, _gross_compiles()))[PROPOSE_PLAN],
        question=question,
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        answered=[AskAnswer(ask=0, outputs=(_COMPARE, "three"))],
        evidence_requirements=[
            dataset("first", _GROSS["spec_id"]),
            dataset("second", _NET),
            dataset("alone", _NET),
            _reduced("one", "first", Reduction.SUM),
            _reduced("two", "second", Reduction.MEAN),
            _reduced("three", "alone", Reduction.MEAN),
            _difference("one", "two"),
        ],
        tool_context=ctx,
    )
    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    row = _basis_row(plan, "second")
    assert row.fixes is not None
    assert row.fixes.source_spec_id == _NET
    ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [_searched(_left_on_net())]

    planner, _ = await _switch(ctx, plan, row, "measure_basis:grant_equivalent")

    (revision,) = planner.revisions
    assert [(r["id"], r["source_spec_id"]) for r in revision["evidence_requirements"]] == [
        ("second", _GRANT_EQUIVALENT)
    ]


_TOTAL_GROSS_INCLUSIVE = f"spec_{'8' * 32}"
_HEALTH_INCLUSIVE = f"spec_{'7' * 32}"


class _ProviderResubmits:
    def __init__(self, state: SessionState) -> None:
        self.state = state
        self.definitions: dict[str, dict[str, Any]] = {}

    def compile(self, base: str, options: tuple[str, ...]) -> dict[str, Any] | None:
        provider = [o for o in options if option_axis(o) == "flow_scope"]
        if len(provider) != 1:
            return None
        health = base == HEALTH
        block = provider_block(
            _HEALTH_INCLUSIVE if health else _TOTAL_GROSS_INCLUSIVE,
            narrow=health,
            active=provider[0],
        )
        posted = {option_axis(o) for o in options}
        for choice in block["resolved"]["scope_choices"]["choices"]:
            if choice["axis"] in posted:
                choice["provenance"] = "explicit"
        return block

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        if op != "resolve_definition":
            return ToolCallResult(is_error=True, structured_content={"code": "unreachable"})
        options = tuple(arguments.get("scope_options") or ())
        block = (
            self.compile(arguments["spec_id"], options)
            if options
            else _held_block(self.state, arguments["spec_id"])
        )
        if block is None:
            return ToolCallResult(is_error=True, structured_content={"code": "unreachable"})
        return compiled_answer(block, self.definitions, options=options)


def _held_block(state: SessionState, spec_id: str) -> dict[str, Any] | None:
    source = held_sources(state).get(spec_id)
    block = source.spec_block(spec_id) if source is not None else None
    return json.loads(json.dumps(block)) if isinstance(block, Mapping) else None


_TOTAL_EDITED = {
    ("flow_scope:bilateral", "measure_basis:grant_equivalent"): TOTAL_BILATERAL,
    ("flow_scope:inclusive", "measure_basis:gross"): TOTAL_GROSS,
    ("flow_scope:bilateral", "measure_basis:gross"): TOTAL_GROSS_BILATERAL,
}


class _ProviderEdits:
    def __init__(self) -> None:
        self.calls: list[Mapping[str, Any]] = []
        self.definitions: dict[str, dict[str, Any]] = {}
        self._counted: dict[str, dict[str, str]] = {
            TOTAL: {
                "flow_scope": "flow_scope:inclusive",
                "measure_basis": "measure_basis:grant_equivalent",
            }
        }
        self._posted: dict[str, set[str]] = {TOTAL: set()}

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        assert op == "resolve_definition", op
        self.calls.append(arguments)
        base = arguments["spec_id"]
        counted = {**self._counted[base]}
        posted = set(self._posted[base])
        for option in arguments["scope_options"]:
            counted[option_axis(option)] = option
            posted.add(option_axis(option))
        spec_id = _TOTAL_EDITED[(counted["flow_scope"], counted["measure_basis"])]
        self._counted[spec_id], self._posted[spec_id] = counted, posted
        block = provider_block(
            spec_id, narrow=False, active=counted["flow_scope"], basis=counted["measure_basis"]
        )
        for choice in block["resolved"]["scope_choices"]["choices"]:
            if choice["axis"] in posted:
                choice["provenance"] = "explicit"
        return compiled_answer(block, self.definitions, options=sorted(counted.values()))


def _us_dataset(requirement_id: str, measure: str, pin: str) -> DatasetRequirement:
    return DatasetRequirement(
        id=requirement_id,
        decision_ids=["measure"],
        measure=measure,
        entities=[Entity(name="United States", role="donor")],
        period=Period(start=2015, end=2024),
        source_spec_id=pin,
    )


async def _bilateral_share(ctx: _FakeToolContext, decision: DecisionFactory) -> Plan:
    """US health aid, which the user asked for bilateral, as a share of the US total, which Search
    counts in grant equivalents with imputed multilateral flows.

    Alignment compiles the total on gross and bilateral with one edit per option.
    """
    health = provider_block(
        HEALTH, narrow=True, active="flow_scope:bilateral", provenance="explicit"
    )
    total = provider_block(
        TOTAL, narrow=False, active="flow_scope:inclusive", basis="measure_basis:grant_equivalent"
    )
    _show_parts(ctx, health, total)
    question = "What share of US bilateral aid goes to health?"
    ctx.state[ASKS_STATE_KEY] = [question]
    result = await call_planner_tool(
        planner_tools(surface=cast(ToolSurface, _ProviderEdits()))[PROPOSE_PLAN],
        question=question,
        answer_mode=AnswerMode.COMPUTED,
        decisions=drafts([decision()]),
        answered=[AskAnswer(ask=0, outputs=("share",))],
        evidence_requirements=[
            _us_dataset("health", "US aid to health", HEALTH),
            _us_dataset("total", "US total ODA", TOTAL),
            ShareOfRequirement(
                id="share",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="health"),
                denominator=RequirementSide(input_id="total"),
                over=(),
            ),
        ],
        tool_context=ctx,
    )
    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(ctx.state)
    assert plan is not None
    assert set(ALIGNMENTS_SLOT.read(ctx.state)) == {"total"}
    ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [_searched(health), _searched(total)]
    return plan


def _provider_row(plan: Plan, requirement_id: str) -> Decision:
    (row,) = [
        d
        for d in plan.decisions
        if d.slot in plan.requirement(requirement_id).decision_ids
        and d.scope is not None
        and d.scope.axis == "flow_scope"
    ]
    return row


async def _switch_provider(
    ctx: _FakeToolContext, plan: Plan, row: Decision, surface: _ProviderResubmits
) -> _RevisingPlanner:
    planner = _RevisingPlanner(cast(ToolSurface, surface))
    async with _serving(surface.compile, surface, ctx.state):
        with suppress(SwitchFailedError):
            await switch_module._switched_plan(
                node_ctx(state=ctx.state),
                plan,
                choice_id=choice_id(plan, row),
                option_id="flow_scope:inclusive",
                planner=cast(Any, planner),
                surface=cast(ToolSurface, surface),
            )
    return planner


async def test_a_switch_of_one_axis_a_compile_moved_leaves_the_other_the_planners(
    decision: DecisionFactory,
) -> None:
    """The user never stated the total's basis, so it stays the planner's."""
    ctx = _FakeToolContext()
    plan = await _bilateral_share(ctx, decision)

    planner = await _switch_provider(
        ctx, plan, _provider_row(plan, "total"), _ProviderResubmits(ctx.state)
    )

    (admitted,) = planner.admitted
    pin = admitted.requirement("total").source_spec_id
    copies = WINDOWED_PINS_SLOT.read(ctx.state)
    assert pin is not None and pin in copies, pin
    assert copies[pin].windowed_from == _TOTAL_GROSS_INCLUSIVE
    by_axis = {
        d.scope.axis: d.resolved_by
        for d in admitted.decisions
        if d.slot in admitted.requirement("total").decision_ids and d.scope is not None
    }
    assert by_axis == {
        "measure_basis": ResolvedBy.PLANNER_DEFAULT,
        "flow_scope": ResolvedBy.USER,
    }


class _AcceptingPlanner:
    def __init__(self) -> None:
        self.revisions: list[dict[str, Any]] = []

    async def revise(self, **kwargs: Any) -> dict[str, Any]:
        self.revisions.append(kwargs)
        return {"plan": kwargs["prior_plan"], "summary": "revised"}


async def _pinning_the_compile(
    ctx: _FakeToolContext, decision: DecisionFactory, *measures: str
) -> Plan:
    plan = await _bilateral_share(ctx, decision)
    ids = [f"bilateral{index}" if index else "bilateral" for index in range(len(measures))]
    amended = await call_planner_tool(
        planner_tools(surface=cast(ToolSurface, _ProviderEdits()))[PROPOSE_PLAN],
        answered=[AskAnswer(ask=0, outputs=("share", *(f"of_{rid}" for rid in ids)))],
        evidence_requirements=[
            requirement
            for rid, measure in zip(ids, measures, strict=True)
            for requirement in (
                _us_dataset(rid, measure, TOTAL_GROSS_BILATERAL),
                ShareOfRequirement(
                    id=f"of_{rid}",
                    decision_ids=["measure"],
                    numerator=RequirementSide(input_id="health"),
                    denominator=RequirementSide(input_id=rid),
                    over=(),
                ),
            )
        ],
        amends_version=plan.version,
        tool_context=ctx,
    )
    assert amended["outcome"] == Outcome.OK.value, amended
    plan = load_plan(ctx.state)
    assert plan is not None
    return plan


@pytest.mark.parametrize(
    ("measures", "stored"),
    [
        (("US bilateral ODA", "US bilateral ODA"), "US bilateral ODA"),
        (("US bilateral ODA", "US gross bilateral aid"), None),
    ],
    ids=["same-words", "different-words"],
)
async def test_a_compile_two_requirements_pin_switches_only_under_words_they_share(
    decision: DecisionFactory, measures: tuple[str, str], stored: str | None
) -> None:
    """One reading of the switched dataset is stored, which would name one of the two wrongly where
    they are worded apart.
    """
    ctx = _FakeToolContext()
    plan = await _pinning_the_compile(ctx, decision, *measures)
    surface = _ProviderResubmits(ctx.state)
    planner = _AcceptingPlanner()

    async with _serving(surface.compile, surface, ctx.state) as route5:
        switching = switch_module._switched_plan(
            node_ctx(state=ctx.state),
            plan,
            choice_id=choice_id(plan, _provider_row(plan, "bilateral")),
            option_id="flow_scope:inclusive",
            planner=cast(Any, planner),
            surface=cast(ToolSurface, surface),
        )
        if stored is None:
            with pytest.raises(SwitchFailedError) as refused:
                await switching
        else:
            await switching

    if stored is None:
        assert refused.value.code == switch_module.SCOPE_CHOICE_NOT_APPLIED
        assert (route5.edits, planner.revisions) == ([], [])
        return
    texts = [
        r["text"]
        for r in ctx.state[ORCHESTRATOR_SEARCHES_KEY]
        if r["spec_id"] == _TOTAL_GROSS_INCLUSIVE
    ]
    assert texts == [stored]


@pytest.mark.parametrize("unread", [(), (TOTAL,), (TOTAL, HEALTH)], ids=["read", "total", "both"])
async def test_a_switch_of_a_row_of_a_compile_pinned_directly_posts_from_the_compile(
    decision: DecisionFactory, unread: tuple[str, ...]
) -> None:
    """The planner was never shown the compile, so the switch posts from its block and stores it
    under the words of the requirement pinning it, with none of the total's provenance.
    """
    ctx = _FakeToolContext()
    plan = await _pinning_the_compile(ctx, decision, "US bilateral ODA")
    shown = PIN_SOURCES_SLOT.read(ctx.state)
    shown[TOTAL] = shown[TOTAL].model_copy(update={"provenance_ref": "oecd-dac1"})
    PIN_SOURCES_SLOT.write(ctx.state, shown)
    ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [
        r for r in ctx.state[ORCHESTRATOR_SEARCHES_KEY] if r["spec_id"] not in unread
    ]
    surface = _ProviderResubmits(ctx.state)
    planner = _AcceptingPlanner()

    async with _serving(surface.compile, surface, ctx.state) as route5:
        await switch_module._switched_plan(
            node_ctx(state=ctx.state),
            plan,
            choice_id=choice_id(plan, _provider_row(plan, "bilateral")),
            option_id="flow_scope:inclusive",
            planner=cast(Any, planner),
            surface=cast(ToolSurface, surface),
        )

    assert sorted(route5.edits, key=lambda edit: edit["base"]) == [
        {"base": HEALTH, "options": ["flow_scope:inclusive"]},
        {"base": TOTAL_GROSS_BILATERAL, "options": ["flow_scope:inclusive"]},
    ]
    (revision,) = planner.revisions
    assert {r["id"]: r["source_spec_id"] for r in revision["evidence_requirements"]} == {
        "health": _HEALTH_INCLUSIVE,
        "bilateral": _TOTAL_GROSS_INCLUSIVE,
    }
    (stored,) = [
        SearchReading.model_validate(r)
        for r in ctx.state[ORCHESTRATOR_SEARCHES_KEY]
        if r["spec_id"] == _TOTAL_GROSS_INCLUSIVE
    ]
    assert (stored.text, stored.asked_roles, stored.provenance_ref) == (
        "US bilateral ODA",
        ("donor",),
        None,
    )
    held = PIN_SOURCES_SLOT.read(ctx.state)[_TOTAL_GROSS_INCLUSIVE]
    assert (held.provenance_ref, held.asked_roles) == (None, ("donor",))


class _Resolves:
    def __init__(
        self,
        *blocks: Mapping[str, Any],
        state: SessionState,
        searched: dict[str, Any] | None = None,
    ) -> None:
        self.blocks = {b["spec_id"]: b for b in blocks}
        self.state = state
        self.searched = searched
        self.calls: list[dict[str, Any]] = []
        self.definitions: dict[str, dict[str, Any]] = {}
        self._made: dict[str, tuple[str, dict[str, str]]] = {}

    def compile(self, base: str, options: tuple[str, ...]) -> dict[str, Any] | None:
        self.calls.append({"base": base, "options": list(options)})
        origin, counted = self._made.get(base, (base, {}))
        if origin not in self.blocks:
            return None
        counted = {**counted, **{option_axis(o): o for o in options}}
        block = _counted_block(self.blocks[origin], counted)
        self._made[block["spec_id"]] = (origin, counted)
        return block

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        if op == "search" and self.searched is not None:
            answer = searched_answer(json.loads(json.dumps(self.searched)), self.definitions)
            (part,) = (answer.meta or {})[SEARCH_ANSWER_META_KEY]["parts"]
            part["warnings"] = list(self.searched.get("warnings") or ())
            return answer
        if op != "resolve_definition":
            return ToolCallResult(is_error=True, structured_content={"code": "unreachable"})
        options = tuple(arguments.get("scope_options") or ())
        block = (
            self.compile(arguments["spec_id"], options)
            if options
            else _held_block(self.state, arguments["spec_id"])
        )
        if block is None:
            return ToolCallResult(is_error=True, structured_content={"code": "unreachable"})
        return compiled_answer(block, self.definitions, options=options)


def _counted_block(block: Mapping[str, Any], counted: Mapping[str, str]) -> dict[str, Any]:
    copied = json.loads(json.dumps(block))
    for choice in copied["resolved"]["scope_choices"]["choices"]:
        if choice["axis"] in counted:
            choice["active"], choice["provenance"] = counted[choice["axis"]], "explicit"
    copied["spec_id"] = dataset_id(copied)
    return copied


@dataclass(frozen=True)
class _ClosedShare:
    ctx: _FakeToolContext
    surface: _Resolves | WholeCompiles
    period: Period
    aligned: str
    requirements: tuple[EvidenceRequirement, ...]
    question: str


def _over_latest(*blocks: dict[str, Any]) -> None:
    for block in blocks:
        block["definition"]["identity"]["requested_window"] = {"kind": "latest"}


def _closed_share(kind: str) -> _ClosedShare:
    """The closed share `kind` names, its inputs found over another year than it reads.

    `searched-total` pins no total, so `propose_plan` searches for it. `whole` compiles the total
    from the health part.
    """
    ctx = _FakeToolContext()
    if kind == "whole":
        part = us_2023_block("health")
        _show_parts(ctx, part)
        period = Period(start=2022, end=2022)
        health = DatasetRequirement(
            id="health",
            decision_ids=["measure"],
            measure="US aid to health",
            entities=[Entity(name="United States", role="donor")],
            period=period,
            source_spec_id=part["spec_id"],
        )
        whole = health.model_copy(
            update={
                "id": "whole",
                "measure": "US total ODA",
                "source_spec_id": None,
                "entities": (),
                "whole_of": WholeOf(part="health", axis="donor"),
            }
        )
        return _ClosedShare(
            ctx=ctx,
            surface=WholeCompiles(),
            period=period,
            aligned="whole",
            requirements=(health, whole, _share_of("whole")),
            question="What share of US aid went to health in 2022?",
        )
    if kind in {"basis", "searched-total"}:
        health = basis_block(HEALTH, narrow=True, active="measure_basis:gross")
        total = basis_block(TOTAL, narrow=False, active="measure_basis:grant_equivalent")
    else:
        health = provider_block(
            HEALTH, narrow=True, active="flow_scope:bilateral", provenance="explicit"
        )
        total = provider_block(
            TOTAL,
            narrow=False,
            active="flow_scope:inclusive",
            basis="measure_basis:grant_equivalent",
        )
    _over_latest(health, total)
    searched = kind == "searched-total"
    _show_parts(ctx, *((health,) if searched else (health, total)))
    period = Period(start=2024, end=2024)

    def dataset(requirement_id: str, measure: str, pin: str | None) -> DatasetRequirement:
        return _us_dataset(requirement_id, measure, TOTAL).model_copy(
            update={"period": period, "source_spec_id": pin}
        )

    return _ClosedShare(
        ctx=ctx,
        surface=_Resolves(
            health,
            total,
            state=ctx.state,
            searched={"status": "definite", "spec": total} if searched else None,
        ),
        period=period,
        aligned="total",
        requirements=(
            dataset("health", "US aid to health", HEALTH),
            dataset("total", "US total ODA", None if searched else TOTAL),
            _share_of("total"),
        ),
        question="What share of US bilateral aid goes to health in 2024?",
    )


def _share_of(denominator: str) -> ShareOfRequirement:
    return ShareOfRequirement(
        id="share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="health"),
        denominator=RequirementSide(input_id=denominator),
        over=(),
    )


async def _propose(
    share: _ClosedShare, decision: DecisionFactory, *, amends: Plan | None = None
) -> Plan:
    share.ctx.state[ASKS_STATE_KEY] = [share.question]
    propose = functools.partial(
        call_planner_tool, planner_tools(surface=cast(ToolSurface, share.surface))[PROPOSE_PLAN]
    )
    stated: dict[str, Any] = (
        {"amends_version": amends.version}
        if amends is not None
        else {
            "question": share.question,
            "answer_mode": AnswerMode.COMPUTED,
            "decisions": drafts([decision()]),
        }
    )
    result = await propose(
        **stated,
        answered=[AskAnswer(ask=0, outputs=("share",))],
        evidence_requirements=list(share.requirements),
        tool_context=share.ctx,
    )
    assert result["outcome"] == Outcome.OK.value, result
    plan = load_plan(share.ctx.state)
    assert plan is not None
    return plan


def _dataset_pins(plan: Plan) -> dict[str, str | None]:
    return {
        r.id: r.source_spec_id
        for r in plan.evidence_requirements
        if isinstance(r, DatasetRequirement)
    }


@pytest.mark.parametrize("kind", ["provider-and-basis", "basis", "whole"])
async def test_an_aligned_input_keeps_the_requirements_period_when_the_search_was_over_another(
    decision: DecisionFactory, kind: str
) -> None:
    share = _closed_share(kind)

    plan = await _propose(share, decision)

    assert set(ALIGNMENTS_SLOT.read(share.ctx.state)) == {share.aligned}
    if kind == "whole":
        assert len(share.surface.calls) == 1
    else:
        gross = {"base": TOTAL, "options": ["measure_basis:gross"]}
        surface = cast(_Resolves, share.surface)
        compiled = _counted_block(surface.blocks[TOTAL], {"measure_basis": "measure_basis:gross"})
        bilateral = {"base": compiled["spec_id"], "options": ["flow_scope:bilateral"]}
        assert share.surface.calls == (
            [gross, bilateral] if kind == "provider-and-basis" else [gross]
        )
    window = dataset_window(period_window(share.period))
    copies = WINDOWED_PINS_SLOT.read(share.ctx.state)
    pins = _dataset_pins(plan)
    (held,) = aligned_pins(share.ctx.state)
    assert {
        rid: copies[pin].identity.get("window") if pin in copies else None
        for rid, pin in pins.items()
    } == dict.fromkeys(pins, window)
    aligned_copy = copies[pins[share.aligned] or ""]
    assert aligned_copy.windowed_from == held.spec_id
    assert held.definition is not None
    assert held.definition.get("window") != window
    assert aligned_copy.identity == {**held.definition, "window": window}
    assert aligned_copy.block is not None
    assert aligned_copy.block["spec_id"] == aligned_copy.spec_id


class _ResolvesCopies:
    def __init__(self, ctx: _FakeToolContext) -> None:
        self._ctx = ctx
        self.tools: list[str] = []
        self.definitions: dict[str, dict[str, Any]] = {}

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        self.tools.append(op)
        block = _held_block(self._ctx.state, str(arguments.get("spec_id") or ""))
        if op != "resolve_definition" or set(arguments) != {"spec_id"} or block is None:
            return ToolCallResult(is_error=True, structured_content={"code": "unreachable"})
        return compiled_answer(block, self.definitions)


async def _pinning_the_basis_compile(
    share: _ClosedShare, decision: DecisionFactory, *, shown: bool = False
) -> Plan:
    plan = await _propose(share, decision)
    (compiled,) = aligned_pins(share.ctx.state)
    if shown:
        assert compiled.block is not None
        PIN_SOURCES_SLOT.write(
            share.ctx.state,
            {
                **PIN_SOURCES_SLOT.read(share.ctx.state),
                compiled.spec_id: held_sources(share.ctx.state)[compiled.spec_id].model_copy(
                    update={"settled": True, "warnings": ()}
                ),
            },
        )
    direct = _us_dataset("direct", "US total ODA", compiled.spec_id).model_copy(
        update={"period": share.period}
    )
    propose = functools.partial(
        call_planner_tool, planner_tools(surface=cast(ToolSurface, share.surface))[PROPOSE_PLAN]
    )
    result = await propose(
        answered=[AskAnswer(ask=0, outputs=("share", "of_direct"))],
        evidence_requirements=[
            direct,
            ShareOfRequirement(
                id="of_direct",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="health"),
                denominator=RequirementSide(input_id="direct"),
                over=(),
            ),
        ],
        amends_version=plan.version,
        tool_context=share.ctx,
    )
    assert result["outcome"] == Outcome.OK.value, result
    assert "direct" not in ALIGNMENTS_SLOT.read(share.ctx.state)
    amended = load_plan(share.ctx.state)
    assert amended is not None
    return amended


@pytest.mark.parametrize(
    ("warnings", "admitted_clean"),
    [
        ((), True),
        (("role_text_not_recognised",), False),
        (("time_text_not_parsed",), False),
        (("role_text_not_recognised",), True),
    ],
    ids=["clean", "role", "time", "role-after-admission"],
)
@pytest.mark.parametrize(
    ("kind", "requirement_id", "record"),
    [
        ("basis", "total", "made"),
        ("basis", "health", "shown"),
        ("whole", "whole", "made"),
        ("basis", "direct", "made"),
        ("searched-total", "total", "made"),
        ("covered", "health", "shown"),
        ("shown-compile", "direct", "clean"),
    ],
    ids=[
        "compiled",
        "searched",
        "whole",
        "compile-pinned",
        "pin-by-search",
        "covered",
        "shown-compile",
    ],
)
async def test_a_copy_of_a_pin_from_a_warned_search_part_is_not_honoured(
    decision: DecisionFactory,
    kind: str,
    requirement_id: str,
    record: str,
    warnings: tuple[str, ...],
    admitted_clean: bool,
) -> None:
    """A search part that dropped the roles asked leaves its pin unwindowed, and discovery searches
    again, except for a whole, whose compile is its only source. A part that only dropped the
    question's years blocks nothing.

    Each pin is judged by the warnings recorded when it was made.
    """
    share = _closed_share("basis" if kind in {"covered", "shown-compile"} else kind)
    if kind == "covered":
        shown = PIN_SOURCES_SLOT.read(share.ctx.state)
        definition = {
            **(shown[HEALTH].definition or {}),
            "window": dataset_window(period_window(share.period)),
        }
        shown[HEALTH] = shown[HEALTH].model_copy(update={"definition": definition})
        PIN_SOURCES_SLOT.write(share.ctx.state, shown)
    stated = share.requirements[0].source_spec_id if kind == "whole" else TOTAL
    stated = HEALTH if requirement_id == "health" else stated
    assert stated is not None
    role = "role_text_not_recognised" in warnings

    def warn() -> None:
        shown = PIN_SOURCES_SLOT.read(share.ctx.state)
        shown[stated] = shown[stated].model_copy(update={"warnings": warnings})
        PIN_SOURCES_SLOT.write(share.ctx.state, shown)

    if not admitted_clean:
        if kind == "searched-total":
            searched = cast(_Resolves, share.surface).searched
            assert searched is not None
            searched["warnings"] = [{"code": code, "severity": "caution"} for code in warnings]
        else:
            warn()
    if requirement_id == "direct":
        plan = await _pinning_the_basis_compile(share, decision, shown=kind == "shown-compile")
    else:
        plan = await _propose(share, decision)
    copied = _dataset_pins(plan)[requirement_id] in WINDOWED_PINS_SLOT.read(share.ctx.state)
    assert copied is (kind != "covered" and (admitted_clean or not role or record == "clean"))
    warn()
    surface = _ResolvesCopies(share.ctx)

    found = await build_discover_source(surface=cast(ToolSurface, surface))(
        requirement_id=requirement_id, state=share.ctx.state
    )

    if not role or record == "clean" or admitted_clean:
        assert surface.tools == ([] if copied else ["resolve_definition"])
        assert found["status"] == "definite", found
    elif kind == "whole":
        assert "search" not in surface.tools
        assert found["code"] == ProblemCode.SHARE_WHOLE_UNDERIVABLE.value, found
    else:
        assert "search" in surface.tools
        assert found.get("status") != "definite", found


@pytest.mark.parametrize(
    ("warnings", "honoured"),
    [((), True), (("role_text_not_recognised",), False)],
    ids=["clean", "role"],
)
async def test_a_compile_stored_before_its_warnings_were_recorded_is_judged_by_its_origin(
    decision: DecisionFactory, warnings: tuple[str, ...], honoured: bool
) -> None:
    share = _closed_share("basis")
    plan = await _propose(share, decision)
    assert _dataset_pins(plan)["total"] in WINDOWED_PINS_SLOT.read(share.ctx.state)
    del share.ctx.state[ALIGNED_PIN_WARNINGS_STATE_KEY]
    del share.ctx.state[PIN_VERDICTS_STATE_KEY]
    shown = PIN_SOURCES_SLOT.read(share.ctx.state)
    shown[TOTAL] = shown[TOTAL].model_copy(update={"warnings": warnings})
    PIN_SOURCES_SLOT.write(share.ctx.state, shown)
    surface = _ResolvesCopies(share.ctx)

    found = await build_discover_source(surface=cast(ToolSurface, surface))(
        requirement_id="total", state=share.ctx.state
    )

    if honoured:
        assert surface.tools == []
        assert found["status"] == "definite", found
    else:
        assert "search" in surface.tools
        assert found.get("status") != "definite", found


@pytest.mark.parametrize("warnings", [(), ("role_text_not_recognised",)], ids=["clean", "role"])
@pytest.mark.parametrize(
    ("kind", "requirement_id", "stated", "row", "option_id"),
    [
        ("provider-and-basis", "health", HEALTH, "flow_scope", "flow_scope:inclusive"),
        ("basis", "total", TOTAL, "measure_basis", "measure_basis:net"),
    ],
    ids=["switched", "switched-compile"],
)
async def test_a_switch_of_a_pin_from_a_warned_search_part_is_honoured(
    decision: DecisionFactory,
    kind: str,
    requirement_id: str,
    stated: str,
    row: str,
    option_id: str,
    warnings: tuple[str, ...],
) -> None:
    """The user picked the switched dataset on the card, so the warnings of the one it replaces do
    not count.
    """
    share = _closed_share(kind)
    shown = PIN_SOURCES_SLOT.read(share.ctx.state)
    shown[stated] = shown[stated].model_copy(update={"warnings": warnings})
    PIN_SOURCES_SLOT.write(share.ctx.state, shown)
    plan = await _propose(share, decision)
    share.ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [
        _searched(shown[HEALTH].block),
        _searched(shown[TOTAL].block),
    ]
    planner = _RevisingPlanner(cast(ToolSurface, share.surface))

    surface = cast(_Resolves, share.surface)

    async with _serving(surface.compile, surface, share.ctx.state):
        with suppress(SwitchFailedError):
            await switch_module._switched_plan(
                node_ctx(state=share.ctx.state),
                plan,
                choice_id=choice_id(
                    plan,
                    _provider_row(plan, requirement_id)
                    if row == "flow_scope"
                    else _basis_row(plan, requirement_id),
                ),
                option_id=option_id,
                planner=cast(Any, planner),
                surface=cast(ToolSurface, share.surface),
            )

    (admitted,) = planner.admitted
    switched = _dataset_pins(admitted)[requirement_id]
    assert switched not in {_dataset_pins(plan)[requirement_id], stated}
    assert switched in WINDOWED_PINS_SLOT.read(share.ctx.state)


async def test_a_restated_closed_share_keeps_its_compile_and_its_copies(
    decision: DecisionFactory,
) -> None:
    """Restating the plan costs no edit beyond the first proposal's."""
    share = _closed_share("provider-and-basis")
    first = await _propose(share, decision)
    copies = WINDOWED_PINS_SLOT.read(share.ctx.state)
    aligned = ALIGNMENTS_SLOT.read(share.ctx.state)
    edits = list(share.surface.calls)
    assert _dataset_pins(first)["total"] in copies

    stated = statement(
        first,
        to_origin={copy.spec_id: copy.windowed_from for copy in copies.values()},
        alignments=aligned,
    )
    again = await _propose(share, decision, amends=first)

    assert _dataset_pins(stated) == {"health": HEALTH, "total": TOTAL}
    assert share.surface.calls == edits
    assert again.version > first.version
    assert _dataset_pins(again) == _dataset_pins(first)
    assert WINDOWED_PINS_SLOT.read(share.ctx.state) == copies
    assert ALIGNMENTS_SLOT.read(share.ctx.state) == aligned


async def test_a_switch_on_a_closed_share_moves_both_inputs_to_copies_over_its_period(
    decision: DecisionFactory,
) -> None:
    """The total is compiled again from the one Search found, so neither switched dataset has a
    search record.
    """
    share = _closed_share("provider-and-basis")
    plan = await _propose(share, decision)
    shown = PIN_SOURCES_SLOT.read(share.ctx.state)
    share.ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [
        _searched(shown[HEALTH].block),
        _searched(shown[TOTAL].block),
    ]
    surface = cast(_Resolves, share.surface)
    planner = _RevisingPlanner(cast(ToolSurface, surface))

    async with _serving(surface.compile, surface, share.ctx.state):
        with suppress(SwitchFailedError):
            await switch_module._switched_plan(
                node_ctx(state=share.ctx.state),
                plan,
                choice_id=choice_id(plan, _provider_row(plan, "health")),
                option_id="flow_scope:inclusive",
                planner=cast(Any, planner),
                surface=cast(ToolSurface, surface),
            )

    assert surface.calls[2:] == [
        {"base": HEALTH, "options": ["flow_scope:inclusive"]},
        {"base": TOTAL, "options": ["measure_basis:gross"]},
    ]
    (admitted,) = planner.admitted
    copies = WINDOWED_PINS_SLOT.read(share.ctx.state)
    pins = _dataset_pins(admitted)
    window = dataset_window(period_window(share.period))
    assert {
        rid: copies[pin].identity.get("window") if pin in copies else None
        for rid, pin in pins.items()
    } == dict.fromkeys(pins, window)


# Dev Search's answers for the share of Kenya's ODA that goes to health, both over the latest year:
# the health part counted gross, the total net, and the total compiled gross.
_KENYA = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "graph" / "share_kenya_health_2024.json").read_text()
)

_KENYA_PLAN: dict[str, Any] = {
    "question": (
        "What share of the ODA Kenya receives goes to health in the latest year with data "
        "(2024)? ODA to health from OECD CRS and total ODA from OECD DAC2a or CRS."
    ),
    "across_years": [],
    "amends_version": 0,
    "answered": [{"ask": 0, "outputs": ["share_health"]}],
    "evidence_requirements": [
        {
            "kind": "dataset",
            "source_spec_id": _KENYA["health"]["spec"]["spec_id"],
            "coverage": {"on_missing": "report_gaps"},
            "measure": "Gross ODA disbursements to Kenya for health",
            "id": "health_oda",
            "frequency": "annual",
            "entities": [{"role": "recipient", "name": "Kenya"}],
            "period": {"end": 2024, "start": 2024},
        },
        {
            "group_by": ["entity", "period"],
            "decision_ids": ["sum_health_providers"],
            "input_id": "health_oda",
            "kind": "aggregate",
            "id": "aggregate_health",
            "reduction": "sum",
        },
        {
            "source_spec_id": _KENYA["total"]["spec"]["spec_id"],
            "entities": [{"role": "recipient", "name": "Kenya"}],
            "period": {"start": 2024, "end": 2024},
            "id": "total_oda",
            "kind": "dataset",
            "measure": "Net disbursements to Kenya for official development assistance",
            "coverage": {"on_missing": "report_gaps"},
            "frequency": "annual",
        },
        {
            "kind": "share_of",
            "decision_ids": [],
            "denominator": {"entity": "Kenya", "input_id": "total_oda"},
            "numerator": {"input_id": "aggregate_health", "entity": "Kenya"},
            "id": "share_health",
        },
    ],
    "decisions": [
        {
            "slot": "sum_health_providers",
            "chosen": "aggregate_health_across_providers",
            "description": "Sum health ODA across providers for Kenya",
            "fixes": ["reduction", "group_by"],
            "rationale": (
                "Kenya receives health aid from multiple bilateral providers, which must be "
                "summed across providers to compute the national total health aid."
            ),
            "options": ["aggregate_health_across_providers", "keep_providers_separate"],
            "resolved_by": "planner_default",
        }
    ],
    "answer_mode": "computed",
}


class _KenyaCompiles:
    def __init__(self) -> None:
        self.calls: list[Mapping[str, Any]] = []
        self.definitions: dict[str, dict[str, Any]] = {}

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        self.calls.append(arguments)
        posted = (arguments.get("spec_id"), tuple(arguments.get("scope_options") or ()))
        compiled = {(_KENYA["total"]["spec"]["spec_id"], ("measure_basis:gross",)): "total_gross"}
        if op != "resolve_definition" or posted not in compiled:
            return ToolCallResult(is_error=True, structured_content={"code": "unreachable"})
        spec = json.loads(json.dumps(_KENYA[compiled[posted]]["spec"]))
        return compiled_answer(spec, self.definitions, options=posted[1])


async def test_the_kenya_share_reads_its_compiled_total_over_the_year_it_asks_for() -> None:
    """Search's compile keeps the latest-year window, which the compiler refuses as short of 2024."""
    blocks = {name: _KENYA[name]["spec"] for name in ("health", "total")}
    ctx = _FakeToolContext()
    ctx.state[ASKS_STATE_KEY] = ["Share of ODA received by Kenya that goes to health"]
    ctx.state[ASK_BREAKDOWNS_STATE_KEY] = [
        AskBreakdown(ask=0, over=("donor",)).model_dump(mode="json")
    ]
    _show_parts(ctx, *blocks.values())
    surface = _KenyaCompiles()
    propose = functools.partial(
        call_planner_tool, planner_tools(surface=cast(ToolSurface, surface))[PROPOSE_PLAN]
    )

    result = await propose(**_KENYA_PLAN, tool_context=ctx)

    assert result["outcome"] == Outcome.OK.value, result
    (compiled,) = surface.calls
    assert compiled == {
        "spec_id": blocks["total"]["spec_id"],
        "scope_options": ["measure_basis:gross"],
    }
    plan = load_plan(ctx.state)
    assert plan is not None
    gross = _KENYA["total_gross"]["spec"]
    assert gross["definition"]["identity"]["requested_window"] == {"kind": "latest"}
    window = dataset_window(period_window(Period(start=2024, end=2024)))
    pins = _dataset_pins(plan)
    copies = WINDOWED_PINS_SLOT.read(ctx.state)
    copy = copies[pins["total_oda"] or ""]
    assert copy.windowed_from == gross["spec_id"]
    assert copy.identity == {**surface.definitions[gross["spec_id"]], "window": window}
    shown = PIN_SOURCES_SLOT.read(ctx.state)
    identities = {
        **{spec_id: shown[spec_id].definition or {} for spec_id in shown},
        **{pin: held.identity for pin, held in copies.items()},
    }
    issues = [
        issue
        for requirement in plan.evidence_requirements
        if isinstance(requirement, DatasetRequirement) and requirement.source_spec_id
        for issue in check_evidence(
            requirement,
            RetrievalEvidence(
                origin="discovery",
                spec_id=requirement.source_spec_id,
                has_data=True,
                identity=dict(identities[requirement.source_spec_id]),
            ),
        )
    ]
    assert EvidenceIssueCode.SCOPE_WINDOW_SHORT not in {issue.code for issue in issues}
