"""A plan-card switch of a plan holding an input alignment moved onto another's pin.

The plan compares US total ODA the user stated gross with its average Search left on
net (`tests.planner.test_aligned_identity`). Alignment moved the average onto
gross, so both inputs read the gross pin's spec_id, each under its own basis row:
the total's the user's, the average's the planner's. A switch of either row moves
the input that row is for alone.
"""

from __future__ import annotations

import functools
import json
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from common.mcp.meta_keys import SEARCH_ENVELOPE_META_KEY
from harness.agents.planner.submit.pins import statement
from harness.cards.plan_card.display import choice_id, shown_decisions
from harness.cards.records.text import SearchReading
from harness.graph.nodes import switch as switch_module
from harness.graph.nodes.switch import SwitchFailedError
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
from harness.plan.search.envelope import source_from_spec_block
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
    PinSource,
    RecordedDefinition,
    aligned_pins,
    current_recorded_identity,
    dataset_window,
    period_window,
)
from harness.plan.state.slot import SessionState
from harness.plan.state.standing import held_sources
from harness.plan.terms.records import EvidenceIssueCode, Period, Reduction
from harness.plan.terms.workflow import ResolvedGroup
from harness.turn.slots.keys import ORCHESTRATOR_SEARCHES_KEY
from testkit.harness.scripted_genai import ScriptedGenai

from ...support.agents import route5_wholes as route5_module
from ...support.agents.basis_alignment import (
    HEALTH,
    TOTAL,
    TOTAL_GROSS_BILATERAL,
    ProviderCompiles,
    WholeCompiles,
    basis_block,
    provider_block,
    us_2023_block,
)
from ...support.agents.decision_drafts import drafts
from ...support.agents.planner_agent import (
    _COMPARE,
    DecisionFactory,
    _difference,
    _FakeToolContext,
    _reduced,
    _show_blocks,
)
from ...support.agents.planner_aligned import (
    _GROSS,
    _NET,
    _gross_compared_with_net_average,
    _gross_compiles,
    _left_on_net,
)
from ...support.agents.planner_host import node_ctx, served_planner
from ...support.agents.planner_tools import PROPOSE_PLAN, call_planner_tool, planner_tools
from ...support.agents.route5_wholes import (
    Route5Wholes,
    compiled_answer,
    definition_of,
    minted_id,
    stored_definition,
)

_GRANT_EQUIVALENT = f"spec_{'9' * 32}"


def _with_edits(part: dict[str, Any]) -> dict[str, Any]:
    """`part`, a route 4 part, with the ready route 5 edit dfo-apis gives each scope
    alternative it can move the dataset to: `{base, options}` on every available
    option that is not active."""
    for alternative in part.get("alternatives") or ():
        if (
            alternative.get("relation") == "scope"
            and not alternative.get("active")
            and alternative.get("available")
        ):
            alternative["edit"] = {"base": part["dataset"]["id"], "options": [alternative["id"]]}
    return part


def _served_definition(
    served: Route5Wholes, spec_id: str, block: Mapping[str, Any]
) -> dict[str, Any]:
    """The definition route 6 serves for `spec_id`, which route 5's window edit of it
    keeps: one `served` stored, one its surface's compile stored, a whole's stored
    definition, else the block's own (`definition_of`)."""
    compiled = getattr(served.surface, "definitions", None)
    for stored in (served.definitions, compiled if isinstance(compiled, Mapping) else {}):
        if spec_id in stored:
            return dict(stored[spec_id])
    if spec_id in served.wholes:
        return stored_definition(served.wholes[spec_id])
    return definition_of(block)


def _stored_definitions(served: Route5Wholes) -> dict[str, dict[str, Any]]:
    """The version 2 definition of each dataset `served` knows as one: each block it
    knows whose identity is a version 2 definition, a malformed identity none, and
    the copies it stored."""
    stored: dict[str, dict[str, Any]] = {}
    for spec_id, block in served._known().items():
        identity = (block.get("definition") or {}).get("identity")
        if isinstance(identity, Mapping) and identity.get("identity_version") == 2:
            stored[spec_id] = dict(identity)
    return {**stored, **served.definitions}


@pytest.fixture(autouse=True)
def _route5_as_dfo_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    """The route 5 doubles answer as dfo-apis does: every route 4 part they describe
    carries its ready edits (`_with_edits`), so a switch can post one; a window edit
    keeps the definition route 6 serves for its base (`_served_definition`); and a
    held block whose identity is malformed names no stored dataset
    (`_stored_definitions`)."""
    plain = route5_module.described
    monkeypatch.setattr(route5_module, "described", lambda block: _with_edits(plain(block)))
    monkeypatch.setattr(Route5Wholes, "_definition_of", _served_definition)
    monkeypatch.setattr(Route5Wholes, "_stored", _stored_definitions)


# What a route 5 options edit stores: the block of the dataset the edit of `base`
# onto `options` is, `None` where dfo-apis refuses it.
type _Compile = Callable[[str, tuple[str, ...]], Mapping[str, Any] | None]


class _Route5:
    """dfo-apis' route 5 and route 4 for a switch: an options edit (`{base, options}`)
    stores the dataset `compile` answers for it, which route 4 describes and route 6
    reads, and is refused `requested_option_unavailable` where `compile` answers
    none; every other request is `Route5Wholes`' over `surface` and `state`. `edits`
    holds each options edit as posted."""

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
            refusal = {"code": "requested_option_unavailable", "action": "fix", "status": 422}
            return httpx2.Response(422, json=refusal)
        copied = json.loads(json.dumps(block))
        self.served.wholes[copied["spec_id"]] = copied
        self.served.definitions[copied["spec_id"]] = {
            **definition_of(copied),
            "options": sorted(body["options"]),
        }
        return httpx2.Response(201, json={"id": copied["spec_id"], "kind": "base"})


@asynccontextmanager
async def _serving(compile: _Compile, surface: Any, state: SessionState) -> AsyncIterator[_Route5]:
    """`_Route5` over `compile`, `surface` and `state` as the process's dfo-apis
    client inside the block."""
    route5 = _Route5(compile, surface, state)
    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=httpx2.MockTransport(route5.handle),
            max_attempts=1,
        )
    )
    try:
        yield route5
    finally:
        await reset_record_lookup()


@contextmanager
def definitions_on_record(definitions: Mapping[str, RecordedDefinition]) -> Iterator[None]:
    """Put `definitions`, by spec_id, on record inside the block
    (`harness.plan.state.plan_slots.recorded_identity`), each looked up before what the
    conversation recorded, as `harness.studio` puts a Studio conversation's
    record in `current_recorded_identity`."""
    outer = current_recorded_identity.get()

    def lookup(spec_id: str) -> RecordedDefinition | None:
        found = definitions.get(spec_id)
        if found is None and outer is not None:
            return outer(spec_id)
        return found

    token = current_recorded_identity.set(lookup)
    try:
        yield
    finally:
        current_recorded_identity.reset(token)


def _counted_on_grant_equivalents() -> dict[str, Any]:
    """`_GROSS`'s part counted in grant equivalents, the user's choice on the card,
    under the spec_id `_GRANT_EQUIVALENT`."""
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
    """`_left_on_net`'s part with net disbursements chosen on the card: the spec_id
    `_NET`, as spec_ids are canonical over the identity, its basis the user's."""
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
    """data-mcp's `resolve_definition` and dfo-apis' route 5 over the DAC1 part, by the
    basis an edit counts: gross as `_GROSS`, grant equivalents as
    `_counted_on_grant_equivalents`, net as `_counted_net`. A call posting no options
    describes the pin it names as it stands; one posting options, and route 5's options
    edit (`compile`), answer the part on the basis posted, recorded in `posted`. Every
    other tool is unreachable."""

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
    """A `harness.graph.interfaces.PlannerModel` whose revision runs the served planner's `revise`
    over `surface` and records its arguments in `revisions` and the plan admission
    recorded in `admitted`, before translation answers."""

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
    """The turn's search reading of `block`, as `search` stores it."""
    return SearchReading.from_part(
        {
            "variable": "US total ODA",
            "status": "definite",
            "spec_id": block["spec_id"],
            "scope": block["resolved"]["scope_choices"],
            "asked_roles": ["donor"],
        }
    ).model_dump(mode="json")


async def _aligned_plan(decision: DecisionFactory) -> tuple[_FakeToolContext, Plan]:
    """The session of a turn that searched the gross and the net total and proposed
    the comparison, and the plan it holds."""
    ctx = _FakeToolContext()
    plan = await _gross_compared_with_net_average(ctx, decision)
    ctx.state[ORCHESTRATOR_SEARCHES_KEY] = [_searched(_GROSS), _searched(_left_on_net())]
    return ctx, plan


def _basis_row(plan: Plan, requirement_id: str) -> Decision:
    """The measure-basis decision `requirement_id` cites."""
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
    """Switch `row` of `plan` on the card to `option_id`, as the switch node does.
    Returns the planner the revision ran through and the route 5 it posted to."""
    surface = _Resubmits()
    planner = _RevisingPlanner(cast(ToolSurface, surface))
    # The revision's translation has no Search to discover through, so the switch
    # ends refused; what admission recorded is what these tests read.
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


@pytest.mark.parametrize("row", ["first", "second"], ids=["users-row", "aligned-row"])
async def test_a_switch_moves_only_the_requirements_its_row_is_for(
    decision: DecisionFactory, row: str
) -> None:
    """The total pins the gross source as the user's own, and the average was moved
    onto the same spec_id by alignment, each with its own basis row. A switch of
    either row to grant equivalents posts one resubmit and re-pins the requirement
    that row is for alone."""
    ctx, plan = await _aligned_plan(decision)

    planner, route5 = await _switch(
        ctx, plan, _basis_row(plan, row), "measure_basis:grant_equivalent"
    )

    assert route5.edits == [
        {"base": _GROSS["spec_id"], "options": ["measure_basis:grant_equivalent"]}
    ]
    (revision,) = planner.revisions
    assert [r["id"] for r in revision["evidence_requirements"]] == [row]
    assert [r["source_spec_id"] for r in revision["evidence_requirements"]] == [_GRANT_EQUIVALENT]


async def test_a_switch_of_the_aligned_row_makes_the_input_the_users_own(
    decision: DecisionFactory,
) -> None:
    """The user switches the average's basis, which alignment moved to gross, to grant
    equivalents. The average becomes the user's own pin on grant equivalents, its
    basis row the user's, and the comparison keeps the contrast the user chose: the
    total stays on its gross pin under its own row."""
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
    """The user switches the average's basis, which alignment moved to gross, back to
    the net basis its own pin counts. The user's pick states net for the average, so
    alignment does not move it again: the average pins its own net source, its basis
    row the user's, and the comparison keeps the contrast the user chose."""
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


@dataclass(frozen=True)
class _Recorded:
    """A definition a search in the conversation recorded
    (`harness.plan.state.plan_slots.RecordedDefinition`)."""

    identity: Mapping[str, Any]
    groups: tuple[ResolvedGroup, ...] = ()


async def test_a_switch_of_the_aligned_row_holds_when_another_input_pins_its_stated_source(
    decision: DecisionFactory,
) -> None:
    """The plan also reads the net average on its own, pinning the net source the
    average states directly, and both sources' identities are on record over 2023.
    The average's moved row still fixes the net pin the average states, and a switch
    of that row posts from the net reading and re-pins the average alone."""
    ctx = _FakeToolContext()
    PIN_SOURCES_SLOT.write(
        ctx.state,
        {
            _GROSS["spec_id"]: PinSource(block=_GROSS, settled=True),
            _NET: PinSource(block=_left_on_net(), settled=True),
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

    window = period_window(Period(start=2023, end=2023))
    with definitions_on_record(
        {
            spec_id: _Recorded({"requested_window": window, "spec_id": spec_id})
            for spec_id in (_GROSS["spec_id"], _NET)
        }
    ):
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
    """dfo-apis' route 5 options edit (`compile`) onto a provider scope, each posted
    axis explicit, and data-mcp's `resolve_definition` over the datasets `state` holds:
    a call posting no options describes the dataset it names as `state` holds it, and
    one posting options answers as the edit does. An edit of US health aid, which
    Search counts gross, onto a provider scope stores `_HEALTH_INCLUSIVE`; an edit of
    the US total or a compile of it onto a provider scope stores
    `_TOTAL_GROSS_INCLUSIVE`, counted gross. An edit posting no provider scope is
    refused, as is every other tool."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        self.definitions: dict[str, dict[str, Any]] = {}

    def compile(self, base: str, options: tuple[str, ...]) -> dict[str, Any] | None:
        provider = [o for o in options if option_axis(o) == "provider"]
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
    """A copy of the block of `spec_id` `state` holds, `None` where it holds none."""
    source = held_sources(state).get(spec_id)
    block = source.spec_block(spec_id) if source is not None else None
    return json.loads(json.dumps(block)) if isinstance(block, Mapping) else None


def _us_dataset(requirement_id: str, measure: str, pin: str) -> DatasetRequirement:
    """`measure` of the United States over 2015-2024, pinning `pin`."""
    return DatasetRequirement(
        id=requirement_id,
        decision_ids=["measure"],
        measure=measure,
        entities=[Entity(name="United States", role="donor")],
        period=Period(start=2015, end=2024),
        source_spec_id=pin,
    )


async def _bilateral_share(ctx: _FakeToolContext, decision: DecisionFactory) -> Plan:
    """Propose US health aid, which the user asked for bilateral, as a share of the
    US total, which Search counts in grant equivalents with imputed multilateral
    flows, and return the plan. Alignment compiles the total on gross and
    bilateral in one resubmit (`TOTAL_GROSS_BILATERAL`). The turn's searches are
    the two shown sources."""
    health = provider_block(HEALTH, narrow=True, active="provider:bilateral", provenance="explicit")
    total = provider_block(
        TOTAL, narrow=False, active="provider:inclusive", basis="measure_basis:grant_equivalent"
    )
    _show_blocks(ctx, health, total)
    question = "What share of US bilateral aid goes to health?"
    ctx.state[ASKS_STATE_KEY] = [question]
    result = await call_planner_tool(
        planner_tools(surface=cast(ToolSurface, ProviderCompiles()))[PROPOSE_PLAN],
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
    """The provider decision `requirement_id` cites."""
    (row,) = [
        d
        for d in plan.decisions
        if d.slot in plan.requirement(requirement_id).decision_ids
        and d.scope is not None
        and d.scope.axis == "provider"
    ]
    return row


async def _switch_provider(
    ctx: _FakeToolContext, plan: Plan, row: Decision, surface: _ProviderResubmits
) -> _RevisingPlanner:
    """Switch `row` of `plan` on the card to imputed multilateral flows, Search and
    route 5 answering through `surface`. Returns the planner the revision ran through."""
    planner = _RevisingPlanner(cast(ToolSurface, surface))
    async with _serving(surface.compile, surface, ctx.state):
        with suppress(SwitchFailedError):
            await switch_module._switched_plan(
                node_ctx(state=ctx.state),
                plan,
                choice_id=choice_id(plan, row),
                option_id="provider:inclusive",
                planner=cast(Any, planner),
                surface=cast(ToolSurface, surface),
            )
    return planner


async def test_a_switch_of_one_axis_a_compile_moved_leaves_the_other_the_planners(
    decision: DecisionFactory,
) -> None:
    """The user switches the total's provider row, which alignment moved to
    bilateral, back to imputed multilateral flows: the total's provider is now the
    user's, and its basis, which the user never stated, stays the planner's."""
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
        "provider": ResolvedBy.USER,
    }


class _AcceptingPlanner:
    """A `harness.graph.interfaces.PlannerModel` whose revision records its arguments in
    `revisions` and offers the plan it was given back, so the switch completes
    and stores what it switched."""

    def __init__(self) -> None:
        self.revisions: list[dict[str, Any]] = []

    async def revise(self, **kwargs: Any) -> dict[str, Any]:
        self.revisions.append(kwargs)
        return {"plan": kwargs["prior_plan"], "summary": "revised"}


async def _pinning_the_compile(
    ctx: _FakeToolContext, decision: DecisionFactory, *measures: str
) -> Plan:
    """`_bilateral_share` amended with health's share of each of `measures`, a
    requirement `bilateral<i>` pinning `TOTAL_GROSS_BILATERAL`, the compile
    alignment made for the share's total, which the planner was never shown.
    Returns the plan on record."""
    plan = await _bilateral_share(ctx, decision)
    ids = [f"bilateral{index}" if index else "bilateral" for index in range(len(measures))]
    amended = await call_planner_tool(
        planner_tools(surface=cast(ToolSurface, ProviderCompiles()))[PROPOSE_PLAN],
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
    """Two requirements pin the compile directly, and the switch re-pins both and
    stores one reading of the switched dataset. Worded alike, it is stored under
    their words. Worded apart, the switch is refused before any resubmit: one
    reading would name one of them wrongly."""
    ctx = _FakeToolContext()
    plan = await _pinning_the_compile(ctx, decision, *measures)
    surface = _ProviderResubmits(ctx.state)
    planner = _AcceptingPlanner()

    async with _serving(surface.compile, surface, ctx.state) as route5:
        switching = switch_module._switched_plan(
            node_ctx(state=ctx.state),
            plan,
            choice_id=choice_id(plan, _provider_row(plan, "bilateral")),
            option_id="provider:inclusive",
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
    """An amendment adds health's share of the gross bilateral total, pinning the compile
    alignment made for the share's total, which the planner was never shown. The card
    lists that requirement's provider row, read from the compile's block, with
    health's. A switch of the row posts the compile's scope, whether or not the total
    it was compiled from has a stored reading, and health's from the block it was
    shown with when it has none, re-pins each requirement onto its own
    resubmit, and holds the switched compile under the words and parties of the
    requirement pinning it, with none of the total's provenance."""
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
            option_id="provider:inclusive",
            planner=cast(Any, planner),
            surface=cast(ToolSurface, surface),
        )

    assert sorted(route5.edits, key=lambda edit: edit["base"]) == [
        {"base": HEALTH, "options": ["provider:inclusive"]},
        {"base": TOTAL_GROSS_BILATERAL, "options": ["provider:inclusive"]},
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
    """dfo-apis' route 5 options edit (`compile`) and data-mcp's `resolve_definition`
    over `blocks`, the blocks of the datasets Search found, and the datasets the
    session holds.

    An edit of one of `blocks`, or of a dataset an earlier edit stored, onto scope
    options answers the found block counted on every option posted so far, each
    active and explicit, under the id route 5 stores that edit under (`minted_id`). A
    `resolve_definition` call posting options answers the same, and one posting none
    describes the dataset it names as `state` holds it. Each edit and compile is
    recorded in `calls` as the base it was posted from and the options it posts. With
    `searched`, its `search` answers that part."""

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
        spec_id = minted_id({"base": origin, "options": sorted(counted.values())})
        self._made[spec_id] = (origin, counted)
        block = json.loads(json.dumps(self.blocks[origin]))
        block["spec_id"] = spec_id
        for choice in block["resolved"]["scope_choices"]["choices"]:
            if choice["axis"] in counted:
                choice["active"], choice["provenance"] = counted[choice["axis"]], "explicit"
        return block

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, Any], on_progress: Any = None
    ) -> ToolCallResult:
        del on_progress
        if op == "search" and self.searched is not None:
            envelope = {"parts": [json.loads(json.dumps(self.searched))]}
            return ToolCallResult(is_error=False, meta={SEARCH_ENVELOPE_META_KEY: envelope})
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


@dataclass(frozen=True)
class _ClosedShare:
    """A share over one year whose inputs Search found over another window, and
    the session that proposed it: `aligned` is the input admission compiled, through
    `surface`, from the base identity Search gave."""

    ctx: _FakeToolContext
    surface: _Resolves | WholeCompiles
    recorded: dict[str, _Recorded]
    period: Period
    aligned: str
    requirements: tuple[EvidenceRequirement, ...]
    question: str


def _over_latest(*blocks: dict[str, Any]) -> dict[str, _Recorded]:
    """Set each of `blocks`' base identity over the latest year, as Search answers a
    question naming none, and return each base identity as the search recorded it."""
    for block in blocks:
        block["resolved"]["scope_choices"]["base"]["identity"]["requested_window"] = {
            "kind": "latest"
        }
    return {
        block["spec_id"]: _Recorded(block["resolved"]["scope_choices"]["base"]["identity"])
        for block in blocks
    }


def _closed_share(kind: str) -> _ClosedShare:
    """The closed share `kind` names. `provider-and-basis`: US bilateral health aid
    over the US total, inclusive and in grant equivalents, both over the latest year
    and read over 2024; alignment compiles the total gross and bilateral in one
    resubmit. `basis`: US health aid counted gross over the total in grant
    equivalents, compiled gross. `searched-total`: `basis` with the total pinned to
    nothing, which `propose_plan` searches for
    (`harness.agents.planner.reads.source_reads.pin_by_search`) and
    Search answers with the total. `whole`: US health aid Search found over 2023, read
    over 2022, as a share of its whole over every donor, compiled from it
    (`harness.agents.planner.reads.source_reads.compile_whole`)."""
    ctx = _FakeToolContext()
    if kind == "whole":
        part = us_2023_block("health")
        _show_blocks(ctx, part)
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
            recorded={part["spec_id"]: _Recorded(part["definition"]["identity"])},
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
            HEALTH, narrow=True, active="provider:bilateral", provenance="explicit"
        )
        total = provider_block(
            TOTAL, narrow=False, active="provider:inclusive", basis="measure_basis:grant_equivalent"
        )
    recorded = _over_latest(health, total)
    searched = kind == "searched-total"
    _show_blocks(ctx, *((health,) if searched else (health, total)))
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
        recorded=recorded,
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
    """Health's share of `denominator`."""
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
    """Propose `share`'s requirements, as an amendment of `amends` when given, with
    its searches' definitions on record, and return the plan admission recorded."""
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
    with definitions_on_record(share.recorded):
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
    """Each dataset requirement of `plan` with its pin."""
    return {
        r.id: r.source_spec_id
        for r in plan.evidence_requirements
        if isinstance(r, DatasetRequirement)
    }


@pytest.mark.parametrize("kind", ["provider-and-basis", "basis", "whole"])
async def test_an_aligned_input_keeps_the_requirements_period_when_the_search_was_over_another(
    decision: DecisionFactory, kind: str
) -> None:
    """Search found both inputs of a share over another window than the one the
    share reads. Alignment compiles one input with one route 5 edit of the pin Search
    gave, which keeps Search's window; the compile is held in the session and in no
    search record. Every dataset the admitted plan pins is moved to the dataset
    route 5 stores for the edit setting its window to the share's period
    (`harness.agents.planner.submit.chain._window_pins`): the compiled input's copy
    is the compile's stored definition, its bindings kept, over that period, and
    holds the describe of the copy."""
    share = _closed_share(kind)

    plan = await _propose(share, decision)

    assert set(ALIGNMENTS_SLOT.read(share.ctx.state)) == {share.aligned}
    assert len(share.surface.calls) == 1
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
    """data-mcp's `resolve_definition` describing a dataset `ctx` holds as it stands
    (`_held_block`), recording each tool it is asked in `tools`. Every other call is
    refused."""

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
    """`share`, the `basis` share, proposed and amended with health's share of a
    requirement `direct` pinning the total's compile, which the planner was never
    shown, or, with `shown`, was shown from a search of its own with no warning, its
    part and the definition route 6 stores for it. Returns the plan on record."""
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
    with definitions_on_record(share.recorded):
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
    """Admission moves each input of a share over 2024 to a copy over that year:
    the total compiled gross from the total Search found, the health aid Search
    found, the whole compiled from that health aid, a requirement pinning the
    total's compile directly, and the total compiled from the one `propose_plan`
    searched for itself. Where the search part a pin was made from dropped the
    roles it was asked (`role_text_not_recognised`), admission leaves the pin
    unwindowed, and discovery does not honour it and searches, but for the whole,
    which is never searched and is referred back. A part that only
    dropped the question's years (`time_text_not_parsed`) blocks no pin retrieved
    over the requirement's period: a copy over it, or health's own identity when
    that is already over 2024 (`covered`), is honoured with no search, as a
    clean part's is.

    Each pin is judged by what was recorded when it was made: a compile by the
    part it was compiled from then, and every pin by the verdict admission
    recorded with the plan, so a warning a part gains after admission blocks
    nothing the translator reads. A dataset shown from a clean search of its
    own is honoured though a compile from a warned part shares its spec_id
    (`shown-compile`)."""
    share = _closed_share("basis" if kind in {"covered", "shown-compile"} else kind)
    if kind == "covered":
        identity = {
            **share.recorded[HEALTH].identity,
            "requested_window": period_window(share.period),
        }
        share = replace(share, recorded={**share.recorded, HEALTH: _Recorded(identity)})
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
            searched["warnings"] = [{"code": code} for code in warnings]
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

    with definitions_on_record(share.recorded):
        found = await build_discover_source(surface=cast(ToolSurface, surface))(
            requirement_id=requirement_id, state=share.ctx.state
        )

    if not role or record == "clean" or admitted_clean:
        # A copy is the dataset route 5 stored over the period, read from its
        # describe with no call; a pin already over it is described through Search.
        assert surface.tools == ([] if copied else ["resolve_definition"])
        assert found["status"] == "definite", found
    elif kind == "whole":
        # A whole is never searched, since its compile is its only source.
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
    """The share's total is compiled gross from the total Search found and moved to a
    copy over 2024, and the session holds the compiles and the plan as a build that
    recorded no compile's warnings and no verdict stored them. The compiles load, and discovery judges the
    compile by the part its origin was shown from: from a clean part the copy is
    honoured with no search, and from one that dropped the roles asked it searches."""
    share = _closed_share("basis")
    plan = await _propose(share, decision)
    assert _dataset_pins(plan)["total"] in WINDOWED_PINS_SLOT.read(share.ctx.state)
    del share.ctx.state[ALIGNED_PIN_WARNINGS_STATE_KEY]
    del share.ctx.state[PIN_VERDICTS_STATE_KEY]
    shown = PIN_SOURCES_SLOT.read(share.ctx.state)
    shown[TOTAL] = shown[TOTAL].model_copy(update={"warnings": warnings})
    PIN_SOURCES_SLOT.write(share.ctx.state, shown)
    surface = _ResolvesCopies(share.ctx)

    with definitions_on_record(share.recorded):
        found = await build_discover_source(surface=cast(ToolSurface, surface))(
            requirement_id="total", state=share.ctx.state
        )

    if honoured:
        # The copy is the dataset route 5 stored over 2024, read from its describe.
        assert surface.tools == []
        assert found["status"] == "definite", found
    else:
        assert "search" in surface.tools
        assert found.get("status") != "definite", found


@pytest.mark.parametrize("warnings", [(), ("role_text_not_recognised",)], ids=["clean", "role"])
@pytest.mark.parametrize(
    ("kind", "requirement_id", "stated", "row", "option_id"),
    [
        ("provider-and-basis", "health", HEALTH, "provider", "provider:inclusive"),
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
    """The user switches the provider row of the 2024 share's health input, a
    dataset Search found, or the basis row of its total, compiled gross from the
    total Search found. The switched dataset is the one the card shows the user
    picked, so the revision admits it over a copy over 2024 for discovery to
    honour, whatever warning the search part of the dataset it replaces
    carried."""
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

    # The revision's translation has no Search to discover through, so the
    # switch ends refused; what admission recorded is what this test reads.
    async with _serving(surface.compile, surface, share.ctx.state):
        with definitions_on_record(share.recorded), suppress(SwitchFailedError):
            await switch_module._switched_plan(
                node_ctx(state=share.ctx.state),
                plan,
                choice_id=choice_id(
                    plan,
                    _provider_row(plan, requirement_id)
                    if row == "provider"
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


@pytest.mark.parametrize("identity", ["bad", ["bad"]], ids=["string", "list"])
async def test_a_shown_block_with_a_malformed_identity_is_admitted_unwindowed(
    decision: DecisionFactory, identity: Any
) -> None:
    """Health's shown block carries an identity that is no mapping, and no search
    recorded one. Admission puts nothing on record for the pin and admits the plan
    with health pinned as stated."""
    share = _closed_share("basis")
    shown = PIN_SOURCES_SLOT.read(share.ctx.state)
    block = json.loads(json.dumps(shown[HEALTH].block))
    block["definition"] = {"identity": identity}
    shown[HEALTH] = shown[HEALTH].model_copy(update={"block": block})
    PIN_SOURCES_SLOT.write(share.ctx.state, shown)
    share = replace(share, recorded={TOTAL: share.recorded[TOTAL]})

    plan = await _propose(share, decision)

    assert _dataset_pins(plan)["health"] == HEALTH


async def test_a_restated_closed_share_keeps_its_compile_and_its_copies(
    decision: DecisionFactory,
) -> None:
    """The planner restates the share the first proposal admitted, pinning the
    datasets it was shown. The plan as the planner states it reads those pins;
    admission takes the same compile with no second resubmit, pins the same copies
    over 2024, and records the same copies and alignment."""
    share = _closed_share("provider-and-basis")
    first = await _propose(share, decision)
    copies = WINDOWED_PINS_SLOT.read(share.ctx.state)
    aligned = ALIGNMENTS_SLOT.read(share.ctx.state)
    assert _dataset_pins(first)["total"] in copies

    stated = statement(
        first,
        to_origin={copy.spec_id: copy.windowed_from for copy in copies.values()},
        alignments=aligned,
    )
    again = await _propose(share, decision, amends=first)

    assert _dataset_pins(stated) == {"health": HEALTH, "total": TOTAL}
    assert len(share.surface.calls) == 1
    assert again.version > first.version
    assert _dataset_pins(again) == _dataset_pins(first)
    assert WINDOWED_PINS_SLOT.read(share.ctx.state) == copies
    assert ALIGNMENTS_SLOT.read(share.ctx.state) == aligned


async def test_a_switch_on_a_closed_share_moves_both_inputs_to_copies_over_its_period(
    decision: DecisionFactory,
) -> None:
    """The user switches health's provider row of the 2024 share to imputed
    multilateral flows. The switch resubmits health from the dataset Search found
    over the latest year with a route 5 options edit, and the revision compiles the
    total gross again from the total Search found, so neither has a search record.
    Both requirements the revision admits read route 5's copies over 2024."""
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
        with definitions_on_record(share.recorded), suppress(SwitchFailedError):
            await switch_module._switched_plan(
                node_ctx(state=share.ctx.state),
                plan,
                choice_id=choice_id(plan, _provider_row(plan, "health")),
                option_id="provider:inclusive",
                planner=cast(Any, planner),
                surface=cast(ToolSurface, surface),
            )

    switched, recompiled = surface.calls[1:]
    assert (switched["base"], recompiled["base"]) == (HEALTH, TOTAL)
    assert switched["options"] == ["provider:inclusive"]
    (admitted,) = planner.admitted
    copies = WINDOWED_PINS_SLOT.read(share.ctx.state)
    pins = _dataset_pins(admitted)
    window = dataset_window(period_window(share.period))
    assert {
        rid: copies[pin].identity.get("window") if pin in copies else None
        for rid, pin in pins.items()
    } == dict.fromkeys(pins, window)


# Dev Search's answers for the share of Kenya's ODA that goes to health, by name:
# the CRS health part counted gross, the DAC2a total counted net, both over the
# latest year, and the total compiled gross (the fixture's `comment` key says where
# the data came from).
_KENYA = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "graph" / "share_kenya_health_2024.json").read_text()
)

# The plan for that question as `propose_plan` receives it: health aid summed over
# providers as a share of the net total, both over 2024.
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
    """data-mcp's `resolve_definition` answering the compile of `_KENYA`'s total
    counted gross (route 5's `{base, options}`) with the route 4 part describing the
    compile dev Search gave, its stored definition held in `definitions`
    (`compiled_answer`), recording each call's arguments in `calls`. Every other call
    is refused."""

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
    """Dev Search found Kenya's health aid counted gross and its ODA total counted
    net, both over the latest year, and the planner proposed health's share of the
    total over 2024. Admission compiles the total gross with one route 5 edit, and
    Search's compile keeps the latest-year window. The admitted plan pins the dataset
    route 5 stores for the edit setting the compile's window to 2024, and no dataset
    it pins is refused by the compiler for a window short of the year."""
    blocks = {name: _KENYA[name]["spec"] for name in ("health", "total")}
    ctx = _FakeToolContext()
    ctx.state[ASKS_STATE_KEY] = ["Share of ODA received by Kenya that goes to health"]
    ctx.state[ASK_BREAKDOWNS_STATE_KEY] = [
        AskBreakdown(ask=0, over=("donor",)).model_dump(mode="json")
    ]
    _show_blocks(ctx, *blocks.values())
    recorded = {
        block["spec_id"]: _Recorded(
            block["definition"]["identity"], source_from_spec_block(block).groups
        )
        for block in blocks.values()
    }
    surface = _KenyaCompiles()
    propose = functools.partial(
        call_planner_tool, planner_tools(surface=cast(ToolSurface, surface))[PROPOSE_PLAN]
    )

    with definitions_on_record(recorded):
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
    identities = {
        **{block["spec_id"]: block["definition"]["identity"] for block in blocks.values()},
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
