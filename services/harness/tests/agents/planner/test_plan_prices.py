"""A plan's retrieval of a part in the unit the conversation decided for it.

A trend fetch of US total ODA in current US dollars decides the part
`default` in constant 2024 US dollars (`harness.turn.price_gate.serve_part`). A
plan over the same part, proposed through `propose_plan` and translated over
data-mcp's `search` and `resolve_definition`, retrieves the part in that unit
(`harness.turn.price_gate.price_plan_reads`): its `get_data` step fetches the
series the fetch read, over the plan's years. An operation pairing a decided
part with an undecided one reads both in the decided unit. A unit the plan
states keeps the plan's retrieval in it, and a part decided as searched, or
not decided and not paired, is retrieved as searched.
"""

from __future__ import annotations

import asyncio
import copy
import itertools
import json
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.server import mcp as data_mcp
from harness.agents.host.surface import child_executor
from harness.agents.planner.draft.lower import lower
from harness.agents.planner.draft.model import Draft, DraftError, Readings
from harness.agents.planner.prompt.refusals import translation_problems
from harness.agents.planner.run import on_record
from harness.agents.planner.submit.chain import Proposal
from harness.agents.planner.submit.pins import statement
from harness.agents.planner.translate import core
from harness.agents.planner.translate import core as core_module
from harness.agents.planner.translate.asked_prices import prices_not_as_asked, share_prices
from harness.agents.planner.translate.repairs import unit_not_served
from harness.agents.planner.translate.tool import build_translate
from harness.cards.plan_card.display import card_rows, card_title, shown_asks
from harness.cards.plan_card.sentence_tables import decline_reason
from harness.cards.plan_card.steps import step_rows
from harness.cards.records.chips import basis_line
from harness.cards.records.plan import RecordedIdentity
from harness.cards.units.price_decisions import (
    PRICES_BEFORE_DECISIONS,
    Part,
    decided,
    part_key,
)
from harness.cards.units.series import Served, resolve_series
from harness.graph.nodes.plan_done import record_plan
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.compilation.issues import CompileIssue, CompileIssueCode, CompileResult
from harness.pipeline.surface.context import current_earlier_words, current_user_message
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSchema
from harness.pipeline.translation.discovery.deadline import NoTimeLeftError
from harness.pipeline.translation.discovery.pins import PartFault, resolved_spec
from harness.pipeline.translation.mechanical import COMPILE_FAILURES_STATE_KEY, _failure_fingerprint
from harness.plan.model.asks import ServedYears
from harness.plan.model.decisions import ResolvedBy
from harness.plan.model.plan import Plan, authored
from harness.plan.model.requirements import (
    AggregateRequirement,
    AskAnswer,
    ComparisonRequirement,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    GrowthRequirement,
    JoinRequirement,
    QuotientRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
    Unit,
    UnsupportedOperation,
)
from harness.plan.search.answer import ANSWER_ENTRY_KEY, source_of_answer, spec_block_view
from harness.plan.search.dataset_definition import NO_HELD_CURRENCIES
from harness.plan.search.envelope import source_from_spec_block
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    ASKS_ACROSS_YEARS_SLOT,
    ASKS_SLOT,
    EDITED_PRICES_SLOT,
    NO_SHARED_UNIT_REASON,
    PIN_SOURCES_SLOT,
    PRICES_MOVED_SLOT,
    SCOPE_UNREAD_BLOCK_KEY,
    UNIT_REFUSED_REASON,
    UNITS_APART_REASON,
    WINDOWED_PINS_SLOT,
    PinSource,
    current_recorded_identity,
    windowed_origins,
)
from harness.plan.terms.operations import RetrieveOperation, Translation
from harness.plan.terms.records import GroupBy, GrowthChange, Period, Reduction
from harness.plan.terms.workflow import LeftOutNode
from harness.tools.call import OrchestratorCall
from harness.turn import price_gate
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.writes import keep_turn_records
from harness.turn.price_gate import (
    PRICE_SERIES_KEY,
    PartRead,
    PartUnit,
    UnitNotServed,
    Unread,
    _PlanRead,
    _series_source,
    _Why,
    hold_edited_unit,
    lacked_prices,
    moved_prices,
    moved_source,
    plan_money,
    prices_asked,
    serve_part,
)
from harness.turn.slots.keys import (
    ORCHESTRATOR_PLAN_RECORDS_KEY,
    ORCHESTRATOR_PRICE_DECISIONS_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPECS_KEY,
)
from harness.turn.slots.units import (
    PartMoney,
    ShownMoney,
    definitions_on_record,
    items_money,
    keep_price_decision,
    keep_shown_defaults,
    last_money,
    money_items,
    own_block,
    price_decision,
    price_decision_order,
    resolve_part,
    show_money,
    with_money,
)
from harness.wire.units import UnitChoice, UnitPrices
from pydantic import TypeAdapter
from testkit import identity_v2
from testkit.harness.data_mcp_definitions import StubDataset, price_edit, serving_apis

from ...support.agents.planner_agent import _FakeToolContext
from ...support.agents.planner_tools import (
    PROPOSE_PLAN,
    PlannerTool,
    call_planner_tool,
    planner_tools,
)
from ...support.agents.route5_wholes import minted_id
from ...support.pipeline.converted_blocks import converted_block
from ...support.tools import orchestrator_tools
from ...support.tools.orchestrator_tools import (
    _CONSTANT_2024,
    _TREND,
    _US_TOTAL_ID,
    US_TOTAL_DEFINITION,
    US_TOTAL_SENTENCE,
    _next_turn,
    _searched_parts,
    _unit_ref,
    _unit_requests,
    _UnitSearch,
    fetch_edit,
    in_unit,
    oda_dataset,
    over_window,
    search_answer,
    stored_copies,
)

_REQUIREMENT: TypeAdapter[EvidenceRequirement] = TypeAdapter(EvidenceRequirement)
_CURRENT = Unit(currency="USD", prices="current")
_CURRENT_CHOICE = UnitChoice.model_validate({"currency": "USD", "prices": "current"})
_ONE_YEAR = {"window": {"kind": "range", "start_year": 2022, "end_year": 2022}}
_TREND_YEARS = Period(start=2010, end=2022)
_LATER = Period(start=2015, end=2022)
# The years Search found US total ODA over.
_FOUND_YEARS = Period(start=2010, end=2023)


def _provider(dataset: StubDataset) -> str:
    """The provider node the part of `dataset` names."""
    (provider,) = [name["node"] for name in dataset.part["names"] if name["kind"] == "provider"]
    return provider


def _unit_named(dataset: StubDataset) -> str:
    """The unit node the part of `dataset` names."""
    (unit,) = [name["node"] for name in dataset.part["names"] if name["kind"] == "unit"]
    return unit


# The source name dfo-apis' part of an OECD DAC1 dataset states.
_DAC1_SOURCE = {
    "kind": "source",
    "label": "OECD DAC1",
    "node": "provenance/OECDDAC1",
    "origin": "provider_reported",
}


def _sourced(dataset: StubDataset) -> StubDataset:
    """`dataset`, its part naming its source, OECD DAC1, as dfo-apis' parts do."""
    return replace(dataset, part={**dataset.part, "names": [*dataset.part["names"], _DAC1_SOURCE]})


def _total(donor: str) -> StubDataset:
    """The `/v2` dataset of `donor`'s total ODA, a country code: net disbursements of
    official development assistance, 2010 to 2023, in current US dollars, US total ODA
    for `USA` and another part, never fetched, for any other donor."""
    if donor == "USA":
        return _sourced(oda_dataset(_US_TOTAL_ID, US_TOTAL_DEFINITION))
    definition = {**US_TOTAL_DEFINITION, "roles": {"provider": [f"country/{donor}"]}}
    return _sourced(
        oda_dataset(
            minted_id(definition),
            definition,
            sentence=US_TOTAL_SENTENCE.replace("USA", donor),
            provider=f"country/{donor}",
        )
    )


def _restated(
    dataset: StubDataset, dataset_id: str, definition: Mapping[str, Any], **part: Any
) -> StubDataset:
    """The dataset `dataset_id` whose definition is `definition`, described as `dataset`
    is, but in `unit_ref` or over `years` where `part` names them (`oda_dataset`)."""
    coverage = dataset.part["coverage"]
    return _sourced(
        oda_dataset(
            dataset_id,
            definition,
            sentence=str(dataset.part["sentence"]),
            unit_ref=part.get("unit_ref", _unit_named(dataset)),
            provider=_provider(dataset),
            years=part.get("years", (coverage["from"], coverage["to"])),
        )
    )


def _in_unit(dataset: StubDataset, unit: UnitChoice) -> StubDataset:
    """The dataset route 5 stores for `dataset` read in `unit` (`in_unit`): its series in
    that unit."""
    stated = unit.model_dump(mode="json", exclude_none=True)
    dataset_id, definition = in_unit(dataset.definition, stated)
    return _restated(dataset, dataset_id, definition, unit_ref=_unit_ref(stated))


def _other_window(dataset: StubDataset, period: Period) -> StubDataset:
    """The dataset route 5 stores for `dataset` over `period` (`over_window`): another
    id."""
    years = (period.start, period.end)
    dataset_id, definition = over_window(dataset.definition, years)
    return _restated(dataset, dataset_id, definition, years=years)


def _without_price_bases(dataset: StubDataset) -> StubDataset:
    """`dataset` served in its unit alone: its part lists no other unit, and route 7
    lists each of its currencies with only the price basis in force, so its prices are
    not the harness's to choose."""
    alternatives = [
        alternative
        for alternative in dataset.part["alternatives"]
        if alternative.get("axis") != "unit" or alternative.get("active")
    ]
    currencies = tuple(
        {
            key: value
            for key, value in item.items()
            if key not in ("current", "constant") or value.get("active")
        }
        for item in dataset.currencies
    )
    return replace(
        dataset, part={**dataset.part, "alternatives": alternatives}, currencies=currencies
    )


_US = _total("USA")
_UK = _total("GBR")
_FR = _total("FRA")
_DE = _total("DEU")
_DONORS = ("GBR", "FRA", "DEU")


class _Translation:
    """The surface a plan's translation reads: the real servers' tool schemas,
    `search` answered with route 4's answer holding a part for each of `found`, held
    datasets of `resolver`, and
    `resolve_definition` answered by `resolver`, data-mcp over dfo-apis' `/v2` routes,
    the one the conversation's fetches read (`_UnitSearch`). An edit setting a unit on
    a dataset of `refused_donor` when set, storing a definition over `refused_window`
    when set, is refused with `refusal`, or raises `raises`. An answer to a call that
    sets no unit describing a dataset of a donor `currencies` names is served in that
    currency; an answer to a call setting a unit states no scope alternatives with
    `unscoped`, and is no `definite` part with `undefinite`."""

    def __init__(
        self, schemas: list[ToolSchema], found: Sequence[StubDataset], resolver: _UnitSearch
    ) -> None:
        self.schemas = schemas
        self.found = found
        self.resolver = resolver
        self.posted: list[dict[str, Any]] = []
        self.searched = 0
        self.refusal: dict[str, Any] | None = None
        self.raises: Exception | None = None
        self.refused_donor: str | None = None
        self.refused_window: dict[str, Any] | None = None
        self.unscoped = False
        self.undefinite = False
        self.currencies: dict[str, str] = {}
        self._translating = 0

    async def list_tools(self) -> list[ToolSchema]:
        return self.schemas

    def _refuses(self, definition: Mapping[str, Any]) -> bool:
        """Whether a unit edit storing `definition` is refused."""
        return (
            self._translating > 0
            and (
                self.refused_donor is None
                or f"country/{self.refused_donor}" in json.dumps(definition.get("roles"))
            )
            and (self.refused_window is None or definition.get("window") == self.refused_window)
        )

    async def call_tool(self, *, op, arguments, on_progress=None) -> ToolCallResult:
        del on_progress
        if op == "search":
            self.searched += 1
            answer = search_answer(self.resolver, *(dataset.id for dataset in self.found))
            return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: answer})
        self.posted.append(dict(arguments))
        edit_set = arguments.get("set") or {}
        unit_set = isinstance(edit_set.get("unit"), Mapping)
        stored = self.resolver.would_store(str(arguments["spec_id"]), edit_set)
        self._translating += 1
        try:
            if unit_set and self.raises is not None and self._refuses(stored):
                raise self.raises
            self.resolver.refusal, self.resolver.refuses = self.refusal, self._refuses
            answer = await self.resolver.call_tool(op=op, arguments=arguments)
        finally:
            self._translating -= 1
        if answer.is_error:
            return answer
        if self.unscoped and unit_set:
            answer = _answer_part(answer, _unscoped)
        if self.undefinite and unit_set:
            answer = _answer_part(answer, _undefinite)
        donor = next(
            (d for d in _DONORS if f"country/{d}" in json.dumps(stored.get("roles"))), None
        )
        currency = self.currencies.get(donor or "") if not unit_set else None
        if currency:
            answer = ToolCallResult(
                is_error=False,
                structured_content=_currency_of(answer.structured_content, currency),
                meta=_currency_of(answer.meta, currency),
            )
        return answer


def _answer_part(
    answer: ToolCallResult, change: Callable[[dict[str, Any]], None]
) -> ToolCallResult:
    """`answer`, a `resolve_definition` answer, with `change` made to each part it holds."""
    meta = json.loads(json.dumps(answer.meta))
    for part in (meta.get(SEARCH_ANSWER_META_KEY) or {}).get("parts") or ():
        change(part)
    return answer.model_copy(update={"meta": meta})


def _unscoped(part: dict[str, Any]) -> None:
    """`part` stating no scope alternatives."""
    part["alternatives"] = [
        alternative
        for alternative in part.get("alternatives") or ()
        if alternative.get("relation") != "scope"
    ]


def _undefinite(part: dict[str, Any]) -> None:
    """`part` not `definite`."""
    part["status"] = "candidates"


def _family(dataset: StubDataset) -> StubDataset:
    """`dataset` as a family of StatVars, its membership unsettled, stating an exact
    publisher code."""
    code = {
        "about": "code:",
        "kind": "code",
        "label": "ODA_TOTAL",
        "node": "ODA_TOTAL",
        "text": "ODA_TOTAL",
        "exact": True,
        "origin": "asked",
    }
    part = {
        **dataset.part,
        "members": {"count": 3, "exact": False},
        "names": [*dataset.part["names"], code],
    }
    return replace(dataset, part=part)


class _Conversation:
    """A conversation that searched and fetched parts, and the planner
    proposing over its session state, its translation answered by
    `translation`."""

    def __init__(
        self,
        planner: _FakeToolContext,
        planner_tools: Mapping[str, PlannerTool],
        fetch_search: _UnitSearch,
        translation: _Translation,
        tools: Mapping[str, Any],
    ) -> None:
        self.planner = planner
        self.planner_tools = planner_tools
        self.fetch_search = fetch_search
        self.translation = translation
        self.tools = tools

    @property
    def state(self) -> Any:
        return self.planner.state

    async def propose(
        self,
        requirements: Sequence[EvidenceRequirement],
        *,
        decisions: Sequence[Mapping[str, Any]] = (),
        answered: Sequence[Any] = (),
        amends_version: int | None = None,
        translated: bool = True,
    ) -> dict[str, Any]:
        """`propose_plan`'s answer to `requirements`, asserted translated
        unless `translated` is unset."""
        arguments: dict[str, Any] = {
            "evidence_requirements": [r.model_dump(mode="json") for r in requirements]
        }
        if answered:
            arguments["answered"] = list(answered)
        if amends_version is None:
            arguments |= {"question": "How has US ODA changed?", "decisions": list(decisions)}
        else:
            arguments["amends_version"] = amends_version
        # dfo-apis' route 6 serves the definition of each dataset the double stores.
        async with serving_apis(self.fetch_search.search):
            answer = await cast(
                "Awaitable[dict[str, Any]]",
                call_planner_tool(
                    self.planner_tools[PROPOSE_PLAN], tool_context=self.planner, **arguments
                ),
            )
        if translated:
            assert answer.get("translation") == {"outcome": "ok"}, answer.get("translation")
        return answer

    @property
    def plan(self) -> Plan:
        plan = load_plan(self.state)
        assert plan is not None and plan.translation is not None and plan.workflow is not None
        return plan

    def retrieved(self, requirement_id: str) -> str:
        """The spec_id the plan's `get_data` step for `requirement_id` fetches."""
        plan = self.plan
        assert plan.translation is not None and plan.workflow is not None
        (spec_id,) = [
            op.spec_id
            for op in plan.translation.operations
            if isinstance(op, RetrieveOperation) and op.requirement_id == requirement_id
        ]
        assert spec_id is not None
        assert [
            step.args["spec_id"]
            for step in plan.workflow.steps
            if step.tool.name == "get_data" and step.args["spec_id"] == spec_id
        ] == [spec_id]
        return spec_id

    def identity(self, spec_id: str) -> Mapping[str, Any]:
        """The definition of the dataset `spec_id` names, as dfo-apis stores it
        (`_UnitSearch.definition`): its `unit` and `window` among it."""
        return self.fetch_search.definition(spec_id)

    def unit_edits(self, party: str) -> list[dict[str, Any]]:
        """The units the translation's route 5 edits set on a dataset binding `party`, a
        country code, in posting order."""
        return [
            unit
            for posted in self.translation.posted
            if (unit := _unit_set(posted)) and self.binds(posted, party)
        ]

    def binds(self, posted: Mapping[str, Any], party: str) -> bool:
        """Whether `posted`, an edit's arguments, edits a dataset binding `party`."""
        roles = self.fetch_search.definition(str(posted["spec_id"])).get("roles")
        return f"country/{party}" in json.dumps(roles)

    def requirement(self, requirement_id: str) -> DatasetRequirement:
        requirement = self.plan.requirement(requirement_id)
        assert isinstance(requirement, DatasetRequirement)
        return requirement

    def stated_pin(self, requirement_id: str) -> str | None:
        """The pin `requirement_id` states as the planner reads it."""
        pin = self.requirement(requirement_id).source_spec_id
        return windowed_origins(self.state).get(pin or "", pin)


async def _conversation(
    *parts: StubDataset,
    fetches: Mapping[str, Mapping[str, Any] | None] | None = None,
    found: Sequence[StubDataset] = (),
    shown: bool = True,
    warnings: tuple[str, ...] = (),
    last: Sequence[ShownMoney] = (),
    unit: str | None = None,
) -> _Conversation:
    """The conversation, whose last money shown is `last`, after a search for `unit` answered by a part
    describing each of `parts`, `/v2` datasets, a fetch of each spec_id of `fetches` over its scope, and, with
    `shown`, every part shown to the planner from a search part warning `warnings`; its
    translation's `search` answers `found`."""
    fetch_search = _UnitSearch()
    for dataset in (*parts, *found):
        fetch_search.hold(dataset)
    tools, ctx, _ = await _searched_parts(fetch_search, *(part.id for part in parts), unit=unit)
    if last:
        ctx.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"money_shown": with_money((), last)}
    for spec_id, scope in (fetches or {}).items():
        await tools["fetch"](spec_id, ctx, edit=fetch_edit(scope) if scope is not None else None)
    planner = _FakeToolContext()
    # The planner runs on the session state the fetch wrote.
    cast("Any", planner).state = ctx.state
    if shown:
        blocks = ctx.state[ORCHESTRATOR_SPECS_KEY]
        PIN_SOURCES_SLOT.write(
            planner.state,
            {
                part.id: PinSource(
                    provenance_ref=_DAC1_SOURCE["node"],
                    block=dict(blocks[part.id]),
                    answer=dict(blocks[part.id][ANSWER_ENTRY_KEY]),
                    definition=dict(part.definition),
                    settled=True,
                    warnings=warnings,
                )
                for part in parts
            },
        )
    schemas = await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()
    translation = _Translation(schemas, found, fetch_search)
    translate = build_translate(surface=translation)
    return _Conversation(
        planner,
        planner_tools(translate=translate, surface=translation),
        fetch_search,
        translation,
        tools,
    )


def _dataset(
    *,
    period: Period = _TREND_YEARS,
    unit: Unit | None = None,
    pin: str | None = _US_TOTAL_ID,
    requirement_id: str = "us_oda",
    measure: str = "US total ODA",
    decision_ids: tuple[str, ...] = (),
    donor: str = "USA",
) -> DatasetRequirement:
    return DatasetRequirement(
        id=requirement_id,
        decision_ids=decision_ids,
        measure=measure,
        entities=(Entity(name=donor, role="donor"),),
        period=period,
        unit=unit,
        source_spec_id=pin,
    )


def _totals(
    reduction: Reduction = Reduction.SUM,
    *,
    input_id: str = "us_oda",
    requirement_id: str = "totals",
) -> AggregateRequirement:
    return AggregateRequirement(
        id=requirement_id, input_id=input_id, reduction=reduction, group_by=(GroupBy.PERIOD,)
    )


def _sum(requirement_id: str, left: str, right: str) -> SumOfRequirement:
    return SumOfRequirement(
        id=requirement_id,
        left=RequirementSide(input_id=left),
        right=RequirementSide(input_id=right),
    )


def _uk(requirement_id: str = "uk_oda", **fields: Any) -> DatasetRequirement:
    return _dataset(
        requirement_id=requirement_id,
        measure="UK total ODA",
        pin=_UK.id,
        donor="GBR",
        **fields,
    )


def _fr(
    dataset: StubDataset = _FR, *, requirement_id: str = "fr_oda", **fields: Any
) -> DatasetRequirement:
    return _dataset(
        requirement_id=requirement_id,
        measure="France total ODA",
        pin=dataset.id,
        donor="FRA",
        **fields,
    )


def _key(dataset: StubDataset) -> str:
    """The key a decision on the part describing `dataset` is held under: its `/v2`
    part read with the definition dfo-apis stores for it (`part_key`)."""
    block = spec_block_view(dataset.part)
    return part_key(dataset.id, block=block, definition_of={dataset.id: dataset.definition}.get)


def _decide(state: Any, dataset: StubDataset, decision: dict[str, Any]) -> None:
    """Hold `decision` on the part describing `dataset`, beside any held."""
    state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = {
        **(state.get(ORCHESTRATOR_PRICE_DECISIONS_KEY) or {}),
        _key(dataset): decision,
    }


def _decision_of(state: Any, dataset: StubDataset) -> dict[str, Any] | None:
    """The decision `state` holds on the part describing `dataset`, keyed through the
    definition on record for it."""
    key = part_key(
        dataset.id,
        block=spec_block_view(dataset.part),
        definition_of=definitions_on_record(state),
    )
    return price_decision(state, key, dataset.id)


_CONSTANT_2022 = UnitChoice.model_validate(
    {"currency": "USD", "prices": "constant", "base_year": 2022}
)
_OTHER_YEARS = Period(start=2012, end=2020)


def _unit_requested(definition: Mapping[str, Any]) -> Any:
    """The unit `definition`, a dataset's as dfo-apis stores it, states."""
    return definition.get("unit")


def _unit_set(posted: Mapping[str, Any]) -> Any:
    """The unit `posted`, a route 5 edit's arguments, sets."""
    return (posted.get("set") or {}).get("unit")


def _window(period: Period) -> dict[str, Any]:
    """`period` as a `/v2` definition's window."""
    return {"kind": "range", "from": period.start, "to": period.end}


# --- a decided part ----------------------------------------------------------


@pytest.mark.parametrize(
    ("beside", "period", "amended"),
    [
        pytest.param(False, _TREND_YEARS, None, id="unit-request"),
        pytest.param(False, Period(start=2012, end=2020), None, id="other-years"),
        pytest.param(True, _TREND_YEARS, None, id="sibling"),
        pytest.param(True, Period(start=2012, end=2020), None, id="sibling-other-years"),
        pytest.param(False, _TREND_YEARS, _LATER, id="amended"),
    ],
)
async def test_a_plan_retrieves_a_trend_part_in_the_unit_its_fetch_decided(
    beside: bool, period: Period, amended: Period | None
) -> None:
    """The fetch over 2010 to 2022 decided constant 2024 US dollars through the
    part's unit edit, which lands on the part's copy in them where the search showed
    that copy beside it. The plan retrieves the series the fetch read over the plan's
    own years, and so does an amendment of its years; the plan states no unit and
    still pins the part the planner chose."""
    part = _US
    copy_2024 = _in_unit(_US, UnitChoice.model_validate(_CONSTANT_2024))
    shown = (part, copy_2024) if beside else (part,)
    conversation = await _conversation(*shown, fetches={part.id: _TREND})
    # The series the fetch read, as the turn holds it for the part.
    (fetched,) = [
        entry["spec_id"]
        for entry in conversation.state[PRICE_SERIES_KEY][part.id].values()
        if entry
    ]
    assert fetched == copy_2024.id
    answer = await conversation.propose([_dataset(period=period), _totals()])
    if amended is not None:
        await conversation.propose([_dataset(period=amended)], amends_version=answer["version"])

    retrieved = conversation.retrieved("us_oda")
    expected = {**conversation.identity(fetched), "window": _window(amended or period)}
    assert conversation.identity(retrieved) == expected
    assert conversation.requirement("us_oda").unit is None
    assert conversation.stated_pin("us_oda") == part.id


async def test_a_plan_over_the_fetched_series_window_reuses_its_block() -> None:
    """The fetch read the part over the years its block holds, 2010 to 2023,
    and kept the series' block. A plan over those years retrieves that
    series with no call to data-mcp, as a copy of the part: the plan as the
    planner states it pins the part, and an amendment carrying the
    requirement keeps the series."""
    found_years = {"window": {"kind": "range", "start_year": 2010, "end_year": 2023}}
    conversation = await _conversation(_US, fetches={_US_TOTAL_ID: found_years})
    (series,) = conversation.fetch_search.stored

    answer = await conversation.propose([_dataset(period=Period(start=2010, end=2023)), _totals()])

    assert conversation.retrieved("us_oda") == series
    assert conversation.translation.posted == []
    assert conversation.translation.searched == 0
    assert series in WINDOWED_PINS_SLOT.read(conversation.state)
    stated = statement(
        conversation.plan, to_origin=windowed_origins(conversation.state), alignments={}
    )
    assert stated.requirement("us_oda").source_spec_id == _US_TOTAL_ID  # type: ignore[union-attr]

    await conversation.propose(
        [_totals(reduction=Reduction.MEAN)], amends_version=answer["version"]
    )

    assert conversation.retrieved("us_oda") == series


async def test_a_carried_requirement_follows_a_later_user_decision() -> None:
    """The plan read the part in the fetch's default, constant 2024 US
    dollars. The user then picks constant 2022 US dollars for it, and an
    amendment carrying the requirement unchanged retrieves it in those."""
    conversation = await _conversation(_US, fetches={_US_TOTAL_ID: _TREND})
    answer = await conversation.propose([_dataset(), _totals()])
    constant_2022 = _CONSTANT_2022
    key = _key(_US)
    conversation.state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = {
        key: decided(constant_2022, source="user")
    }

    await conversation.propose(
        [_totals(reduction=Reduction.MEAN)], amends_version=answer["version"]
    )

    retrieved = conversation.identity(conversation.retrieved("us_oda"))
    assert _unit_requested(retrieved) == constant_2022.model_dump(mode="json", exclude_none=True)
    assert retrieved["window"] == _window(_TREND_YEARS)
    assert conversation.stated_pin("us_oda") == _US_TOTAL_ID


async def test_an_unpinned_requirement_reads_its_found_part_in_the_decided_unit() -> None:
    """A requirement pinning nothing is searched for, and Search finds the
    part the fetch decided: the plan retrieves it in the decided unit and
    still pins nothing."""
    conversation = await _conversation(_US, fetches={_US_TOTAL_ID: _TREND}, found=[_US])

    await conversation.propose([_dataset(pin=None), _totals()])

    retrieved = conversation.identity(conversation.retrieved("us_oda"))
    assert conversation.translation.searched == 1
    assert _unit_requested(retrieved) == _CONSTANT_2024
    assert conversation.requirement("us_oda").source_spec_id is None


@pytest.mark.parametrize(
    ("shown", "warnings"),
    [
        pytest.param(True, ("role_text_not_recognised",), id="narrowed"),
        pytest.param(False, (), id="no-identity-on-record"),
    ],
)
async def test_a_pin_its_own_search_confirms_reads_the_decided_unit(
    shown: bool, warnings: tuple[str, ...]
) -> None:
    """A pin shown from a search part that dropped part of the ask, and a
    pin with no identity on record, are each confirmed by the translator's
    own search, and retrieved in the decided unit over the years Search
    found it over."""
    conversation = await _conversation(
        _US,
        fetches={_US_TOTAL_ID: _TREND},
        found=[_US],
        shown=shown,
        warnings=warnings,
    )

    await conversation.propose([_dataset(), _totals()])

    retrieved = conversation.identity(conversation.retrieved("us_oda"))
    assert conversation.translation.searched == 1
    assert _unit_requested(retrieved) == _CONSTANT_2024
    assert retrieved["window"] == _window(_FOUND_YEARS)
    # The series over the years Search found the part over is the one the
    # fetch read through its window copy, and the plan states the part it serves.
    (series,) = stored_copies(conversation.fetch_search)
    assert conversation.retrieved("us_oda") == series
    assert conversation.stated_pin("us_oda") == _US_TOTAL_ID


async def test_a_part_with_no_held_block_reads_its_decision_by_the_found_identity() -> None:
    """An earlier turn decided the part; this turn holds no block of it.
    Search finds the part for an unpinned requirement, and the plan reads the
    decision by the identity of the source Search stated."""
    conversation = await _conversation(
        _US, fetches={_US_TOTAL_ID: _TREND}, found=[_US], shown=False
    )
    state = conversation.state
    held = dict(state[ORCHESTRATOR_PRICE_DECISIONS_KEY])
    state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"price_decisions": held}
    state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = {}
    state[ORCHESTRATOR_SPECS_KEY] = {}

    await conversation.propose([_dataset(pin=None), _totals()])

    retrieved = conversation.identity(conversation.retrieved("us_oda"))
    assert _unit_requested(retrieved) == _CONSTANT_2024


async def _refused_for_the_decision() -> tuple[_Conversation, list[EvidenceRequirement]]:
    conversation = await _conversation(_US)
    _decide(conversation.state, _US, _USER_2022)
    return conversation, [_dataset(period=Period(start=2012, end=2020)), _totals()]


async def _refused_for_the_statement() -> tuple[_Conversation, list[EvidenceRequirement]]:
    conversation = await _conversation(_US)
    stated = _dataset(
        unit=Unit(currency="USD", prices="constant", base_year=2022), pin=_US_TOTAL_ID
    )
    return conversation, [
        stated,
        _dataset(requirement_id="us_again"),
        _compare("both", "us_oda", "us_again"),
    ]


async def _refused_for_the_statement_elsewhere() -> tuple[_Conversation, list[EvidenceRequirement]]:
    constant = _in_unit(_US, _CONSTANT_2022)
    conversation = await _conversation(_US, constant)
    # Only the series us_again moves to is refused, so the stated read's pin,
    # already in its unit, is found.
    conversation.translation.refused_window = _window(_LATER)
    return conversation, [
        _dataset(unit=Unit(currency="USD", prices="constant", base_year=2022), pin=constant.id),
        _dataset(requirement_id="us_again", period=_LATER),
        _totals(input_id="us_oda", requirement_id="us_total"),
        _totals(input_id="us_again", requirement_id="again_total"),
    ]


async def _refused_for_the_decision_and_the_form() -> tuple[
    _Conversation, list[EvidenceRequirement]
]:
    part = _US
    fr_constant = _in_unit(_FR, _CONSTANT_2022)
    conversation = await _conversation(part, _in_unit(_US, _CONSTANT_2022), fr_constant)
    _decide(conversation.state, part, _USER_2022)
    _decide(conversation.state, _FR, _USER_2022)
    return conversation, [_dataset(), _fr(fr_constant), _sum("both", "us_oda", "fr_oda")]


@pytest.mark.parametrize(
    ("plan_of", "requirement_id", "partners"),
    [
        pytest.param(_refused_for_the_decision, "us_oda", None, id="decided"),
        pytest.param(_refused_for_the_statement, "us_oda", None, id="stated"),
        pytest.param(_refused_for_the_statement_elsewhere, "us_again", None, id="stated-elsewhere"),
        pytest.param(
            _refused_for_the_decision_and_the_form, "us_oda", ["fr_oda"], id="decided-and-form"
        ),
    ],
)
async def test_a_unit_no_series_serves_refers_the_plan_back_naming_why(
    plan_of: Callable[[], Awaitable[tuple[_Conversation, list[EvidenceRequirement]]]],
    requirement_id: str,
    partners: list[str] | None,
) -> None:
    """data-mcp refuses the series a US total ODA read is moved to. The
    plan is referred back on that read as unmeetable, and is never
    compiled. Its partners are the reads an operation combines it with
    whose unit or request form moved it:

    - none for a unit the conversation decided, the plan states on the
      read, or the plan states on another read of the part that no
      operation combines with it;
    - the French read by request where the US read, picked in a unit its
      part offers by ref, moves for its unit and is read by request for
      the French read's form."""
    conversation, requirements = await plan_of()
    conversation.translation.refused_donor = "USA"
    conversation.translation.refusal = {"code": "unit_request_unsupported", "message": "no series"}

    answer = await conversation.propose(requirements, translated=False)

    referral = answer["translation"]
    assert (referral["kind"], referral["requirement_id"], referral["stop_code"]) == (
        "requirement_unmeetable",
        requirement_id,
        "unit_not_served",
    )
    assert referral.get("partners") == partners
    plan = load_plan(conversation.state)
    assert plan is not None and plan.workflow is None


# --- an operation pairing a decided and an undecided part --------------------


async def test_a_sum_reads_an_undecided_part_in_the_unit_of_the_decided_one() -> None:
    """US total ODA is decided in constant 2024 US dollars; UK total ODA
    was never fetched. A sum of the two reads both in constant 2024 US
    dollars, and decides the UK part `default` in them."""
    conversation = await _conversation(_US, _UK, fetches={_US_TOTAL_ID: _TREND})
    uk_key = _key(_UK)
    assert price_decision(conversation.state, uk_key) is None

    await conversation.propose(
        [
            _dataset(),
            _dataset(
                requirement_id="uk_oda",
                measure="UK total ODA",
                pin=_UK.id,
                donor="GBR",
            ),
            SumOfRequirement(
                id="both",
                left=RequirementSide(input_id="us_oda"),
                right=RequirementSide(input_id="uk_oda"),
            ),
        ]
    )

    for requirement_id in ("us_oda", "uk_oda"):
        identity = conversation.identity(conversation.retrieved(requirement_id))
        assert _unit_requested(identity) == _CONSTANT_2024, requirement_id
    decision = price_decision(conversation.state, uk_key)
    assert decision is not None
    assert (decision["source"], decision["unit"]) == ("default", _CONSTANT_2024)


# --- one unit over the whole plan --------------------------------------------

_YEAR = Period(start=2022, end=2022)
_IN_2024 = UnitChoice.model_validate(_CONSTANT_2024)
_SERVED_CURRENT = _CURRENT_CHOICE.model_dump(mode="json", exclude_none=True)


async def _edit(conversation: _Conversation, requirements: Sequence[EvidenceRequirement]) -> None:
    """The user's edit of the plan on record into `requirements`, readied as an entry of the
    planner readies it (`on_record`)."""
    prior = conversation.plan
    on_record(
        Proposal(evidence_requirements=[r.model_dump(mode="json") for r in requirements]),
        conversation.state,
        prior_plan=prior,
    )
    base = load_plan(conversation.state)
    assert base is not None
    await conversation.propose(requirements, amends_version=base.version)


@contextmanager
def user_message(message: str | None, *, earlier: Sequence[str] = ()) -> Iterator[None]:
    """The user's own message of the turn is `message`, after those of the `earlier` turns."""
    token = current_user_message.set(message)
    before = current_earlier_words.set(tuple(earlier))
    try:
        yield
    finally:
        current_user_message.reset(token)
        current_earlier_words.reset(before)


def _in_currency(dataset: StubDataset, currency: str) -> StubDataset:
    """`dataset` served in `currency` at current prices instead of US dollars: another
    part, its part listing current `currency` active, then current and constant 2024
    US dollars with the ready edits storing it in them, and route 7 converting it to
    `currency` and US dollars alike."""
    served = {"currency": currency, "prices": "current"}
    definition = {**dataset.definition, "unit": served}
    restated = _restated(dataset, minted_id(definition), definition, unit_ref=_unit_ref(served))
    (usd,) = restated.currencies
    years = usd["current"]["coverage"]
    own = {
        "id": currency,
        "label": currency,
        "current": {"coverage": years, "active": True},
        "constant": usd["constant"],
        "edits": [
            price_edit(
                "constant",
                {
                    "base": restated.id,
                    "set": {"unit": {**served, "prices": "constant", "base_year": 2024}},
                },
            )
        ],
    }
    current_usd = {"currency": "USD", "prices": "current"}
    usd = {
        **usd,
        "current": {"coverage": years, "active": False},
        "edits": [
            price_edit("current", {"base": restated.id, "set": {"unit": current_usd}}),
            *usd["edits"],
        ],
    }
    return replace(restated, currencies=(own, usd))


def _asked_in(dataset: StubDataset) -> StubDataset:
    """`dataset` as a search whose words fixed its prices describes it."""
    rows = [
        {**row, "settled_by": "asked"} if row.get("axis") == "unit" and row.get("active") else row
        for row in dataset.part["alternatives"]
    ]
    return replace(dataset, part={**dataset.part, "alternatives": rows})


def _read_units(conversation: _Conversation, *names: str) -> list[Any]:
    """The unit the plan reads each of the requirements `names` in, the served one named."""
    return [
        _unit_requested(conversation.identity(conversation.retrieved(name))) or _SERVED_CURRENT
        for name in names
    ]


@pytest.mark.parametrize("compared", [True, False], ids=["compared", "side-by-side"])
async def test_one_year_beside_a_part_held_in_constant_prices_is_read_in_them(
    compared: bool,
) -> None:
    """One year alone would be read in current prices."""
    conversation = await _conversation(_US, _UK, fetches={_US_TOTAL_ID: _TREND})
    over = (
        [_compare("gap", "us_oda", "uk_oda")]
        if compared
        else [_totals(), _totals(input_id="uk_oda", requirement_id="uk_totals")]
    )

    await conversation.propose([_dataset(period=_YEAR), _uk(period=_YEAR), *over])

    assert _read_units(conversation, "us_oda", "uk_oda") == [_CONSTANT_2024] * 2


async def test_a_year_read_on_its_own_first_follows_the_plan_and_so_do_its_later_reads() -> None:
    """The UK fetch over one year served current prices, for that turn."""
    conversation = await _conversation(_US, _UK, fetches={_UK.id: _ONE_YEAR, _US_TOTAL_ID: _TREND})
    assert _decision_unit(conversation.state, _UK) == ("default_refused", _CURRENT_CHOICE)

    await conversation.propose(
        [_dataset(period=_YEAR), _uk(period=_YEAR), _compare("gap", "us_oda", "uk_oda")]
    )

    assert _read_units(conversation, "us_oda", "uk_oda") == [_CONSTANT_2024] * 2
    assert _decision_unit(conversation.state, _UK) == ("default", _IN_2024)


@pytest.mark.parametrize(
    ("us", "fr", "read_in"),
    [
        pytest.param(("default", "2024"), ("user", "2022"), "2022", id="the-users-pick"),
        pytest.param(("default", "2024"), ("default", "current"), "2024", id="constant-first"),
        pytest.param(("default", "2024"), ("default", "2022"), "2022", id="the-latest-constant"),
        pytest.param(("default", "2022"), ("default", "2024"), "2024", id="the-latest-2024"),
        pytest.param(None, None, "2024", id="nothing-held-over-years"),
    ],
)
async def test_every_amount_of_a_plan_takes_the_one_unit_that_prevails(
    us: tuple[Any, str] | None, fr: tuple[Any, str] | None, read_in: str
) -> None:
    """No operation combines the amounts, and only the US one covers several years."""
    units = {"2022": _CONSTANT_2022, "2024": _IN_2024, "current": _CURRENT_CHOICE}
    conversation = await _conversation(_US, _UK, _FR)
    for part, held in ((_US, us), (_FR, fr)):
        if held is not None:
            source, unit = held
            _decide(conversation.state, part, decided(units[unit], source=source))

    await conversation.propose(
        [
            _dataset(),
            _uk(period=_YEAR),
            _fr(period=_YEAR),
            _totals(),
            _totals(input_id="uk_oda", requirement_id="uk_totals"),
            _totals(input_id="fr_oda", requirement_id="fr_totals"),
        ]
    )

    stated = units[read_in].model_dump(mode="json", exclude_none=True)
    assert _read_units(conversation, "us_oda", "uk_oda", "fr_oda") == [stated] * 3


async def test_an_amount_alone_that_has_no_constant_prices_keeps_its_own() -> None:
    conversation = await _conversation(_US, _UK, fetches={_US_TOTAL_ID: _TREND})
    conversation.translation.refused_donor = "GBR"
    conversation.translation.refusal = {"code": "recipe_not_declared", "message": "no deflator"}

    await conversation.propose(
        [_dataset(), _uk(), _totals(), _totals(input_id="uk_oda", requirement_id="uk_totals")]
    )

    assert _read_units(conversation, "us_oda", "uk_oda") == [_CONSTANT_2024, _SERVED_CURRENT]


@pytest.mark.parametrize("held", ["by-default", "by-the-user"])
async def test_an_amount_alone_in_another_currency_leaves_it_only_for_the_users_unit(
    held: str,
) -> None:
    """Else it takes the plan's constant prices in its own currency."""
    uk_in_pounds = _in_currency(_UK, "GBP")
    conversation = await _conversation(_US, uk_in_pounds)
    conversation.translation.currencies["GBR"] = "GBP"
    _decide(conversation.state, _US, _BY_USER if held == "by-the-user" else _BY_DEFAULT)
    uk = _dataset(requirement_id="uk_oda", measure="UK total ODA", pin=uk_in_pounds.id, donor="GBR")

    await conversation.propose(
        [_dataset(), uk, _totals(), _totals(input_id="uk_oda", requirement_id="uk_totals")]
    )

    unit = UnitChoice.model_validate(_read_units(conversation, "uk_oda")[0])
    assert (unit.currency, unit.prices) == ("USD" if held == "by-the-user" else "GBP", "constant")


# --- kept as searched -------------------------------------------------------

# A row of the plan the user picked: current prices.
_PRICES_ROW = {
    "slot": "prices",
    "description": "Which prices to read US ODA in.",
    "options": ["current prices", "constant prices"],
    "chosen": "current prices",
    "resolved_by": ResolvedBy.USER.value,
    "rationale": "The user picked current prices.",
    "fixes": ["unit"],
}


@pytest.mark.parametrize(
    ("fetched", "period", "unit", "decisions"),
    [
        pytest.param(_TREND, _TREND_YEARS, _CURRENT, [_PRICES_ROW], id="user-row"),
        pytest.param(_ONE_YEAR, Period(start=2022, end=2022), None, [], id="default-refused"),
        pytest.param(None, _YEAR, None, [], id="no-decision-over-one-year"),
    ],
)
async def test_a_plan_keeps_its_own_unit_and_retrieves_an_undefaulted_part_as_searched(
    fetched: Mapping[str, Any] | None,
    period: Period,
    unit: Unit | None,
    decisions: list[dict[str, Any]],
) -> None:
    """A plan row the user picked keeps the unit it states over the part's
    default; a part whose fetch covered one period (`default_refused`), and a part no
    fetch decided read over one year, are retrieved as searched, in current US dollars."""
    conversation = await _conversation(
        _US, fetches={_US_TOTAL_ID: fetched} if fetched is not None else None
    )

    await conversation.propose(
        [
            _dataset(
                period=period,
                unit=unit,
                decision_ids=tuple(decision["slot"] for decision in decisions),
            ),
            _totals(),
        ],
        decisions=decisions,
    )

    retrieved = conversation.identity(conversation.retrieved("us_oda"))
    assert _unit_requested(retrieved) is None
    assert retrieved["shape"]["measurement_qualifier"] == "Nominal"
    assert conversation.requirement("us_oda").unit == unit


async def test_every_read_of_a_paired_part_takes_the_unit_it_is_paired_with() -> None:
    """A sum pairs UK total ODA with US total ODA, decided in constant 2024
    US dollars. A second requirement reading UK total ODA on its own, over
    other years, reads it in the same unit: one dataset, one unit."""
    conversation = await _conversation(_US, _UK, fetches={_US_TOTAL_ID: _TREND})

    await conversation.propose(
        [
            _dataset(),
            _uk(),
            _uk("uk_again", period=_OTHER_YEARS),
            _sum("both", "us_oda", "uk_oda"),
            _totals(input_id="uk_again"),
        ]
    )

    for requirement_id in ("us_oda", "uk_oda", "uk_again"):
        identity = conversation.identity(conversation.retrieved(requirement_id))
        assert _unit_requested(identity) == _CONSTANT_2024, requirement_id


async def test_the_users_pick_for_one_amount_governs_every_amount_of_the_plan() -> None:
    """The sums share the UK part, and only the French one holds the pick."""
    conversation = await _conversation(_US, _UK, _FR, fetches={_US_TOTAL_ID: _TREND})
    held = _decision_of(conversation.state, _US)
    _decide(conversation.state, _FR, _BY_USER)

    await conversation.propose(
        [
            _dataset(),
            _uk(),
            _uk("uk_again", period=_OTHER_YEARS),
            _fr(period=_OTHER_YEARS),
            _sum("us_and_uk", "us_oda", "uk_oda"),
            _sum("fr_and_uk", "fr_oda", "uk_again"),
        ]
    )

    names = ("us_oda", "uk_oda", "uk_again", "fr_oda")
    assert _read_units(conversation, *names) == [_IN_2022] * 4
    assert _decision_of(conversation.state, _US) == held
    assert _decision_unit(conversation.state, _UK) == ("default", _CONSTANT_2022)


async def test_two_shares_compared_are_each_in_current_prices() -> None:
    """The user picked constant 2024 US dollars for US total ODA and constant 2022 ones for
    French. The plan compares the US share of UK ODA with the French share of German ODA."""
    conversation = await _conversation(_US, _UK, _FR, _DE, fetches={_US_TOTAL_ID: _TREND})
    _decide(conversation.state, _US, decided(_IN_2024, source="user"))
    _decide(conversation.state, _FR, decided(_CONSTANT_2022, source="user"))

    await conversation.propose(
        [
            _dataset(),
            _uk(),
            _fr(),
            _dataset(
                requirement_id="de_oda",
                measure="Germany total ODA",
                pin=_DE.id,
                donor="DEU",
            ),
            ShareOfRequirement(
                id="us_share",
                numerator=RequirementSide(input_id="us_oda"),
                denominator=RequirementSide(input_id="uk_oda"),
            ),
            ShareOfRequirement(
                id="fr_share",
                numerator=RequirementSide(input_id="fr_oda"),
                denominator=RequirementSide(input_id="de_oda"),
            ),
            ComparisonRequirement(
                id="shares",
                minuend=RequirementSide(input_id="us_share"),
                subtrahend=RequirementSide(input_id="fr_share"),
            ),
        ]
    )

    assert (
        _read_units(conversation, "us_oda", "uk_oda", "fr_oda", "de_oda") == [_SERVED_CURRENT] * 4
    )


def _share(top: str = "us_oda", under: str = "uk_oda") -> ShareOfRequirement:
    return ShareOfRequirement(
        id="share",
        numerator=RequirementSide(input_id=top),
        denominator=RequirementSide(input_id=under),
        over=(),
    )


@pytest.mark.parametrize("over", ["one-year", "each-year", "pooled"])
@pytest.mark.parametrize("chosen", ["by-default", "by-a-pick", "in-words"])
async def test_a_share_is_in_current_prices_and_the_amount_beside_it_keeps_its_own(
    over: str, chosen: str
) -> None:
    conversation = await _conversation(_US, _UK)
    if chosen != "in-words":
        held = _BY_USER if chosen == "by-a-pick" else decided(_CONSTANT_2022, source="default")
        _decide(conversation.state, _US, held)
    period = Period(start=2022, end=2022) if over == "one-year" else _TREND_YEARS
    pooled = [
        AggregateRequirement(
            id=f"{name}_pooled", input_id=f"{name}_oda", reduction=Reduction.SUM, group_by=()
        )
        for name in ("us", "uk")
    ]
    sides = ("us_pooled", "uk_pooled") if over == "pooled" else ("us_oda", "uk_oda")
    uk = _uk().model_copy(update={"period": period})
    plan = [_dataset(period=period), uk, _totals(), *(pooled if over == "pooled" else ())]
    words = "US aid in constant 2022 dollars" if chosen == "in-words" else "US aid"

    answered = [AskAnswer(ask=0, outputs=("totals",)), AskAnswer(ask=1, outputs=("share",))]
    ASKS_SLOT.write(conversation.state, ["US aid by year", "The US share of UK aid"])
    ASKS_ACROSS_YEARS_SLOT.write(conversation.state, [1] if over == "pooled" else [])

    with user_message(f"{words}, and its share of UK aid"):
        await conversation.propose(
            [*plan, _share(*sides)], answered=[each.model_dump(mode="json") for each in answered]
        )
        said = share_prices(conversation.state, conversation.plan)
        apart = prices_not_as_asked(conversation.state, conversation.plan)

    recorded = conversation.plan
    copies = {copy.origin_id: copy.copy_id for copy in recorded.share_copies}
    assert _read_units(conversation, "us_oda", copies["us_oda"], "uk_oda") == [
        _IN_2022,
        _SERVED_CURRENT,
        _SERVED_CURRENT,
    ]
    (sentence,) = said
    assert "current prices" in sentence and "price index" in sentence
    assert apart == ()
    # The copy is no step of the planner's, and the money shown is the amount alone.
    assert copies.keys() <= {r.id for r in authored(recorded).evidence_requirements}
    assert not {r.id for r in authored(recorded).evidence_requirements} & set(copies.values())
    assert [m.shown.unit for m in plan_money(conversation.state, recorded, ())] == [_CONSTANT_2022]
    rows = {str(row["id"]): str(row["description"]) for row in card_rows(recorded)}
    assert [step for step, text in rows.items() if "current prices" in text] == ["share"]
    assert not set(copies.values()) & rows.keys()


def _grown(name: str) -> GrowthRequirement:
    return GrowthRequirement(
        id=f"{name}_change",
        input_id=f"{name}_oda",
        window_start=_TREND_YEARS.start,
        window_end=_TREND_YEARS.end,
        change=GrowthChange.ABSOLUTE,
    )


@pytest.mark.parametrize("words", ["by-default", "in-current-prices"])
@pytest.mark.parametrize(
    ("divided", "under"),
    [("share", "uk_change"), ("ratio", "uk_change"), ("share", "uk_total"), ("ratio", "uk_total")],
)
async def test_a_share_of_a_change_reads_the_amounts_of_the_change(
    divided: str, under: str, words: str
) -> None:
    """The change of US aid as a share, or a ratio, of the change of UK aid, or of UK aid over
    the years, beside both."""
    conversation = await _conversation(_US, _UK)
    total = AggregateRequirement(
        id="uk_total", input_id="uk_oda", reduction=Reduction.SUM, group_by=()
    )
    if divided == "share":
        share = _share("us_change", under)
    else:
        share = _ratio(top="us_change", under=under).model_copy(update={"over": ()})
    ASKS_SLOT.write(conversation.state, ["The changes", "The US share of the fall"])
    ASKS_ACROSS_YEARS_SLOT.write(conversation.state, [0, 1] if under == "uk_total" else [])
    answered = [
        AskAnswer(ask=0, outputs=("us_change", under)),
        AskAnswer(ask=1, outputs=(divided,)),
    ]

    with user_message(None if words == "by-default" else "How US aid fell, in current prices"):
        await conversation.propose(
            [
                _dataset(),
                _uk(),
                _grown("us"),
                _grown("uk") if under == "uk_change" else total,
                share,
            ],
            answered=[each.model_dump(mode="json") for each in answered],
        )
        (sentence,) = share_prices(conversation.state, conversation.plan)

    unit = _CONSTANT_2024 if words == "by-default" else _SERVED_CURRENT
    assert _read_units(conversation, "us_oda", "uk_oda") == [unit] * 2
    assert conversation.plan.share_copies == ()
    assert conversation.plan.money_shares == ()
    reads = [r.id for r in conversation.plan.evidence_requirements if r.kind == "dataset"]
    assert reads == ["us_oda", "uk_oda"]
    assert ("constant 2024" in sentence) is (words == "by-default")
    assert "changes over time" in sentence and "because" not in sentence


async def test_a_share_of_a_level_beside_one_of_a_change_reads_copies() -> None:
    conversation = await _conversation(_US, _UK)
    of_change = _share("us_change", "uk_change").model_copy(update={"id": "change_share"})

    await conversation.propose([_dataset(), _uk(), _grown("us"), _grown("uk"), of_change, _share()])

    copies = {copy.origin_id: copy.copy_id for copy in conversation.plan.share_copies}
    assert copies.keys() == {"us_oda", "uk_oda"}
    assert _read_units(conversation, "us_oda", "uk_oda") == [_CONSTANT_2024] * 2
    assert _read_units(conversation, *copies.values()) == [_SERVED_CURRENT] * 2
    assert [each.requirement_id for each in conversation.plan.money_shares] == ["share"]
    level, change = share_prices(conversation.state, conversation.plan)
    assert "current prices" in level and "price index" in level
    assert "constant 2024" in change
    assert Plan.model_validate(conversation.plan.model_dump(mode="json")) == conversation.plan


async def test_a_share_alone_is_in_current_prices_though_its_amounts_were_asked_in_constant() -> (
    None
):
    """The unit each requirement states stays what the planner wrote."""
    conversation = await _conversation(_US, _UK)
    constant = Unit(currency="USD", prices="constant", base_year=2022)
    uk = _uk().model_copy(update={"unit": constant})

    with user_message("The US share of UK aid in constant 2022 dollars"):
        await conversation.propose([_dataset(unit=constant), uk, _share()])
        (sentence,) = share_prices(conversation.state, conversation.plan)

    assert _read_units(conversation, "us_oda", "uk_oda") == [_SERVED_CURRENT] * 2
    assert conversation.plan.share_copies == ()
    assert [conversation.requirement(name).unit for name in ("us_oda", "uk_oda")] == [constant] * 2
    assert "price index" in sentence
    assert plan_money(conversation.state, conversation.plan, ()) == []


async def test_a_share_says_why_where_a_search_read_its_amount_in_the_prices_asked() -> None:
    """Search bound the words to the amount, so they fix no other amount's prices; a share
    follows them for none."""
    found = _in_unit(_US, _CONSTANT_2022)

    with user_message("The US share of UK aid in constant 2022 US dollars"):
        conversation = await _conversation(_asked_in(found), _UK)
        await conversation.propose([_dataset(pin=found.id), _uk(), _share()])
        assert prices_asked(conversation.state) is None
        (sentence,) = share_prices(conversation.state, conversation.plan)

    assert _read_units(conversation, "uk_oda") == [_SERVED_CURRENT]
    assert "current prices" in sentence and "price index" in sentence


async def test_a_refusal_of_a_share_names_the_requirements_the_planner_wrote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation = await _conversation(_US, _UK)
    _decide(conversation.state, _US, _BY_USER)
    copied: list[str] = []

    def refused(*, plan: Plan, **_: Any) -> CompileResult:
        ((copy_id, _origin),) = [(each.copy_id, each.origin_id) for each in plan.share_copies]
        copied.append(copy_id)
        issue = CompileIssue(
            code=CompileIssueCode.SHARE_PART_OUTSIDE_WHOLE,
            reason=f"state `whole_of` with part {copy_id!r}",
            operation_id="share",
            requirement_id=copy_id,
        )
        return CompileResult(workflow=None, issues=(issue,))

    monkeypatch.setattr(core_module, "compile_plan", refused)

    answer = await conversation.propose([_dataset(), _uk(), _totals(), _share()], translated=False)

    assert copied
    told = json.dumps(answer)
    assert copied[0] not in told and "part 'us_oda'" in told


async def test_a_share_in_the_prices_of_the_amounts_beside_it_reads_no_copy() -> None:
    conversation = await _conversation(_US, _UK)
    year = Period(start=2022, end=2022)

    await conversation.propose(
        [
            _dataset(period=year),
            _uk().model_copy(update={"period": year}),
            _totals(),
            _share(),
        ]
    )

    assert conversation.plan.share_copies == ()
    assert _read_units(conversation, "us_oda", "uk_oda") == [_SERVED_CURRENT] * 2
    (sentence,) = share_prices(conversation.state, conversation.plan)
    assert "current prices" in sentence and "price index" not in sentence


@pytest.mark.parametrize("divided", ["share", "ratio"])
async def test_a_share_whose_whole_has_no_current_prices_follows_the_amounts_rule(
    divided: str,
) -> None:
    """The reason is given where pricing found the prices lacking. A plan stored before pricing
    recorded that gives none."""
    whole = _in_unit(_UK, _CONSTANT_2022)
    conversation = await _conversation(_US, whole)
    conversation.translation.refused_donor = "GBR"
    conversation.translation.refusal = {"code": "recipe_not_declared", "message": "no deflator"}
    _decide(conversation.state, _US, _BY_USER)

    await conversation.propose(
        [
            _dataset(),
            _dataset(requirement_id="uk_oda", pin=whole.id, donor="GBR"),
            _share() if divided == "share" else _ratio(under="uk_oda"),
        ]
    )

    assert _read_units(conversation, "us_oda", "uk_oda") == [_IN_2022] * 2
    (sentence,) = share_prices(conversation.state, conversation.plan)
    assert "constant 2022" in sentence and "not all of the amounts" in sentence
    if divided == "share":
        stored = _stored_before(conversation.plan)
        (sentence,) = share_prices(conversation.state, stored)
        assert "constant 2022" in sentence and "because" not in sentence


def _stored_before(plan: Plan) -> Plan:
    """`plan` as a release that did not record the prices of its shares stored it."""
    stored = plan.model_dump(mode="json")
    del stored["money_shares"]
    return Plan.model_validate(stored)


def _ratio(
    requirement_id: str = "ratio", *, top: str = "us_oda", under: str = "fr_oda"
) -> QuotientRequirement:
    return QuotientRequirement(
        id=requirement_id,
        numerator=RequirementSide(input_id=top),
        denominator=RequirementSide(input_id=under),
    )


_BY_USER = decided(_CONSTANT_2022, source="user")
_BY_DEFAULT = decided(UnitChoice.model_validate(_CONSTANT_2024), source="default")
_IN_2022 = _CONSTANT_2022.model_dump(exclude_none=True)


@pytest.mark.parametrize(
    ("top", "under"),
    [
        pytest.param(_BY_DEFAULT, None, id="constant-over-never-fetched"),
        pytest.param(_BY_DEFAULT, _BY_DEFAULT, id="one-base-year"),
        pytest.param(_BY_USER, None, id="the-users-pick-over-open"),
        pytest.param(_BY_USER, "unpriced", id="the-users-pick-over-no-constant-prices"),
        pytest.param(_BY_USER, decided(_CURRENT_CHOICE, source="user"), id="two-picks"),
    ],
)
async def test_a_ratio_of_money_is_in_current_prices_as_a_share_is(
    top: dict[str, Any] | None, under: Any
) -> None:
    french = _without_price_bases(_FR) if under == "unpriced" else _FR
    conversation = await _conversation(_US, french)
    for part, decision in ((_US, top), (french, under)):
        if isinstance(decision, dict):
            _decide(conversation.state, part, decision)
    grown = GrowthRequirement(
        id="grown", input_id="ratio", window_start=_TREND_YEARS.start, window_end=_TREND_YEARS.end
    )

    with user_message("US aid over French aid in constant prices" if top is _BY_USER else None):
        await conversation.propose([_dataset(), _fr(french), _ratio(), grown])
        (sentence,) = share_prices(conversation.state, conversation.plan)

    assert _read_units(conversation, "us_oda", "fr_oda") == [_SERVED_CURRENT] * 2
    # What the conversation decided for a part stands for its next read.
    assert _decision_of(conversation.state, _US) == top
    assert "The ratio" in sentence and "current prices" in sentence
    assert ("price index of their own" in sentence) is (top is _BY_USER)
    rows = {str(row["id"]): str(row["description"]) for row in card_rows(conversation.plan)}
    assert "current prices" in rows["ratio"]


@pytest.mark.parametrize("under", ["unpriced", "picked-current"])
async def test_a_comparison_the_users_pick_cannot_reach_is_refused_with_a_way_on(
    under: str,
) -> None:
    french = _without_price_bases(_FR) if under == "unpriced" else _FR
    conversation = await _conversation(_US, french)
    conversation.translation.refused_donor = "FRA"
    conversation.translation.refusal = {"code": "recipe_not_declared", "message": "no deflator"}
    _decide(conversation.state, _US, _BY_USER)
    if under == "picked-current":
        _decide(conversation.state, _FR, decided(_CURRENT_CHOICE, source="user"))

    answer = await conversation.propose(
        [_dataset(), _fr(french), _compare("gap", "us_oda", "fr_oda")], translated=False
    )

    referral = answer["translation"]
    assert (referral["kind"], referral["stop_code"]) == (
        "requirement_unmeetable",
        "unit_not_served",
    )
    assert {referral["requirement_id"], *referral["partners"]} == {"us_oda", "fr_oda"}
    # The way on reaches the planner whole, and asks the user nothing no answer settles.
    [problem] = translation_problems(referral, ("us_oda", "fr_oda", "gap"))
    assert referral["unit_refused"]["way_on"] in problem["say"]
    assert "Ask the user" not in problem["say"]
    assert referral["unit_refused"]["gap"] == UNITS_APART_REASON


async def test_a_refusal_tells_what_failed_one_amount_its_reason_and_two_whether_current_did() -> (
    None
):
    detail = (
        "There is no exchange rate for Saudi riyals in 2024. Constant prices in this currency "
        "work with base year 2023."
    )
    conversation = await _conversation(_US, _FR)
    conversation.translation.refusal = {"code": "rate_coverage_gap", "message": detail}
    _decide(conversation.state, _US, _BY_USER)

    alone = await conversation.propose([_dataset(), _totals()], translated=False)

    [problem] = translation_problems(alone["translation"], ("us_oda", "totals"))
    # The base year that works is told whole.
    assert detail.rstrip(".") in problem["say"]
    told = alone["translation"]["unit_refused"]["gap"]
    assert told == f"{UNIT_REFUSED_REASON}{detail}"
    assert decline_reason(UnsupportedOperation.UNSUPPORTED_ASK, told).startswith("there is no")

    held = await _conversation(_US, _in_currency(_FR, "EUR"))
    held.translation.currencies["FRA"] = "EUR"
    held.translation.refusal = {"code": "recipe_not_declared", "message": "no rate"}
    french = _dataset(
        requirement_id="fr_oda",
        measure="France total ODA",
        pin=_in_currency(_FR, "EUR").id,
        donor="FRA",
    )

    apart = await held.propose([_dataset(), french, _ratio()], translated=False)

    assert apart["translation"]["unit_refused"]["gap"] == NO_SHARED_UNIT_REASON


@pytest.mark.parametrize("source", ["default", "user"])
async def test_a_default_not_served_over_new_years_gives_way_to_current_prices(
    source: Literal["default", "user"],
) -> None:
    conversation = await _conversation(_US)
    _after(conversation, _CONSTANT_2024)
    _decide(conversation.state, _US, decided(_IN_2024, source=source))
    conversation.translation.refusal = {"code": "recipe_not_declared", "message": "no deflator"}

    answer = await conversation.propose(
        [_dataset(period=_YEAR), _totals()], translated=source == "default"
    )

    if source == "user":
        assert answer["translation"]["stop_code"] == "unit_not_served"
        return
    assert _read_units(conversation, "us_oda") == [_SERVED_CURRENT]
    money = plan_money(conversation.state, conversation.plan, ())
    (said,) = moved_prices(conversation.state, money)
    assert "constant 2024" in said.split(", while ")[1]


async def test_reads_moved_at_once_are_refused_for_the_first_in_the_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first read's series is refused last."""
    conversation = await _conversation(_US, _UK)
    for part in (_US, _UK):
        _decide(conversation.state, part, decided(_IN_2024, source="user"))
    translation = conversation.translation
    translation.refusal = {"code": "recipe_not_declared", "message": "no deflator"}
    answer_tool, uk_answered = translation.call_tool, asyncio.Event()

    async def us_last(*, op: str, arguments: Any, on_progress: Any = None) -> ToolCallResult:
        moves = op == "resolve_definition" and _unit_set(arguments)
        if moves and conversation.binds(arguments, "USA"):
            async with asyncio.timeout(2.0):
                await uk_answered.wait()
        answer = await answer_tool(op=op, arguments=arguments, on_progress=on_progress)
        if moves and conversation.binds(arguments, "GBR"):
            uk_answered.set()
        return answer

    monkeypatch.setattr(translation, "call_tool", us_last)

    answer = await conversation.propose(
        [_dataset(), _uk(), _totals(), _totals(input_id="uk_oda", requirement_id="uk_totals")],
        translated=False,
    )

    assert answer["translation"]["requirement_id"] == "us_oda"


def _constant(year: int) -> UnitChoice:
    return UnitChoice(currency="USD", prices=UnitPrices.CONSTANT, base_year=year)


@pytest.mark.parametrize(
    ("message", "found", "taken"),
    [
        ("Show US aid in current US dollars", _CURRENT_CHOICE, True),
        ("in current U.S. dollars", _CURRENT_CHOICE, True),
        ("in today\u2019s dollars", _CURRENT_CHOICE, True),
        ("in today's money", _CURRENT_CHOICE, True),
        ("at the current price", _CURRENT_CHOICE, True),
        ("in current-price terms", _CURRENT_CHOICE, True),
        ("in current US$", _CURRENT_CHOICE, True),
        ("in current Canadian dollars", _CURRENT_CHOICE, True),
        ("in current Kenyan shillings", _CURRENT_CHOICE, True),
        ("Kenya's nominal GDP", _CURRENT_CHOICE, True),
        ("And in 2015 dollars?", _constant(2015), True),
        ("in prices of 2015", _constant(2015), True),
        ("at 2015 prices", _constant(2015), True),
        ("in 2015 KES", _constant(2015), True),
        ("in constant 2015 dollars", _constant(2015), True),
        ("constant prices, base year 2015", _constant(2015), True),
        ("in real terms", _constant(2015), True),
        ("Kenya's real GDP", _constant(2015), True),
        ("adjusted for inflation", _constant(2015), True),
        ("in real dollars, 2010 to 2022", _constant(2015), True),
        ("US aid 2010 to 2022 constant 2020 dollars", _constant(2020), True),
        ("in constant 2015 or 2020 dollars", _constant(2015), True),
        ("in constant 2015 or 2020 dollars", _constant(2020), True),
        ("at 2015, 2018 and 2020 prices", _constant(2018), True),
        ("in 2015 dollars and in prices of 2020", _constant(2020), True),
        ("not adjusted for inflation", _CURRENT_CHOICE, True),
        ("unadjusted", _CURRENT_CHOICE, True),
        ("it shouldn't be adjusted for inflation", _CURRENT_CHOICE, True),
        ("in current won", _CURRENT_CHOICE, True),
        ("US aid before adjusting for inflation", _CURRENT_CHOICE, True),
        ("in 2015's dollars", _constant(2015), True),
        ("Switch to current", _CURRENT_CHOICE, True),
        ("Thanks. Can you change it to current?", _CURRENT_CHOICE, True),
        ("switch from constant to current", _CURRENT_CHOICE, True),
        ("in constant 2020 usd", _constant(2020), True),
        ("in 2020 terms", _constant(2020), True),
        ("please change the chart to current, thanks", _CURRENT_CHOICE, True),
        ("non-inflation-adjusted", _CURRENT_CHOICE, True),
        ("as before adjusted for inflation", _constant(2015), True),
        ("Adjust it for inflation", _constant(2015), True),
        ("please don't adjust these figures for inflation", _CURRENT_CHOICE, True),
        ("before adjusting for inflation", _CURRENT_CHOICE, True),
        # The words name other prices than the search fixed.
        ("in current dollars", _constant(2015), False),
        ("in constant dollars", _CURRENT_CHOICE, False),
        ("US aid 2010 to 2023 constant 2020 dollars", _constant(2023), False),
        ("in 2010, 2015 dollars", _constant(2010), False),
        ("not adjusted for inflation", _constant(2015), False),
        ("unadjusted for inflation", _constant(2015), False),
        ("without inflation adjustment", _constant(2015), False),
        ("switch to current health spending", _CURRENT_CHOICE, False),
        ("How did US aid change from 2010 to current?", _CURRENT_CHOICE, False),
        ("How did US aid change to current?", _CURRENT_CHOICE, False),
        ("Change the period to current", _CURRENT_CHOICE, False),
        ("change it from 2010 to current", _CURRENT_CHOICE, False),
        ("in constant 2020 usd", _constant(2015), False),
        ("And in 2015 dollars?", _CURRENT_CHOICE, False),
        ("in constant 2015 dollars", _constant(2024), False),
        ("constant prices, base year 2015", _constant(2024), False),
        # The words name no prices, whatever the search made of them.
        ("How much aid did Kenya get in 2020 in dollars?", _constant(2020), False),
        ("How much aid did Kenya get in 2020 in dollars?", _CURRENT_CHOICE, False),
        ("aid 2020 USD", _CURRENT_CHOICE, False),
        ("aid as a share of 2020 GDP", _constant(2020), False),
        ("Kenya's 2020 GDP", _CURRENT_CHOICE, False),
        ("Kenya's 2020 GDP", _constant(2020), False),
        ("the 2020 value", _constant(2020), False),
        ("Change the start to 2010 and the end to current", _CURRENT_CHOICE, False),
        ("Move the end to current", _CURRENT_CHOICE, False),
        ("US aid before adjusting for inflation", _constant(2015), False),
        ("Oil prices in 2020 and US aid since 2010", _constant(2020), False),
        ("Countries where US aid stayed constant since 2010", _constant(2015), False),
        ("Countries which got over 2000 dollars per person", _constant(2000), False),
        ("aid in 2015 million US dollars", _constant(2015), False),
        ("Kenya's current GDP", _CURRENT_CHOICE, False),
        ("Show US aid again", _CURRENT_CHOICE, False),
        ("What are current food prices and inflation?", _CURRENT_CHOICE, False),
        ("aid to Kenya in 2015 top donors", _constant(2015), False),
        ("what the current government spends", _CURRENT_CHOICE, False),
        (None, _CURRENT_CHOICE, False),
    ],
)
async def test_a_search_replaces_the_users_pick_only_where_their_message_names_its_prices(
    message: str | None, found: UnitChoice, taken: bool, caplog: pytest.LogCaptureFixture
) -> None:
    dataset = _US if found == _CURRENT_CHOICE else _in_unit(_US, found)
    turn = await _conversation(_asked_in(dataset))
    turn.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {
        "price_decisions": {_key(dataset): _BY_USER},
        "currencies": {"spec_other": [{"id": "KES", "label": "Kenyan shillings"}]},
    }
    searched = OrchestratorCall(state=turn.state, turn_id="turn-2")
    with user_message(message), caplog.at_level("INFO", logger="harness.turn.slots.units"):
        await turn.tools["search"](searched, [{"variable": "US total ODA"}])

    held = found if taken else _CONSTANT_2022
    assert _decision_unit(turn.state, dataset) == ("user", held)
    logged = [record.getMessage() for record in caplog.records if hasattr(record, "kept")]
    assert len(logged) <= (not taken)
    assert not any(message and message in line for line in logged)


@pytest.mark.parametrize("named", [True, False], ids=["by-the-user", "by-the-search"])
async def test_prices_only_a_search_named_give_way_where_an_amount_lacks_them(
    named: bool,
) -> None:
    """The search fixed constant 2022 prices for US aid, which French aid does not have."""
    asked, french = _asked_in(_in_unit(_US, _CONSTANT_2022)), _without_price_bases(_FR)
    with user_message("US aid in constant 2022 dollars" if named else "US and French aid"):
        conversation = await _conversation(asked, french)
    held = (_decision_of(conversation.state, asked) or {}).get("source")
    assert held == ("user" if named else None)
    if named:
        conversation.translation.refused_donor = "FRA"
        conversation.translation.refusal = {"code": "recipe_not_declared", "message": "no deflator"}

    answer = await conversation.propose(
        [_dataset(pin=asked.id), _fr(french), _sum("both", "us_oda", "fr_oda")],
        translated=not named,
    )

    if named:
        assert answer["translation"]["stop_code"] == "unit_not_served"
    else:
        read = [
            _unit_requested(conversation.identity(conversation.retrieved(name)))
            for name in ("us_oda", "fr_oda")
        ]
        assert [unit or _SERVED_CURRENT for unit in read] == [_SERVED_CURRENT] * 2


async def test_a_fetch_of_data_found_in_constant_prices_falls_back_to_current_ones() -> None:
    """The part is held in constant 2024 prices by default and searched in constant 2022."""
    found = _in_unit(_US, _CONSTANT_2022)
    conversation = await _conversation(found)
    _decide(conversation.state, found, _BY_DEFAULT)
    search = conversation.fetch_search
    search.refusal = {"code": "recipe_not_declared", "message": "no deflator"}
    search.refuses = lambda definition: "2024" in json.dumps(definition.get("unit"))
    call = OrchestratorCall(state=conversation.state, turn_id="turn-1")

    read = await conversation.tools["fetch"](found.id, call, edit=fetch_edit(_TREND))

    assert read["unit_served"]["unit"] == _SERVED_CURRENT
    assert read["unit_served"]["source"] == "default_refused"
    assert read["unit_served"]["reason"]


@pytest.mark.parametrize(
    ("second", "code", "retry"),
    [
        (TimeoutError(), "unit_not_served", "retry_after_delay"),
        ("facet_not_available", "unit_not_served", "do_not_retry"),
        ("window_not_served", "window_not_served", None),
    ],
    ids=["passing-fault", "never-served", "scope-refused"],
)
async def test_a_second_read_in_current_prices_is_bounded_and_tells_its_own_failure(
    second: Exception | str, code: str, retry: str | None
) -> None:
    """Data searched in constant 2022 prices and held in constant 2024 by default is read
    again in current prices once `get_data` refuses the default ones."""
    found = _in_unit(_US, _CONSTANT_2022)
    conversation = await _conversation(found)
    _decide(conversation.state, found, _BY_DEFAULT)
    waits: list[float | None] = []

    async def get_data(_args: dict[str, Any], seconds: float | None) -> dict[str, Any]:
        waits.append(seconds)
        answer = "facet_not_available" if len(waits) == 1 else second
        if isinstance(answer, Exception):
            raise answer
        return {"outcome": "refusal", "refusal": {"code": answer, "message": "no"}}

    token = current_turn_budget.set(
        TurnBudget(model_time_s=60, model_calls_max=9, wall_s=60, first_chunk_s=9)
    )
    try:
        async with serving_apis(conversation.fetch_search.search):
            gated = await serve_part(
                conversation.state,
                part=found.id,
                block=spec_block_view(found.part),
                args={"spec_id": found.id, "scope": _TREND},
                surface=conversation.fetch_search,
                get_data=get_data,
                block_of=lambda _spec: None,
            )
    finally:
        current_turn_budget.reset(token)

    first, after = waits
    assert first is None and after is not None and 0 < after <= 60
    refusal = gated.refusal or (gated.data or {})["refusal"]
    assert (refusal["code"], refusal.get("retry_mode")) == (code, retry)


@pytest.mark.parametrize("held", [_BY_DEFAULT, _BY_USER], ids=["default", "user"])
@pytest.mark.parametrize("last", [(), (_CONSTANT_2024, _SERVED_CURRENT)], ids=["none", "both"])
@pytest.mark.parametrize("stated", [True, False])
def test_figures_in_current_prices_of_data_held_in_others_by_default_say_so(
    held: dict[str, Any], last: tuple[dict[str, Any], ...], stated: bool
) -> None:
    state: dict[str, Any] = {ORCHESTRATOR_PRIOR_LEDGER_KEY: {"money_shown": _money(*last)}}
    _decide(state, _US, held)
    part = Part(_key(_US), _US.id, spec_block_view(_US.part))
    money = [PartMoney(part, ShownMoney(unit=_CURRENT_CHOICE), stated=stated)]

    said = moved_prices(state, money)

    assert len(said) == (held is _BY_DEFAULT and not stated)
    assert all("constant 2024" in each and "last ones" not in each for each in said)


def test_new_prices_after_an_answer_in_several_units_name_none_of_them_as_the_last() -> None:
    state = {
        ORCHESTRATOR_PRIOR_LEDGER_KEY: {"money_shown": _money(_CONSTANT_2024, _SERVED_CURRENT)}
    }
    part = Part(_key(_US), _US.id, spec_block_view(_US.part))

    (said,) = moved_prices(state, [PartMoney(part, ShownMoney(unit=_CONSTANT_2022))])

    assert "constant 2022" in said
    assert "2024" not in said and "last ones" not in said


@pytest.mark.parametrize("stated", [True, False])
async def test_a_plan_a_later_turn_finishes_holds_no_unit_it_stated(stated: bool) -> None:
    conversation = await _conversation(_US, found=[_in_unit(_US, _CONSTANT_2022)])
    unit = Unit(currency="USD", prices="constant", base_year=2022) if stated else None
    await conversation.propose([_dataset(unit=unit, pin=None if stated else _US.id), _totals()])
    money = items_money(money_items(plan_money(conversation.state, conversation.plan, ())))
    later: dict[str, Any] = {}

    keep_shown_defaults(later, money)

    assert len(money) == 1
    assert len(later.get(ORCHESTRATOR_PRICE_DECISIONS_KEY) or {}) == (not stated)


async def test_a_plan_a_later_turn_finishes_keeps_its_default_prices() -> None:
    conversation = await _conversation(_US)
    await conversation.propose([_dataset(), _totals()])
    turn = ConversationState(conversation_id="c1")
    later = _next_turn(turn, conversation.state, 2)
    assert _decision_of(later.state, _US) is None

    money = plan_money(conversation.state, conversation.plan, ())
    show_money(later.state, money)
    keep_shown_defaults(later.state, money)
    keep_turn_records(turn, later.state)

    assert turn.turn.price_decisions[_key(_US)]["source"] == "default"


async def test_a_card_change_leaves_a_default_it_cannot_read_to_be_refused() -> None:
    conversation = await _conversation(_US)
    unread = {"source": "default", "unit": {"currency": "USD", "prices": "real"}}
    _decide(conversation.state, _US, unread)

    read = PartRead(_US.id, block=spec_block_view(_US.part))
    hold_edited_unit(conversation.state, read, _CURRENT_CHOICE)

    assert _decision_of(conversation.state, _US) == unread


async def test_a_decision_replaced_in_a_turn_is_its_latest() -> None:
    conversation = await _conversation(_US, _UK)
    _decide(conversation.state, _US, _BY_DEFAULT)
    _decide(conversation.state, _UK, _BY_DEFAULT)

    keep_price_decision(conversation.state, _key(_US), _BY_USER)

    assert price_decision_order(conversation.state) == [_key(_UK), _key(_US)]


async def test_the_users_new_words_for_prices_win_over_an_earlier_pick() -> None:
    """A comparison the pick refused is made once the user asks for it in current prices."""
    french = _without_price_bases(_FR)
    conversation = await _conversation(_US, french)
    conversation.translation.refused_donor = "FRA"
    conversation.translation.refusal = {"code": "recipe_not_declared", "message": "no deflator"}
    _decide(conversation.state, _US, _BY_USER)
    plan = [_dataset(), _fr(french), _compare("gap", "us_oda", "fr_oda")]
    await conversation.propose(plan, translated=False)

    asked = _asked_in(_US)
    turn = await _conversation(asked, french)
    turn.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"price_decisions": {_key(_US): _BY_USER}}
    searched = OrchestratorCall(state=turn.state, turn_id="turn-2")
    with user_message("Use current prices then"):
        await turn.tools["search"](searched, [{"variable": "US total ODA in current US dollars"}])
    await turn.propose(plan)

    assert _read_units(turn, "us_oda", "fr_oda") == [_SERVED_CURRENT] * 2
    assert _decision_unit(turn.state, _US) == ("user", _CURRENT_CHOICE)


@pytest.mark.parametrize(
    ("message", "us"),
    [
        pytest.param("US aid in current dollars, beside UK aid", _SERVED_CURRENT, id="the-users"),
        pytest.param("US aid beside UK aid, 2010 to 2022", _CONSTANT_2024, id="the-models"),
        pytest.param(None, _CONSTANT_2024, id="no-message"),
    ],
)
async def test_words_that_fix_the_prices_of_one_amount_leave_the_others_to_the_rule(
    message: str | None, us: dict[str, Any]
) -> None:
    """The search of US aid names current prices, which count only where the user named them."""
    with user_message(message):
        conversation = await _conversation(_asked_in(_US), _UK)

    await conversation.propose(
        [_dataset(), _uk(), _totals(), _totals(input_id="uk_oda", requirement_id="uk_totals")]
    )

    assert _read_units(conversation, "us_oda", "uk_oda") == [us, _CONSTANT_2024]


@pytest.mark.parametrize("found", [_US, _in_unit(_US, _CONSTANT_2022)], ids=["current", "constant"])
@pytest.mark.parametrize("years", [_YEAR, _TREND_YEARS], ids=["one-year", "several"])
async def test_the_prices_the_model_searches_in_do_not_change_the_plans(
    found: StubDataset, years: Period
) -> None:
    """Two tries at one question, whose searches the model words differently."""
    with user_message("How did US aid change since 2010?"):
        worded = await _conversation(_asked_in(found))
        plain = await _conversation(_US)
    await worded.propose([_dataset(pin=found.id, period=years), _totals()])
    await plain.propose([_dataset(period=years), _totals()])

    assert _read_units(worded, "us_oda") == _read_units(plain, "us_oda")
    assert _shown(worded) == _shown(plain)


@pytest.mark.parametrize("worded", [True, False], ids=["current-usd-searched", "no-unit-searched"])
async def test_the_same_for_several_years_reads_constant_prices_however_it_is_searched(
    worded: bool,
) -> None:
    """After a year's difference in current prices by default, the model may search the years
    in "current USD", which the user's message does not say."""
    found = [_asked_in(each) if worded else each for each in (_US, _UK)]
    with user_message("Do the same for each year from 2018 to 2022."):
        conversation = await _conversation(
            *found, last=[ShownMoney(unit=_CURRENT_CHOICE, by_default=True)]
        )
        await conversation.propose([_dataset(), _uk(), _compare("gap", "us_oda", "uk_oda")])

    assert _read_units(conversation, "us_oda", "uk_oda") == [_CONSTANT_2024] * 2
    [said] = moved_prices(conversation.state, plan_money(conversation.state, conversation.plan, ()))
    assert said.endswith(price_gate._TREND_PRICES)


@pytest.mark.parametrize("by_default", [True, False], ids=["one-years-default", "chosen"])
async def test_a_fetch_of_several_years_after_one_says_why_its_prices_changed(
    by_default: bool,
) -> None:
    last = ShownMoney(unit=_CURRENT_CHOICE, by_default=by_default)
    conversation = await _conversation(_US, last=[last])
    call = OrchestratorCall(state=conversation.state, turn_id="turn-1")

    read = await conversation.tools["fetch"](_US.id, call, edit=fetch_edit(_TREND))

    note = read.get("prices_note", "")
    assert note.endswith(price_gate._TREND_PRICES) is by_default
    assert ("constant 2024" in note) is by_default


@pytest.mark.parametrize("words", ["nominal US ODA in 2022", "US ODA in 2022 in current dollars"])
@pytest.mark.parametrize("later", [_US, _asked_in(_US), _UK], ids=["same", "worded", "other"])
async def test_prices_the_user_named_in_an_earlier_turn_hold_for_later_years(
    words: str, later: StubDataset
) -> None:
    with user_message(words):
        first = await _conversation(_asked_in(_US), fetches={_US.id: _ONE_YEAR})
    assert _decision_unit(first.state, _US) == ("user", _CURRENT_CHOICE)
    earlier = {
        "price_decisions": first.state[ORCHESTRATOR_PRICE_DECISIONS_KEY],
        "money_shown": [each.model_dump(mode="json") for each in last_money(first.state)],
    }

    with user_message("Do the same for each year from 2018 to 2022."):
        then = await _conversation(later)
        then.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = earlier
        call = OrchestratorCall(state=then.state, turn_id="turn-1")
        read = await then.tools["fetch"](later.id, call, edit=fetch_edit(_TREND))

    assert "error" not in read
    assert [each.unit for each in last_money(then.state)] == [_CURRENT_CHOICE]


_EACH_YEAR = "Do the same for each year from 2018 to 2022."


@pytest.mark.parametrize(
    ("earlier", "message", "shown", "read_in"),
    [
        pytest.param(
            ["ODA in constant dollars", "Now in current dollars", "And the UK?"],
            _EACH_YEAR,
            _IN_2024,
            _CURRENT_CHOICE,
            id="the-latest-naming-any",
        ),
        pytest.param(
            ["ODA in current dollars", "Adjust it for inflation"],
            _EACH_YEAR,
            _CURRENT_CHOICE,
            _IN_2024,
            id="constant-at-the-default-year",
        ),
        pytest.param(
            ["ODA in constant 2022 dollars"],
            _EACH_YEAR,
            _CURRENT_CHOICE,
            _CONSTANT_2022,
            id="constant-at-their-year",
        ),
        pytest.param(
            ["ODA in current dollars"],
            "The same in constant dollars",
            _CURRENT_CHOICE,
            _IN_2024,
            id="this-turns-own",
        ),
    ],
)
async def test_the_latest_prices_the_user_named_hold_before_those_last_shown(
    earlier: list[str], message: str, shown: UnitChoice, read_in: UnitChoice
) -> None:
    """In a fetch and in a plan, over data whose search names no prices."""
    last = [ShownMoney(unit=shown)]
    with user_message(message, earlier=earlier):
        fetched = await _conversation(_US, fetches={_US.id: _TREND}, last=last)
        planned = await _conversation(_US, last=last)
        await planned.propose([_dataset(period=_FOUND_YEARS), _totals()])
        [by_default] = [each.by_default for each in last_money(fetched.state)]

    assert _read_units(planned, "us_oda") == [read_in.model_dump(mode="json", exclude_none=True)]
    assert [each.unit for each in last_money(fetched.state)] == [read_in]
    assert not by_default


@pytest.mark.parametrize(
    ("message", "read_in"),
    [
        pytest.param("US aid since 2018", _IN_2024, id="the-models"),
        pytest.param("US aid since 2018 in constant dollars", _IN_2024, id="constant"),
        pytest.param("US aid since 2018 in constant 2022 dollars", _CONSTANT_2022, id="2022"),
    ],
)
async def test_a_base_year_only_the_model_searched_in_gives_way_to_the_default(
    message: str, read_in: UnitChoice
) -> None:
    """A search in "constant 2022 US dollars" finds the data; a fetch and a plan read it alike."""
    found = _asked_in(_in_unit(_US, _CONSTANT_2022))
    unit = "constant 2022 US dollars"
    with user_message(message):
        fetched = await _conversation(found, fetches={found.id: _TREND}, unit=unit)
        planned = await _conversation(found, unit=unit)
        await planned.propose([_dataset(pin=found.id, period=_FOUND_YEARS), _totals()])

    assert _read_units(planned, "us_oda") == [read_in.model_dump(mode="json", exclude_none=True)]
    assert [each.unit for each in last_money(fetched.state)] == [read_in]


_NOW_CURRENT = "US aid in constant 2022 dollars\n(then: Use current US dollars)"


@pytest.mark.parametrize(
    ("earlier", "message", "picked", "read_in"),
    [
        pytest.param([], _NOW_CURRENT, None, _CURRENT_CHOICE, id="amendment"),
        pytest.param(
            [],
            f"{_NOW_CURRENT}\n(then: Constant 2022 dollars after all)",
            None,
            _CONSTANT_2022,
            id="two-amendments",
        ),
        pytest.param(
            ["US aid"], "Use current US dollars", [1, 0], _CURRENT_CHOICE, id="words-after-a-pick"
        ),
        pytest.param(
            ["US aid"], "Use current US dollars", None, _CURRENT_CHOICE, id="after-an-undated-pick"
        ),
        pytest.param(
            ["US aid", "Use current US dollars"],
            _EACH_YEAR,
            [1, 0],
            _CURRENT_CHOICE,
            id="earlier-words-after-a-pick",
        ),
        pytest.param(
            ["US aid in current US dollars"],
            _EACH_YEAR,
            [1, 0],
            _CONSTANT_2022,
            id="a-pick-after-words",
        ),
        pytest.param([], _NOW_CURRENT, [0, 2], _CONSTANT_2022, id="a-pick-after-an-amendment"),
        pytest.param(
            ["US aid"], "Don't use constant prices", [1, 0], _CURRENT_CHOICE, id="a-denial"
        ),
        pytest.param(
            ["US aid"],
            "Use current prices instead of constant prices",
            [1, 0],
            _CURRENT_CHOICE,
            id="one-kind-instead-of-the-other",
        ),
        pytest.param(
            ["US aid in current US dollars", "What are constant prices?"],
            _EACH_YEAR,
            [0, 0],
            _CURRENT_CHOICE,
            id="a-question-about-prices-between",
        ),
        pytest.param(
            ["US aid in current US dollars", "Kenya's real GDP growth since 2010"],
            _EACH_YEAR,
            [0, 0],
            _CURRENT_CHOICE,
            id="the-name-of-a-series-between",
        ),
        pytest.param(
            ["US aid in current US dollars", "Compare it in current and constant dollars"],
            _EACH_YEAR,
            [0, 0],
            _CURRENT_CHOICE,
            id="a-comparison-of-the-two-between",
        ),
    ],
)
async def test_the_users_newest_choice_of_prices_wins_words_or_pick(
    earlier: list[str], message: str, picked: list[int] | None, read_in: UnitChoice
) -> None:
    """In a fetch and in a plan, over data picked in constant 2022 dollars, and the
    conversation holds the data in it after."""
    pick = {**decided(_CONSTANT_2022, source="user"), "after": picked}
    with user_message(message, earlier=earlier):
        fetched, planned = await _conversation(_US), await _conversation(_US)
        for each in (fetched, planned):
            _decide(each.state, _US, pick)
        call = OrchestratorCall(state=fetched.state, turn_id="turn-1")
        await fetched.tools["fetch"](_US.id, call, edit=fetch_edit(_TREND))
        await planned.propose([_dataset(), _totals()])

    assert [each.unit for each in last_money(fetched.state)] == [read_in]
    assert _read_units(planned, "us_oda") == [read_in.model_dump(mode="json", exclude_none=True)]
    for each in (fetched, planned):
        assert _decision_unit(each.state, _US) == ("user", read_in)


@pytest.mark.parametrize("year", [2022, 2010], ids=["served", "served-at-another-year"])
async def test_an_amendment_wins_over_the_prices_the_search_before_it_was_asked_in(
    year: int,
) -> None:
    found = _asked_in(_in_unit(_US, _CONSTANT_2022))
    question = f"US aid in constant {year} dollars"
    with user_message(question):
        conversation = await _conversation(found, unit=f"constant {year} US dollars")
    with user_message(f"{question}\n(then: Use current US dollars)"):
        await conversation.propose([_dataset(pin=found.id), _totals()])

    assert _read_units(conversation, "us_oda") == [_SERVED_CURRENT]


async def test_a_card_drawn_in_later_words_keeps_its_unit_over_an_older_pick() -> None:
    conversation = await _conversation(_US)
    _decide(conversation.state, _US, {**decided(_CONSTANT_2022, source="user"), "after": [1, 0]})
    with user_message("", earlier=["US aid", "Use current US dollars"]):
        hold_edited_unit(
            conversation.state,
            PartRead(_US.id, block=own_block(conversation.state, _US.id)),
            _CURRENT_CHOICE,
        )

    assert _decision_unit(conversation.state, _US) == ("user", _CURRENT_CHOICE)


def _headed(dataset: StubDataset, heading: str) -> StubDataset:
    """`dataset` whose sentence opens with `heading`, then its years."""
    tokens = [
        {"kind": "measure", "segment": "heading", "text": heading},
        {"kind": "text", "segment": "heading", "text": ", "},
        {"kind": "period", "about": "when:", "segment": "heading", "text": "2010 to 2022"},
    ]
    return replace(dataset, part={**dataset.part, "tokens": tokens})


@pytest.mark.parametrize(
    ("words", "uk", "asked"),
    [
        ("in constant dollars", _without_price_bases(_UK), "constant"),
        ("in constant 1971 dollars", _without_price_bases(_UK), "constant 1971"),
        ("in constant dollars", _UK, None),
        ("since 2010", _without_price_bases(_UK), None),
    ],
    ids=["lacks-them", "lacks-the-year", "has-them", "names-none"],
)
async def test_the_reader_hears_which_amount_lacks_the_prices_they_named(
    words: str, uk: StubDataset, asked: str | None
) -> None:
    """The figures follow the rest of the rule. A later pick for the amount ends it."""
    uk = _headed(uk, "UK total ODA")
    with user_message(f"US and UK aid {words}"):
        conversation = await _conversation(_headed(_US, "US total ODA"), uk)
        await conversation.propose([_dataset(), _uk(), _compare("gap", "us_oda", "uk_oda")])
        money = plan_money(conversation.state, conversation.plan, ())
        said = lacked_prices(conversation.state, money)
        _decide(conversation.state, uk, decided(_CURRENT_CHOICE, source="user"))
        after_a_pick = lacked_prices(conversation.state, money)
        fetched = await _conversation(uk)
        call = OrchestratorCall(state=fetched.state, turn_id="turn-1")
        note = (await fetched.tools["fetch"](uk.id, call, edit=fetch_edit(_TREND))).get(
            "prices_note", ""
        )

    assert after_a_pick == ()
    if asked is None:
        assert said == ()
        assert "UK total ODA" not in note
        return
    figures = {part for each in said for part in ("US total ODA", "UK total ODA") if part in each}
    assert all(f" {asked} prices" in each for each in (*said, note))
    assert figures == {"UK total ODA"}
    assert "UK total ODA" in note and "2010" not in note
    assert _read_units(conversation, "us_oda", "uk_oda") == [_SERVED_CURRENT] * 2


@pytest.mark.parametrize(
    ("picked", "names"), [([0, 0], True), ([1, 0], False)], ids=["older-pick", "newer-pick"]
)
async def test_the_prices_asked_for_a_part_are_the_newest_of_words_and_pick(
    picked: list[int], names: bool
) -> None:
    """Another part of the same turn keeps the words."""
    conversation = await _conversation(_US, _FR)
    _decide(conversation.state, _US, {**decided(_CONSTANT_2022, source="user"), "after": picked})
    us, fr = (
        resolve_part(conversation.state, each.id, block=own_block(conversation.state, each.id))
        for each in (_US, _FR)
    )
    with user_message("", earlier=["Aid in current US dollars"]):
        asked = [prices_asked(conversation.state, part) for part in (us, fr, None)]

    assert [each is not None and each.names("current") for each in asked] == [names, True, True]


async def test_amounts_the_user_picked_two_units_for_keep_them_apart() -> None:
    conversation = await _conversation(_US, _FR)
    _decide(conversation.state, _US, _BY_USER)
    _decide(conversation.state, _FR, decided(_CURRENT_CHOICE, source="user"))

    await conversation.propose(
        [_dataset(), _fr(), _totals(), _totals(input_id="fr_oda", requirement_id="fr_totals")]
    )

    assert _read_units(conversation, "us_oda", "fr_oda") == [_IN_2022, _SERVED_CURRENT]


async def test_a_unit_the_user_chose_is_tried_once_where_the_plan_reads_the_data_in_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The user picked constant 2022 prices, which the new years are not served in, and the
    plan reads the same data in current prices too."""
    conversation = await _conversation(_US)
    _decide(conversation.state, _US, _BY_USER)
    conversation.translation.refusal = {"code": "recipe_not_declared", "message": "no deflator"}
    solved, calls = price_gate._solved, itertools.count(1)

    def bounded(*args: Any, **kwargs: Any) -> Any:
        if next(calls) > 10:
            pytest.fail("a refused unit is tried again")
        return solved(*args, **kwargs)

    monkeypatch.setattr(price_gate, "_solved", bounded)

    answer = await conversation.propose(
        [
            _dataset(),
            _dataset(requirement_id="us_current", unit=_CURRENT),
            _totals(),
            _totals(input_id="us_current", requirement_id="current_totals"),
        ],
        translated=False,
    )

    referral = answer["translation"]
    assert (referral["requirement_id"], referral["stop_code"]) == ("us_oda", "unit_not_served")


async def test_a_plan_may_state_a_unit_beside_an_amount_whose_prices_it_leaves_open() -> None:
    """UK aid 2010 to 2022, and US aid in constant 2022 dollars."""
    conversation = await _conversation(_US, _UK)

    await conversation.propose(
        [
            _dataset(unit=Unit(currency="USD", prices="constant", base_year=2022)),
            _uk(),
            _totals(),
            _totals(input_id="uk_oda", requirement_id="uk_totals"),
        ]
    )

    assert _read_units(conversation, "us_oda", "uk_oda") == [_IN_2022, _CONSTANT_2024]


def _shown(conversation: _Conversation) -> list[dict[str, Any]]:
    """The money the turn records once the plan of `conversation` has run."""
    money = plan_money(conversation.state, conversation.plan, ())
    return with_money((), [each.shown for each in money])


def _money(*units: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Money shown in each of `units`, as a turn record holds it."""
    return [
        ShownMoney(unit=UnitChoice.model_validate(unit)).model_dump(mode="json") for unit in units
    ]


def _after(conversation: _Conversation, *units: Mapping[str, Any]) -> None:
    """The last earlier turn of `conversation` that showed money used `units`, oldest first."""
    state = conversation.state
    earlier = state.get(ORCHESTRATOR_PRIOR_LEDGER_KEY) or {}
    shown = [{"unit": dict(unit)} for unit in units]
    state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {**earlier, "money_shown": shown}


@pytest.mark.parametrize(
    ("last", "years", "uk", "held", "read_in"),
    [
        pytest.param([_CONSTANT_2024], _YEAR, _UK, None, _CONSTANT_2024, id="one-year"),
        pytest.param(
            [_CONSTANT_2024],
            _YEAR,
            _without_price_bases(_UK),
            None,
            _SERVED_CURRENT,
            id="a-read-lacks-it",
        ),
        pytest.param(
            [_SERVED_CURRENT], _TREND_YEARS, _UK, None, _SERVED_CURRENT, id="current-then-a-trend"
        ),
        pytest.param(
            [_SERVED_CURRENT],
            _TREND_YEARS,
            _UK,
            _CONSTANT_2024,
            _CONSTANT_2024,
            id="data-in-the-plan-first",
        ),
        pytest.param(
            [_CONSTANT_2024, _SERVED_CURRENT],
            _YEAR,
            _UK,
            None,
            _CONSTANT_2024,
            id="a-turn-in-both",
        ),
        pytest.param(
            [_CONSTANT_2024, _SERVED_CURRENT],
            _YEAR,
            _without_price_bases(_UK),
            None,
            _SERVED_CURRENT,
            id="a-turn-in-both-and-a-read-lacks-one",
        ),
        pytest.param(
            [_IN_2022],
            _YEAR,
            _UK,
            None,
            _IN_2022,
            id="a-base-year-the-user-named-holds-for-the-next-countrys-aid",
        ),
    ],
)
async def test_a_plan_over_new_data_takes_the_unit_the_last_money_was_shown_in(
    last: list[dict[str, Any]],
    years: Period,
    uk: StubDataset,
    held: dict[str, Any] | None,
    read_in: dict[str, Any],
) -> None:
    conversation = await _conversation(_US, uk)
    _after(conversation, *last)
    if held is not None:
        _decide(conversation.state, _US, decided(UnitChoice.model_validate(held), source="default"))

    await conversation.propose(
        [
            _dataset(period=years),
            _uk(period=years),
            _totals(),
            _totals(input_id="uk_oda", requirement_id="uk_totals"),
        ]
    )

    assert _read_units(conversation, "us_oda", "uk_oda") == [read_in] * 2
    money = plan_money(conversation.state, conversation.plan, ())
    told = moved_prices(conversation.state, money)
    assert [", as " in each for each in told] == [read_in in last]
    assert "USD" not in told[0]


@pytest.mark.parametrize(
    ("first", "carried", "chosen", "then", "read_in", "said"),
    [
        pytest.param(_YEAR, None, None, _TREND_YEARS, _CONSTANT_2024, True, id="default-year"),
        pytest.param(_YEAR, None, None, _YEAR, _SERVED_CURRENT, False, id="another-year"),
        pytest.param(_YEAR, None, "words", _TREND_YEARS, _SERVED_CURRENT, False, id="words"),
        pytest.param(
            _YEAR, None, "search", _TREND_YEARS, _CONSTANT_2024, True, id="the-models-words"
        ),
        pytest.param(_YEAR, None, "pick", _TREND_YEARS, _SERVED_CURRENT, False, id="pick"),
        pytest.param(
            _YEAR, _SERVED_CURRENT, None, _TREND_YEARS, _SERVED_CURRENT, False, id="carried-over"
        ),
        pytest.param(_TREND_YEARS, None, None, _YEAR, _CONSTANT_2024, False, id="trend-first"),
    ],
)
async def test_a_follow_up_keeps_the_last_answers_prices_unless_they_were_one_years_default(
    first: Period,
    carried: dict[str, Any] | None,
    chosen: str | None,
    then: Period,
    read_in: dict[str, Any],
    said: bool,
) -> None:
    with user_message("US aid in current dollars" if chosen == "words" else "US aid"):
        asked = await _conversation(_asked_in(_US) if chosen in ("words", "search") else _US)
    if chosen == "pick":
        _decide(asked.state, _US, decided(_CURRENT_CHOICE, source="user"))
    if carried is not None:
        _after(asked, carried)
    await asked.propose([_dataset(period=first), _totals()])
    shown = _shown(asked)

    later = await _conversation(_UK)
    later.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"money_shown": shown}
    await later.propose([_uk(period=then), _totals(input_id="uk_oda")])

    assert _read_units(later, "uk_oda") == [read_in]
    moved = moved_prices(later.state, plan_money(later.state, later.plan, ()))
    assert [", as " in each for each in moved] == [not said]
    if said:
        assert "constant 2024" in moved[0] and "current" in moved[0]


@pytest.mark.parametrize(
    ("dataset", "last", "scope", "years", "read_in"),
    [
        pytest.param(_UK, ShownMoney(unit=_IN_2024), _ONE_YEAR, _YEAR, _IN_2024, id="year"),
        pytest.param(
            _without_price_bases(_UK),
            ShownMoney(unit=_IN_2024),
            _ONE_YEAR,
            _YEAR,
            _CURRENT_CHOICE,
            id="lacks-it",
        ),
        pytest.param(
            _UK,
            ShownMoney(unit=_CURRENT_CHOICE, by_default=True),
            _TREND,
            _FOUND_YEARS,
            _IN_2024,
            id="default-year-then-trend",
        ),
        pytest.param(
            _UK,
            ShownMoney(unit=_CURRENT_CHOICE),
            _TREND,
            _FOUND_YEARS,
            _CURRENT_CHOICE,
            id="chosen-then-trend",
        ),
        pytest.param(
            _in_currency(_UK, "EUR"),
            ShownMoney(unit=_CURRENT_CHOICE, by_default=True),
            _ONE_YEAR,
            _YEAR,
            UnitChoice(currency="EUR", prices=UnitPrices.CURRENT),
            id="euros-after-dollars",
        ),
        pytest.param(
            _in_currency(_UK, "EUR"),
            ShownMoney(unit=_CURRENT_CHOICE),
            _TREND,
            _FOUND_YEARS,
            UnitChoice(currency="EUR", prices=UnitPrices.CURRENT),
            id="euros-over-years-after-current-dollars",
        ),
        pytest.param(
            _in_currency(_UK, "EUR"),
            ShownMoney(unit=_CURRENT_CHOICE, by_default=True),
            _TREND,
            _FOUND_YEARS,
            UnitChoice(currency="EUR", prices=UnitPrices.CONSTANT, base_year=2024),
            id="euros-over-years-after-one-years-dollars",
        ),
        pytest.param(
            _in_currency(_UK, "EUR"),
            ShownMoney(unit=_IN_2024),
            _ONE_YEAR,
            _YEAR,
            UnitChoice(currency="EUR", prices=UnitPrices.CONSTANT, base_year=2024),
            id="euros-after-constant-dollars",
        ),
    ],
)
async def test_a_fetch_and_a_plan_follow_the_last_money_shown_alike(
    dataset: StubDataset,
    last: ShownMoney,
    scope: dict[str, Any],
    years: Period,
    read_in: UnitChoice,
) -> None:
    fetched = await _conversation(dataset, fetches={dataset.id: scope}, last=[last])
    planned = await _conversation(dataset, last=[last])
    uk = _uk(period=years).model_copy(update={"source_spec_id": dataset.id})
    await planned.propose([uk, _totals(input_id="uk_oda")])

    units = [each["unit"] for each in _shown(planned)]
    assert units == [each.unit.model_dump(exclude_none=True) for each in last_money(fetched.state)]
    assert units == [read_in.model_dump(mode="json", exclude_none=True)]


@pytest.mark.parametrize(
    ("message", "read_in"),
    [
        pytest.param("US aid in 2022 in current dollars", _CURRENT_CHOICE, id="the-users"),
        pytest.param("US aid in 2022", _IN_2024, id="the-models"),
    ],
)
async def test_the_users_own_words_win_over_the_last_money_shown(
    message: str, read_in: UnitChoice
) -> None:
    """The model's words give way to it, in a fetch and in a plan."""
    asked, last = _asked_in(_US), [ShownMoney(unit=_IN_2024)]
    with user_message(message):
        fetched = await _conversation(asked, fetches={asked.id: _ONE_YEAR}, last=last)
        planned = await _conversation(asked, last=last)
        await planned.propose([_dataset(period=_YEAR), _totals()])

    assert _read_units(planned, "us_oda") == [read_in.model_dump(mode="json", exclude_none=True)]
    assert [each.unit for each in last_money(fetched.state)] == [read_in]


async def test_the_unit_of_the_last_money_shown_gives_way_to_current_prices() -> None:
    conversation = await _conversation(_US, _UK)
    _after(conversation, _CONSTANT_2024)
    conversation.translation.refused_donor = "GBR"
    conversation.translation.refusal = {"code": "recipe_not_declared", "message": "no deflator"}

    await conversation.propose(
        [_dataset(period=_YEAR), _uk(period=_YEAR), _compare("gap", "us_oda", "uk_oda")]
    )

    assert _read_units(conversation, "us_oda", "uk_oda") == [_SERVED_CURRENT] * 2


async def test_a_plan_shows_the_money_its_answers_are_in() -> None:
    """An answer whose step stopped shows none."""
    apart = await _conversation(_US, _FR)
    await apart.propose([_dataset(), _fr(), _compare("gap", "us_oda", "fr_oda")])
    money = plan_money(apart.state, apart.plan, ())
    assert [each.shown for each in money] == [ShownMoney(unit=_IN_2024)] * 2
    assert plan_money(apart.state, apart.plan, {"gap"}) == []


async def test_a_chart_after_a_ratio_is_not_held_to_the_ratios_prices() -> None:
    """The ratio decides no prices for the data, and shows no money."""
    conversation = await _conversation(_US, _FR)
    await conversation.propose([_dataset(), _fr(), _ratio()])
    assert _read_units(conversation, "us_oda", "fr_oda") == [_SERVED_CURRENT] * 2
    assert [_decision_of(conversation.state, part) for part in (_US, _FR)] == [None, None]
    assert plan_money(conversation.state, conversation.plan, ()) == []

    later = await _conversation(_US)
    later.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {
        "price_decisions": conversation.state.get(ORCHESTRATOR_PRICE_DECISIONS_KEY) or {}
    }
    await later.propose([_dataset(), _totals()])

    assert _read_units(later, "us_oda") == [_CONSTANT_2024]


async def test_prices_that_differ_from_a_ratios_name_the_calculation() -> None:
    conversation = await _conversation(_US)
    taken = ShownMoney(unit=_CURRENT_CHOICE, taken=True)
    conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"money_shown": with_money((), [taken])}
    _decide(conversation.state, _US, _BY_USER)

    await conversation.propose([_dataset(), _totals()])

    money = plan_money(conversation.state, conversation.plan, ())
    (said,) = moved_prices(conversation.state, money)
    assert "calculation" in said and "last ones" not in said


@pytest.mark.parametrize("by_whom", ["rule", "user", "read", "search", "edit"])
def test_kept_prices_are_said_to_follow_the_last_ones_only_where_the_rule_kept_them(
    by_whom: str,
) -> None:
    state: dict[str, Any] = {ORCHESTRATOR_PRIOR_LEDGER_KEY: {"money_shown": _money(_IN_2022)}}
    dataset = _asked_in(_US) if by_whom == "search" else _US
    if by_whom == "user":
        _decide(state, _US, _BY_USER)
    if by_whom == "edit":
        EDITED_PRICES_SLOT.write(state, {_key(_US): _IN_2022})
    part = Part(_key(_US), _US.id, spec_block_view(dataset.part))
    money = PartMoney(part, ShownMoney(unit=_CONSTANT_2022), stated=by_whom == "read")

    assert len(moved_prices(state, [money])) == (by_whom == "rule")


@pytest.mark.parametrize(
    "earlier",
    [pytest.param((), id="first-answer"), pytest.param((_CONSTANT_2024,), id="later-answer")],
)
def test_new_prices_are_compared_with_those_of_an_earlier_answer(
    earlier: tuple[dict[str, Any], ...],
) -> None:
    """The reader has seen none of the figures this turn fetched before."""
    state: dict[str, Any] = {ORCHESTRATOR_PRIOR_LEDGER_KEY: {"money_shown": _money(*earlier)}}
    part = Part(_key(_US), _US.id, spec_block_view(_US.part))
    shown = _CURRENT_CHOICE if earlier else _IN_2024
    show_money(state, [PartMoney(part, ShownMoney(unit=shown))])

    said = moved_prices(state, [PartMoney(part, ShownMoney(unit=_CURRENT_CHOICE))])

    assert len(said) == len(earlier)
    assert all("constant 2024" in each.split(", while ")[1] for each in said)


@pytest.mark.parametrize(
    ("last", "us", "setup", "with_ratio", "reason"),
    [
        pytest.param(
            [ShownMoney(unit=_CURRENT_CHOICE, by_default=True)],
            _US,
            None,
            False,
            price_gate._TREND_PRICES,
            id="one-year-then-several",
        ),
        pytest.param(
            [ShownMoney(unit=_CURRENT_CHOICE)],
            _US,
            "user",
            False,
            price_gate._CHOSEN_PRICES,
            id="chosen",
        ),
        pytest.param(
            [ShownMoney(unit=_IN_2024)],
            _US,
            "beside-other-prices",
            False,
            None,
            id="chosen-for-one-of-two",
        ),
        pytest.param(
            [ShownMoney(unit=_IN_2024)], _without_price_bases(_US), None, False, None, id="lacks-it"
        ),
        pytest.param([ShownMoney(unit=_IN_2024)], _US, "refused", False, None, id="refused"),
        pytest.param([ShownMoney(unit=_IN_2024)], _asked_in(_US), None, False, None, id="searched"),
        pytest.param([ShownMoney(unit=_IN_2024)], _US, None, True, None, id="ratio"),
        pytest.param(
            [ShownMoney(unit=_IN_2024)],
            _without_price_bases(_US),
            None,
            True,
            None,
            id="ratio-of-data-that-lacks-it",
        ),
        pytest.param([ShownMoney(unit=_CURRENT_CHOICE)], _US, "earlier", False, None, id="held"),
        pytest.param(
            [ShownMoney(unit=_CURRENT_CHOICE, by_default=True)],
            _US,
            "earlier",
            False,
            None,
            id="held-after-one-year",
        ),
        pytest.param(
            [ShownMoney(unit=UnitChoice(currency="EUR", prices=UnitPrices.CURRENT))],
            _US,
            None,
            False,
            None,
            id="after-prices-the-data-lacks",
        ),
        pytest.param([ShownMoney(unit=_IN_2024)], _US, "edited", False, None, id="kept-by-an-edit"),
        pytest.param(
            [ShownMoney(unit=_IN_2024), ShownMoney(unit=_CURRENT_CHOICE)],
            _US,
            "added",
            False,
            None,
            id="added-to-data-searched-in-current-prices",
        ),
    ],
)
async def test_a_change_of_prices_gives_its_reason_only_where_that_is_plain(
    last: list[ShownMoney],
    us: StubDataset,
    setup: str | None,
    with_ratio: bool,
    reason: str | None,
) -> None:
    french = {"added": _asked_in(_FR), "beside-other-prices": _without_price_bases(_FR)}
    conversation = await _conversation(us, french.get(setup or "", _FR))
    if setup == "edited":
        await conversation.propose([_dataset(period=_YEAR), _totals()])
        conversation.state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = {}
    if setup == "refused":
        conversation.translation.refusal = {"code": "recipe_not_declared", "message": "none"}
    decisions = {_key(_US): _BY_DEFAULT} if setup == "earlier" else {}
    conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {
        "money_shown": with_money((), last),
        "price_decisions": decisions,
    }
    if setup in ("user", "beside-other-prices"):
        _decide(conversation.state, _US, _BY_USER)
    plan = [_dataset(), _totals(), *([_fr(), _ratio()] if with_ratio else [])]
    if setup == "added":
        _decide(conversation.state, _US, _BY_DEFAULT)
        plan = [_dataset(), _fr(), _sum("both", "us_oda", "fr_oda")]
    if setup == "beside-other-prices":
        plan = [_dataset(), _fr()]

    if setup == "edited":
        await _edit(conversation, plan)
    else:
        await conversation.propose(plan)

    money = plan_money(conversation.state, conversation.plan, ())
    (said,) = moved_prices(conversation.state, money)
    assert said.partition(". ")[2] == (reason or "")


@pytest.mark.parametrize(
    ("asks", "outputs", "by_step"),
    [
        (
            ("US aid in current US dollars", "US aid in constant 2024 US dollars"),
            [("a",), ("b",)],
            False,
        ),
        (
            ("US aid in constant 2024 US dollars", "US aid in current US dollars"),
            [("a",), ("b",)],
            True,
        ),
        (("US aid in current US dollars",), [("a", "b")], True),
        (("US aid in US dollars",), [("a", "b")], False),
    ],
    ids=["as-served", "the-other-way-round", "one-step-of-two", "both-steps"],
)
async def test_an_ask_keeps_its_words_where_its_own_step_serves_the_prices_they_name(
    asks: tuple[str, ...], outputs: list[tuple[str, ...]], by_step: bool
) -> None:
    """The number that tells two steps of one label apart stays on the steps."""
    conversation = await _conversation(_US)
    reads = [("a", _SERVED_CURRENT), ("b", _CONSTANT_2024)]
    await conversation.propose([_dataset(requirement_id=name, unit=unit) for name, unit in reads])
    answered = tuple(AskAnswer(ask=n, outputs=of) for n, of in enumerate(outputs))
    plan = conversation.plan.model_copy(update={"asks": asks, "answered": answered})

    label = "Fetch US total ODA from USA"
    assert [row["label"] for row in card_rows(plan)] == [f"{label} (1)", f"{label} (2)"]
    shown = [label] * len(asks) if by_step else list(asks)
    assert shown_asks(plan) == shown
    assert card_title(plan) in shown


async def test_an_edit_of_the_years_titles_the_plan_by_its_step() -> None:
    """The ask names the years of the first draft, which the edited plan no longer reads."""
    ask = f"US aid, {_TREND_YEARS.start} to {_TREND_YEARS.end}"
    conversation = await _conversation(_US)
    shown = []
    for start in (_TREND_YEARS.start, _TREND_YEARS.start + 1):
        years = Period(start=start, end=_TREND_YEARS.end)
        await conversation.propose(
            [_dataset(period=years)],
            amends_version=conversation.plan.version if shown else None,
        )
        answered = (AskAnswer(ask=0, outputs=("us_oda",)),)
        plan = conversation.plan.model_copy(update={"asks": (ask,), "answered": answered})
        shown.append(card_title(plan))

    assert shown == [ask, "Fetch US total ODA for USA"]


async def test_an_ask_keeps_its_words_while_the_plan_reads_the_years_it_was_first_served() -> None:
    """A change of prices keeps them, a later start does not, and the first years bring them back.
    An amended plan stored without those years goes by its step."""
    ask, label = f"US aid since {_TREND_YEARS.start}", "Fetch US total ODA for USA"
    later = Period(start=_TREND_YEARS.start + 1, end=_TREND_YEARS.end)
    conversation = await _conversation(_US)
    ASKS_SLOT.write(conversation.state, [ask])
    shown = []
    for years, unit in [
        (_TREND_YEARS, _SERVED_CURRENT),
        (_TREND_YEARS, _CONSTANT_2024),
        (later, _CONSTANT_2024),
        (_TREND_YEARS, _CONSTANT_2024),
    ]:
        await conversation.propose(
            [_dataset(period=years, unit=unit)],
            answered=[{"ask": 0, "outputs": ["us_oda"]}],
            amends_version=conversation.plan.version if shown else None,
        )
        shown.append(card_title(conversation.plan))

    assert shown == [ask, ask, label, ask]
    unknown = conversation.plan.model_copy(update={"first_served": None})
    assert card_title(unknown) == label
    assert unknown.amend().first_served is None


async def test_a_draft_moved_before_it_was_translated_goes_by_its_step() -> None:
    """The words made the period of the first draft, whose translation was refused."""
    ask = "US aid over the last thirteen years"
    answered = [AskAnswer(ask=0, outputs=("us_oda",))]
    conversation = await _conversation(_US)
    ASKS_SLOT.write(conversation.state, [ask])
    await conversation.propose([_dataset()], answered=[{"ask": 0, "outputs": ["us_oda"]}])
    shown = conversation.plan
    draft = shown.model_copy(update={"translation": None, "workflow": None})
    later = Period(start=_TREND_YEARS.start + 5, end=_TREND_YEARS.end)

    def titled(amended: Plan, served: Plan) -> str:
        update = {"first_served": amended.first_served, "version": amended.version}
        return card_title(served.model_copy(update=update))

    await conversation.propose([_dataset(period=later)], amends_version=shown.version)
    moved = draft.amend(evidence_requirements=[_dataset(period=later)], answered=answered)
    assert titled(moved, conversation.plan) == "Fetch US total ODA for USA"
    assert titled(draft.amend(), shown) == ask


async def test_the_first_years_of_an_ask_are_kept_by_its_words() -> None:
    """An ask that leaves and returns has the years it first had, and two asks of the same words
    have those of both."""
    conversation = await _conversation(_US)
    ASKS_SLOT.write(conversation.state, ["US aid"])
    await conversation.propose([_dataset()], answered=[{"ask": 0, "outputs": ["us_oda"]}])
    later = Period(start=_TREND_YEARS.start + 1, end=_TREND_YEARS.end)
    one = [AskAnswer(ask=0, outputs=("us_oda",))]

    left = conversation.plan.amend(
        asks=["Aid, by year"], answered=one, evidence_requirements=[_dataset(period=later)]
    )
    back = left.amend(asks=["US aid"], answered=one).amend()
    assert back.first_served == (
        ServedYears(ask="US aid", periods=(_TREND_YEARS,)),
        ServedYears(ask="Aid, by year", periods=(later,)),
    )

    twice = conversation.plan.model_copy(
        update={
            "asks": ("US aid", "US aid"),
            "answered": (*one, AskAnswer(ask=1, outputs=("later",))),
            "evidence_requirements": (
                _dataset(),
                _dataset(requirement_id="later", period=later),
            ),
        }
    )
    assert twice.amend().first_served == (ServedYears(ask="US aid", periods=(_TREND_YEARS, later)),)


async def test_new_data_in_another_currency_gives_no_untrue_reason() -> None:
    """French aid searched in euros, after US aid of one year in US dollars."""
    french = _in_currency(_FR, "EUR")
    conversation = await _conversation(french)
    last = ShownMoney(unit=_CURRENT_CHOICE, by_default=True)
    conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"money_shown": with_money((), [last])}

    await conversation.propose([_fr(french, period=_YEAR), _totals(input_id="fr_oda")])

    money = plan_money(conversation.state, conversation.plan, ())
    (said,) = moved_prices(conversation.state, money)
    assert "EUR" in said and ". " not in said


@pytest.mark.parametrize(
    ("picked", "read_in"),
    [
        pytest.param(False, _SERVED_CURRENT, id="keeps-its-prices"),
        pytest.param(True, _IN_2022, id="the-users-pick-first"),
    ],
)
async def test_an_edited_plan_keeps_the_prices_it_states(
    picked: bool, read_in: dict[str, Any]
) -> None:
    """A plan of one year in current prices, though the conversation has charted its data in
    constant ones since, takes more years and a country in current prices."""
    conversation = await _conversation(_US, _UK)
    await conversation.propose([_dataset(period=_YEAR), _totals()])
    assert _read_units(conversation, "us_oda") == [_SERVED_CURRENT]
    _decide(conversation.state, _US, _BY_USER if picked else _BY_DEFAULT)

    await _edit(conversation, [_dataset(), _uk(), _compare("gap", "us_oda", "uk_oda")])

    assert _read_units(conversation, "us_oda", "uk_oda") == [read_in] * 2
    # The user knows of the prices they picked.
    assert not PRICES_MOVED_SLOT.read(conversation.state)


async def test_an_edit_whose_prices_do_not_serve_what_it_adds_says_they_changed() -> None:
    conversation = await _conversation(_US, _UK)
    _decide(conversation.state, _US, _BY_DEFAULT)
    await conversation.propose([_dataset(), _totals()])
    conversation.translation.refused_donor = "GBR"
    conversation.translation.refusal = {"code": "recipe_not_declared", "message": "no deflator"}

    await _edit(conversation, [_dataset(), _uk(), _compare("gap", "us_oda", "uk_oda")])

    assert _read_units(conversation, "us_oda", "uk_oda") == [_SERVED_CURRENT] * 2
    [said] = PRICES_MOVED_SLOT.read(conversation.state)
    assert "constant 2024" in said and "current" in said
    assert ". " not in said


@pytest.mark.parametrize("operation", ["sum", "comparison"])
@pytest.mark.parametrize("held", ["by-the-user", "by-default"])
async def test_amounts_deflated_by_different_prices_are_combined_in_no_constant_ones(
    monkeypatch: pytest.MonkeyPatch, held: str, operation: str
) -> None:
    """Held in donor and recipient prices by default, both are read in current prices;
    picked by the user, the plan is refused."""
    combined = {
        "sum": _sum("both", "us_oda", "fr_oda"),
        "comparison": _compare("both", "us_oda", "fr_oda"),
    }[operation]
    described = orchestrator_tools.oda_part

    def deflated(dataset_id: str, *, unit_ref: str, provider: str, **facts: Any) -> Any:
        part = described(dataset_id, unit_ref=unit_ref, provider=provider, **facts)
        whose = "recipient" if provider == "country/FRA" else "donor"
        names = [
            {**name, "label": f"{unit_ref}, {whose} prices"} if name["kind"] == "unit" else name
            for name in part["names"]
        ]
        return {**part, "names": names}

    monkeypatch.setattr(orchestrator_tools, "oda_part", deflated)
    conversation = await _conversation(_US, _FR)
    for part in (_US, _FR):
        _decide(conversation.state, part, _BY_USER if held == "by-the-user" else _BY_DEFAULT)
    if held == "by-default":
        await conversation.propose([_dataset(), _fr(), combined])
        for name in ("us_oda", "fr_oda"):
            identity = conversation.identity(conversation.retrieved(name))
            assert _unit_requested(identity) is None, name
        return

    answer = await conversation.propose([_dataset(), _fr(), combined], translated=False)

    referral = answer["translation"]
    assert referral["stop_code"] == "unit_not_served"
    assert "donor prices" in referral["reason"] and "recipient prices" in referral["reason"]


async def test_a_ratio_beside_a_trend_leaves_the_trend_its_prices() -> None:
    """The ratio reads a copy of the part a chart shows."""
    french = _without_price_bases(_FR)
    conversation = await _conversation(_US, _UK, french, fetches={_US_TOTAL_ID: _TREND})

    await conversation.propose(
        [
            _dataset(),
            _fr(french),
            _uk(),
            _ratio(),
            _totals(),
            _totals(input_id="uk_oda", requirement_id="uk_totals"),
        ]
    )

    ((copy_id, origin_id),) = [(c.copy_id, c.origin_id) for c in conversation.plan.share_copies]
    assert origin_id == "us_oda"
    assert _read_units(conversation, "us_oda", copy_id, "fr_oda", "uk_oda") == [
        _CONSTANT_2024,
        _SERVED_CURRENT,
        _SERVED_CURRENT,
        _CONSTANT_2024,
    ]
    # A stored plan loads as it is, and gives back the plan the model wrote.
    stored = Plan.model_validate(conversation.plan.model_dump(mode="json"))
    assert stored == conversation.plan
    written = authored(stored)
    assert written.money_shares == () and copy_id not in {
        r.id for r in written.evidence_requirements
    }


async def test_a_sum_under_a_ratio_is_read_in_the_ratios_prices() -> None:
    conversation = await _conversation(_US, _UK, _FR, fetches={_US_TOTAL_ID: _TREND})

    await conversation.propose(
        [_dataset(), _uk(), _fr(), _sum("both", "us_oda", "uk_oda"), _ratio(top="both")]
    )

    for name in ("us_oda", "uk_oda", "fr_oda"):
        assert _unit_requested(conversation.identity(conversation.retrieved(name))) is None, name


async def test_a_sum_over_the_same_sum_in_other_years_keeps_the_held_unit() -> None:
    conversation = await _conversation(_US, _UK, fetches={_US_TOTAL_ID: _TREND})
    before = [
        _dataset(requirement_id="us_before", period=_OTHER_YEARS),
        _uk().model_copy(update={"id": "uk_before", "period": _OTHER_YEARS}),
        _sum("before", "uk_before", "us_before"),
    ]

    await conversation.propose(
        [
            _dataset(),
            _uk(),
            _sum("both", "us_oda", "uk_oda"),
            *before,
            _ratio("times", top="both", under="before"),
        ]
    )

    for name in ("us_oda", "uk_oda", "us_before", "uk_before"):
        read = conversation.identity(conversation.retrieved(name))
        assert _unit_requested(read) == _CONSTANT_2024, name


async def test_a_division_by_no_money_or_by_the_part_itself_keeps_the_held_unit() -> None:
    people = _unitless(_FR)
    conversation = await _conversation(_US, people, fetches={_US_TOTAL_ID: _TREND})
    earlier = _dataset(requirement_id="us_before", period=_OTHER_YEARS)

    await conversation.propose(
        [
            _dataset(),
            _fr(people),
            earlier,
            _ratio("per_head"),
            _ratio("times", under="us_before"),
        ]
    )

    for name in ("us_oda", "us_before"):
        read = conversation.identity(conversation.retrieved(name))
        assert _unit_requested(read) == _CONSTANT_2024, name


@pytest.mark.parametrize("operation", ["compared", "summed"])
async def test_amounts_one_of_which_has_no_constant_prices_are_read_in_current_ones(
    operation: str,
) -> None:
    """The UK part, which no operation combines with the French one, keeps the constant
    prices the conversation holds the US part in."""
    unpriced = _without_price_bases(_FR)
    conversation = await _conversation(_US, _UK, unpriced, fetches={_US_TOTAL_ID: _TREND})
    combined = _compare if operation == "compared" else _sum

    await conversation.propose(
        [
            _dataset(),
            _fr(unpriced),
            _uk(),
            combined("both", "us_oda", "fr_oda"),
            _totals(input_id="uk_oda"),
        ]
    )

    assert _read_units(conversation, "us_oda", "fr_oda", "uk_oda") == [
        _SERVED_CURRENT,
        _SERVED_CURRENT,
        _CONSTANT_2024,
    ]
    assert conversation.unit_edits("FRA") == []
    assert _decision_of(conversation.state, unpriced) is None


def _gross_total() -> StubDataset:
    """US gross aid, whose source names US dollars by another ref than that of `_US`."""
    shape = US_TOTAL_DEFINITION["shape"]
    slots = {**shape["slots"], "nettingBasis": "Gross"}
    definition = {**US_TOTAL_DEFINITION, "shape": {**shape, "slots": slots}}
    sentence = US_TOTAL_SENTENCE.replace("net", "gross")
    return _sourced(
        oda_dataset(minted_id(definition), definition, sentence=sentence, unit_ref="USDollar")
    )


_US_GROSS = _gross_total()


def _gross(dataset: StubDataset) -> DatasetRequirement:
    return _dataset(requirement_id="us_gross", measure="US gross ODA", pin=dataset.id)


@pytest.mark.parametrize(
    ("gross", "pick", "read_in"),
    [
        pytest.param(
            _without_price_bases(_US_GROSS), None, [_SERVED_CURRENT] * 3, id="lacks-constant"
        ),
        pytest.param(
            _without_price_bases(_in_unit(_US_GROSS, _CONSTANT_2022)),
            None,
            [_CONSTANT_2024, _IN_2022, _CONSTANT_2024],
            id="lacks-current",
        ),
        pytest.param(
            _without_price_bases(_US_GROSS),
            decided(_CONSTANT_2022, source="user"),
            [_IN_2022, _SERVED_CURRENT, _IN_2022],
            id="prices-picked",
        ),
    ],
)
async def test_amounts_side_by_side_in_one_table_are_read_in_current_prices(
    gross: StubDataset, pick: dict[str, Any] | None, read_in: list[dict[str, Any]]
) -> None:
    """The table holds US aid net and gross, and a comparison holds UK aid to the US prices."""
    conversation = await _conversation(_US, _UK, gross)
    if pick is not None:
        _decide(conversation.state, _US, pick)

    await conversation.propose(
        [
            _dataset(),
            _gross(gross),
            _uk(),
            JoinRequirement(id="table", left_id="us_oda", right_id="us_gross"),
            _compare("gap", "us_oda", "uk_oda"),
        ]
    )

    assert _read_units(conversation, "us_oda", "us_gross", "uk_oda") == read_in


@pytest.mark.parametrize(
    ("named", "read_in"),
    [("current", [_SERVED_CURRENT] * 2), ("constant 2022", [_IN_2022, _CONSTANT_2024])],
)
async def test_an_amount_beside_one_whose_prices_were_named_joins_it_only_in_current_prices(
    named: str, read_in: list[dict[str, Any]]
) -> None:
    net = _US if named == "current" else _in_unit(_US, _CONSTANT_2022)
    with user_message(f"US aid in {named} dollars, beside gross aid"):
        conversation = await _conversation(_asked_in(net), _US_GROSS)
        await conversation.propose(
            [
                _dataset(pin=net.id),
                _gross(_US_GROSS),
                JoinRequirement(id="table", left_id="us_oda", right_id="us_gross"),
            ]
        )

    assert _read_units(conversation, "us_oda", "us_gross") == read_in


async def test_a_draft_reads_an_amount_a_join_moves_in_current_prices() -> None:
    gross = _without_price_bases(_US_GROSS)
    conversation = await _conversation(_US, gross)
    ASKS_SLOT.write(conversation.state, ["Question"])
    over = {"from": str(_TREND_YEARS.start), "to": str(_TREND_YEARS.end)}

    def codes(unit: Mapping[str, Any]) -> list[str]:
        steps = [
            {"id": "net", "op": "read", "spec": _US.id, "unit": unit, **over},
            {"id": "gross", "op": "read", "spec": gross.id, **over},
            {"id": "table", "op": "join", "of": "net", "with": "gross", "ask": 0},
        ]
        with pytest.raises(DraftError) as raised:
            lower(Draft.model_validate({"steps": steps}), Readings.from_state(conversation.state))
        return [problem.code for problem in raised.value.problems if problem.step == "net"]

    assert codes(_SERVED_CURRENT) == ["field_not_taken"]
    assert codes(_CONSTANT_2024) == ["unit_not_in_reading"]


async def test_a_table_moved_to_current_prices_says_so_where_others_were_asked_or_shown() -> None:
    gross = _without_price_bases(_US_GROSS)
    plan = [
        _dataset(),
        _gross(gross),
        JoinRequirement(id="table", left_id="us_oda", right_id="us_gross"),
    ]
    with user_message("US aid, net and gross, in one table, in constant dollars"):
        conversation = await _conversation(_US, gross)
        await conversation.propose(plan)
        asked = prices_not_as_asked(conversation.state, conversation.plan)
    shown = await _conversation(_US, gross, last=[ShownMoney(unit=_IN_2024)])
    await shown.propose(plan)

    assert len(asked) == 1
    assert _read_units(conversation, "us_oda", "us_gross") == [_SERVED_CURRENT] * 2
    assert moved_prices(shown.state, plan_money(shown.state, shown.plan, ()))


async def test_a_unit_the_plan_states_governs_the_amounts_it_is_combined_with() -> None:
    conversation = await _conversation(_US, _UK, _FR, fetches={_US_TOTAL_ID: _TREND})

    await conversation.propose(
        [
            _dataset(requirement_id="us_before", period=_OTHER_YEARS),
            _uk(unit=_CURRENT),
            _fr(),
            _fr(requirement_id="fr_again", period=_OTHER_YEARS),
            _sum("uk_and_fr", "uk_oda", "fr_oda"),
            _sum("us_and_fr", "us_before", "fr_again"),
        ]
    )

    names = ("us_before", "uk_oda", "fr_oda", "fr_again")
    assert _read_units(conversation, *names) == [_SERVED_CURRENT] * 4


async def test_a_decision_whose_unit_cannot_be_read_refers_the_plan_back() -> None:
    """US total ODA holds a default whose unit the harness cannot read. It
    stays decided, so the plan is referred back as `serve_part` refuses a
    fetch of it, and the UK part summed with it is never paired."""
    conversation = await _conversation(_US, _UK)
    unreadable = {**decided(_CURRENT_CHOICE, source="default"), "unit": {"currency": "USD"}}
    _decide(conversation.state, _US, unreadable)

    answer = await conversation.propose(
        [_dataset(), _uk(), _sum("both", "us_oda", "uk_oda")], translated=False
    )

    referral = answer["translation"]
    assert (referral["kind"], referral["requirement_id"], referral["stop_code"]) == (
        "requirement_unmeetable",
        "us_oda",
        "unit_not_served",
    )
    assert _decision_of(conversation.state, _UK) is None


@pytest.mark.parametrize("held", ["by-default", "by-the-user"])
async def test_a_sum_with_a_part_no_series_serves_is_read_in_current_prices_unless_picked(
    held: str,
) -> None:
    """Search refuses the UK part in the constant prices held for the US one. The user's own
    pick gives way to none: the plan is referred back with a way on, and writes nothing."""
    conversation = await _conversation(_US, _UK, fetches={_US_TOTAL_ID: _TREND})
    if held == "by-the-user":
        _decide(conversation.state, _US, _BY_USER)
    detail = "Constant prices in this currency work with base year 2015."
    conversation.translation.refused_donor = "GBR"
    conversation.translation.refusal = {"code": "rate_coverage_gap", "message": detail}
    plan = [_dataset(), _uk(), _sum("both", "us_oda", "uk_oda")]

    answer = await conversation.propose(plan, translated=held == "by-default")

    if held == "by-default":
        assert _read_units(conversation, "us_oda", "uk_oda") == [_SERVED_CURRENT] * 2
        return
    referral = answer["translation"]
    assert (referral["kind"], referral["requirement_id"]) == ("requirement_unmeetable", "uk_oda")
    assert referral["partners"] == ["us_oda"]
    [problem] = translation_problems(referral, ("us_oda", "uk_oda", "both"))
    assert detail.rstrip(".") in problem["say"]
    assert referral["unit_refused"]["way_on"] in problem["say"]
    assert referral["unit_refused"]["gap"] == UNITS_APART_REASON
    assert _decision_of(conversation.state, _UK) is None
    assert _UK.id not in (conversation.state.get(PRICE_SERIES_KEY) or {})


async def test_a_resolve_never_issued_is_referred_as_the_entry_out_of_time() -> None:
    """The planner entry has no time left to resolve the series of the
    decided part. The plan is referred back as discovery unavailable, marked
    `not_issued`, and the repeat guard records nothing."""
    conversation = await _conversation(_US, fetches={_US_TOTAL_ID: _TREND})
    conversation.translation.raises = NoTimeLeftError("no time left")

    answer = await conversation.propose(
        [_dataset(period=_OTHER_YEARS), _totals()], translated=False
    )

    referral = answer["translation"]
    assert (referral["kind"], referral["requirement_id"], referral.get("not_issued")) == (
        "discovery_unavailable",
        "us_oda",
        True,
    )
    assert not conversation.state.get(COMPILE_FAILURES_STATE_KEY)


async def test_a_moved_read_is_the_series_own_source() -> None:
    """US total ODA was searched as a family of StatVars stating an exact
    publisher code; its series in constant 2024 US dollars, resolved over
    other years, serves one StatVar and states no code. The plan's retrieval
    reads the series as Search states it: no exact code, and no StatVar
    reading for the rule to set. A source moved to a series keeps the nodes of
    the members a step leaves out."""
    family = _family(_US)
    assert source_of_answer(family.part).exact_codes == ("ODA_TOTAL",)
    conversation = await _conversation(family, fetches={family.id: _TREND})

    await conversation.propose([_dataset(period=_OTHER_YEARS), _totals()])

    retrieved = conversation.retrieved("us_oda")
    assert retrieved != family.id
    workflow = conversation.plan.workflow
    assert workflow is not None
    (source,) = [source for source in workflow.sources if source.spec_id == retrieved]
    assert (source.exact_codes, source.stat_var_reading_set_by) == ((), None)
    without = (LeftOutNode(name="France", role="recipient", ref="country/FRA"),)
    searched = source.model_copy(update={"left_out_nodes": without})
    assert (await moved_source(searched, resolved_spec(family.part))).left_out_nodes == without


@pytest.mark.parametrize("part_opens", [False, True], ids=["opened-by-the-plan", "as-searched"])
async def test_a_read_moved_back_to_its_searched_prices_keeps_the_side_the_plan_opened(
    part_opens: bool,
) -> None:
    """The part Search found states no provider, and the plan reads its copy opening that
    side in other prices. The edit back to the part's prices opens the side again. A part
    that opens it needs no such edit."""
    window = {"kind": "range", "from": 2020, "to": 2024}
    opened = identity_v2.made(open_roles=["provider"], window=window)
    part = opened if part_opens else identity_v2.made(window=window)
    read = SimpleNamespace(
        source=SimpleNamespace(identity=opened, spec_id="spec_" + "b" * 32),
        part=SimpleNamespace(spec_id="spec_" + "a" * 32),
        block={"spec_id": "spec_" + "a" * 32},
    )
    token = current_recorded_identity.set(lambda _: RecordedIdentity(identity=part))
    try:
        edit = await price_gate._series_wanted(
            cast(Any, read), _CURRENT_CHOICE, _CURRENT_CHOICE, currencies=NO_HELD_CURRENCIES
        )
    finally:
        current_recorded_identity.reset(token)

    side = {} if part_opens else {"open_roles": ["provider"]}
    assert edit == {"base": read.part.spec_id, "set": {"window": window, **side}}


async def test_a_part_decided_as_searched_pairs_its_partner_in_its_served_unit() -> None:
    """A fetch of US total ODA over one year decided it `default_refused`:
    it is read as searched, in current US dollars. A sum pairs UK total ODA,
    undecided, with it, so the UK part is read in current US dollars, as it
    is searched, and decided `default` in them; the US part is not moved."""
    conversation = await _conversation(_US, _UK, fetches={_US_TOTAL_ID: _ONE_YEAR})
    refused = _decision_of(conversation.state, _US)
    assert refused is not None and refused["source"] == "default_refused"

    await conversation.propose([_dataset(), _uk(), _sum("both", "us_oda", "uk_oda")])

    assert _unit_requested(conversation.identity(conversation.retrieved("us_oda"))) is None
    assert conversation.stated_pin("us_oda") == _US_TOTAL_ID
    assert _decision_of(conversation.state, _US) == refused
    decision = _decision_of(conversation.state, _UK)
    assert decision is not None
    assert (decision["source"], UnitChoice.model_validate(decision["unit"])) == (
        "default",
        _CURRENT_CHOICE,
    )


async def test_a_resolved_series_is_kept_as_a_fetch_keeps_it() -> None:
    """The plan's series over other years is resolved, and kept as a fetch
    serving it keeps it: held for the turn under its part, and its block held
    with the turn's as the `/v2` part describing it, which states every scope
    option the series has, so a part listing none is read, not marked unread."""
    conversation = await _conversation(_US, fetches={_US_TOTAL_ID: _TREND})
    conversation.translation.unscoped = True

    await conversation.propose([_dataset(period=_OTHER_YEARS), _totals()])

    retrieved = conversation.retrieved("us_oda")
    held = conversation.state[PRICE_SERIES_KEY][_US_TOTAL_ID]
    assert retrieved in [entry["spec_id"] for entry in held.values() if entry]
    block = conversation.state[ORCHESTRATOR_SPECS_KEY][retrieved]
    assert block[ANSWER_ENTRY_KEY]["dataset"]["id"] == retrieved
    assert SCOPE_UNREAD_BLOCK_KEY not in block


_NAMED_SETS = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "agents" / "search_named_sets.json").read_text()
)


def _dac_origin() -> dict[str, Any]:
    """The block of "the DAC countries that gave the most humanitarian aid in
    2023" once converted (`converted_block`): the `/v2` part describing the dataset
    Search's version 1 block imports to, which lists no unit alternative."""
    return converted_block(_NAMED_SETS["searches"]["rank-dac-humanitarian-2023"]["spec"])


_CONSTANT_USD = UnitChoice.model_validate(_CONSTANT_2024)


async def test_a_series_of_a_part_listing_no_unit_edit_sets_the_unit_on_its_dataset() -> None:
    """The series serving the DAC part, whose block lists no unit alternative, in
    constant 2024 US dollars (`harness.cards.units.series.resolve_series`) is the dataset
    route 5 stores for `{base, set: {unit}}` on the part's dataset, under the id dfo-apis
    names."""
    origin = _dac_origin()
    stored = "spec_" + "e" * 32
    surface = _EditEcho(stored)

    served = await resolve_series(
        surface,  # ty: ignore[invalid-argument-type] -- the one tool a series read calls
        part=origin["spec_id"],
        part_block=origin,
        unit=_CONSTANT_USD,
        scope=None,
        currencies={},
    )

    assert surface.posted == [{"spec_id": origin["spec_id"], "set": {"unit": _CONSTANT_2024}}]
    assert isinstance(served, Served)
    assert served.spec_id == stored


class _EditEcho:
    """data-mcp's `resolve_definition`: each route 5 edit posted is recorded, and
    answered with the recorded `/v2` part describing `stored`."""

    def __init__(self, stored: str) -> None:
        self.stored = stored
        self.posted: list[dict[str, Any]] = []

    async def call_tool(self, *, op, arguments, on_progress=None) -> ToolCallResult:
        del op, on_progress
        self.posted.append(dict(arguments))
        part = copy.deepcopy(_V2_PART)
        part["dataset"] = {"id": self.stored, "href": f"/v2/datasets/{self.stored}"}
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: {"parts": [part]}})


# A recorded route 4 part (`answer-definite-fetch`), and the unit alternative dfo-apis
# lists beside it for its constant 2024 reading, with the ready edit between them.
_V2_PART: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[2]
        / "fixtures"
        / "answers_v2"
        / "answer-definite-fetch.exchanges_0_response_json.json"
    ).read_text()
)["parts"][0]
_V2_CONSTANT_EDIT = {"base": _V2_PART["dataset"]["id"], "set": {"unit": _CONSTANT_2024}}


def _v2_read(*, identity: Mapping[str, Any] | None = None) -> _PlanRead:
    """A plan's read of the recorded `/v2` part, whose block lists its constant 2024
    unit alternative, by a source stating `identity` where given."""
    part_json = {
        **_V2_PART,
        "alternatives": [
            *_V2_PART["alternatives"],
            {
                "relation": "scope",
                "axis": "unit",
                "label": "Constant 2024 US dollars",
                "active": False,
                "available": True,
                "edit": _V2_CONSTANT_EDIT,
            },
        ],
    }
    block = spec_block_view(part_json)
    source = source_from_spec_block(block)
    if identity is not None:
        source = source.model_copy(update={"identity": dict(identity)})
    spec_id = _V2_PART["dataset"]["id"]
    part = Part(key=spec_id, spec_id=spec_id, block=block)
    return _PlanRead(
        id="us_oda",
        selected=source,
        unit=PartUnit(part=part, decision=None, held_under=None, verdict=Unread(), wanted=None),
        pin=spec_id,
    )


async def test_a_plan_read_moved_to_a_series_posts_the_parts_unit_edit() -> None:
    """A plan reads a `/v2` part in constant 2024 US dollars, so its read moves to the
    series serving it (`harness.turn.price_gate._series_source`): the dataset route 5
    stores for the ready edit of the part's unit alternative in that unit, posted as
    dfo-apis offers it, under the id dfo-apis names."""
    stored = "spec_" + "c" * 32
    surface = _EditEcho(stored)

    moved = await _series_source(
        {},
        _v2_read(),
        _CONSTANT_USD,
        surface,  # ty: ignore[invalid-argument-type] -- the one tool a series read calls
        because=_Why(),
    )

    assert surface.posted == [
        {"spec_id": _V2_PART["dataset"]["id"], "set": {"unit": _CONSTANT_2024}}
    ]
    assert not isinstance(moved, UnitNotServed)
    source, served = moved
    assert source.spec_id == served.spec_id == stored
    assert served.edit == {"base": _V2_PART["dataset"]["id"], "set": {"unit": _CONSTANT_2024}}


# A version 1 identity over 2015 to 2020, as the stored records of an earlier build
# state one.
_V1_OVER_YEARS: dict[str, Any] = {
    "identity_version": "spec1",
    "shape": {"kind": "stat_var", "id": "ODA"},
    "requested_window": {"kind": "range", "start_year": 2015, "end_year": 2020},
}


@pytest.mark.parametrize(
    ("identity", "posted"),
    [
        (
            identity_v2.made(window={"kind": "range", "from": 2015, "to": 2020}),
            {"kind": "range", "from": 2015, "to": 2020},
        ),
        (
            identity_v2.made(window={"kind": "all", "include": ["projected"]}),
            {"kind": "all", "include": ["projected"]},
        ),
        (
            identity_v2.made(window={"kind": "latest", "include": ["partial"]}),
            {"kind": "latest", "include": ["partial"]},
        ),
        (_V1_OVER_YEARS, None),
    ],
    ids=["range", "all-with-include", "latest-with-include", "version-1-source"],
)
async def test_a_plan_read_back_in_its_searched_unit_sets_the_sources_window(
    identity: dict[str, Any], posted: dict[str, Any] | None
) -> None:
    """A read whose source is the part over other years, back in the unit the part is
    searched in, is the part with a `/v2` source's window set on route 5, `include`
    kept on every kind. A version 1 source sets no window."""
    surface = _EditEcho("spec_" + "d" * 32)

    moved = await _series_source(
        {},
        _v2_read(identity=identity),
        _CURRENT_CHOICE,
        surface,  # ty: ignore[invalid-argument-type] -- the one tool a series read calls
        because=_Why(),
        searched=_CURRENT_CHOICE,
    )

    windowed = {"set": {"window": posted}} if posted is not None else {}
    assert surface.posted == [{"spec_id": _V2_PART["dataset"]["id"], **windowed}]
    assert not isinstance(moved, UnitNotServed)


async def test_a_moved_pin_replaces_the_copy_it_held() -> None:
    """Admission copied the pin over the plan's years; pricing moves the
    requirement to the series. The copies held are the ones the plan pins:
    the series alone."""
    conversation = await _conversation(_US, fetches={_US_TOTAL_ID: _TREND})

    await conversation.propose([_dataset(period=_OTHER_YEARS), _totals()])

    assert set(WINDOWED_PINS_SLOT.read(conversation.state)) == {conversation.retrieved("us_oda")}


@pytest.mark.parametrize(
    "between", ["edits-alone", "fetch", "stale-fetch", "later-turn", "later-turn-fetch"]
)
async def test_an_edited_plan_keeps_stating_the_dataset_its_priced_copy_was_made_from(
    between: str,
) -> None:
    """Pricing moves the requirement to a copy of its dataset. Each edit of the plan reads
    that copy again and still states the dataset the planner chose, also where a fetch
    between the edits served the copy, or dropped it as stale, and where a later turn
    plans the dataset again."""
    conversation = await _conversation(_US)
    await conversation.propose([_dataset(), _totals()])
    copy = conversation.retrieved("us_oda")
    assert copy != _US_TOTAL_ID
    if between == "stale-fetch":
        # `get_data` answers no read of the copy, so the fetch forgets it.
        price_gate._drop_series(
            conversation.state,
            Served(copy, None, None, price_gate._wanted_link(_US_TOTAL_ID, None, _IN_2024)),
        )

    if between.startswith("later-turn"):
        shown = PIN_SOURCES_SLOT.read(conversation.state)[_US_TOTAL_ID]
        later = _next_turn(ConversationState(conversation_id="c1"), conversation.state, 2)
        conversation.planner.state = later.state
        PIN_SOURCES_SLOT.write(conversation.state, {_US_TOTAL_ID: shown})
        assert own_block(conversation.state, copy) is not None
        if between == "later-turn-fetch":
            await conversation.tools["fetch"](_US_TOTAL_ID, later)
        await conversation.propose([_dataset(), _totals()])
        assert conversation.stated_pin("us_oda") == _US_TOTAL_ID

    for reduction in (Reduction.MEAN, Reduction.SUM):
        if between == "fetch":
            found = await conversation.tools["fetch"](
                _US_TOTAL_ID,
                OrchestratorCall(state=conversation.state, turn_id="turn-1"),
            )
            assert found["unit_served"]["unit"] == _CONSTANT_2024
        await _edit(conversation, [_dataset(), _totals(reduction=reduction)])

        assert conversation.retrieved("us_oda") == copy
        assert conversation.stated_pin("us_oda") == _US_TOTAL_ID


async def test_a_plan_over_the_years_a_fetch_read_states_the_dataset_the_planner_chose() -> None:
    """A fetch served the part's constant-price series over the years the plan reads. The
    plan retrieves that series and states the dataset the planner chose, so an edit to
    other years reads it with no search of the translation's own."""
    found_years = {"window": {"kind": "range", "start_year": 2010, "end_year": 2023}}
    conversation = await _conversation(_US, fetches={_US_TOTAL_ID: found_years})
    (series,) = conversation.fetch_search.stored

    await conversation.propose([_dataset(period=Period(start=2010, end=2023)), _totals()])

    assert conversation.retrieved("us_oda") == series
    stated = conversation.stated_pin("us_oda")
    assert stated == _US_TOTAL_ID

    await _edit(conversation, [_dataset(period=_OTHER_YEARS, pin=stated), _totals()])

    retrieved = conversation.identity(conversation.retrieved("us_oda"))
    assert retrieved["window"] == _window(_OTHER_YEARS)
    assert _unit_requested(retrieved) == _CONSTANT_2024
    assert conversation.stated_pin("us_oda") == _US_TOTAL_ID
    assert conversation.translation.searched == 0


async def test_a_plan_stating_a_dataset_and_its_priced_series_states_the_series_for_both() -> None:
    """An earlier turn served the series for its dataset, a search of this turn found the
    series, and the plan states each. Both requirements retrieve the series, whose one pin
    is the dataset the second states."""
    conversation = await _conversation(_US)
    await conversation.propose([_dataset(), _totals()])
    series = conversation.retrieved("us_oda")
    shown = PIN_SOURCES_SLOT.read(conversation.state)[_US_TOTAL_ID]
    later = _next_turn(ConversationState(conversation_id="c1"), conversation.state, 2)
    conversation.planner.state = later.state
    block = own_block(later.state, series)
    assert block is not None
    found = PinSource(
        provenance_ref=_DAC1_SOURCE["node"],
        block=dict(block),
        answer=dict(block[ANSWER_ENTRY_KEY]),
        definition=dict(conversation.identity(series)),
        settled=True,
    )
    PIN_SOURCES_SLOT.write(later.state, {_US_TOTAL_ID: shown, series: found})
    both = [_dataset(), _dataset(pin=series, requirement_id="us_constant"), _totals()]

    await conversation.propose(both)

    for requirement_id in ("us_oda", "us_constant"):
        assert conversation.requirement(requirement_id).source_spec_id == series
        assert conversation.stated_pin(requirement_id) == series


async def test_a_later_round_of_the_entry_reuses_a_resolved_series() -> None:
    """The first proposal resolves the US series, then is referred back
    because data-mcp could not be reached for the UK series. The amended
    proposal in the same planner entry reads the US series with no
    second resolve."""
    conversation = await _conversation(_US, _UK, fetches={_US_TOTAL_ID: _TREND})
    constant_2024 = UnitChoice.model_validate(_CONSTANT_2024)
    _decide(conversation.state, _UK, decided(constant_2024, source="user"))
    conversation.translation.refused_donor = "GBR"
    conversation.translation.refusal = {
        "code": "upstream_unavailable",
        "message": "busy",
        "retry_mode": "retry_after_delay",
    }
    answer = await conversation.propose(
        [_dataset(period=_OTHER_YEARS), _uk(period=_OTHER_YEARS), _sum("both", "us_oda", "uk_oda")],
        translated=False,
    )
    assert answer["translation"]["kind"] == "surface_unavailable"
    conversation.translation.refusal = None

    await conversation.propose([_totals()], amends_version=answer["version"])

    assert conversation.retrieved("us_oda") in conversation.fetch_search.stored
    assert conversation.unit_edits("USA") == [_CONSTANT_2024]


# --- one unit per part, in order --------------------------------------------


async def test_a_plan_first_read_of_a_part_decides_the_unit_a_later_fetch_reads() -> None:
    conversation = await _conversation(_US)

    await conversation.propose([_dataset(), _totals()])

    assert _read_units(conversation, "us_oda") == [_CONSTANT_2024]
    assert _decision_unit(conversation.state, _US) == ("default", _IN_2024)
    show_money(conversation.state, plan_money(conversation.state, conversation.plan, ()))
    second = _next_turn(ConversationState(conversation_id="c1"), conversation.state, 2)

    found = await conversation.tools["fetch"](_US_TOTAL_ID, second, edit=fetch_edit(_TREND))

    assert found["unit_served"]["source"] == "default"
    assert found["unit_served"]["unit"] == _CONSTANT_2024


@pytest.mark.parametrize(
    ("answer", "ran", "chosen", "kept"),
    [
        pytest.param("total", True, False, True, id="shown"),
        pytest.param("total", False, False, False, id="stopped"),
        pytest.param("share", True, False, False, id="share"),
        pytest.param("total", False, True, True, id="stopped-user"),
    ],
)
async def test_a_plans_default_prices_last_once_its_figures_were_shown(
    answer: str, ran: bool, chosen: bool, kept: bool
) -> None:
    conversation = await _conversation(_US, _UK)
    share = ShareOfRequirement(
        id="share",
        numerator=RequirementSide(input_id="us_oda"),
        denominator=RequirementSide(input_id="uk_oda"),
    )
    await conversation.propose(
        [_dataset(), _totals()] if answer == "total" else [_dataset(), _uk(), share]
    )
    assert (_decision_of(conversation.state, _US) is None) is (answer == "share")
    if chosen:
        _decide(conversation.state, _US, _BY_USER)
    if ran:
        show_money(conversation.state, plan_money(conversation.state, conversation.plan, ()))

    turn = ConversationState(conversation_id="c1")
    keep_turn_records(turn, conversation.state)

    assert (_key(_US) in turn.turn.price_decisions) is kept


async def test_a_stated_read_holds_its_part_unstated_reads_in_its_unit() -> None:
    """The plan reads US total ODA, undecided, in constant 2022 US dollars
    as it states, which Search finds, and again pinned over other years
    stating no unit. One part is read in one unit: the unstated read takes
    the stated one, and the part is decided `default` in it."""
    conversation = await _conversation(_US, found=[_in_unit(_US, _CONSTANT_2022)])
    constant_2022 = Unit(currency="USD", prices="constant", base_year=2022)

    await conversation.propose(
        [
            _dataset(requirement_id="us_constant", unit=constant_2022, pin=None),
            _totals(input_id="us_constant", requirement_id="constant_totals"),
            _dataset(period=_OTHER_YEARS),
            _totals(),
        ]
    )

    identity = conversation.identity(conversation.retrieved("us_oda"))
    assert UnitChoice.model_validate(_unit_requested(identity)) == _CONSTANT_2022
    assert conversation.requirement("us_constant").unit == constant_2022
    decision = _decision_of(conversation.state, _US)
    assert decision is not None
    assert (decision["source"], UnitChoice.model_validate(decision["unit"])) == (
        "default",
        _CONSTANT_2022,
    )


async def test_reads_of_one_part_under_two_spec_ids_read_its_one_decision() -> None:
    """A fetch decided US total ODA `default` in constant 2024 US dollars;
    the user picked constant 2022 US dollars for its spec_id when no block
    of it was in reach, so the pick is held under the spec_id. The plan
    reads the part pinned, and through Search over other years under
    another spec_id: both reads take the user's pick, which is then held
    under the part's key."""
    other = _other_window(_US, _OTHER_YEARS)
    conversation = await _conversation(_US, fetches={_US_TOTAL_ID: _TREND}, found=[other])
    state = conversation.state
    state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = {
        **state[ORCHESTRATOR_PRICE_DECISIONS_KEY],
        _US_TOTAL_ID: decided(_CONSTANT_2022, source="user"),
    }

    await conversation.propose(
        [
            _dataset(),
            _totals(),
            _dataset(requirement_id="us_found", pin=None, period=_OTHER_YEARS),
            _totals(input_id="us_found", requirement_id="found_totals"),
        ]
    )

    for requirement_id in ("us_oda", "us_found"):
        identity = conversation.identity(conversation.retrieved(requirement_id))
        assert UnitChoice.model_validate(_unit_requested(identity)) == _CONSTANT_2022
    key = _key(_US)
    held = state[ORCHESTRATOR_PRICE_DECISIONS_KEY][key]
    assert (held["source"], UnitChoice.model_validate(held["unit"])) == ("user", _CONSTANT_2022)


async def test_a_decision_made_while_the_plan_compiled_prices_it_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another `propose_plan` in the same planner response records US total
    ODA `default` in constant 2024 US dollars while this plan, priced with
    the part undecided, compiles. The plan is priced again and reads the
    part in the unit the record holds."""
    conversation = await _conversation(_US)
    constant_2024 = UnitChoice.model_validate(_CONSTANT_2024)
    compiles = 0

    def compiled(**kwargs: Any) -> Any:
        nonlocal compiles
        compiles += 1
        if compiles == 1:
            _decide(conversation.state, _US, decided(constant_2024, source="default"))
        return compile_plan(**kwargs)

    monkeypatch.setattr(core, "compile_plan", compiled)

    await conversation.propose([_dataset(), _totals()])

    identity = conversation.identity(conversation.retrieved("us_oda"))
    assert UnitChoice.model_validate(_unit_requested(identity)) == constant_2024
    decision = _decision_of(conversation.state, _US)
    assert decision is not None and decision["source"] == "default"
    assert UnitChoice.model_validate(decision["unit"]) == constant_2024


def test_two_unit_refusals_of_one_translation_are_two_failures() -> None:
    """The repeat guard tells two refusals of one translation apart by what
    they refuse."""
    translation = Translation(
        operations=(RetrieveOperation(id="us", requirement_id="us_oda", spec_id=_US_TOTAL_ID),),
        terminal=("us",),
    )
    first = unit_not_served(UnitNotServed("us_oda", "no series", partners=("uk_oda",)))
    second = unit_not_served(UnitNotServed("us_oda", "no series", partners=("fr_oda",)))

    assert _failure_fingerprint(translation, first) != _failure_fingerprint(translation, second)


async def test_a_series_search_answers_as_no_one_dataset_is_refused_for_that_fault() -> None:
    """Search answers the series of the part in the unit the user chose with no one dataset:
    the plan is referred back for that fault, not for another dataset."""
    conversation = await _conversation(_US)
    _decide(conversation.state, _US, _USER_2022)
    from harness.cards.units.series import PART_FAULTS  # noqa: PLC0415 -- see below

    # Imported here so the rest of this module runs on a tree without it.
    conversation.translation.undefinite = True

    answer = await conversation.propose(
        [_dataset(period=_OTHER_YEARS), _totals()], translated=False
    )

    reason = answer["translation"]["reason"]
    assert PART_FAULTS[PartFault.NOT_DEFINITE].rstrip(".") in reason
    assert PART_FAULTS[PartFault.ANOTHER_DATASET].rstrip(".") not in reason


# --- every key a plan reads takes one unit and records the first read ------


def _currency_of(value: Any, currency: str) -> Any:
    """`value`, read from a block served in US dollars, served in `currency`."""
    return json.loads(
        json.dumps(value)
        .replace('"USD"', f'"{currency}"')
        .replace("CurrencyUSD", f"Currency{currency}")
    )


def _decision_unit(state: Any, block: Mapping[str, Any]) -> tuple[str, UnitChoice | None]:
    decision = _decision_of(state, block)
    assert decision is not None
    unit = UnitChoice.model_validate(decision["unit"]) if decision["unit"] else None
    return decision["source"], unit


async def test_a_plan_read_of_one_year_decides_the_part_as_searched_for_the_turn() -> None:
    """A plan reads US total ODA over one year, its first read: the part is
    decided `default_refused` in the current US dollars it is searched in.
    A trend fetch of it later in the turn reads it as searched too."""
    conversation = await _conversation(_US)

    await conversation.propose([_dataset(period=Period(start=2022, end=2022)), _totals()])

    assert _decision_unit(conversation.state, _US) == ("default_refused", _CURRENT_CHOICE)
    call = OrchestratorCall(state=conversation.state, turn_id="turn-1")
    await conversation.tools["fetch"](_US_TOTAL_ID, call, edit=fetch_edit(_TREND))
    assert _unit_requests(conversation.fetch_search) == []


async def test_a_refused_parts_unstated_read_takes_the_unit_the_plan_states() -> None:
    """The refused default lasts the turn, and the unit the plan read the part in replaces
    it, so a later card of the part shows the same prices."""
    constant = _in_unit(_US, _CONSTANT_2022)
    conversation = await _conversation(_US, found=[constant])
    _decide(
        conversation.state,
        _US,
        decided(_CURRENT_CHOICE, source="default_refused", reason="one period"),
    )

    await conversation.propose(
        [
            _dataset(requirement_id="us_constant", unit=_STATED_2022, pin=None),
            _totals(input_id="us_constant", requirement_id="constant_totals"),
            _dataset(period=_OTHER_YEARS),
            _totals(),
        ]
    )

    assert _read_units(conversation, "us_oda") == [_IN_2022]
    assert _decision_unit(conversation.state, _US) == ("default", _CONSTANT_2022)


@pytest.mark.parametrize("period", [_TREND_YEARS, _YEAR], ids=["trend", "one-year"])
async def test_two_undecided_parts_searched_in_different_currencies_are_summed_in_dollars(
    period: Period,
) -> None:
    uk_in_pounds = _in_currency(_UK, "GBP")
    conversation = await _conversation(_US, uk_in_pounds)
    conversation.translation.currencies["GBR"] = "GBP"
    uk = _dataset(
        requirement_id="uk_oda",
        measure="UK total ODA",
        pin=uk_in_pounds.id,
        donor="GBR",
        period=period,
    )

    await conversation.propose([_dataset(period=period), uk, _sum("both", "us_oda", "uk_oda")])

    unit = _IN_2024 if period is _TREND_YEARS else _CURRENT_CHOICE
    stated = unit.model_dump(mode="json", exclude_none=True)
    assert _read_units(conversation, "us_oda", "uk_oda") == [stated] * 2
    assert _decision_unit(conversation.state, uk_in_pounds) == ("default", unit)


async def test_a_part_whose_prices_are_never_open_pairs_an_open_part_in_its_unit() -> None:
    """French total ODA is served only in constant 2022 US dollars, with no
    price bases listed; US total ODA, undecided and open, is summed with
    it. The French part holds its unit, so the US part is read in it."""
    fixed = _without_price_bases(_in_unit(_FR, _CONSTANT_2022))
    conversation = await _conversation(_US, fixed)

    await conversation.propose([_dataset(), _fr(fixed), _sum("both", "us_oda", "fr_oda")])

    us_identity = conversation.identity(conversation.retrieved("us_oda"))
    assert UnitChoice.model_validate(_unit_requested(us_identity)) == _CONSTANT_2022
    assert _decision_unit(conversation.state, _US) == ("default", _CONSTANT_2022)
    assert _decision_of(conversation.state, fixed) is None


async def test_a_part_the_plan_reads_only_in_a_stated_unit_is_decided_as_searched() -> None:
    """The plan reads US total ODA, undecided, only through a requirement
    stating current US dollars: as a fetch naming its unit does, the part
    is decided `default_refused` in that unit for the turn."""
    conversation = await _conversation(_US)

    await conversation.propose([_dataset(unit=_CURRENT), _totals()])

    assert _decision_unit(conversation.state, _US) == ("default_refused", _CURRENT_CHOICE)


async def test_amounts_the_user_picked_two_units_for_are_not_summed() -> None:
    conversation = await _conversation(_US, _FR)
    _decide(conversation.state, _US, _BY_USER)
    _decide(conversation.state, _FR, decided(_CURRENT_CHOICE, source="user"))

    answer = await conversation.propose(
        [_dataset(), _fr(), _sum("both", "us_oda", "fr_oda")], translated=False
    )

    referral = answer["translation"]
    assert (referral["kind"], referral["stop_code"]) == (
        "requirement_unmeetable",
        "unit_not_served",
    )
    assert {referral["requirement_id"], *referral["partners"]} == {"us_oda", "fr_oda"}
    assert referral["unit_refused"]["gap"] == UNITS_APART_REASON

    repaired = await _conversation(_US, _FR)
    _decide(repaired.state, _US, _BY_USER)
    _decide(repaired.state, _FR, decided(_CURRENT_CHOICE, source="user"))
    await repaired.propose(
        [_dataset(unit=_CURRENT), _fr(unit=_CURRENT), _sum("both", "us_oda", "fr_oda")]
    )
    assert _read_units(repaired, "us_oda", "fr_oda") == [_SERVED_CURRENT] * 2


async def test_an_amendment_after_the_users_pick_reads_a_pinned_copy_in_the_pick() -> None:
    """A plan pinned US total ODA's constant 2024 series over other years,
    the part's default. The user then picks current US dollars, and an
    amendment of the plan reads the part in them, not in the copy's unit."""
    conversation = await _conversation(_US, fetches={_US_TOTAL_ID: _TREND})
    answer = await conversation.propose([_dataset(period=_OTHER_YEARS), _totals()])
    copy = conversation.retrieved("us_oda")
    assert UnitChoice.model_validate(_unit_requested(conversation.identity(copy))) == (
        UnitChoice.model_validate(_CONSTANT_2024)
    )
    _decide(conversation.state, _US, decided(_CURRENT_CHOICE, source="user"))

    await conversation.propose(
        [_totals(reduction=Reduction.MEAN)], amends_version=answer["version"]
    )

    assert _unit_requested(conversation.identity(conversation.retrieved("us_oda"))) is None


async def test_a_decision_moving_during_two_compiles_refers_the_plan_retryably(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each time the plan compiles, another `propose_plan` in the same
    planner response records US total ODA in another unit. After the second
    the plan is referred back as one to propose again, and no plan is
    recorded."""
    conversation = await _conversation(_US)
    units = iter([_CONSTANT_2022, UnitChoice.model_validate(_CONSTANT_2024)])

    def compiled(**kwargs: Any) -> Any:
        key = _key(_US)
        conversation.state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = {
            key: decided(next(units), source="user")
        }
        return compile_plan(**kwargs)

    monkeypatch.setattr(core, "compile_plan", compiled)

    answer = await conversation.propose([_dataset(), _totals()], translated=False)

    referral = answer["translation"]
    assert (referral["kind"], referral["stop_code"]) == ("surface_unavailable", "unit_not_served")
    plan = load_plan(conversation.state)
    assert plan is not None and plan.translation is None


# --- one outcome per state, by fetch and by plan ----------------------------

_USER_2022 = decided(_CONSTANT_2022, source="user")


def _seeded(state: Any, seed: str) -> None:
    """`state` holding the decision `seed` names on US total ODA."""
    key = _key(_US)
    constant_2024 = UnitChoice.model_validate(_CONSTANT_2024)
    held = {
        "default": {key: decided(constant_2024, source="default")},
        "user": {key: decided(_CURRENT_CHOICE, source="user")},
        "default_refused": {
            key: decided(_CURRENT_CHOICE, source="default_refused", reason="one period")
        },
    }
    if seed in held:
        state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = held[seed]
    elif seed == "user-under-spec-id":
        state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {"price_decisions": {_US_TOTAL_ID: _USER_2022}}
    elif seed == "prices-before-decisions":
        state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}


# By state: the unit a fetch and a plan over the same years read in, and the
# decision on record after either, (source, unit) or None.
_OUTCOMES = {
    "undecided": (_CONSTANT_2024, ("default", _CONSTANT_2024)),
    "default": (_CONSTANT_2024, ("default", _CONSTANT_2024)),
    "user": (None, ("user", _SERVED_CURRENT)),
    "default_refused": (None, ("default_refused", _SERVED_CURRENT)),
    "user-under-spec-id": (_USER_2022["unit"], ("user", _USER_2022["unit"])),
    "prices-before-decisions": (None, None),
}


@pytest.mark.parametrize("seed", list(_OUTCOMES))
async def test_a_fetch_and_a_plan_read_a_part_by_one_answer(seed: str) -> None:
    """Each reads the unit the record holds, or records the one it chose."""
    unit, after = _OUTCOMES[seed]

    fetched = await _conversation(_US)
    _seeded(fetched.state, seed)
    call = OrchestratorCall(state=fetched.state, turn_id="turn-1")
    await fetched.tools["fetch"](_US_TOTAL_ID, call, edit=fetch_edit(_TREND))
    requested = [_unit_set(body) for body in _unit_requests(fetched.fetch_search)]
    assert requested == ([unit] if unit else [])

    planned = await _conversation(_US)
    _seeded(planned.state, seed)
    await planned.propose([_dataset(), _totals()])
    assert _unit_requested(planned.identity(planned.retrieved("us_oda"))) == unit

    for conversation in (fetched, planned):
        decision = price_decision(conversation.state, _key(_US), _US_TOTAL_ID)
        assert (decision and (decision["source"], decision["unit"])) == after


async def test_two_units_the_plan_states_go_to_the_compiler() -> None:
    """The compile's own unit repair answers, and no read moves to one form."""
    constant = _in_unit(_US, _CONSTANT_2022)
    conversation = await _conversation(constant, _FR)

    answer = await conversation.propose(
        [
            _dataset(unit=_STATED_2022, pin=constant.id),
            _fr(unit=_CURRENT),
            _sum("both", "us_oda", "fr_oda"),
        ],
        translated=False,
    )

    referral = answer["translation"]
    assert referral.get("stop_code") is None
    assert "partners" not in referral
    assert conversation.unit_edits("FRA") == []


async def test_a_conversation_taking_no_default_prices_only_the_users_pick() -> None:
    """A conversation recorded before price decisions: the user picked
    constant 2022 US dollars for US total ODA, and French total ODA, open
    and undecided, takes no default. The plan reads the US part in the
    user's pick and the French part as discovered, decides nothing, and
    leaves the sum of two units to the compile's own referral."""
    conversation = await _conversation(_US, _FR)
    conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}
    _decide(conversation.state, _US, _USER_2022)

    answer = await conversation.propose(
        [_dataset(), _fr(), _sum("both", "us_oda", "fr_oda")], translated=False
    )

    referral = answer["translation"]
    assert referral.get("stop_code") is None
    posted = [p for p in conversation.translation.posted if _unit_set(p)]
    assert [_unit_set(p) for p in posted] == [_USER_2022["unit"]]
    assert conversation.binds(posted[0], "USA")
    assert _decision_of(conversation.state, _FR) is None


async def test_a_conversation_taking_no_default_reads_a_picked_part_in_the_pick() -> None:
    """A conversation recorded before price decisions, where the user picked
    constant 2022 US dollars for US total ODA: a plan over the part reads it
    in the pick, as every fetch of it does."""
    conversation = await _conversation(_US)
    conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}
    _decide(conversation.state, _US, _USER_2022)

    await conversation.propose([_dataset(), _totals()])

    identity = conversation.identity(conversation.retrieved("us_oda"))
    assert _unit_requested(identity) == _USER_2022["unit"]


async def test_a_conversation_taking_no_default_leaves_an_unpicked_plan_as_discovered() -> None:
    """A conversation recorded before price decisions: a plan pins the
    constant 2024 series a fetch once served US total ODA through, and the
    part was never picked. The plan reads the series it pins, decides
    nothing, and resolves nothing."""
    constant_2024 = UnitChoice.model_validate(_CONSTANT_2024)
    series = _in_unit(_US, constant_2024)
    conversation = await _conversation(_US, series)
    link = {"part": _US_TOTAL_ID, "unit": _CONSTANT_2024, "sibling": None, "facets": None}
    conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {
        PRICES_BEFORE_DECISIONS: True,
        "unit_defaults": {series.id: [link]},
    }

    await conversation.propose([_dataset(pin=series.id), _totals()])

    retrieved = conversation.identity(conversation.retrieved("us_oda"))
    assert UnitChoice.model_validate(_unit_requested(retrieved)) == constant_2024
    assert _decision_of(conversation.state, _US) is None


@pytest.mark.parametrize("french_pick", [None, _USER_2022], ids=["unpicked", "picked-elsewhere"])
async def test_a_conversation_taking_no_default_pairs_two_forms_of_one_unit(
    french_pick: dict[str, Any] | None,
) -> None:
    """A conversation recorded before price decisions: the plan states
    current US dollars on US total ODA, served by ref, and on French total
    ODA, pinned to its series requesting them, and compares the two. No US
    read is picked, and the French pick, where the user made one, governs
    no read the plan leaves unstated. No read moves, nothing is kept, and the
    compile pairs the two forms."""
    fr_current = _in_unit(_FR, _CURRENT_CHOICE)
    conversation = await _conversation(_US, fr_current)
    conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}
    if french_pick is not None:
        _decide(conversation.state, _FR, french_pick)

    await conversation.propose(
        [
            _dataset(unit=_CURRENT),
            _fr(fr_current, unit=_CURRENT),
            _compare("both", "us_oda", "fr_oda"),
        ]
    )

    assert conversation.unit_edits("USA") == []
    assert not conversation.state.get(PRICE_SERIES_KEY)


@pytest.mark.parametrize("before_decisions", [True, False], ids=["old", "new"])
async def test_a_chain_of_reads_in_one_unit_moves_none_of_them(before_decisions: bool) -> None:
    """The user picked current US dollars for French total ODA, read by request. The plan
    compares US with UK total ODA, both served in them by ref, then the UK part with the
    French one. The three are in one unit, so none is read from another series, and Search
    refusing every other US series stops nothing."""
    fr_current = _in_unit(_FR, _CURRENT_CHOICE)
    conversation = await _conversation(_US, _UK, fr_current)
    if before_decisions:
        conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}
    _decide(conversation.state, _FR, decided(_CURRENT_CHOICE, source="user"))
    conversation.translation.refused_donor = "USA"
    conversation.translation.refusal = {"code": "unit_request_unsupported", "message": "no series"}

    await conversation.propose(
        [
            _dataset(unit=_CURRENT),
            _uk(),
            _fr(fr_current),
            _compare("us_uk", "us_oda", "uk_oda"),
            _compare("uk_fr", "uk_oda", "fr_oda"),
        ]
    )

    current = _CURRENT_CHOICE.model_dump(mode="json", exclude_none=True)
    assert [_requested(conversation, name) for name in ("us_oda", "uk_oda", "fr_oda")] == [
        None,
        None,
        current,
    ]


def _unitless(dataset: StubDataset) -> StubDataset:
    """`dataset` served in no unit the harness reads: its part names a unit node that
    names no currency and lists no unit, and route 7 lists no currency for it, a part
    read in no unit."""
    part = {
        **dataset.part,
        "names": [
            {**name, "node": "SomeUnit", "label": "Some unit"} if name["kind"] == "unit" else name
            for name in dataset.part["names"]
        ],
        "alternatives": [
            alternative
            for alternative in dataset.part["alternatives"]
            if alternative.get("axis") != "unit"
        ],
    }
    return replace(dataset, part=part, currencies=())


_STATED_2022 = Unit(currency="USD", prices="constant", base_year=2022)
_STATED_2015 = Unit(currency="USD", prices="constant", base_year=2015)
_STATED_EUR = Unit(currency="EUR", prices="current")


def _alone() -> tuple[list[StubDataset], list[EvidenceRequirement]]:
    return [], [_totals()]


def _beside_a_unitless_part() -> tuple[list[StubDataset], list[EvidenceRequirement]]:
    unitless = _unitless(_UK)
    return [unitless], [_uk(), _compare("both", "us_oda", "uk_oda")]


@pytest.mark.parametrize(
    ("plan_of", "stated_unit", "picked_2022", "before_decisions"),
    [
        pytest.param(_alone, _STATED_2022, False, False, id="alone"),
        pytest.param(_beside_a_unitless_part, _STATED_2022, False, False, id="beside-unitless"),
        pytest.param(_alone, _STATED_2022, False, True, id="alone-before-decisions"),
        pytest.param(_alone, _STATED_2015, True, False, id="other-base-year-than-the-pick"),
        pytest.param(_alone, _STATED_EUR, True, False, id="other-currency-than-the-pick"),
    ],
)
async def test_a_stated_read_out_of_its_unit_moves_by_its_parts_route(
    plan_of: Callable[[], tuple[list[StubDataset], list[EvidenceRequirement]]],
    stated_unit: Unit,
    picked_2022: bool,
    before_decisions: bool,
) -> None:
    """The plan states a unit on US total ODA, pinned to the part served in
    current US dollars, and reads it alone or beside a part read in no unit. The US
    read moves to the series route 5 stores for its stated unit, and alone it
    translates. Where the user picked constant 2022 US dollars and the search showed
    the part's copy in them beside it, a read stating another unit is requested in
    that unit on the part itself: the copy serves the pick's unit only. In a
    conversation recorded before price decisions the read is unpicked, so it keeps
    its pin and the compile refers it."""
    part = _US
    copy_2022 = _in_unit(_US, _CONSTANT_2022)
    partners, requirements = plan_of()
    shown = (part, copy_2022) if picked_2022 else (part,)
    conversation = await _conversation(*shown, *partners)
    if picked_2022:
        _decide(conversation.state, part, decided(_CONSTANT_2022, source="user"))
    if before_decisions:
        conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}
    stated = _dataset(unit=stated_unit)

    answer = await conversation.propose([stated, *requirements], translated=False)

    us_requests = conversation.unit_edits("USA")
    referral = answer.get("translation") or {}
    if before_decisions:
        assert not us_requests
        assert referral["requirement_id"] == "us_oda"
        return
    wanted = UnitChoice.model_validate(stated_unit.model_dump(mode="json"))
    assert us_requests == [wanted.model_dump(mode="json", exclude_none=True)]
    if picked_2022:
        posted = {p["spec_id"] for p in conversation.translation.posted}
        assert copy_2022.id not in posted
    if not partners:
        assert _requested(conversation, "us_oda") == us_requests[0]


async def test_a_stated_only_read_of_a_part_whose_prices_are_never_open_records_nothing() -> None:
    """The plan reads French total ODA, served with no price bases, only
    through a requirement stating current US dollars. No read of the part
    chooses its prices, so nothing is recorded on it."""
    unpriced = _without_price_bases(_FR)
    conversation = await _conversation(unpriced)

    await conversation.propose([_fr(unpriced, unit=_CURRENT), _totals(input_id="fr_oda")])

    assert _decision_of(conversation.state, unpriced) is None


# --- one unit in two forms ---------------------------------------------------


def _requested(conversation: _Conversation, requirement_id: str) -> Any:
    return _unit_requested(conversation.identity(conversation.retrieved(requirement_id)))


def _compare(requirement_id: str, left: str, right: str) -> ComparisonRequirement:
    return ComparisonRequirement(
        id=requirement_id,
        minuend=RequirementSide(input_id=left),
        subtrahend=RequirementSide(input_id=right),
    )


async def test_a_share_of_one_unit_under_two_refs_is_read_as_served() -> None:
    """Two sources name current US dollars by two refs, which are one unit."""
    total = _restated(_FR, _FR.id, _FR.definition, unit_ref="USDollar")
    conversation = await _conversation(_US, total)

    await conversation.propose([_dataset(), _fr(total), _share(under="fr_oda")])

    assert [_requested(conversation, name) for name in ("us_oda", "fr_oda")] == [None, None]


async def test_a_part_read_by_request_beside_its_partner_records_its_own_route() -> None:
    """US total ODA, undecided, is shown beside its copy in constant 2022 US dollars;
    French total ODA, which the user picked in them, is read by request. The US part
    is read once, through a unit edit, and decided `default` on its own route, the unit
    edit, the copy beside it read by no edit."""
    part = _US
    copy_2022 = _in_unit(_US, _CONSTANT_2022)
    fr_constant = _in_unit(_FR, _CONSTANT_2022)
    conversation = await _conversation(part, copy_2022, fr_constant)
    _decide(conversation.state, _FR, _USER_2022)

    await conversation.propose([_dataset(), _fr(fr_constant), _sum("both", "us_oda", "fr_oda")])

    # A series of the US part: an edit setting a unit on it, or one of the copy beside it.
    us_series = [
        p
        for p in conversation.translation.posted
        if conversation.binds(p, "USA") and (_unit_set(p) or p["spec_id"] == copy_2022.id)
    ]
    assert len(us_series) == 1 and _unit_set(us_series[0])
    decision = _decision_of(conversation.state, part)
    assert decision is not None
    assert decision["route"] == "unit_request"
    assert "sibling" not in decision


async def test_a_part_decided_in_an_unreadable_unit_read_only_as_stated_translates() -> None:
    """US total ODA holds a default whose unit cannot be read; the plan
    reads it only through a requirement stating current US dollars. The
    stated read is read as stated."""
    conversation = await _conversation(_US)
    unreadable = {**decided(_CURRENT_CHOICE, source="default"), "unit": {"currency": "USD"}}
    _decide(conversation.state, _US, unreadable)

    await conversation.propose([_dataset(unit=_CURRENT), _totals()])

    assert _requested(conversation, "us_oda") is None


async def test_a_unit_the_plan_states_that_a_part_cannot_take_refers_that_part_back() -> None:
    """The US part is read as the plan states and again with no unit, and both are summed
    with a French part listing no price bases."""
    series = _in_unit(_US, _IN_2024)
    unpriced = _without_price_bases(_FR)
    conversation = await _conversation(_US, series, unpriced, fetches={_US_TOTAL_ID: _TREND})
    conversation.translation.refused_donor = "FRA"
    conversation.translation.refusal = {"code": "recipe_not_declared", "message": "no deflator"}

    answer = await conversation.propose(
        [
            _dataset(
                requirement_id="us_stated",
                unit=Unit(currency="USD", prices="constant", base_year=2024),
                pin=series.id,
            ),
            _dataset(),
            _fr(unpriced),
            _sum("us_twice", "us_stated", "us_oda"),
            _sum("with_fr", "us_twice", "fr_oda"),
        ],
        translated=False,
    )

    referral = answer["translation"]
    assert (referral["requirement_id"], referral["partners"]) == ("fr_oda", ["us_stated"])


# --- a plan the planner drafted ----------------------------------------------


def _basis_rows(unit_ref: str) -> list[dict[str, Any]]:
    """The options a part served in the unit `unit_ref` names lists on its `measure_basis`
    axis, gross disbursements active, as dfo-apis labels them."""
    return [
        {
            "relation": "scope",
            "axis": "measure_basis",
            "id": f"measure_basis:{count}",
            "label": f"{count} disbursements, {unit_ref}",
            "active": count == "gross",
            "available": True,
        }
        for count in ("gross", "net")
    ]


def _sentence_in(unit_ref: str, sentence: str) -> str:
    """`sentence` naming the unit `unit_ref` names, as dfo-apis writes it."""
    unit = "Constant " + unit_ref.rpartition("_")[2] if unit_ref.startswith("Constant") else None
    return sentence.replace("Current", unit) if unit is not None else sentence


def _counted(dataset: StubDataset) -> StubDataset:
    """`dataset`, its part stating how it is counted (`_basis_rows`)."""
    rows = [*dataset.part["alternatives"], *_basis_rows(_unit_named(dataset))]
    return replace(dataset, part={**dataset.part, "alternatives": rows})


def _drafted(state: Any, *, years: Period, compared: bool) -> Proposal:
    """What a draft reading the US and UK parts over `years` lowers to, over the readings
    `state` holds: the UK's less the US's with `compared`, else each alone."""
    steps: list[dict[str, Any]] = [
        {"id": name, "op": "read", "spec": spec_id, "from": str(years.start), "to": str(years.end)}
        for name, spec_id in (("us", _US.id), ("uk", _UK.id))
    ]
    if compared:
        steps.append({"id": "gap", "op": "compare", "of": "uk", "with": "us", "ask": 0})
    else:
        steps = [{**step, "ask": number} for number, step in enumerate(steps)]
    asks = [step for step in steps if "ask" in step]
    ASKS_SLOT.write(state, [f"Question {number}" for number, _ in enumerate(asks)])
    return lower(Draft.model_validate({"steps": steps}), Readings.from_state(state))


@pytest.mark.parametrize(
    ("fetched", "years", "taken", "refused"),
    [
        (True, _TREND_YEARS, _CONSTANT_2024, _SERVED_CURRENT),
        (False, _YEAR, _SERVED_CURRENT, _CONSTANT_2024),
        (False, _TREND_YEARS, _CONSTANT_2024, _SERVED_CURRENT),
    ],
    ids=["decided", "undecided-one-year", "undecided-over-years"],
)
async def test_a_draft_may_state_the_unit_its_plan_is_sure_to_read_a_part_in(
    fetched: bool, years: Period, taken: dict[str, Any], refused: dict[str, Any]
) -> None:
    conversation = await _conversation(_US, fetches={_US.id: _TREND} if fetched else None)
    readings = Readings.from_state(conversation.state)
    ASKS_SLOT.write(conversation.state, ["Question"])
    over = {"from": str(years.start), "to": str(years.end)}

    def codes(unit: Mapping[str, Any]) -> list[str]:
        read = {"id": "us", "op": "read", "spec": _US.id, "ask": 0, "unit": unit, **over}
        with pytest.raises(DraftError) as raised:
            lower(Draft.model_validate({"steps": [read]}), readings)
        return [problem.code for problem in raised.value.problems]

    assert codes(taken) == ["field_not_taken"]
    assert codes(refused) == ["unit_not_in_reading"]


@pytest.mark.parametrize("compared", [True, False], ids=["compared", "apart"])
@pytest.mark.parametrize(
    ("other", "unit", "code"),
    [
        pytest.param(_YEAR, _SERVED_CURRENT, "field_not_taken", id="one-year-both"),
        pytest.param(_TREND_YEARS, _CONSTANT_2024, "field_not_taken", id="years-beside-it"),
        pytest.param(_TREND_YEARS, _SERVED_CURRENT, "unit_not_in_reading", id="not-its-own-year"),
    ],
)
async def test_a_draft_states_the_unit_the_whole_plan_is_read_in(
    compared: bool, other: Period, unit: dict[str, Any], code: str
) -> None:
    """The unit a read of one year may state is the plan's, which a read of several years beside
    it settles, never the one its own data would be read in alone."""
    conversation = await _conversation(_US, _UK)
    over = {"from": str(other.start), "to": str(other.end)}
    year = {"from": str(_YEAR.start), "to": str(_YEAR.end)}
    steps: list[dict[str, Any]] = [
        {"id": "us", "op": "read", "spec": _US.id, "unit": unit, **year},
        {"id": "uk", "op": "read", "spec": _UK.id, **over},
    ]
    if compared:
        steps.append({"id": "gap", "op": "compare", "of": "uk", "with": "us", "ask": 0})
    else:
        steps = [{**step, "ask": number} for number, step in enumerate(steps)]
    ASKS_SLOT.write(conversation.state, ["Question"] * sum("ask" in step for step in steps))

    with pytest.raises(DraftError) as raised:
        lower(Draft.model_validate({"steps": steps}), Readings.from_state(conversation.state))

    # Whose prices deflate a series no search described is unknown, so a comparison is not
    # sure to be in constant ones.
    if compared and unit == _CONSTANT_2024:
        code = "unit_not_in_reading"
    assert code in [problem.code for problem in raised.value.problems if problem.step == "us"]


@pytest.mark.parametrize("compared", [True, False], ids=["compared", "apart"])
@pytest.mark.parametrize(
    ("years", "fetched", "decision", "read_in"),
    [
        pytest.param(_TREND_YEARS, True, None, _CONSTANT_2024, id="fetched-by-default"),
        pytest.param(_TREND_YEARS, False, None, _CONSTANT_2024, id="undecided"),
        pytest.param(Period(start=2022, end=2022), False, None, None, id="one-year"),
        pytest.param(
            _TREND_YEARS,
            False,
            decided(_CURRENT_CHOICE, source="default_refused", reason="No constant series."),
            None,
            id="default-refused",
        ),
        pytest.param(
            _TREND_YEARS,
            False,
            decided(_CONSTANT_2022, source="user"),
            _CONSTANT_2022.model_dump(exclude_none=True),
            id="user-pick",
        ),
        pytest.param(
            _TREND_YEARS,
            True,
            decided(_CONSTANT_2022, source="user"),
            _CONSTANT_2022.model_dump(exclude_none=True),
            id="user-pick-after-a-fetch",
        ),
        pytest.param(
            _TREND_YEARS,
            True,
            decided(_CURRENT_CHOICE, source="user"),
            None,
            id="current-prices-after-a-fetch",
        ),
    ],
)
async def test_a_drafted_plan_reads_each_part_in_the_unit_the_conversation_holds(
    monkeypatch: pytest.MonkeyPatch,
    compared: bool,
    years: Period,
    fetched: bool,
    decision: dict[str, Any] | None,
    read_in: dict[str, Any] | None,
) -> None:
    """Lowering states no unit nobody chose, so the dataset each `get_data` step names, over
    which data-mcp derives a sum of it, is the part in the unit its fetch or the user
    decided, or the one its years call for, and the part as searched where the default was
    refused.
    The "Counted as" line states that dataset's basis, whatever unit an earlier fetch was
    served in, and so do the plan card's steps and choices."""
    described = orchestrator_tools.oda_part

    def counted_part(dataset_id: str, *, sentence: str, unit_ref: str, **facts: Any) -> Any:
        sentence = _sentence_in(unit_ref, sentence)
        part = described(dataset_id, sentence=sentence, unit_ref=unit_ref, **facts)
        return {**part, "alternatives": [*part["alternatives"], *_basis_rows(unit_ref)]}

    monkeypatch.setattr(orchestrator_tools, "oda_part", counted_part)
    fetches = {_US.id: _TREND, _UK.id: _TREND} if fetched else None
    conversation = await _conversation(_counted(_US), _counted(_UK), fetches=fetches)
    if decision is not None:
        _decide(conversation.state, _US, decision)
        _decide(conversation.state, _UK, decision)
    drafted = _drafted(conversation.state, years=years, compared=compared)

    await conversation.propose(
        [_REQUIREMENT.validate_python(dict(r)) for r in drafted.evidence_requirements],
        decisions=drafted.decisions,
        answered=drafted.answered,
    )

    current = _CURRENT_CHOICE.model_dump(exclude_none=True)
    for name, part in (("us", _US), ("uk", _UK)):
        read = conversation.identity(conversation.retrieved(name))
        assert (read.get("unit") or current) == (read_in or current)
        assert conversation.stated_pin(name) == part.id
    record_plan(conversation.state, conversation.plan)
    line = basis_line(
        conversation.state[ORCHESTRATOR_SEARCHES_KEY],
        specs=conversation.state[ORCHESTRATOR_SPECS_KEY],
        plans=conversation.state[ORCHESTRATOR_PLAN_RECORDS_KEY],
    )
    unit_ref = _unit_ref(read_in) if read_in is not None else _unit_named(_US)
    basis = _basis_rows(unit_ref)[0]["label"]
    assert line == f"Counted as: {basis}."
    # The card the user approves names that basis in each place it states one.
    rows = {row["id"]: str(row["description"]) for row in step_rows(conversation.plan)}
    unit = _sentence_in(unit_ref, "Current US dollars")
    assert unit in rows["us"] and unit in rows["uk"]
    decisions = [d for d in conversation.plan.decisions if d.scope is not None]
    assert decisions and {d.chosen for d in decisions} == {basis}
    assert all(d.active_option_id == "measure_basis:gross" for d in decisions)


_LATER_PICK = {**_BY_USER, "after": [0, 2]}


@pytest.mark.parametrize(
    ("question", "words", "beside", "pick", "told"),
    [
        pytest.param(None, "Use current US dollars", None, None, None, id="served"),
        pytest.param(None, "Use constant 1950 US dollars", None, None, "1950", id="not-offered"),
        pytest.param(None, "Use constant 2022 US dollars", "lacks", None, "2022", id="one-lacks"),
        pytest.param(
            None, "Use constant 1950 US dollars", None, _LATER_PICK, None, id="later-pick"
        ),
        pytest.param(
            None, "Use constant 1950 US dollars", "beside", _LATER_PICK, None, id="pick-for-both"
        ),
        pytest.param(None, "Use constant 1950 US dollars", None, _BY_USER, "1950", id="older-pick"),
        pytest.param(
            "Aid by year in current US dollars",
            "Use constant 1950 US dollars",
            None,
            None,
            "1950",
            id="both-kinds-named",
        ),
        pytest.param(None, "Use constant 1950 US dollars", "ratio", None, None, id="ratio"),
        pytest.param(
            None,
            "Use constant 1950 US dollars",
            "ratio-and-amount",
            None,
            "figures are",
            id="ratio-beside-an-amount",
        ),
        pytest.param(None, "Only the total", None, None, None, id="no-prices-named"),
    ],
)
async def test_an_accepted_plan_in_other_prices_than_asked_says_so(
    question: str | None,
    words: str,
    beside: str | None,
    pick: dict[str, Any] | None,
    told: str | None,
) -> None:
    """The plan states no unit, as where the planner drops the one it was asked for."""
    question = question or "Aid by year"
    french = _without_price_bases(_FR) if beside == "lacks" else _FR
    conversation = await _conversation(_US, french)
    plan: list[EvidenceRequirement] = [_dataset()]
    if beside:
        plan.append(_fr(french))
    if beside in ("ratio", "ratio-and-amount"):
        plan.append(_ratio())
    if beside == "ratio-and-amount":
        plan.append(_totals())
    with user_message(question):
        await conversation.propose(plan)
    if pick is not None:
        _decide(conversation.state, _US, pick)

    with user_message(f"{question}\n(then: {words})"):
        await _edit(conversation, plan)
        apart = prices_not_as_asked(conversation.state, conversation.plan)

    said = PRICES_MOVED_SLOT.read(conversation.state) or ()
    if told is None:
        assert apart == ()
    else:
        (sentence,) = apart
        assert told in sentence
        assert sentence in said
