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

import copy
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY, SEARCH_ENVELOPE_META_KEY
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.definitions.writes import unit_identity, windowed_identity
from data_mcp.server import mcp as data_mcp
from harness.agents.host.surface import child_executor
from harness.agents.planner.submit.pins import statement
from harness.agents.planner.translate import core
from harness.agents.planner.translate.repairs import unit_not_served
from harness.agents.planner.translate.tool import build_translate
from harness.cards.units.price_decisions import (
    PRICES_BEFORE_DECISIONS,
    Part,
    decided,
    part_identity,
)
from harness.cards.units.series import Served, resolve_series
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.contracts import resolver_digest
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSchema
from harness.pipeline.translation.discovery.deadline import NoTimeLeftError
from harness.pipeline.translation.discovery.pins import PartFault
from harness.pipeline.translation.mechanical import COMPILE_FAILURES_STATE_KEY, _failure_fingerprint
from harness.plan.model.decisions import ResolvedBy
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AggregateRequirement,
    ComparisonRequirement,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    QuotientRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
    Unit,
)
from harness.plan.search.answer import spec_block_view
from harness.plan.search.envelope import source_from_spec_block
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    PIN_SOURCES_SLOT,
    SCOPE_UNREAD_BLOCK_KEY,
    WINDOWED_PINS_SLOT,
    PinSource,
    windowed_origins,
)
from harness.plan.terms.operations import RetrieveOperation, Translation
from harness.plan.terms.records import GroupBy, Period, Reduction
from harness.tools.call import OrchestratorCall
from harness.turn.conversation.state import ConversationState
from harness.turn.price_gate import (
    PRICE_SERIES_KEY,
    PartUnit,
    UnitNotServed,
    Unread,
    _PlanRead,
    _series_source,
    _Why,
)
from harness.turn.slots.keys import (
    ORCHESTRATOR_PRICE_DECISIONS_KEY,
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SPECS_KEY,
)
from harness.turn.slots.units import price_decision
from harness.wire.units import UnitChoice
from testkit.harness.data_mcp_definitions import serving_apis

from ...support.agents.planner_agent import _FakeToolContext
from ...support.agents.planner_tools import (
    PROPOSE_PLAN,
    PlannerTool,
    call_planner_tool,
    planner_tools,
)
from ...support.search_results import search_result_parts
from ...support.tools.orchestrator_tools import (
    _CONSTANT_2024,
    _TREND,
    _US_TOTAL,
    _next_turn,
    _searched_parts,
    _sibling_part,
    _UnitSearch,
)

_CURRENT = Unit(currency="USD", prices="current")
_CURRENT_CHOICE = UnitChoice.model_validate({"currency": "USD", "prices": "current"})
_ONE_YEAR = {"window": {"kind": "range", "start_year": 2022, "end_year": 2022}}
_TREND_YEARS = Period(start=2010, end=2022)
_LATER = Period(start=2015, end=2022)


def _donor_total(donor: str) -> dict[str, Any]:
    """`_US_TOTAL` as the total ODA of `donor`, a country code: another
    part, never fetched."""
    block = _as_donor(donor, _US_TOTAL)
    spec_id = spec_id_for(canonicalize(block["definition"]["identity"]))
    block["spec_id"] = block["definition"]["spec_id"] = spec_id
    return block


def _as_donor(donor: str, value: Any) -> Any:
    """`value`, read from `_US_TOTAL`, as `donor`'s total ODA states it."""
    return json.loads(json.dumps(value).replace("USA", donor))


def _without_price_bases(block: dict[str, Any]) -> dict[str, Any]:
    """`block` with no price bases or conversion listed: its prices are not
    the harness's to choose."""
    resolved = {
        key: value
        for key, value in block["resolved"].items()
        if key not in ("price_bases", "unit_conversion")
    }
    return {**block, "resolved": resolved}


_UK_TOTAL = _donor_total("GBR")
_FR_TOTAL = _donor_total("FRA")
_DE_TOTAL = _donor_total("DEU")
_DONORS = ("GBR", "FRA", "DEU")


class _Translation:
    """The surface a plan's translation reads: the real servers' tool schemas,
    `search` answered with a definite part for each of `found`, and
    `resolve_definition` answered by `resolver`, data-mcp over dfo-apis' `/v2` routes,
    the one the conversation's fetches read (`_UnitSearch`). An edit setting a unit on
    a dataset of `refused_donor` when set, storing a definition over `refused_window`
    when set, is refused with `refusal`, or raises `raises`. An answer to a call that
    sets no unit is answered through `searched_as` when set, and one describing a
    dataset of a donor `currencies` names is served in that currency; an answer to a
    call setting a unit states no scope alternatives with `unscoped`, and is no
    `definite` part with `undefinite`."""

    def __init__(
        self, schemas: list[ToolSchema], found: Sequence[Mapping[str, Any]], resolver: _UnitSearch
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
        self.searched_as: Any = None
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
            envelope = {
                "status": "resolved",
                "parts": [
                    {"status": "definite", "variable_text": "US total ODA", "spec": dict(block)}
                    for block in self.found
                ],
            }
            return ToolCallResult(is_error=False, **search_result_parts(envelope))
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
        if self.searched_as and not unit_set:
            answer = self.searched_as(answer)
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

    def resolved(self, spec_id: str) -> int:
        """How many times `spec_id` was posted."""
        return sum(posted["spec_id"] == spec_id for posted in self.posted)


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


def _as_family(answer: ToolCallResult) -> ToolCallResult:
    """`answer`, a resolve's, with its spec a family of StatVars stating an
    exact publisher code."""
    meta = json.loads(json.dumps(answer.meta))
    for part in meta[SEARCH_ENVELOPE_META_KEY]["parts"]:
        part["spec"] = _family(part["spec"])
    return answer.model_copy(update={"meta": meta})


def _family(block: Mapping[str, Any]) -> dict[str, Any]:
    """`block` as a family of StatVars, its membership unsettled, stating an
    exact publisher code."""
    family = json.loads(json.dumps(block))
    stat_vars = family["resolved"]["stat_vars"]
    stat_vars.pop("served_count", None)
    stat_vars["source_codes"] = [{"code": "ODA_TOTAL", "exact": True}]
    return family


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
        amends_version: int | None = None,
        translated: bool = True,
    ) -> dict[str, Any]:
        """`propose_plan`'s answer to `requirements`, asserted translated
        unless `translated` is unset."""
        arguments: dict[str, Any] = {
            "evidence_requirements": [r.model_dump(mode="json") for r in requirements]
        }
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

    def requirement(self, requirement_id: str) -> DatasetRequirement:
        requirement = self.plan.requirement(requirement_id)
        assert isinstance(requirement, DatasetRequirement)
        return requirement

    def stated_pin(self, requirement_id: str) -> str | None:
        """The pin `requirement_id` states as the planner reads it."""
        pin = self.requirement(requirement_id).source_spec_id
        return windowed_origins(self.state).get(pin or "", pin)


async def _conversation(
    *parts: Mapping[str, Any],
    fetches: Mapping[str, Mapping[str, Any] | None] | None = None,
    found: Sequence[Mapping[str, Any]] = (),
    shown: bool = True,
    warnings: tuple[str, ...] = (),
) -> _Conversation:
    """The conversation after a search answered by `parts`, a fetch of each
    spec_id of `fetches` over its scope, and, with `shown`, every part shown
    to the planner from a search part warning `warnings`; its translation's
    `search` answers `found`."""
    fetch_search = _UnitSearch()
    tools, ctx, _ = await _searched_parts(fetch_search, *(dict(part) for part in parts))
    for spec_id, scope in (fetches or {}).items():
        await tools["fetch"](spec_id, ctx, scope=dict(scope) if scope is not None else None)
    planner = _FakeToolContext()
    # The planner runs on the session state the fetch wrote.
    cast("Any", planner).state = ctx.state
    if shown:
        PIN_SOURCES_SLOT.write(
            planner.state,
            {
                part["spec_id"]: PinSource(block=dict(part), settled=True, warnings=warnings)
                for part in parts
            },
        )
    schemas = await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()
    for block in found:
        fetch_search.hold(block)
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
    pin: str | None = _US_TOTAL["spec_id"],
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
        pin=_UK_TOTAL["spec_id"],
        donor="GBR",
        **fields,
    )


def _fr(
    block: Mapping[str, Any] = _FR_TOTAL, *, requirement_id: str = "fr_oda", **fields: Any
) -> DatasetRequirement:
    return _dataset(
        requirement_id=requirement_id,
        measure="France total ODA",
        pin=block["spec_id"],
        donor="FRA",
        **fields,
    )


def _decide(state: Any, block: Mapping[str, Any], decision: dict[str, Any]) -> None:
    """Hold `decision` on the part `block` states, beside any held."""
    key = part_identity(block, block["spec_id"])
    state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = {
        **(state.get(ORCHESTRATOR_PRICE_DECISIONS_KEY) or {}),
        key: decision,
    }


def _decision_of(state: Any, block: Mapping[str, Any]) -> dict[str, Any] | None:
    return price_decision(state, part_identity(block, block["spec_id"]), block["spec_id"])


_CONSTANT_2022 = UnitChoice.model_validate(
    {"currency": "USD", "prices": "constant", "base_year": 2022}
)
_OTHER_YEARS = Period(start=2012, end=2020)


def _unit_requested(definition: Mapping[str, Any]) -> Any:
    """The unit `definition`, a dataset's as dfo-apis stores it, states."""
    return definition.get("unit")


def _window(period: Period) -> dict[str, Any]:
    """`period` as a `/v2` definition's window."""
    return {"kind": "range", "from": period.start, "to": period.end}


# --- a decided part ----------------------------------------------------------


@pytest.mark.parametrize(
    ("part", "period", "amended"),
    [
        pytest.param(_US_TOTAL, _TREND_YEARS, None, id="unit-request"),
        pytest.param(_US_TOTAL, Period(start=2012, end=2020), None, id="other-years"),
        pytest.param(_sibling_part(), _TREND_YEARS, None, id="sibling"),
        pytest.param(_sibling_part(), Period(start=2012, end=2020), None, id="sibling-other-years"),
        pytest.param(_US_TOTAL, _TREND_YEARS, _LATER, id="amended"),
    ],
)
async def test_a_plan_retrieves_a_trend_part_in_the_unit_its_fetch_decided(
    part: Mapping[str, Any], period: Period, amended: Period | None
) -> None:
    """The fetch over 2010 to 2022 decided constant US dollars: through the
    part's identity requesting them, or the constant reading Search offered
    beside it. The plan retrieves the series the fetch read over the plan's
    own years, and so does an amendment of its years; the plan states no
    unit and still pins the part the planner chose."""
    conversation = await _conversation(part, fetches={part["spec_id"]: _TREND})
    # The series the fetch read, as the turn holds it for the part.
    (fetched,) = [
        entry["spec_id"]
        for entry in conversation.state[PRICE_SERIES_KEY][part["spec_id"]].values()
        if entry
    ]
    answer = await conversation.propose([_dataset(period=period), _totals()])
    if amended is not None:
        await conversation.propose([_dataset(period=amended)], amends_version=answer["version"])

    retrieved = conversation.retrieved("us_oda")
    expected = {**conversation.identity(fetched), "window": _window(amended or period)}
    assert conversation.identity(retrieved) == expected
    assert conversation.requirement("us_oda").unit is None
    assert conversation.stated_pin("us_oda") == part["spec_id"]


async def test_a_plan_over_the_fetched_series_window_reuses_its_block() -> None:
    """The fetch read the part over the years its block holds, 2010 to 2023,
    and kept the series' block. A plan over those years retrieves that
    series with no call to data-mcp, pinned as the dataset on record it is:
    no copy is recorded, the plan as the planner states it pins the series,
    and an amendment carrying the requirement keeps it."""
    conversation = await _conversation(_US_TOTAL, fetches={_US_TOTAL["spec_id"]: None})
    (posted,) = conversation.fetch_search.posted
    series = posted["spec_id"]

    answer = await conversation.propose([_dataset(period=Period(start=2010, end=2023)), _totals()])

    assert conversation.retrieved("us_oda") == series
    assert conversation.translation.posted == []
    assert conversation.translation.searched == 0
    assert series not in WINDOWED_PINS_SLOT.read(conversation.state)
    stated = statement(
        conversation.plan, to_origin=windowed_origins(conversation.state), alignments={}
    )
    assert stated.requirement("us_oda").source_spec_id == series  # type: ignore[union-attr]

    await conversation.propose(
        [_totals(reduction=Reduction.MEAN)], amends_version=answer["version"]
    )

    assert conversation.retrieved("us_oda") == series


async def test_a_carried_requirement_follows_a_later_user_decision() -> None:
    """The plan read the part in the fetch's default, constant 2024 US
    dollars. The user then picks constant 2022 US dollars for it, and an
    amendment carrying the requirement unchanged retrieves it in those."""
    conversation = await _conversation(_US_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})
    answer = await conversation.propose([_dataset(), _totals()])
    constant_2022 = _CONSTANT_2022
    key = part_identity(_US_TOTAL, _US_TOTAL["spec_id"])
    conversation.state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = {
        key: decided(constant_2022, source="user")
    }

    await conversation.propose(
        [_totals(reduction=Reduction.MEAN)], amends_version=answer["version"]
    )

    retrieved = conversation.identity(conversation.retrieved("us_oda"))
    assert _unit_requested(retrieved) == constant_2022.model_dump(mode="json", exclude_none=True)
    assert retrieved["requested_window"] == _window(_TREND_YEARS)
    assert conversation.stated_pin("us_oda") == _US_TOTAL["spec_id"]


async def test_an_unpinned_requirement_reads_its_found_part_in_the_decided_unit() -> None:
    """A requirement pinning nothing is searched for, and Search finds the
    part the fetch decided: the plan retrieves it in the decided unit and
    still pins nothing."""
    conversation = await _conversation(
        _US_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND}, found=[_US_TOTAL]
    )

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
        _US_TOTAL,
        fetches={_US_TOTAL["spec_id"]: _TREND},
        found=[_US_TOTAL],
        shown=shown,
        warnings=warnings,
    )

    await conversation.propose([_dataset(), _totals()])

    retrieved = conversation.identity(conversation.retrieved("us_oda"))
    assert conversation.translation.searched == 1
    assert _unit_requested(retrieved) == _CONSTANT_2024
    assert retrieved["requested_window"] == _US_TOTAL["definition"]["identity"]["requested_window"]
    # The series over the years Search found the part over is the one the
    # fetch read, a dataset on record, pinned as itself.
    (posted,) = conversation.fetch_search.posted
    assert conversation.stated_pin("us_oda") == posted["spec_id"]


async def test_a_part_with_no_held_block_reads_its_decision_by_the_found_identity() -> None:
    """An earlier turn decided the part; this turn holds no block of it.
    Search finds the part for an unpinned requirement, and the plan reads the
    decision by the identity of the source Search stated."""
    conversation = await _conversation(
        _US_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND}, found=[_US_TOTAL], shown=False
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
    conversation = await _conversation(_US_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})
    return conversation, [_dataset(period=Period(start=2012, end=2020)), _totals()]


async def _refused_for_the_statement() -> tuple[_Conversation, list[EvidenceRequirement]]:
    conversation = await _conversation(_US_TOTAL)
    stated = _dataset(
        unit=Unit(currency="USD", prices="constant", base_year=2022), pin=_US_TOTAL["spec_id"]
    )
    return conversation, [
        stated,
        _dataset(requirement_id="us_again"),
        _compare("both", "us_oda", "us_again"),
    ]


async def _refused_for_the_form() -> tuple[_Conversation, list[EvidenceRequirement]]:
    fr_current = _in_unit(_FR_TOTAL, _CURRENT_CHOICE)
    conversation = await _conversation(_US_TOTAL, fr_current)
    _decide(conversation.state, _FR_TOTAL, decided(_CURRENT_CHOICE, source="user"))
    return conversation, [
        _dataset(unit=_CURRENT),
        _fr(fr_current),
        _compare("both", "us_oda", "fr_oda"),
    ]


async def _refused_for_the_statement_elsewhere() -> tuple[_Conversation, list[EvidenceRequirement]]:
    constant = _in_unit(_US_TOTAL, _CONSTANT_2022)
    conversation = await _conversation(_US_TOTAL, constant)
    # Only the series us_again moves to is refused, so the stated read's pin,
    # already in its unit, is found.
    conversation.translation.refused_window = _window(_LATER)
    return conversation, [
        _dataset(
            unit=Unit(currency="USD", prices="constant", base_year=2022), pin=constant["spec_id"]
        ),
        _dataset(requirement_id="us_again", period=_LATER),
        _totals(input_id="us_oda", requirement_id="us_total"),
        _totals(input_id="us_again", requirement_id="again_total"),
    ]


async def _refused_for_the_form_down_a_chain() -> tuple[_Conversation, list[EvidenceRequirement]]:
    fr_current = _in_unit(_FR_TOTAL, _CURRENT_CHOICE)
    conversation = await _conversation(_US_TOTAL, _UK_TOTAL, fr_current)
    _decide(conversation.state, _FR_TOTAL, decided(_CURRENT_CHOICE, source="user"))
    return conversation, [
        _dataset(),
        _uk(),
        _fr(fr_current),
        _compare("us_uk", "us_oda", "uk_oda"),
        _compare("uk_fr", "uk_oda", "fr_oda"),
    ]


async def _refused_for_the_decision_and_the_form() -> tuple[
    _Conversation, list[EvidenceRequirement]
]:
    part = _sibling_part()
    fr_constant = _in_unit(_FR_TOTAL, _CONSTANT_2022)
    conversation = await _conversation(part, fr_constant)
    _decide(conversation.state, part, _USER_2022)
    _decide(conversation.state, _FR_TOTAL, _USER_2022)
    return conversation, [_dataset(), _fr(fr_constant), _sum("both", "us_oda", "fr_oda")]


@pytest.mark.parametrize(
    ("plan_of", "requirement_id", "partners"),
    [
        pytest.param(_refused_for_the_decision, "us_oda", None, id="decided"),
        pytest.param(_refused_for_the_statement, "us_oda", None, id="stated"),
        pytest.param(_refused_for_the_statement_elsewhere, "us_again", None, id="stated-elsewhere"),
        pytest.param(_refused_for_the_form, "us_oda", ["fr_oda"], id="form"),
        pytest.param(_refused_for_the_form_down_a_chain, "us_oda", ["uk_oda"], id="form-chain"),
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
    - the French read by request where the US read, in its unit by ref,
      moves only for its form;
    - the UK read the US read is compared with, where the French read by
      request sits one comparison further down the chain;
    - the French read by request where the US read, picked in a unit its
      part offers by ref, moves for its unit and is read by request for
      the French read's form."""
    conversation, requirements = await plan_of()
    conversation.translation.refused_donor = "USA"
    conversation.translation.refusal = {"code": "definition_not_found", "message": "no series"}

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
    conversation = await _conversation(_US_TOTAL, _UK_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})
    uk_key = part_identity(_UK_TOTAL, _UK_TOTAL["spec_id"])
    assert price_decision(conversation.state, uk_key) is None

    await conversation.propose(
        [
            _dataset(),
            _dataset(
                requirement_id="uk_oda",
                measure="UK total ODA",
                pin=_UK_TOTAL["spec_id"],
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
        pytest.param(None, _TREND_YEARS, None, [], id="no-decision"),
    ],
)
async def test_a_plan_keeps_its_own_unit_and_retrieves_an_undefaulted_part_as_searched(
    fetched: Mapping[str, Any] | None,
    period: Period,
    unit: Unit | None,
    decisions: list[dict[str, Any]],
) -> None:
    """A plan row the user picked keeps the unit it states over the part's
    default; a part whose fetch covered one period (`default_refused`), and a
    part no fetch decided, are retrieved as searched, in current US dollars."""
    conversation = await _conversation(
        _US_TOTAL, fetches={_US_TOTAL["spec_id"]: fetched} if fetched is not None else None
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
    conversation = await _conversation(_US_TOTAL, _UK_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})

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


async def test_a_part_paired_with_two_units_refers_the_plan_back() -> None:
    """UK total ODA is summed with US total ODA, decided in constant 2024 US
    dollars, and with French total ODA, which the user read in constant 2022
    US dollars. One dataset cannot take both, so the plan is referred back
    naming both partners, and nothing is decided."""
    conversation = await _conversation(
        _US_TOTAL, _UK_TOTAL, _FR_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND}
    )
    _decide(conversation.state, _FR_TOTAL, decided(_CONSTANT_2022, source="user"))

    answer = await conversation.propose(
        [
            _dataset(),
            _uk(),
            _uk("uk_again"),
            _fr(),
            _sum("us_and_uk", "us_oda", "uk_oda"),
            _sum("fr_and_uk", "fr_oda", "uk_again"),
        ],
        translated=False,
    )

    referral = answer["translation"]
    assert (referral["kind"], referral["stop_code"]) == (
        "requirement_unmeetable",
        "unit_not_served",
    )
    assert referral["requirement_id"] in ("uk_oda", "uk_again")
    assert set(referral["partners"]) == {"us_oda", "fr_oda"}
    assert _decision_of(conversation.state, _UK_TOTAL) is None


async def test_a_share_ends_the_unit_its_sides_are_paired_in() -> None:
    """US total ODA is decided in constant 2024 US dollars and French total
    ODA in constant 2022 US dollars. The plan compares the US share of US and
    UK ODA with the French share of French and German ODA. A share is in per
    cent whatever its sides' unit, so the comparison pairs no side of one
    share with a side of the other: the UK part is read in constant 2024 US
    dollars, the German part in constant 2022 US dollars."""
    conversation = await _conversation(
        _US_TOTAL, _UK_TOTAL, _FR_TOTAL, _DE_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND}
    )
    _decide(conversation.state, _FR_TOTAL, decided(_CONSTANT_2022, source="user"))

    await conversation.propose(
        [
            _dataset(),
            _uk(),
            _fr(),
            _dataset(
                requirement_id="de_oda",
                measure="Germany total ODA",
                pin=_DE_TOTAL["spec_id"],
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

    constant_2024 = UnitChoice.model_validate(_CONSTANT_2024)
    for requirement_id, unit in (("uk_oda", constant_2024), ("de_oda", _CONSTANT_2022)):
        identity = conversation.identity(conversation.retrieved(requirement_id))
        assert UnitChoice.model_validate(_unit_requested(identity)) == unit, requirement_id


async def test_a_quotient_pairs_neither_side() -> None:
    """French total ODA, undecided and open to a price choice, is divided
    into US total ODA, decided in constant 2024 US dollars. A quotient
    divides sides in any two units, so the French part is read as searched,
    in current US dollars, and decided `default` in them."""
    conversation = await _conversation(_US_TOTAL, _FR_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})

    await conversation.propose(
        [
            _dataset(),
            _fr(),
            QuotientRequirement(
                id="per_fr",
                numerator=RequirementSide(input_id="us_oda"),
                denominator=RequirementSide(input_id="fr_oda"),
            ),
        ]
    )

    assert _unit_requested(conversation.identity(conversation.retrieved("fr_oda"))) is None
    assert _unit_requested(conversation.identity(conversation.retrieved("us_oda"))) == (
        _CONSTANT_2024
    )
    decision = _decision_of(conversation.state, _FR_TOTAL)
    assert decision is not None
    assert (decision["source"], UnitChoice.model_validate(decision["unit"])) == (
        "default",
        _CURRENT_CHOICE,
    )


async def test_a_part_whose_prices_are_not_open_holds_its_unit_against_a_decided_part() -> None:
    """French total ODA, served with no price bases listed, is summed with
    US total ODA, decided in constant 2024 US dollars. Its prices are not
    the harness's to choose, so it holds the unit it is served in: no
    series is resolved for it, nothing is decided on it, and the sum of
    two units the conversation fixed refers the plan back naming both."""
    unpriced = _without_price_bases(_FR_TOTAL)
    conversation = await _conversation(_US_TOTAL, unpriced, fetches={_US_TOTAL["spec_id"]: _TREND})

    answer = await conversation.propose(
        [_dataset(), _fr(unpriced), _sum("both", "us_oda", "fr_oda")], translated=False
    )

    referral = answer["translation"]
    assert (referral["kind"], referral["stop_code"]) == (
        "requirement_unmeetable",
        "unit_not_served",
    )
    assert {referral["requirement_id"], *referral["partners"]} == {"us_oda", "fr_oda"}
    assert not [
        posted
        for posted in conversation.translation.posted
        if "country/FRA" in json.dumps(posted["identity"]) and _unit_requested(posted["identity"])
    ]
    assert _decision_of(conversation.state, unpriced) is None


async def test_a_stated_unit_is_a_fixed_member_of_its_pairing() -> None:
    """The plan states current US dollars for UK total ODA. French total
    ODA, undecided, is summed with it and, read again, with US total ODA,
    decided in constant 2024 US dollars. The stated unit pairs as the
    decided one does, so the French part is paired with two units and the
    plan is referred back naming both partners."""
    conversation = await _conversation(
        _US_TOTAL, _UK_TOTAL, _FR_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND}
    )

    answer = await conversation.propose(
        [
            _dataset(),
            _uk(unit=_CURRENT),
            _fr(),
            _fr(requirement_id="fr_again"),
            _sum("uk_and_fr", "uk_oda", "fr_oda"),
            _sum("us_and_fr", "us_oda", "fr_again"),
        ],
        translated=False,
    )

    referral = answer["translation"]
    assert (referral["kind"], referral["stop_code"]) == (
        "requirement_unmeetable",
        "unit_not_served",
    )
    assert set(referral["partners"]) == {"uk_oda", "us_oda"}
    assert _decision_of(conversation.state, _FR_TOTAL) is None


async def test_a_decision_whose_unit_cannot_be_read_refers_the_plan_back() -> None:
    """US total ODA holds a default whose unit the harness cannot read. It
    stays decided, so the plan is referred back as `serve_part` refuses a
    fetch of it, and the UK part summed with it is never paired."""
    conversation = await _conversation(_US_TOTAL, _UK_TOTAL)
    unreadable = {**decided(_CURRENT_CHOICE, source="default"), "unit": {"currency": "USD"}}
    _decide(conversation.state, _US_TOTAL, unreadable)

    answer = await conversation.propose(
        [_dataset(), _uk(), _sum("both", "us_oda", "uk_oda")], translated=False
    )

    referral = answer["translation"]
    assert (referral["kind"], referral["requirement_id"], referral["stop_code"]) == (
        "requirement_unmeetable",
        "us_oda",
        "unit_not_served",
    )
    assert _decision_of(conversation.state, _UK_TOTAL) is None


async def test_a_paired_part_with_no_series_names_its_partner_and_writes_nothing() -> None:
    """UK total ODA, summed with US total ODA decided in constant 2024 US
    dollars, has no series in them. The plan is referred back on the UK
    requirement for that cause, citing the US requirement and no decision
    on the UK part, and nothing is written for it."""
    conversation = await _conversation(_US_TOTAL, _UK_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})
    conversation.translation.refused_donor = "GBR"
    conversation.translation.refusal = {"code": "definition_not_found", "message": "no series"}

    answer = await conversation.propose(
        [_dataset(), _uk(), _sum("both", "us_oda", "uk_oda")], translated=False
    )

    referral = answer["translation"]
    assert (referral["kind"], referral["requirement_id"]) == ("requirement_unmeetable", "uk_oda")
    assert referral["partners"] == ["us_oda"]
    assert _decision_of(conversation.state, _UK_TOTAL) is None
    assert _UK_TOTAL["spec_id"] not in (conversation.state.get(PRICE_SERIES_KEY) or {})


async def test_a_resolve_never_issued_is_referred_as_the_entry_out_of_time() -> None:
    """The planner entry has no time left to resolve the series of the
    decided part. The plan is referred back as discovery unavailable, marked
    `not_issued`, and the repeat guard records nothing."""
    conversation = await _conversation(_US_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})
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
    reading for the rule to set."""
    family = _family(_US_TOTAL)
    conversation = await _conversation(family, fetches={family["spec_id"]: _TREND})
    conversation.translation.searched_as = _as_family

    await conversation.propose([_dataset(period=_OTHER_YEARS), _totals()])

    retrieved = conversation.retrieved("us_oda")
    assert retrieved != family["spec_id"]
    workflow = conversation.plan.workflow
    assert workflow is not None
    (source,) = [source for source in workflow.sources if source.spec_id == retrieved]
    assert (source.exact_codes, source.stat_var_reading_set_by) == ((), None)


async def test_a_part_decided_as_searched_pairs_its_partner_in_its_served_unit() -> None:
    """A fetch of US total ODA over one year decided it `default_refused`:
    it is read as searched, in current US dollars. A sum pairs UK total ODA,
    undecided, with it, so the UK part is read in current US dollars, as it
    is searched, and decided `default` in them; the US part is not moved."""
    conversation = await _conversation(
        _US_TOTAL, _UK_TOTAL, fetches={_US_TOTAL["spec_id"]: _ONE_YEAR}
    )
    refused = _decision_of(conversation.state, _US_TOTAL)
    assert refused is not None and refused["source"] == "default_refused"

    await conversation.propose([_dataset(), _uk(), _sum("both", "us_oda", "uk_oda")])

    assert _unit_requested(conversation.identity(conversation.retrieved("us_oda"))) is None
    assert conversation.stated_pin("us_oda") == _US_TOTAL["spec_id"]
    assert _decision_of(conversation.state, _US_TOTAL) == refused
    decision = _decision_of(conversation.state, _UK_TOTAL)
    assert decision is not None
    assert (decision["source"], UnitChoice.model_validate(decision["unit"])) == (
        "default",
        _CURRENT_CHOICE,
    )


async def test_a_resolved_series_is_kept_as_a_fetch_keeps_it() -> None:
    """The plan's series over other years is resolved, and kept as a fetch
    serving it keeps it: held for the turn under its part, and its block,
    which states no scope choices, marked unread."""
    conversation = await _conversation(_US_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})
    conversation.translation.unscoped = True

    await conversation.propose([_dataset(period=_OTHER_YEARS), _totals()])

    retrieved = conversation.retrieved("us_oda")
    held = conversation.state[PRICE_SERIES_KEY][_US_TOTAL["spec_id"]]
    assert retrieved in [entry["spec_id"] for entry in held.values() if entry]
    assert conversation.state[ORCHESTRATOR_SPECS_KEY][retrieved][SCOPE_UNREAD_BLOCK_KEY] is True


_NAMED_SETS = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "agents" / "search_named_sets.json").read_text()
)


def _dac_origin() -> dict[str, Any]:
    """The block of "the DAC countries that gave the most humanitarian aid in
    2023", as its search's digest holds it: Search bound "DAC countries" to the
    published total and each member, and labels the set "OECD Development
    Assistance Committee"."""
    return resolver_digest({"parts": [_NAMED_SETS["searches"]["rank-dac-humanitarian-2023"]]})[
        "spec_block"
    ]


_CONSTANT_USD = UnitChoice.model_validate(_CONSTANT_2024)


async def test_a_series_of_a_resolve_route_part_sets_the_unit_on_its_dataset() -> None:
    """The series serving the DAC part, a block of the resolve route, in constant 2024
    US dollars (`harness.cards.units.series.resolve_series`) is the dataset route 5
    stores for `{base, set: {unit}}` on the part's dataset, under the id dfo-apis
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


def _v2_read(*, by_window: Mapping[str, Any] | None = None) -> _PlanRead:
    """A plan's read of the recorded `/v2` part, whose block lists its constant 2024
    unit alternative, over the source's `by_window` where given."""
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
    block = spec_block_view(part_json, part=part_json)
    source = source_from_spec_block(block)
    if by_window is not None:
        source = source.model_copy(
            update={"identity": {"identity_version": 2, "window": dict(by_window)}}
        )
    spec_id = _V2_PART["dataset"]["id"]
    part = Part(key=spec_id, spec_id=spec_id, block=block)
    return _PlanRead(
        requirement=_dataset(pin=spec_id, measure="ODA"),
        source=source,
        unit=PartUnit(part=part, decision=None, held_under=None, verdict=Unread(), wanted=None),
        stated=None,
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
        decision=None,
    )

    assert surface.posted == [
        {"spec_id": _V2_PART["dataset"]["id"], "set": {"unit": _CONSTANT_2024}}
    ]
    assert not isinstance(moved, UnitNotServed)
    source, served, on_record = moved
    assert not on_record
    assert source.spec_id == served.spec_id == stored


async def test_a_plan_read_back_in_its_searched_unit_sets_the_sources_window() -> None:
    """A read whose source is the part over other years, back in the unit the part is
    searched in, is the part with the source's window set on route 5."""
    surface = _EditEcho("spec_" + "d" * 32)
    window = {"kind": "range", "from": 2015, "to": 2020}

    moved = await _series_source(
        {},
        _v2_read(by_window=window),
        _CURRENT_CHOICE,
        surface,  # ty: ignore[invalid-argument-type] -- the one tool a series read calls
        because=_Why(),
        decision=None,
        searched=_CURRENT_CHOICE,
    )

    assert surface.posted == [{"spec_id": _V2_PART["dataset"]["id"], "set": {"window": window}}]
    assert not isinstance(moved, UnitNotServed)


async def test_a_moved_pin_replaces_the_copy_it_held() -> None:
    """Admission copied the pin over the plan's years; pricing moves the
    requirement to the series. The copies held are the ones the plan pins:
    the series alone."""
    conversation = await _conversation(_US_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})

    await conversation.propose([_dataset(period=_OTHER_YEARS), _totals()])

    assert set(WINDOWED_PINS_SLOT.read(conversation.state)) == {conversation.retrieved("us_oda")}


async def test_a_later_round_of_the_entry_reuses_a_resolved_series() -> None:
    """The first proposal resolves the US series, then is referred back
    because data-mcp could not be reached for the UK series. The amended
    proposal in the same planner entry reads the US series with no
    second resolve."""
    conversation = await _conversation(_US_TOTAL, _UK_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})
    constant_2024 = UnitChoice.model_validate(_CONSTANT_2024)
    _decide(conversation.state, _UK_TOTAL, decided(constant_2024, source="user"))
    conversation.translation.refused_donor = "GBR"
    conversation.translation.refusal = {
        "code": "upstream_error",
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

    assert conversation.translation.resolved(conversation.retrieved("us_oda")) == 1


# --- one unit per part, in order --------------------------------------------


def _in_unit(block: Mapping[str, Any], unit: UnitChoice) -> dict[str, Any]:
    """`block` as Search states the series requesting `unit`."""
    restated = json.loads(json.dumps(block))
    spec_id, identity = unit_identity(
        block["definition"]["identity"], unit.model_dump(mode="json", exclude_none=True)
    )
    restated["definition"]["identity"] = identity
    restated["spec_id"] = restated["definition"]["spec_id"] = spec_id
    return restated


def _other_window(block: Mapping[str, Any], period: Period) -> dict[str, Any]:
    """`block` as Search states the part over `period`: another spec_id."""
    restated = json.loads(json.dumps(block))
    spec_id, identity = windowed_identity(block["definition"]["identity"], _window(period))
    restated["definition"]["identity"] = identity
    restated["spec_id"] = restated["definition"]["spec_id"] = spec_id
    return restated


async def test_a_plan_first_read_of_a_part_decides_the_unit_a_later_fetch_reads() -> None:
    """A plan reads US total ODA, never fetched, over its trend years: the
    plan's read is the part's first, so the part is decided `default` in
    current US dollars, the unit it is searched in. A fetch of it in the next
    turn reads it in that unit, with no series resolved."""
    conversation = await _conversation(_US_TOTAL)

    await conversation.propose([_dataset(), _totals()])

    assert _unit_requested(conversation.identity(conversation.retrieved("us_oda"))) is None
    decision = _decision_of(conversation.state, _US_TOTAL)
    assert decision is not None
    assert (decision["source"], UnitChoice.model_validate(decision["unit"])) == (
        "default",
        _CURRENT_CHOICE,
    )
    second = _next_turn(ConversationState(conversation_id="c1"), conversation.state, 2)

    found = await conversation.tools["fetch"](_US_TOTAL["spec_id"], second, scope=_TREND)

    assert found["spec_id"] == _US_TOTAL["spec_id"]
    assert [p for p in conversation.fetch_search.posted if _unit_requested(p["identity"])] == []


async def test_a_stated_read_holds_its_part_unstated_reads_in_its_unit() -> None:
    """The plan reads US total ODA, undecided, in constant 2022 US dollars
    as it states, which Search finds, and again pinned over other years
    stating no unit. One part is read in one unit: the unstated read takes
    the stated one, and the part is decided `default` in it."""
    conversation = await _conversation(_US_TOTAL, found=[_in_unit(_US_TOTAL, _CONSTANT_2022)])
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
    decision = _decision_of(conversation.state, _US_TOTAL)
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
    other = _other_window(_US_TOTAL, _OTHER_YEARS)
    conversation = await _conversation(
        _US_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND}, found=[other]
    )
    state = conversation.state
    state[ORCHESTRATOR_PRICE_DECISIONS_KEY] = {
        **state[ORCHESTRATOR_PRICE_DECISIONS_KEY],
        _US_TOTAL["spec_id"]: decided(_CONSTANT_2022, source="user"),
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
    key = part_identity(_US_TOTAL, _US_TOTAL["spec_id"])
    held = state[ORCHESTRATOR_PRICE_DECISIONS_KEY][key]
    assert (held["source"], UnitChoice.model_validate(held["unit"])) == ("user", _CONSTANT_2022)


async def test_a_decision_made_while_the_plan_compiled_prices_it_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another `propose_plan` in the same planner response records US total
    ODA `default` in constant 2024 US dollars while this plan, priced with
    the part undecided, compiles. The plan is priced again and reads the
    part in the unit the record holds."""
    conversation = await _conversation(_US_TOTAL)
    constant_2024 = UnitChoice.model_validate(_CONSTANT_2024)
    compiles = 0

    def compiled(**kwargs: Any) -> Any:
        nonlocal compiles
        compiles += 1
        if compiles == 1:
            _decide(conversation.state, _US_TOTAL, decided(constant_2024, source="default"))
        return compile_plan(**kwargs)

    monkeypatch.setattr(core, "compile_plan", compiled)

    await conversation.propose([_dataset(), _totals()])

    identity = conversation.identity(conversation.retrieved("us_oda"))
    assert UnitChoice.model_validate(_unit_requested(identity)) == constant_2024
    decision = _decision_of(conversation.state, _US_TOTAL)
    assert decision is not None and decision["source"] == "default"
    assert UnitChoice.model_validate(decision["unit"]) == constant_2024


def test_two_unit_refusals_of_one_translation_are_two_failures() -> None:
    """The repeat guard tells two refusals of one translation apart by what
    they refuse."""
    translation = Translation(
        operations=(
            RetrieveOperation(id="us", requirement_id="us_oda", spec_id=_US_TOTAL["spec_id"]),
        ),
        terminal=("us",),
    )
    first = unit_not_served(UnitNotServed("us_oda", "no series", partners=("uk_oda",)))
    second = unit_not_served(UnitNotServed("us_oda", "no series", partners=("fr_oda",)))

    assert _failure_fingerprint(translation, first) != _failure_fingerprint(translation, second)


async def test_a_series_search_answers_as_no_one_dataset_is_refused_for_that_fault() -> None:
    """Search answers the series of the decided part with no one dataset:
    the plan is referred back for that fault, not for another dataset."""
    conversation = await _conversation(_US_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})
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


def _in_currency(block: Mapping[str, Any], currency: str) -> dict[str, Any]:
    """`block` served in `currency` instead of US dollars: another part."""
    other = _currency_of(block, currency)
    spec_id = spec_id_for(canonicalize(other["definition"]["identity"]))
    other["spec_id"] = other["definition"]["spec_id"] = spec_id
    return other


def _decision_unit(state: Any, block: Mapping[str, Any]) -> tuple[str, UnitChoice | None]:
    decision = _decision_of(state, block)
    assert decision is not None
    unit = UnitChoice.model_validate(decision["unit"]) if decision["unit"] else None
    return decision["source"], unit


async def test_a_plan_read_of_one_year_decides_the_part_as_searched_for_the_turn() -> None:
    """A plan reads US total ODA over one year, its first read: the part is
    decided `default_refused` in the current US dollars it is searched in.
    A trend fetch of it later in the turn reads it as searched too."""
    conversation = await _conversation(_US_TOTAL)

    await conversation.propose([_dataset(period=Period(start=2022, end=2022)), _totals()])

    assert _decision_unit(conversation.state, _US_TOTAL) == ("default_refused", _CURRENT_CHOICE)
    call = OrchestratorCall(state=conversation.state, turn_id="turn-1")
    await conversation.tools["fetch"](_US_TOTAL["spec_id"], call, scope=_TREND)
    assert [p for p in conversation.fetch_search.posted if _unit_requested(p["identity"])] == []


async def test_a_refused_parts_unstated_read_takes_the_searched_unit_not_a_stated_reads() -> None:
    """US total ODA is decided `default_refused`. The plan reads it stating
    constant 2022 US dollars through the series Search found in them, and
    again over other years stating no unit. The unstated read takes the
    part's searched unit, current US dollars, never the stated read's."""
    constant = _in_unit(_US_TOTAL, _CONSTANT_2022)
    conversation = await _conversation(_US_TOTAL, found=[constant])
    _decide(
        conversation.state,
        _US_TOTAL,
        decided(_CURRENT_CHOICE, source="default_refused", reason="one period"),
    )

    await conversation.propose(
        [
            _dataset(
                requirement_id="us_constant",
                unit=Unit(currency="USD", prices="constant", base_year=2022),
                pin=None,
            ),
            _totals(input_id="us_constant", requirement_id="constant_totals"),
            _dataset(period=_OTHER_YEARS),
            _totals(),
        ]
    )

    assert _unit_requested(conversation.identity(conversation.retrieved("us_oda"))) is None


async def test_two_free_parts_searched_in_different_units_are_read_in_one() -> None:
    """US total ODA, in US dollars, and UK total ODA served in pounds, both
    undecided and open, are summed. Neither is fixed, so the first in plan
    order seeds the sum's unit: both parts are read in current US dollars,
    in one form, by request, the plan translates, and each part is decided
    `default` in them."""
    uk_in_pounds = _in_currency(_UK_TOTAL, "GBP")
    conversation = await _conversation(_US_TOTAL, uk_in_pounds)
    conversation.translation.currencies["GBR"] = "GBP"
    uk = _dataset(
        requirement_id="uk_oda", measure="UK total ODA", pin=uk_in_pounds["spec_id"], donor="GBR"
    )

    await conversation.propose([_dataset(), uk, _sum("both", "us_oda", "uk_oda")])

    for requirement_id in ("us_oda", "uk_oda"):
        identity = conversation.identity(conversation.retrieved(requirement_id))
        assert UnitChoice.model_validate(_unit_requested(identity)) == _CURRENT_CHOICE
    for block in (_US_TOTAL, uk_in_pounds):
        assert _decision_unit(conversation.state, block) == ("default", _CURRENT_CHOICE)


async def test_a_part_whose_prices_are_never_open_pairs_an_open_part_in_its_unit() -> None:
    """French total ODA is served only in constant 2022 US dollars, with no
    price bases listed; US total ODA, undecided and open, is summed with
    it. The French part holds its unit, so the US part is read in it."""
    fixed = _without_price_bases(_in_unit(_FR_TOTAL, _CONSTANT_2022))
    conversation = await _conversation(_US_TOTAL, fixed)

    await conversation.propose([_dataset(), _fr(fixed), _sum("both", "us_oda", "fr_oda")])

    us_identity = conversation.identity(conversation.retrieved("us_oda"))
    assert UnitChoice.model_validate(_unit_requested(us_identity)) == _CONSTANT_2022
    assert _decision_unit(conversation.state, _US_TOTAL) == ("default", _CONSTANT_2022)
    assert _decision_of(conversation.state, fixed) is None


async def test_a_part_the_plan_reads_only_in_a_stated_unit_is_decided_as_searched() -> None:
    """The plan reads US total ODA, undecided, only through a requirement
    stating current US dollars: as a fetch naming its unit does, the part
    is decided `default_refused` in that unit for the turn."""
    conversation = await _conversation(_US_TOTAL)

    await conversation.propose([_dataset(unit=_CURRENT), _totals()])

    assert _decision_unit(conversation.state, _US_TOTAL) == ("default_refused", _CURRENT_CHOICE)


async def test_a_decided_part_summed_with_a_part_picked_in_another_unit_is_referred() -> None:
    """US total ODA is decided in constant 2024 US dollars and the user
    picked current US dollars for French total ODA; a plan sums them. The
    plan is referred back naming both, before any compile, and stating the
    same unit on both requirements prices."""
    conversation = await _conversation(_US_TOTAL, _FR_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})
    _decide(conversation.state, _FR_TOTAL, decided(_CURRENT_CHOICE, source="user"))

    answer = await conversation.propose(
        [_dataset(), _fr(), _sum("both", "us_oda", "fr_oda")], translated=False
    )

    referral = answer["translation"]
    assert (referral["kind"], referral["stop_code"]) == (
        "requirement_unmeetable",
        "unit_not_served",
    )
    assert {referral["requirement_id"], *referral["partners"]} == {"us_oda", "fr_oda"}

    repaired = await _conversation(_US_TOTAL, _FR_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})
    _decide(repaired.state, _FR_TOTAL, decided(_CURRENT_CHOICE, source="user"))
    await repaired.propose(
        [_dataset(unit=_CURRENT), _fr(unit=_CURRENT), _sum("both", "us_oda", "fr_oda")]
    )


async def test_an_amendment_after_the_users_pick_reads_a_pinned_copy_in_the_pick() -> None:
    """A plan pinned US total ODA's constant 2024 series over other years,
    the part's default. The user then picks current US dollars, and an
    amendment of the plan reads the part in them, not in the copy's unit."""
    conversation = await _conversation(_US_TOTAL, fetches={_US_TOTAL["spec_id"]: _TREND})
    answer = await conversation.propose([_dataset(period=_OTHER_YEARS), _totals()])
    copy = conversation.retrieved("us_oda")
    assert UnitChoice.model_validate(_unit_requested(conversation.identity(copy))) == (
        UnitChoice.model_validate(_CONSTANT_2024)
    )
    _decide(conversation.state, _US_TOTAL, decided(_CURRENT_CHOICE, source="user"))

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
    conversation = await _conversation(_US_TOTAL)
    units = iter([_CONSTANT_2022, UnitChoice.model_validate(_CONSTANT_2024)])

    def compiled(**kwargs: Any) -> Any:
        key = part_identity(_US_TOTAL, _US_TOTAL["spec_id"])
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
    key = part_identity(_US_TOTAL, _US_TOTAL["spec_id"])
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
        state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {
            "price_decisions": {_US_TOTAL["spec_id"]: _USER_2022}
        }
    elif seed == "prices-before-decisions":
        state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}


# By state: the unit a fetch reads in, the unit a plan reads in, and the
# decision on record after each, (source, unit) or None. The undecided row
# is the one intended difference a first read makes: a fetch takes constant
# prices, a plan the searched unit; each records what it read in.
_OUTCOMES = {
    "undecided": (_CONSTANT_2024, None, ("default", _CONSTANT_2024), ("default", None)),
    "default": (_CONSTANT_2024, _CONSTANT_2024, ("default", _CONSTANT_2024), None),
    "user": (None, None, ("user", None), None),
    "default_refused": (None, None, ("default_refused", None), None),
    "user-under-spec-id": (
        _USER_2022["unit"],
        _USER_2022["unit"],
        ("user", _USER_2022["unit"]),
        None,
    ),
    "prices-before-decisions": (None, None, None, None),
}


@pytest.mark.parametrize("seed", list(_OUTCOMES))
async def test_a_fetch_and_a_plan_read_a_part_by_one_answer(seed: str) -> None:
    """The same state of US total ODA's prices, read by a trend fetch and
    by a plan over the same years: each reads the unit the record holds, or
    records what it read; the one difference is a first read's chooser."""
    fetch_unit, plan_unit, after_fetch, after_plan = _OUTCOMES[seed]

    fetched = await _conversation(_US_TOTAL)
    _seeded(fetched.state, seed)
    call = OrchestratorCall(state=fetched.state, turn_id="turn-1")
    await fetched.tools["fetch"](_US_TOTAL["spec_id"], call, scope=_TREND)
    requested = [
        _unit_requested(p["identity"])
        for p in fetched.fetch_search.posted
        if _unit_requested(p["identity"])
    ]
    assert requested == ([fetch_unit] if fetch_unit else [])

    planned = await _conversation(_US_TOTAL)
    _seeded(planned.state, seed)
    await planned.propose([_dataset(), _totals()])
    assert _unit_requested(planned.identity(planned.retrieved("us_oda"))) == plan_unit

    for conversation, after in ((fetched, after_fetch), (planned, after_plan or after_fetch)):
        decision = price_decision(
            conversation.state,
            part_identity(_US_TOTAL, _US_TOTAL["spec_id"]),
            _US_TOTAL["spec_id"],
        )
        if after is None:
            assert decision is None
            continue
        source, unit = after
        assert decision is not None and decision["source"] == source
        if seed == "undecided" and conversation is planned:
            assert decision["unit"] == _CURRENT_CHOICE.model_dump(mode="json", exclude_none=True)
        elif unit is not None:
            assert decision["unit"] == unit


async def test_two_units_neither_the_conversation_chose_go_to_the_compiler() -> None:
    """French total ODA, served with no price bases, is summed with US total
    ODA read in constant 2022 US dollars as the plan states. Neither unit is
    one the conversation decided, so pricing refers nothing and the
    compile's own unit repair answers."""
    unpriced = _without_price_bases(_FR_TOTAL)
    constant = _in_unit(_US_TOTAL, _CONSTANT_2022)
    conversation = await _conversation(constant, unpriced)

    answer = await conversation.propose(
        [
            _dataset(
                unit=Unit(currency="USD", prices="constant", base_year=2022),
                pin=constant["spec_id"],
            ),
            _fr(unpriced),
            _sum("both", "us_oda", "fr_oda"),
        ],
        translated=False,
    )

    referral = answer["translation"]
    assert referral["kind"] == "requirement_unmeetable"
    assert referral.get("stop_code") is None
    assert "partners" not in referral
    # The sum holds two units, so no read moves to read it in one form.
    assert not [
        p
        for p in conversation.translation.posted
        if "country/FRA" in json.dumps(p["identity"]) and _unit_requested(p["identity"])
    ]


async def test_a_conversation_taking_no_default_prices_only_the_users_pick() -> None:
    """A conversation recorded before price decisions: the user picked
    constant 2022 US dollars for US total ODA, and French total ODA, open
    and undecided, takes no default. The plan reads the US part in the
    user's pick and the French part as discovered, decides nothing, and
    leaves the sum of two units to the compile's own referral."""
    conversation = await _conversation(_US_TOTAL, _FR_TOTAL)
    conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}
    _decide(conversation.state, _US_TOTAL, _USER_2022)

    answer = await conversation.propose(
        [_dataset(), _fr(), _sum("both", "us_oda", "fr_oda")], translated=False
    )

    referral = answer["translation"]
    assert referral.get("stop_code") is None
    posted = [p for p in conversation.translation.posted if _unit_requested(p["identity"])]
    assert [_unit_requested(p["identity"]) for p in posted] == [_USER_2022["unit"]]
    assert "country/USA" in json.dumps(posted[0]["identity"])
    assert _decision_of(conversation.state, _FR_TOTAL) is None


async def test_a_conversation_taking_no_default_reads_a_picked_part_in_the_pick() -> None:
    """A conversation recorded before price decisions, where the user picked
    constant 2022 US dollars for US total ODA: a plan over the part reads it
    in the pick, as every fetch of it does."""
    conversation = await _conversation(_US_TOTAL)
    conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}
    _decide(conversation.state, _US_TOTAL, _USER_2022)

    await conversation.propose([_dataset(), _totals()])

    identity = conversation.identity(conversation.retrieved("us_oda"))
    assert _unit_requested(identity) == _USER_2022["unit"]


async def test_a_conversation_taking_no_default_leaves_an_unpicked_plan_as_discovered() -> None:
    """A conversation recorded before price decisions: a plan pins the
    constant 2024 series a fetch once served US total ODA through, and the
    part was never picked. The plan reads the series it pins, decides
    nothing, and resolves nothing."""
    constant_2024 = UnitChoice.model_validate(_CONSTANT_2024)
    series = _in_unit(_US_TOTAL, constant_2024)
    conversation = await _conversation(_US_TOTAL, series)
    link = {"part": _US_TOTAL["spec_id"], "unit": _CONSTANT_2024, "sibling": None, "facets": None}
    conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {
        PRICES_BEFORE_DECISIONS: True,
        "unit_defaults": {series["spec_id"]: [link]},
    }

    await conversation.propose([_dataset(pin=series["spec_id"]), _totals()])

    retrieved = conversation.identity(conversation.retrieved("us_oda"))
    assert UnitChoice.model_validate(_unit_requested(retrieved)) == constant_2024
    assert _decision_of(conversation.state, _US_TOTAL) is None


@pytest.mark.parametrize("french_pick", [None, _USER_2022], ids=["unpicked", "picked-elsewhere"])
async def test_a_conversation_taking_no_default_leaves_stated_forms_to_the_compile(
    french_pick: dict[str, Any] | None,
) -> None:
    """A conversation recorded before price decisions: the plan states
    current US dollars on US total ODA, served by ref, and on French total
    ODA, pinned to its series requesting them, and compares the two. No US
    read is picked, and the French pick, where the user made one, governs
    no read the plan leaves unstated. No read moves to one form, nothing is
    kept, and the compile refers the two forms back."""
    fr_current = _in_unit(_FR_TOTAL, _CURRENT_CHOICE)
    conversation = await _conversation(_US_TOTAL, fr_current)
    conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}
    if french_pick is not None:
        _decide(conversation.state, _FR_TOTAL, french_pick)

    answer = await conversation.propose(
        [
            _dataset(unit=_CURRENT),
            _fr(fr_current, unit=_CURRENT),
            _compare("both", "us_oda", "fr_oda"),
        ],
        translated=False,
    )

    assert not [
        p
        for p in conversation.translation.posted
        if "country/USA" in json.dumps(p["identity"]) and _unit_requested(p["identity"])
    ]
    assert not conversation.state.get(PRICE_SERIES_KEY)
    referral = answer["translation"]
    assert (referral["kind"], referral["constraint"]) == (
        "requirement_needs_repair",
        CompileIssueCode.FRAME_UNIT_FORMS_DIFFER,
    )


@pytest.mark.parametrize(
    ("before_decisions", "refused"),
    [
        pytest.param(True, False, id="old"),
        pytest.param(False, False, id="new"),
        pytest.param(False, True, id="new-refused"),
    ],
)
async def test_a_read_with_no_unit_links_no_reads_into_one_form(
    before_decisions: bool, refused: bool
) -> None:
    """The user picked current US dollars for French total ODA, read by
    request. The plan states current US dollars on US total ODA, served by
    ref, and compares it with UK total ODA, undecided, then the UK part with
    the French one.

    In a conversation recorded before price decisions the UK read takes no
    unit and keeps its form, so it links the US read to nothing: no US read
    moves and the compile refers the two forms back. In a later
    conversation the UK read is paired in current US dollars, the three are
    read by request, and the plan translates; with the US series refused,
    the referral names the UK read as the US read's partner."""
    fr_current = _in_unit(_FR_TOTAL, _CURRENT_CHOICE)
    conversation = await _conversation(_US_TOTAL, _UK_TOTAL, fr_current)
    if before_decisions:
        conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}
    _decide(conversation.state, _FR_TOTAL, decided(_CURRENT_CHOICE, source="user"))
    if refused:
        conversation.translation.refused_donor = "USA"
        conversation.translation.refusal = {"code": "definition_not_found", "message": "no series"}

    answer = await conversation.propose(
        [
            _dataset(unit=_CURRENT),
            _uk(),
            _fr(fr_current),
            _compare("us_uk", "us_oda", "uk_oda"),
            _compare("uk_fr", "uk_oda", "fr_oda"),
        ],
        translated=not before_decisions and not refused,
    )

    us_requests = [
        p
        for p in conversation.translation.posted
        if "country/USA" in json.dumps(p["identity"]) and _unit_requested(p["identity"])
    ]
    referral = answer.get("translation")
    if before_decisions:
        assert not us_requests
        assert (referral["kind"], referral["constraint"]) == (
            "requirement_needs_repair",
            CompileIssueCode.FRAME_UNIT_FORMS_DIFFER,
        )
    elif refused:
        assert (referral["requirement_id"], referral["stop_code"], referral["partners"]) == (
            "us_oda",
            "unit_not_served",
            ["uk_oda"],
        )
    else:
        current = _CURRENT_CHOICE.model_dump(mode="json", exclude_none=True)
        for requirement_id in ("us_oda", "uk_oda", "fr_oda"):
            assert _requested(conversation, requirement_id) == current, requirement_id


def _unitless(block: Mapping[str, Any]) -> dict[str, Any]:
    """`block` served in no unit the harness reads, with no price bases: a
    part read in no unit."""
    restated = json.loads(json.dumps(_without_price_bases(dict(block))))
    restated["resolved"].get("facets", {}).pop("unit", None)
    return restated


_STATED_2022 = Unit(currency="USD", prices="constant", base_year=2022)
_STATED_2015 = Unit(currency="USD", prices="constant", base_year=2015)
_STATED_EUR = Unit(currency="EUR", prices="current")


def _alone() -> tuple[list[Mapping[str, Any]], list[EvidenceRequirement]]:
    return [], [_totals()]


def _beside_a_unitless_part() -> tuple[list[Mapping[str, Any]], list[EvidenceRequirement]]:
    unitless = _unitless(_UK_TOTAL)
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
    plan_of: Callable[[], tuple[list[Mapping[str, Any]], list[EvidenceRequirement]]],
    stated_unit: Unit,
    picked_2022: bool,
    before_decisions: bool,
) -> None:
    """The plan states a unit on US total ODA, pinned to the part served in
    current US dollars by ref, and reads it alone or beside a part read in
    no unit. The US read moves to the series requesting its stated unit,
    and alone it translates. Where the user picked constant 2022 US
    dollars, read through the reading the part offers in them, a read
    stating another unit is requested in that unit: the pick's reading
    serves the pick's unit only. In a conversation
    recorded before price decisions the read is unpicked, so it keeps its
    pin and the compile refers it."""
    part = _sibling_part() if picked_2022 else _US_TOTAL
    partners, requirements = plan_of()
    conversation = await _conversation(part, *partners)
    reading = (part["resolved"].get("alternative_measures") or [None])[0]
    if picked_2022:
        sibling = reading["definition"]["spec_id"]
        _decide(conversation.state, part, decided(_CONSTANT_2022, source="user", sibling=sibling))
    if before_decisions:
        conversation.state[ORCHESTRATOR_PRIOR_LEDGER_KEY] = {PRICES_BEFORE_DECISIONS: True}
    stated = _dataset(unit=stated_unit)

    answer = await conversation.propose([stated, *requirements], translated=False)

    us_requests = [
        _unit_requested(p["identity"])
        for p in conversation.translation.posted
        if "country/USA" in json.dumps(p["identity"]) and _unit_requested(p["identity"])
    ]
    referral = answer.get("translation") or {}
    if before_decisions:
        assert not us_requests
        assert referral["requirement_id"] == "us_oda"
        return
    wanted = UnitChoice.model_validate(stated_unit.model_dump(mode="json"))
    assert us_requests == [wanted.model_dump(mode="json", exclude_none=True)]
    if picked_2022:
        posted = {p["spec_id"] for p in conversation.translation.posted}
        assert reading["definition"]["spec_id"] not in posted
    if not partners:
        assert _requested(conversation, "us_oda") == us_requests[0]


async def test_a_stated_only_read_of_a_part_whose_prices_are_never_open_records_nothing() -> None:
    """The plan reads French total ODA, served with no price bases, only
    through a requirement stating current US dollars. No read of the part
    chooses its prices, so nothing is recorded on it."""
    unpriced = _without_price_bases(_FR_TOTAL)
    conversation = await _conversation(unpriced)

    await conversation.propose([_fr(unpriced, unit=_CURRENT), _totals(input_id="fr_oda")])

    assert _decision_of(conversation.state, unpriced) is None


# --- one form per component -------------------------------------------------


def _requested(conversation: _Conversation, requirement_id: str) -> Any:
    return _unit_requested(conversation.identity(conversation.retrieved(requirement_id)))


def _compare(requirement_id: str, left: str, right: str) -> ComparisonRequirement:
    return ComparisonRequirement(
        id=requirement_id,
        minuend=RequirementSide(input_id=left),
        subtrahend=RequirementSide(input_id=right),
    )


async def test_a_chain_of_comparisons_is_read_in_one_form() -> None:
    """US and UK total ODA, undecided, are read by ref in current US
    dollars; French total ODA, picked by the user in current US dollars, is
    read by request. The plan compares the US with the UK part, then the UK
    with the French: one retrieval of the UK part sits in both, so all three
    are read by request, and the plan translates."""
    fr_current = _in_unit(_FR_TOTAL, _CURRENT_CHOICE)
    conversation = await _conversation(_US_TOTAL, _UK_TOTAL, fr_current)
    _decide(conversation.state, _FR_TOTAL, decided(_CURRENT_CHOICE, source="user"))

    await conversation.propose(
        [
            _dataset(),
            _uk(),
            _fr(fr_current),
            _compare("us_uk", "us_oda", "uk_oda"),
            _compare("uk_fr", "uk_oda", "fr_oda"),
        ]
    )

    current = _CURRENT_CHOICE.model_dump(mode="json", exclude_none=True)
    for requirement_id in ("us_oda", "uk_oda", "fr_oda"):
        assert _requested(conversation, requirement_id) == current, requirement_id


async def test_a_stated_read_by_ref_moves_onto_the_request_in_its_stated_unit() -> None:
    """The plan states current US dollars for US total ODA, served by ref,
    and compares it with French total ODA, which the user picked in current US
    dollars and is read by request. The stated read moves onto the series
    requesting its stated unit, which the requirement still states."""
    fr_current = _in_unit(_FR_TOTAL, _CURRENT_CHOICE)
    conversation = await _conversation(_US_TOTAL, fr_current)
    _decide(conversation.state, _FR_TOTAL, decided(_CURRENT_CHOICE, source="user"))

    await conversation.propose(
        [_dataset(unit=_CURRENT), _fr(fr_current), _compare("both", "us_oda", "fr_oda")]
    )

    current = _CURRENT_CHOICE.model_dump(mode="json", exclude_none=True)
    assert _requested(conversation, "us_oda") == current
    assert conversation.requirement("us_oda").unit == _CURRENT


async def test_a_part_read_by_request_beside_its_partner_records_its_own_route() -> None:
    """US total ODA, undecided, offers constant 2022 US dollars as a reading
    beside it; French total ODA, which the user picked in them, is read by
    request. The US part is read once, by request, and decided `default`
    on its own route, the sibling reading."""
    part = _sibling_part()
    fr_constant = _in_unit(_FR_TOTAL, _CONSTANT_2022)
    conversation = await _conversation(part, fr_constant)
    _decide(conversation.state, _FR_TOTAL, _USER_2022)

    await conversation.propose([_dataset(), _fr(fr_constant), _sum("both", "us_oda", "fr_oda")])

    us_series = [
        p
        for p in conversation.translation.posted
        if "country/USA" in json.dumps(p["identity"])
        and "unit" in (p["identity"].get("facets") or {})
    ]
    assert len(us_series) == 1 and _unit_requested(us_series[0]["identity"])
    decision = _decision_of(conversation.state, part)
    assert decision is not None
    (sibling,) = part["resolved"]["alternative_measures"]
    assert (decision["route"], decision["sibling"]) == (
        "sibling",
        sibling["definition"]["spec_id"],
    )


async def test_a_part_decided_in_an_unreadable_unit_read_only_as_stated_translates() -> None:
    """US total ODA holds a default whose unit cannot be read; the plan
    reads it only through a requirement stating current US dollars. The
    stated read is read as stated."""
    conversation = await _conversation(_US_TOTAL)
    unreadable = {**decided(_CURRENT_CHOICE, source="default"), "unit": {"currency": "USD"}}
    _decide(conversation.state, _US_TOTAL, unreadable)

    await conversation.propose([_dataset(unit=_CURRENT), _totals()])

    assert _requested(conversation, "us_oda") is None


async def test_a_conversations_unit_against_another_names_the_decided_member() -> None:
    """US total ODA is decided in constant 2024 US dollars. The plan reads
    it stating that unit, then again stating none, and sums both with
    French total ODA, served in current US dollars with no price bases. The
    referral is on the read the conversation fixed, beside the French one."""
    constant_2024 = UnitChoice.model_validate(_CONSTANT_2024)
    series = _in_unit(_US_TOTAL, constant_2024)
    unpriced = _without_price_bases(_FR_TOTAL)
    conversation = await _conversation(
        _US_TOTAL, series, unpriced, fetches={_US_TOTAL["spec_id"]: _TREND}
    )

    answer = await conversation.propose(
        [
            _dataset(
                requirement_id="us_stated",
                unit=Unit(currency="USD", prices="constant", base_year=2024),
                pin=series["spec_id"],
            ),
            _dataset(),
            _fr(unpriced),
            _sum("us_twice", "us_stated", "us_oda"),
            _sum("with_fr", "us_twice", "fr_oda"),
        ],
        translated=False,
    )

    referral = answer["translation"]
    assert (referral["requirement_id"], referral["partners"]) == ("us_oda", ["fr_oda"])
