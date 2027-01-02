"""Fixtures for the executor suite: a scripted surface and approved plans. The surface's schemas are
the real servers', so the capability table's pinned hashes match and the executor's surface check
passes.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import pytest
import rfc8785
from analysis_mcp.errors.refusal import ToolRefusal, to_tool_result
from analysis_mcp.server import mcp as analysis_mcp
from common.mcp.meta_keys import LATEST_YEAR_META_KEY
from data_mcp.server import mcp as data_mcp
from harness.agents.host.surface import child_executor
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.compilation.rolling import is_rolling
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import (
    ProgressCallback,
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
)
from harness.plan.model.decisions import Decision, PlanStatus
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    DerivedRequirement,
    Entity,
    FirstYear,
    GrowthRequirement,
    JoinRequirement,
)
from harness.plan.search.families import member_digest
from harness.plan.terms.operations import (
    AggregateOperation,
    CompareOperation,
    FilterOperation,
    GrowthOperation,
    JoinOperation,
    Operation,
    QuotientOfOperation,
    RetrieveOperation,
    ShareOfOperation,
    Side,
    Translation,
)
from harness.plan.terms.records import (
    GroupBy,
    Period,
    PeriodThreshold,
    Reduction,
    RelativePeriod,
    RollingWindow,
)
from harness.plan.terms.workflow import ResolvedEntity, SelectedSource

from ...support.pipeline.version_results import (
    stub_frame_series_statistics,
    version_facts,
    version_result,
)
from ...support.plan.requirement_builders import (
    aggregate_of,
    comparison_of,
    filter_of,
    quotient_of,
    share_of,
)

SPEC_KENYA = "spec_" + "a" * 32
SPEC_POPULATION = "spec_" + "c" * 32
SPEC_GDP = "spec_" + "d" * 32
CONTENT_VERSION = "cv_" + "1" * 32
RESULT_FRAME: dict[str, Any] = {
    "spec_id": "ops_" + "2" * 32,
    "content_version": "ocv_" + "3" * 32,
    "rows": 1,
    "role_keys": [],
    "stat_var_count": 1,
}


def _fixture_stat_var(source: SelectedSource) -> str:
    return str((source.identity or {}).get("stat_var") or "Stat")


# Registered by reference, so a test that changes the list afterwards changes what the evidence
# check reads.
_StatsRegistry = dict[tuple[str, str], list[dict[str, Any]]]


@pytest.fixture
def _stats_by_manifest() -> _StatsRegistry:
    return {}


@pytest.fixture(autouse=True)
def _stub_fetch_series_statistics(
    monkeypatch: pytest.MonkeyPatch, _stats_by_manifest: _StatsRegistry
) -> None:
    """Read each retrieval's statistics from `_stats_by_manifest`, since tests script `get_data`
    directly and register no frame.
    """
    stub_frame_series_statistics(monkeypatch, _stats_by_manifest)


class ScriptedSurface:
    """Answers each tool from a queue of results, repeating the last one and raising an `Exception`.

    The wait of `delays` comes after the answer is picked, so concurrent callers get answers in call
    order. `max_concurrency` is the most calls in that wait at once.
    """

    def __init__(
        self,
        *,
        schemas: Sequence[ToolSchema],
        responses: Mapping[str, Sequence[ToolCallResult | Exception]],
        delays: Mapping[str, float] | None = None,
    ) -> None:
        self.schemas = list(schemas)
        self.queues = {name: deque(items) for name, items in responses.items()}
        self.delays = dict(delays or {})
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.listed = 0
        self.max_concurrency = 0
        self._in_flight = 0

    async def list_tools(self) -> list[ToolSchema]:
        self.listed += 1
        return list(self.schemas)

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        self.calls.append((op, dict(arguments)))
        queue = self.queues.get(op)
        if not queue:
            raise ToolSurfaceUnavailableError(f"no scripted answer for {op!r}", retryable=True)
        item = queue.popleft() if len(queue) > 1 else queue[0]
        delay = self.delays.get(op)
        if delay:
            self._in_flight += 1
            self.max_concurrency = max(self.max_concurrency, self._in_flight)
            try:
                await asyncio.sleep(delay)
            finally:
                self._in_flight -= 1
        if isinstance(item, Exception):
            raise item
        return item


def ok(structured_content: Mapping[str, Any], text: str = "digest") -> ToolCallResult:
    return ToolCallResult(is_error=False, structured_content=dict(structured_content), text=text)


def refusal(code: str, retry_mode: str, **extra: Any) -> ToolCallResult:
    return ToolCallResult(
        is_error=True,
        structured_content={"code": code, "retry_mode": retry_mode, **extra},
        text=f"refused: {code}",
    )


@pytest.fixture
async def real_schemas() -> list[ToolSchema]:
    return await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()


def with_raw_schema_pins(plan: Plan, schemas: Sequence[ToolSchema]) -> Plan:
    """Each step pins the SHA-256 of its tool's whole schema, prose included, as a plan compiled
    before pins went structural does.
    """

    def raw(schema: Mapping[str, object]) -> str:
        return hashlib.sha256(rfc8785.dumps(dict(schema))).hexdigest()

    by_name = {schema.name: schema for schema in schemas}
    assert plan.workflow is not None
    steps = tuple(
        step.model_copy(
            update={
                "input_schema_hash": raw(by_name[step.tool.name].parameters),
                "output_schema_hash": (
                    None
                    if (output := by_name[step.tool.name].output_schema) is None
                    else raw(output)
                ),
            }
        )
        for step in plan.workflow.steps
    )
    workflow = plan.workflow.model_copy(update={"steps": steps})
    legacy = plan.model_copy(update={"workflow": workflow})
    return legacy.model_copy(update={"approved_revision": plan_revision(legacy)})


def _statistics(stat_var: str, entity: ResolvedEntity, unit: str | None) -> list[dict[str, Any]]:
    return [
        {
            "stat_var": f"dcid:{stat_var}",
            "entities": [{"role": entity.role, "ref": entity.ref}],
            "facet": {"unit": unit} if unit else {},
            "observations": 10,
            "first": {"value": 100.0, "period": "2015"},
            "latest": {"value": 109.0, "period": "2024"},
            "minimum": {"value": 100.0, "period": "2015"},
            "maximum": {"value": 109.0, "period": "2024"},
        }
    ]


_FLOW_AXES = {"recipient": "destination", "donor": "origin"}
_COLUMN_ON_AXIS = {axis: column for column, axis in _FLOW_AXES.items()}


def frame_role_keys(role_keys: Sequence[str]) -> list[str]:
    """`role_keys` spelled as a test frame's columns, as analysis-mcp reports them."""
    return [_COLUMN_ON_AXIS.get(key, key) for key in role_keys]


def _retrieval(
    registry: _StatsRegistry,
    *,
    spec_id: str,
    statistics: list[dict[str, Any]],
    content_version: str = CONTENT_VERSION,
    frame_ref: dict[str, str] | None = None,
    stat_var_count: int = 1,
    role_keys: Sequence[str] = (),
    **facts: Any,
) -> dict[str, Any]:
    """`get_data`'s result for one version. `statistics` is registered as its frame's statistics and
    kept on the result for a test to change.
    """
    registry[(spec_id, content_version)] = statistics
    dimensions = [{"name": role, "axis": _FLOW_AXES.get(role)} for role in role_keys]
    facts = version_facts(dataset=spec_id, version=content_version, dimensions=dimensions) | facts
    result = version_result(
        facts, frame_ref=frame_ref, role_keys=role_keys, stat_var_count=stat_var_count
    )
    return result | {"statistics": statistics}


@pytest.fixture
def manifest(_stats_by_manifest: _StatsRegistry) -> Callable[..., dict[str, Any]]:
    """Ten annual observations for Kenya, 2015 to 2024, in USD. Changing the returned `statistics`
    list changes what the evidence check reads.
    """

    def _manifest(**overrides: Any) -> dict[str, Any]:
        statistics = _statistics(
            "DebtServicePaid",
            ResolvedEntity(role="recipient", ref="country/KEN", label="Kenya"),
            "USD",
        )
        return _retrieval(
            _stats_by_manifest,
            **(
                {"spec_id": SPEC_KENYA, "statistics": statistics, "role_keys": ("recipient",)}
                | overrides
            ),
        )

    return _manifest


@pytest.fixture
def manifest_for(_stats_by_manifest: _StatsRegistry) -> Callable[..., dict[str, Any]]:
    def _manifest_for(source: SelectedSource, **overrides: Any) -> dict[str, Any]:
        entity = (
            source.entities[0]
            if source.entities
            else ResolvedEntity(role="recipient", ref="country/KEN", label="Kenya")
        )
        statistics = _statistics(_fixture_stat_var(source), entity, source.unit_ref)
        roles = tuple(dict.fromkeys(entity.role for entity in source.entities)) or (entity.role,)
        return _retrieval(
            _stats_by_manifest,
            **(
                {"spec_id": source.spec_id, "statistics": statistics, "role_keys": roles}
                | overrides
            ),
        )

    return _manifest_for


@pytest.fixture
def population_source() -> Callable[..., SelectedSource]:
    def _population_source(**overrides: Any) -> SelectedSource:
        fields: dict[str, Any] = {
            "spec_id": SPEC_POPULATION,
            "sentence": "total population of Kenya, 2015 to 2024",
            "confidence": "high",
            "has_data": True,
            "served_count": 1,
            "shape_member_count": 1,
            "shape_member_digest": member_digest(["Population"]),
            "entities": (ResolvedEntity(role="country", ref="country/KEN", label="Kenya"),),
            "unit_ref": None,
            "unit_label": None,
            "coverage_window": Period(start=2015, end=2024),
            "identity": {"stat_var": "Population"},
        }
        return SelectedSource(**(fields | overrides))

    return _population_source


@pytest.fixture
def approved_plan(
    decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    derived_requirement: Callable[..., AggregateRequirement],
    source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> Callable[..., Plan]:
    def _approved(**overrides: Any) -> Plan:
        approved_at = overrides.pop("approved_at", datetime.now(UTC))
        dataset = overrides.pop("requirement", requirement())
        draft = Plan(
            question="How much does Kenya pay to service its debt each year?",
            decisions=[decision()],
            evidence_requirements=[dataset, derived_requirement()],
            status=PlanStatus.DRAFT,
        )
        translation = Translation(
            operations=[
                RetrieveOperation(
                    id="debt", requirement_id="annual_debt_service", spec_id=SPEC_KENYA
                ),
                AggregateOperation(
                    id="totals",
                    requirement_id="annual_totals",
                    input="debt",
                    reduction=Reduction.SUM,
                    group_by=(GroupBy.PERIOD,),
                ),
            ],
            terminal=["totals"],
        )
        compiled = compile_plan(
            plan=draft,
            translation=translation,
            schemas={schema.name: schema for schema in real_schemas},
            discovered={"annual_debt_service": overrides.pop("source", source())},
        )
        assert compiled.workflow is not None, compiled.issues
        return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
            at=approved_at
        )

    return _approved


@pytest.fixture
def two_source_plan(
    decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    derived_requirement: Callable[..., AggregateRequirement],
    source: Callable[..., SelectedSource],
    population_source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> Callable[..., Plan]:
    def _two_source(**overrides: Any) -> Plan:
        population = DatasetRequirement(
            id="population",
            decision_ids=["measure"],
            measure="total population",
            entities=[Entity(name="Kenya")],
            period=Period(start=2015, end=2024),
        )
        population_totals = aggregate_of("population_totals", "population", GroupBy.PERIOD)
        draft = Plan(
            question=(
                "How much does Kenya pay to service its debt each year, and what is its population?"
            ),
            decisions=[decision()],
            evidence_requirements=[
                requirement(),
                derived_requirement(),
                population,
                population_totals,
            ],
            status=PlanStatus.DRAFT,
        )
        translation = Translation(
            operations=[
                RetrieveOperation(
                    id="debt", requirement_id="annual_debt_service", spec_id=SPEC_KENYA
                ),
                AggregateOperation(
                    id="totals",
                    requirement_id="annual_totals",
                    input="debt",
                    reduction=Reduction.SUM,
                    group_by=(GroupBy.PERIOD,),
                ),
                RetrieveOperation(id="pop", requirement_id="population", spec_id=SPEC_POPULATION),
                AggregateOperation(
                    id="population_totals_op",
                    requirement_id="population_totals",
                    input="pop",
                    reduction=Reduction.SUM,
                    group_by=(GroupBy.PERIOD,),
                ),
            ],
            terminal=["totals", "population_totals_op"],
        )
        compiled = compile_plan(
            plan=draft,
            translation=translation,
            schemas={schema.name: schema for schema in real_schemas},
            discovered={
                "annual_debt_service": overrides.pop("source", source()),
                "population": overrides.pop("population_source", population_source()),
            },
        )
        assert compiled.workflow is not None, compiled.issues
        return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
            at=datetime.now(UTC)
        )

    return _two_source


@pytest.fixture
def gdp_source(source: Callable[..., SelectedSource]) -> Callable[..., SelectedSource]:
    def _gdp_source(**overrides: Any) -> SelectedSource:
        fields: dict[str, Any] = {
            "spec_id": SPEC_GDP,
            "sentence": "gross domestic product of Kenya, 2010 to 2024",
            "served_count": 1,
            "shape_member_digest": member_digest(["Gdp"]),
            "identity": {"stat_var": "Gdp"},
        }
        return source(**(fields | overrides))

    return _gdp_source


@pytest.fixture
def two_input_plan(
    decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    source: Callable[..., SelectedSource],
    gdp_source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> Callable[..., Plan]:
    """A debt and a GDP retrieval feed one terminal step named `combined`, of the given `kind`."""

    def _two_input(
        *, kind: str = "join", retrieval_ids: tuple[str, str] = ("debt", "gdp"), **overrides: Any
    ) -> Plan:
        debt_id, gdp_id = retrieval_ids
        gdp = requirement(id="annual_gdp", measure="gross domestic product")
        derived: DerivedRequirement
        operation: Operation
        match kind:
            case "join":
                derived = JoinRequirement(
                    id="combined",
                    decision_ids=["measure"],
                    left_id="annual_debt_service",
                    right_id="annual_gdp",
                )
                operation = JoinOperation(
                    id="combined", requirement_id="combined", left=debt_id, right=gdp_id
                )
            case "compare":
                derived = comparison_of("combined", "annual_gdp", "annual_debt_service")
                operation = CompareOperation(
                    id="combined",
                    requirement_id="combined",
                    left=Side(input=debt_id),
                    right=Side(input=gdp_id),
                )
            case "share_of":
                derived = share_of("combined", "annual_debt_service", "annual_gdp")
                operation = ShareOfOperation(
                    id="combined",
                    requirement_id="combined",
                    numerator=Side(input=debt_id),
                    denominator=Side(input=gdp_id),
                )
            case "quotient_of":
                derived = quotient_of("combined", "annual_debt_service", "annual_gdp")
                operation = QuotientOfOperation(
                    id="combined",
                    requirement_id="combined",
                    numerator=Side(input=debt_id),
                    denominator=Side(input=gdp_id),
                )
            case _:
                raise AssertionError(f"unknown terminal kind: {kind!r}")
        draft = Plan(
            question="How does Kenya's debt service compare with its GDP?",
            decisions=[decision()],
            evidence_requirements=[requirement(), gdp, derived],
            status=PlanStatus.DRAFT,
        )
        translation = Translation(
            operations=[
                RetrieveOperation(
                    id=debt_id, requirement_id="annual_debt_service", spec_id=SPEC_KENYA
                ),
                RetrieveOperation(id=gdp_id, requirement_id="annual_gdp", spec_id=SPEC_GDP),
                operation,
            ],
            terminal=["combined"],
        )
        compiled = compile_plan(
            plan=draft,
            translation=translation,
            schemas={schema.name: schema for schema in real_schemas},
            discovered={
                "annual_debt_service": overrides.pop("source", source()),
                "annual_gdp": overrides.pop("gdp_source", gdp_source()),
            },
        )
        assert compiled.workflow is not None, compiled.issues
        return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
            at=datetime.now(UTC)
        )

    return _two_input


@pytest.fixture
def join_plan(two_input_plan: Callable[..., Plan]) -> Callable[..., Plan]:
    def _join(**overrides: Any) -> Plan:
        return two_input_plan(kind="join", **overrides)

    return _join


LAST_FIVE = RollingWindow(
    window_start=RelativePeriod(offset=-5), window_end=RelativePeriod(offset=0)
)


def counted_from(result: ToolCallResult, year: str) -> ToolCallResult:
    meta = {**(result.meta or {}), LATEST_YEAR_META_KEY: {"period": year, "rule": "half1"}}
    return result.model_copy(update={"meta": meta})


@pytest.fixture
def rolling_plan(
    decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    source: Callable[..., SelectedSource],
    population_source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> Callable[..., Plan]:
    """`change` is the growth of `debt` over the last five years and `newest` keeps its newest year.
    The `second_retrieval` is read by neither.
    """

    def _plan(
        *,
        rolling: bool = True,
        second_retrieval: bool = False,
        newest: int = 2024,
        start: int = 2015,
    ) -> Plan:
        window: dict[str, Any] = {"window_start": newest - 5, "window_end": newest}
        if rolling:
            window["rolling"] = LAST_FIVE
        kept = (
            PeriodThreshold(
                op="eq", year=newest, rolling=RelativePeriod(offset=0) if rolling else None
            ),
        )
        requirements: list[Any] = [
            requirement(period=Period(start=start, end=2024), period_end_open=rolling),
            GrowthRequirement(
                id="growth_of_debt",
                decision_ids=["measure"],
                input_id="annual_debt_service",
                **window,
            ),
            filter_of("newest_year", "annual_debt_service", predicates=kept),
        ]
        operations: list[Any] = [
            RetrieveOperation(id="debt", requirement_id="annual_debt_service", spec_id=SPEC_KENYA),
            GrowthOperation(id="change", requirement_id="growth_of_debt", input="debt", **window),
            FilterOperation(
                id="newest", requirement_id="newest_year", input="debt", predicates=kept
            ),
        ]
        terminal = ["change", "newest"]
        discovered = {"annual_debt_service": source()}
        if second_retrieval:
            requirements += [
                DatasetRequirement(
                    id="population",
                    decision_ids=["measure"],
                    measure="total population",
                    entities=[Entity(name="Kenya")],
                    period=Period(start=2015, end=2024),
                    period_end_open=rolling,
                ),
                aggregate_of("population_totals", "population", GroupBy.PERIOD),
            ]
            operations += [
                RetrieveOperation(id="pop", requirement_id="population", spec_id=SPEC_POPULATION),
                AggregateOperation(
                    id="people",
                    requirement_id="population_totals",
                    input="pop",
                    reduction=Reduction.SUM,
                    group_by=(GroupBy.PERIOD,),
                ),
            ]
            terminal.append("people")
            discovered["population"] = population_source()
        draft = Plan(
            question="How has Kenya's debt service changed over the last five years?",
            decisions=[decision()],
            evidence_requirements=requirements,
            first_years=[
                FirstYear(requirement_id=r.id, year=r.period.start)
                for r in requirements
                if isinstance(r, DatasetRequirement) and r.period_end_open
            ],
            status=PlanStatus.DRAFT,
        )
        translation = Translation(operations=operations, terminal=terminal)
        compiled = compile_plan(
            plan=draft,
            translation=translation,
            schemas={schema.name: schema for schema in real_schemas},
            discovered=discovered,
        )
        assert compiled.workflow is not None, compiled.issues
        return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
            at=datetime.now(UTC)
        )

    return _plan


def analysis_answers(plan: Plan, *, newest: str = "2024") -> dict[str, list[ToolCallResult]]:
    assert plan.workflow is not None
    answers: dict[str, list[ToolCallResult]] = {}
    for step in plan.workflow.steps:
        if step.tool.server != "analysis-mcp":
            continue
        answer = ok(
            {
                "spec_id": "spec_" + "2" * 32,
                "content_version": "cv_" + "3" * 32,
                "rows": 1,
                "role_keys": frame_role_keys(step.expected_role_keys),
                "stat_var_count": 1,
            }
        )
        answers[step.tool.name] = [counted_from(answer, newest) if is_rolling(step) else answer]
    return answers


def served_refusal(served: ToolRefusal) -> ToolCallResult:
    result = to_tool_result(served)
    return ToolCallResult(
        is_error=True, structured_content=result.structured_content, text=served.message
    )
