"""Fixtures for the executor suite: a scripted surface and approved plans.

`ScriptedSurface` answers each tool from a queue of canned results, repeating
the last one, and records every call; an `Exception` in a queue is raised in
place of an answer, which is how a transport failure is scripted. Its schemas
are the real servers', so the capability table's pinned hashes hold and the
executor's own surface check passes. `delays` optionally holds one tool's
answer for a fixed number of seconds after it is called, and `max_concurrency`
is the highest number of that surface's calls ever in flight at once -- a
test proving two steps run concurrently delays one tool and reads this back.

`approved_plan` compiles a retrieve-then-aggregate translation against those
schemas and approves it, the state a run starts from. `two_source_plan` adds
a second, independent retrieve-then-aggregate pair reading a population
requirement -- for tests that check a step's evidence is bound to the source
it was compiled to retrieve, not whichever one a tool happens to answer with.
`join_plan` retrieves a debt and a GDP series and joins them into one terminal
frame, and `two_input_plan` does the same for a compare, a share_of or a
quotient_of -- for tests of a terminal frame that rests on more than one retrieval.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import httpx2
import pytest
import rfc8785
from analysis_mcp.errors.refusal import ToolRefusal, to_tool_result
from analysis_mcp.runner.client import refusal_for
from analysis_mcp.server import mcp as analysis_mcp
from data_mcp.frames.series_statistics import series_statistics_table
from data_mcp.get_data.manifest import SeriesStatisticsModel
from data_mcp.server import mcp as data_mcp
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import (
    ProgressCallback,
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
)
from harness.pipeline.surface.vouched import vouched_executor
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
from mcp.types import TextContent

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
    """The one StatVar a fixture source's identity names (`{"stat_var": ...}`)."""
    return str((source.identity or {}).get("stat_var") or "Stat")


def _resolved_stat_vars_trace(source: SelectedSource) -> dict[str, Any]:
    """A manifest `trace` serving the fixture source's one StatVar, and stating the family
    digest the source was approved with, so membership is confirmed by default."""
    return {
        "resolved_stat_vars": [{"ref": f"dcid:{_fixture_stat_var(source)}", "roles": []}],
        "family_member_digest": source.shape_member_digest,
        "family_member_count": source.shape_member_count,
    }


_STATISTICS_ARTIFACT_DIGEST = "sha256:" + "9" * 64


def _statistics_artifact() -> dict[str, Any]:
    """A `rendering: {"statistics": "series"}` artifact entry -- the manifest's own
    reference to its statistics artifact, matched by `find_statistics_artifact` and never
    actually fetched over the network in this suite (see `_stub_fetch_series_statistics`,
    which reads `_stats_by_manifest` instead).
    """
    return {
        "artifact_digest": _STATISTICS_ARTIFACT_DIGEST,
        "rendering": {"statistics": "series"},
        "bytes": 512,
        "media_type": "application/vnd.apache.parquet",
        "created_at": "2026-08-11T00:00:00+00:00",
        "tier": "working",
    }


# `(spec_id, content_version) -> statistics`, the raw list each test's own `manifest`/
# `manifest_for` factory built -- registered by reference, so a test that mutates the
# list after the factory returns it (`two["statistics"].append(...)`,
# `sparse["statistics"][0]["observations"] = 7`) is seen by `_stub_fetch_series_statistics`
# too, without either side re-deriving the other. Cleared and rebuilt by
# `_stats_by_manifest` every test, so entries never survive across tests.
_StatsRegistry = dict[tuple[str, str], list[dict[str, Any]]]


@pytest.fixture
def _stats_by_manifest() -> _StatsRegistry:
    return {}


@pytest.fixture(autouse=True)
def _stub_fetch_series_statistics(
    monkeypatch: pytest.MonkeyPatch, _stats_by_manifest: _StatsRegistry
) -> None:
    """Stand in for `data_mcp.frames.series_statistics.fetch_series_statistics_table`:
    every test in this suite scripts `get_data`'s own manifest dict directly
    (`ScriptedSurface`), never a real signed-URL round trip, so the real fetch -- which needs
    a live `data_mcp.upstream.holder` client and a real Parquet GET -- has nothing to reach
    here. Reads `_stats_by_manifest`, which the `manifest`/`manifest_for` factories populate
    by `(spec_id, content_version)`, the same pair
    `harness.pipeline.execution.statistics.default_fetch_series_stats` looks the artifact up
    under.
    """

    async def _stub(*, subject_id: str, content_version: str, artifact: Any, **_: Any) -> Any:
        del artifact
        rows = _stats_by_manifest.get((subject_id, content_version), [])
        return series_statistics_table([SeriesStatisticsModel.model_validate(row) for row in rows])

    monkeypatch.setattr(
        "harness.pipeline.execution.statistics.fetch_series_statistics_table", _stub
    )


class ScriptedSurface:
    """A `ToolSurface` answering from canned results and recording every call.

    `delays` optionally names, per tool, how many seconds `call_tool` waits
    after picking its scripted answer and before returning (or raising) it.
    The answer is picked before the wait, so two concurrent callers of the
    same tool still get their answers in the order they called in, the same
    order a serial loop would have called in. `max_concurrency` counts the
    wait alone: it is the highest number of calls this surface ever held in
    that wait at once, across every tool, so a test can prove two steps
    overlapped rather than merely both having run. `listed` counts the
    `list_tools` reads.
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


def runner_problem(
    *, status: int, code: str, title: str, retryable: bool = True, retry_after: int | None = None
) -> httpx2.Response:
    """A refusal as dfo-apis' analysis route renders one its own handling does not
    name (`datasets_api.doors.analysis._refused`, through `Envelope.render`): the
    problem document with `retryable` and no `retry_mode` or `fix`, and a
    `Retry-After` of `retry_after` seconds when given."""
    body = {
        "type": f"/codes/{code}",
        "title": title,
        "status": status,
        "detail": f"{title}: the run could not finish.",
        "code": code,
        "trace_id": "0af7651916cd43dd8448eb211c80319c",
        "capability_version": "cap_2026_11",
        "retryable": retryable,
    }
    return httpx2.Response(
        status,
        json=body,
        headers={
            "content-type": "application/problem+json",
            "cache-control": "no-store",
            **({} if retry_after is None else {"retry-after": str(retry_after)}),
        },
    )


async def runner_refused(
    *, status: int, code: str, title: str, retryable: bool = True, retry_after: int | None = None
) -> ToolCallResult:
    """The result an analysis-mcp tool returns for `runner_problem`'s refusal."""
    served = to_tool_result(
        await refusal_for(
            runner_problem(
                status=status,
                code=code,
                title=title,
                retryable=retryable,
                retry_after=retry_after,
            ),
            refs_by_root={},
        )
    )
    text = "".join(part.text for part in served.content if isinstance(part, TextContent))
    return ToolCallResult(is_error=True, structured_content=served.structured_content, text=text)


@pytest.fixture
async def real_schemas() -> list[ToolSchema]:
    """The real servers' tool schemas, which the capability table is pinned to."""
    return await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=vouched_executor
    ).list_tools()


def with_raw_schema_pins(plan: Plan, schemas: Sequence[ToolSchema]) -> Plan:
    """`plan` approved with each step pinning the SHA-256 of its tool's whole
    schema as canonical JSON, prose included: the hash a plan compiled before
    pins went structural carries."""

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


def with_frame_ref(result: dict[str, Any]) -> dict[str, Any]:
    """`result` with the `frame_ref` `get_data` states beside its manifest: the
    manifest's own pair, as for a frame minted with the default columns, unless
    `result` states one already or names no definition."""
    definition = result.get("definition")
    if "frame_ref" in result or not isinstance(definition, dict):
        return result
    return result | {
        "frame_ref": {
            "spec_id": definition.get("spec_id"),
            "content_version": result.get("content_version"),
        }
    }


@pytest.fixture
def manifest(
    source: Callable[..., SelectedSource], _stats_by_manifest: _StatsRegistry
) -> Callable[..., dict[str, Any]]:
    """Return a factory for a `get_data` manifest matching the `source` fixture.

    Ten annual observations for Kenya, 2015 to 2024, in USD, under the same
    identity the source was approved with. `statistics` still rides the
    returned dict under its own key -- tests read and mutate it directly
    (`two["statistics"].append(...)`, `sparse["statistics"][0]["observations"]
    = 7`) -- but the manifest itself carries only `series_count` plus a
    statistics artifact reference, per the real wire shape; `statistics`'s
    same list object is registered into `_stats_by_manifest`
    (`_stub_fetch_series_statistics` reads it back), so a mutation after this
    call still reaches `evidence_from_manifest` the way a real fetch would.
    """

    def _manifest(**overrides: Any) -> dict[str, Any]:
        base = source()
        statistics: list[dict[str, Any]] = [
            {
                "stat_var": "dcid:DebtServicePaid",
                "entities": [{"role": "recipient", "ref": "country/KEN"}],
                "facet": {"unit": "USD"},
                "observations": 10,
                "first": {"value": 100.0, "period": "2015"},
                "latest": {"value": 109.0, "period": "2024"},
                "minimum": {"value": 100.0, "period": "2015"},
                "maximum": {"value": 109.0, "period": "2024"},
            }
        ]
        content_version = overrides.get("content_version", CONTENT_VERSION)
        spec_id = (overrides.get("definition") or {}).get("spec_id", SPEC_KENYA)
        _stats_by_manifest[(spec_id, content_version)] = statistics
        fields: dict[str, Any] = {
            "schema_version": 1,
            "definition": {
                "schema_version": 1,
                "spec_id": SPEC_KENYA,
                "identity": dict(base.identity),
            },
            "content_version": CONTENT_VERSION,
            "coverage": {"rows": 10, "dimensions": []},
            "citation": {"text": "World Bank, International Debt Statistics", "sources": []},
            "trace": _resolved_stat_vars_trace(base),
            "warnings": [],
            "artifacts": [_statistics_artifact()],
            "series_count": len(statistics),
            "statistics": statistics,
        }
        return with_frame_ref(fields | overrides)

    return _manifest


@pytest.fixture
def manifest_for(_stats_by_manifest: _StatsRegistry) -> Callable[..., dict[str, Any]]:
    """Return a factory for a `get_data` manifest under a given source's own spec_id and identity.

    Ten annual observations, 2015 to 2024, under the source's first entity and
    unit -- for tests that hand one step's retrieval the manifest a different
    source would produce. See `manifest`'s own docstring for `statistics` /
    `_stats_by_manifest`.
    """

    def _manifest_for(source: SelectedSource, **overrides: Any) -> dict[str, Any]:
        entity = (
            source.entities[0]
            if source.entities
            else ResolvedEntity(role="recipient", ref="country/KEN", label="Kenya")
        )
        stat_var = _fixture_stat_var(source)
        statistics: list[dict[str, Any]] = [
            {
                "stat_var": f"dcid:{stat_var}",
                "entities": [{"role": entity.role, "ref": entity.ref}],
                "facet": {"unit": source.unit_ref} if source.unit_ref else {},
                "observations": 10,
                "first": {"value": 100.0, "period": "2015"},
                "latest": {"value": 109.0, "period": "2024"},
                "minimum": {"value": 100.0, "period": "2015"},
                "maximum": {"value": 109.0, "period": "2024"},
            }
        ]
        content_version = overrides.get("content_version", CONTENT_VERSION)
        spec_id = (overrides.get("definition") or {}).get("spec_id", source.spec_id)
        _stats_by_manifest[(spec_id, content_version)] = statistics
        fields: dict[str, Any] = {
            "schema_version": 1,
            "definition": {
                "schema_version": 1,
                "spec_id": source.spec_id,
                "identity": dict(source.identity),
            },
            "content_version": CONTENT_VERSION,
            "coverage": {"rows": 10, "dimensions": []},
            "citation": {"text": "World Bank, International Debt Statistics", "sources": []},
            "trace": _resolved_stat_vars_trace(source),
            "warnings": [],
            "artifacts": [_statistics_artifact()],
            "series_count": len(statistics),
            "statistics": statistics,
        }
        return with_frame_ref(fields | overrides)

    return _manifest_for


@pytest.fixture
def population_source() -> Callable[..., SelectedSource]:
    """Return a factory for a discovered population source, distinct from `source`'s debt one."""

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
    """Return a factory for an approved retrieve-then-aggregate plan, approved
    now unless `approved_at` says when."""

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
    """Return a factory for an approved plan retrieving two independent sources.

    A debt requirement (`annual_debt_service`) feeding `totals`, and a
    population requirement (`population`) feeding `population_totals` -- for
    tests that check a step's evidence is bound to the source it was compiled
    to retrieve, not whichever one a tool happens to answer with.
    """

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
    """Return a factory for a discovered GDP source that shares `source`'s entity column.

    The same Kenya entity and unit as the debt `source`, so a join of the two
    has a role column to key on and a compare or share_of reads both sides.
    """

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
    """Return a factory for an approved plan whose one terminal frame rests on two retrievals.

    A debt retrieval (`debt`) and a GDP retrieval (`gdp`) feed a single
    terminal step named `combined`, a `join` by default or a `compare`, a
    `share_of` or a `quotient_of` when `kind` says so. Either side reads its own retrieval
    directly, so the terminal frame's lineage is exactly those two.
    `retrieval_ids` renames the two retrieval steps, debt first.
    """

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
    """Return a factory for an approved plan joining a debt and a GDP retrieval into one frame."""

    def _join(**overrides: Any) -> Plan:
        return two_input_plan(kind="join", **overrides)

    return _join


# --- Rolling periods: an approved rolling plan and the answers its run reads.

ANCHOR_KEY = "rak_" + "7" * 32
LAST_FIVE = RollingWindow(
    window_start=RelativePeriod(offset=-5), window_end=RelativePeriod(offset=0)
)
LEFT_OUT = {"root": 0, "coordinates": {"recipient": "country/UGA"}}


def rolling_anchor(period: str = "2024") -> ToolCallResult:
    """`resolve_anchor`'s answer naming `period` as the newest."""
    return ok({"anchor_key": ANCHOR_KEY, "period": period, "left_out": [LEFT_OUT]})


@pytest.fixture
def rolling_plan(
    decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    source: Callable[..., SelectedSource],
    population_source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> Callable[..., Plan]:
    """Return a factory for an approved plan whose growth and filter follow the newest year.

    `debt` is retrieved from `start` to 2024, `change` is its growth over the
    last five years and `newest` keeps its newest year, both planned against
    `newest`. `rolling=False` plans the same years fixed.
    `second_retrieval=True` adds a population retrieval and its total, which
    neither rolling step reads.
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


def analysis_answers(plan: Plan) -> dict[str, list[ToolCallResult]]:
    """A scripted answer for each analysis tool of `plan`, declaring the shape its step expects."""
    assert plan.workflow is not None
    return {
        step.tool.name: [
            ok(
                {
                    "spec_id": "ops_" + "2" * 32,
                    "content_version": "ocv_" + "3" * 32,
                    "rows": 1,
                    "role_keys": list(step.expected_role_keys),
                    "stat_var_count": 1,
                }
            )
        ]
        for step in plan.workflow.steps
        if step.tool.server == "analysis-mcp"
    }


def served_refusal(served: ToolRefusal) -> ToolCallResult:
    """`served` as the surface hands the executor a refusal analysis-mcp answered."""
    result = to_tool_result(served)
    return ToolCallResult(
        is_error=True, structured_content=result.structured_content, text=served.message
    )
