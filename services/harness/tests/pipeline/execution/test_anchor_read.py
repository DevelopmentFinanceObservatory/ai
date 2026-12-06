"""Tests for the newest years a translation reads before approval, and the run that follows it.

`translator.tool`'s `propose_operations` reads each group's newest year as the
run will (`executor.run.read_anchors`), over a surface scripted like the
executor suite's, and restates a plan whose rolling years count from a later
year than the data now holds. The run of the approved plan then resolves the
same year, which `executor.run._Run._check_anchor_held` lets through.
"""

from __future__ import annotations

import importlib
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from data_mcp.frames.series_statistics import SeriesStatisticsSchemaError
from data_mcp.refusals.refusal import ToolRefusal as DataRefusal
from data_mcp.refusals.refusal import from_upstream_error
from data_mcp.upstream.errors import UpstreamError
from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.execution.entry import execute_approved_plan
from harness.pipeline.execution.outcomes import Accepted, RefusalKind
from harness.pipeline.results import ProblemCode
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSchema
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.pipeline.translation.discovery.log import DiscoveryRecord, load_log, save_log
from harness.pipeline.translation.mechanical import build_translation
from harness.pipeline.translation.referral import ReferralKind
from harness.plan.model.decisions import Decision, PlanStatus
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.requirements import (
    DatasetRequirement,
    Entity,
    FilterRequirement,
    FirstYear,
    GrowthRequirement,
)
from harness.plan.search.envelope import DiscoveryStatus
from harness.plan.state.plan_slots import PLAN_STATE_KEY, current_discovery_time_left
from harness.plan.terms.records import (
    EntityIn,
    Period,
    PeriodThreshold,
    RelativePeriod,
    RollingWindow,
)
from harness.plan.terms.workflow import SelectedSource
from harness.plan_display import step_rows
from translator import tool
from translator.tool import build_translator_core

from .conftest import ScriptedSurface, ok, refusal

LAST_FIVE = RollingWindow(
    window_start=RelativePeriod(offset=-5), window_end=RelativePeriod(offset=0)
)


class _Context:
    """A stand-in for a tool call's context: only `.state` is read."""

    def __init__(self, plan: Plan, *sources: SelectedSource) -> None:
        """`sources` settle `plan`'s dataset requirements, one each, in plan order."""
        self.state: dict[str, Any] = {PLAN_STATE_KEY: plan.model_dump_json()}
        datasets = [r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement)]
        for dataset, source in zip(datasets, sources, strict=True):
            record = DiscoveryRecord(
                revision=plan_revision(plan),
                tool="search",
                requirement_id=dataset.id,
                requirement_key=requirement_revision(dataset),
                status=DiscoveryStatus.DEFINITE,
                spec_ids=(source.spec_id,),
            )
            save_log(self.state, load_log(self.state).with_record(record, (source,)))
        self.specs = {
            dataset.id: source.spec_id for dataset, source in zip(datasets, sources, strict=True)
        }

    def plan(self) -> Plan:
        return Plan.model_validate_json(self.state[PLAN_STATE_KEY])


@pytest.fixture
def rolling_draft(
    decision: Callable[..., Decision], requirement: Callable[..., DatasetRequirement]
) -> Callable[..., Plan]:
    """Return a factory for a draft over Kenya's debt service, 2015 to 2024, with no end year.

    `growth` is its growth over `window` and `newest` keeps its newest year,
    both planned against 2024. `period` states other years for the dataset,
    and `first_year` the first year it holds on record.
    """

    def _draft(
        *,
        window: RollingWindow = LAST_FIVE,
        start: int = 2019,
        period: Period | None = None,
        first_year: int = 2015,
    ) -> Plan:
        dataset = requirement(period_end_open=True, **({"period": period} if period else {}))
        return Plan(
            question="How has Kenya's debt service changed over the last five years?",
            decisions=[decision()],
            evidence_requirements=[
                dataset,
                GrowthRequirement(
                    id="growth",
                    decision_ids=["measure"],
                    input_id=dataset.id,
                    window_start=start,
                    window_end=2024,
                    rolling=window,
                ),
                FilterRequirement(
                    id="newest",
                    decision_ids=["measure"],
                    input_id=dataset.id,
                    predicates=(
                        PeriodThreshold(op="eq", year=2024, rolling=RelativePeriod(offset=0)),
                    ),
                ),
            ],
            first_years=[FirstYear(requirement_id=dataset.id, year=first_year)],
            status=PlanStatus.DRAFT,
        )

    return _draft


def _anchor(period: str) -> ToolCallResult:
    return ok({"anchor_key": "rak_" + "7" * 32, "period": period, "left_out": []})


def _script_analysis(surface: ScriptedSurface, plan: Plan) -> None:
    """Script an answer for each analysis step of `plan`, declaring the shape it expects."""
    assert plan.workflow is not None
    for step in plan.workflow.steps:
        if step.tool.server == "analysis-mcp":
            surface.queues[step.tool.name] = deque(
                [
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
            )


async def _propose(context: _Context, surface: ScriptedSurface) -> dict[str, Any]:
    translation = build_translation(context.plan(), context.specs)
    core = build_translator_core(surface=surface)
    return await core.propose_operations(translation=translation, state=context.state)


@pytest.mark.parametrize(
    ("newest", "window", "stated"),
    [
        ("2023", (2018, 2023), None),
        ("2024", (2019, 2024), None),
        # Stated from 2019 with 2010 on record, the growth reads the whole history.
        ("2023", (2018, 2023), Period(start=2019, end=2024)),
    ],
    ids=["behind", "held", "behind-over-the-whole-history"],
)
async def test_a_translation_states_its_rolling_years_from_the_newest_year_the_data_holds(
    rolling_draft: Callable[..., Plan],
    source: Callable[..., SelectedSource],
    manifest: Callable[..., dict[str, Any]],
    real_schemas: list[ToolSchema],
    newest: str,
    window: tuple[int, int],
    stated: Period | None,
) -> None:
    """Planned against 2024. Where fewer than half the series hold 2024 the
    plan reaching approval counts from 2023, the answer names the years
    moved, and the run of it resolves 2023 again and runs; where 2024
    holds, the plan is recorded as written."""
    draft = rolling_draft(period=stated, first_year=2015 if stated is None else 2010)
    context = _Context(draft, source())
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={
            "get_data": [ok(manifest())],
            "resolve_anchor": [_anchor(newest)],
        },
    )

    answer = await _propose(context, surface)

    assert answer["outcome"] == "ok", answer
    moved = (
        []
        if newest == "2024"
        else [
            {
                "requirement_id": "growth",
                "anchor": 2023,
                "years_from": [2019, 2024],
                "years_to": [2018, 2023],
            },
            {"requirement_id": "newest", "anchor": 2023, "years_from": [2024], "years_to": [2023]},
        ]
    )
    assert answer.get("restated", []) == moved
    # The planner reads the moved years beside the verdict.
    assert tool._planner_answer(answer) == {"outcome": "ok"} | (
        {"restated": moved} if moved else {}
    )
    stored = context.plan()
    assert stored.status is PlanStatus.PENDING_APPROVAL
    growth = stored.requirement("growth")
    kept = stored.requirement("newest")
    assert isinstance(growth, GrowthRequirement)
    assert isinstance(kept, FilterRequirement)
    assert (growth.window_start, growth.window_end) == window
    assert [p.year for p in kept.predicates if isinstance(p, PeriodThreshold)] == [window[1]]
    # The approval card reads the plan as recorded, so it states the years the answer names.
    card = {row["id"]: row["description"] for row in step_rows(stored)}
    assert f"from {window[0]} to {window[1]}, following the newest year" in str(card["growth"])
    assert [name for name, _ in surface.calls] == ["get_data", "resolve_anchor"]
    # The compile and the read each list the surface.
    assert surface.listed == 2

    _script_analysis(surface, stored)
    _, outcome = await execute_approved_plan(stored.approve(at=datetime.now(UTC)), surface=surface)

    assert isinstance(outcome, Accepted), outcome
    assert [anchor.period for anchor in outcome.anchors] == [newest]
    # The run lists the surface and reads the newest year again for itself.
    assert surface.listed == 3
    assert [name for name, _ in surface.calls].count("resolve_anchor") == 2
    ((_, sent),) = [call for call in surface.calls if call[0] == "growth"]
    assert (sent["window_start"], sent["window_end"]) == tuple(str(year) for year in window)


@pytest.mark.parametrize(
    ("moved", "restated"),
    [(False, False), (False, True), (True, False)],
    ids=["as-it-was", "restated", "requirement-moved"],
)
async def test_a_translation_again_stands_on_the_read_of_a_group_left_as_it_was(
    rolling_draft: Callable[..., Plan],
    source: Callable[..., SelectedSource],
    manifest: Callable[..., dict[str, Any]],
    real_schemas: list[ToolSchema],
    moved: bool,
    restated: bool,
) -> None:
    """A switch or an amendment translates the draft again. A group whose retrievals and
    requirement are as they were reads as the earlier read did, with no retrieval and no
    `resolve_anchor`, and so does the translated plan amended, its years restated from
    the newest year the first read found. One whose requirement moved reads again."""
    draft = rolling_draft()
    context = _Context(draft, source())
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={"get_data": [ok(manifest())], "resolve_anchor": [_anchor("2023")]},
    )
    first = await _propose(context, surface)
    translated = context.plan()
    listed_first = surface.listed

    if moved:
        again = rolling_draft(period=Period(start=2016, end=2024))
    elif restated:
        again = translated.amend(evidence_requirements=[])
    else:
        again = draft
    context.state[PLAN_STATE_KEY] = again.model_dump_json()
    if moved:
        context.specs = {"annual_debt_service": source().spec_id}
        save_log(
            context.state,
            load_log(context.state).with_record(
                DiscoveryRecord(
                    revision=plan_revision(again),
                    tool="search",
                    requirement_id="annual_debt_service",
                    requirement_key=requirement_revision(again.evidence_requirements[0]),
                    status=DiscoveryStatus.DEFINITE,
                    spec_ids=(source().spec_id,),
                ),
                (source(),),
            ),
        )
    second = await _propose(context, surface)

    assert second["outcome"] == "ok", second
    # The restated plan states the years the first read found, so none move again.
    assert second.get("restated") == (None if restated else first.get("restated"))
    reads = [name for name, _ in surface.calls]
    assert reads == ["get_data", "resolve_anchor"] * (2 if moved else 1)
    # A read standing wholly on the earlier one lists no surface for the run.
    assert surface.listed - listed_first == listed_first - (0 if moved else 1)
    if restated:
        assert context.plan().workflow == translated.workflow
    elif not moved:
        assert second == first
        assert context.plan() == translated


async def test_a_restatement_a_plan_rule_refuses_goes_back_as_a_compile_issue_naming_the_year(
    rolling_draft: Callable[..., Plan],
    source: Callable[..., SelectedSource],
    manifest: Callable[..., dict[str, Any]],
    real_schemas: list[ToolSchema],
) -> None:
    """Growth from a fixed 2023 to the newest year reads one year once the
    newest year is 2023, so the plan goes back to the planner unchanged."""
    draft = rolling_draft(window=RollingWindow(window_end=RelativePeriod(offset=0)), start=2023)
    context = _Context(draft, source())
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={"get_data": [ok(manifest())], "resolve_anchor": [_anchor("2023")]},
    )

    answer = await _propose(context, surface)

    assert answer["code"] == ProblemCode.COMPILE_FAILED.value, answer
    (issue,) = answer["detail"]["issues"]
    assert (issue["code"], issue["requirement_id"]) == (
        CompileIssueCode.ROLLING_ANCHOR_BEHIND.value,
        "growth",
    )
    assert "2023" in issue["reason"]
    assert answer["action"]["arguments"]["kind"] == ReferralKind.REQUIREMENT_NEEDS_REPAIR.value
    assert answer["action"]["arguments"]["constraint"] == CompileIssueCode.ROLLING_ANCHOR_BEHIND
    assert context.plan() == draft


class _ChangingSurface(ScriptedSurface):
    """A `ScriptedSurface` whose `get_data` takes other arguments from its second listing on."""

    async def list_tools(self) -> list[ToolSchema]:
        listed = await super().list_tools()
        if self.listed == 1:
            return listed
        return [
            schema.model_copy(update={"parameters": {"type": "object", "properties": {}}})
            if schema.name == "get_data"
            else schema
            for schema in listed
        ]


async def test_a_tool_changed_after_the_compile_stops_the_newest_year_read(
    rolling_draft: Callable[..., Plan],
    source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> None:
    """The newest-year read lists the surface itself, so a tool that changed since
    the compile listed it stops the read before any retrieval, as it stops the run."""
    draft = rolling_draft()
    context = _Context(draft, source())
    surface = _ChangingSurface(
        schemas=real_schemas,
        responses={"get_data": [ok({})], "resolve_anchor": [_anchor("2024")]},
    )

    answer = await _propose(context, surface)

    assert answer["code"] == ProblemCode.RUN_WOULD_STOP.value, answer
    assert answer["action"]["arguments"]["stop_code"] == RefusalKind.SURFACE_CHANGED.value
    assert surface.calls == []
    assert context.plan() == draft


async def test_a_refused_retrieval_stops_the_translation_with_the_code_the_run_gives(
    rolling_draft: Callable[..., Plan],
    source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> None:
    draft = rolling_draft()
    context = _Context(draft, source())
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={"get_data": [refusal("no_data_at_source", "do_not_retry")]},
    )

    answer = await _propose(context, surface)

    assert answer["code"] == ProblemCode.RUN_WOULD_STOP.value, answer
    detail = answer["detail"]
    assert (detail["code"], detail["step_id"], detail["requirement_id"]) == (
        "no_data_at_source",
        "annual_debt_service",
        "annual_debt_service",
    )
    referral = answer["action"]["arguments"]
    assert (referral["kind"], referral["requirement_id"], referral["stop_code"]) == (
        ReferralKind.REQUIREMENT_UNMEETABLE.value,
        "annual_debt_service",
        "no_data_at_source",
    )
    assert [name for name, _ in surface.calls] == ["get_data"]
    assert context.plan() == draft


@pytest.mark.parametrize(
    ("served", "kind"),
    [
        # An upstream service that failed of itself is no fact of the data.
        (
            from_upstream_error(
                UpstreamError(status=502, code="boom", detail="failed"), tool="get_data"
            ),
            ReferralKind.INTERNAL_FAILURE,
        ),
        # A refusal of the request under a code data-mcp does not map is one
        # the requirement cannot be met from as asked.
        (
            from_upstream_error(
                UpstreamError(status=422, code="unmapped_code", detail="refused"), tool="get_data"
            ),
            ReferralKind.REQUIREMENT_UNMEETABLE,
        ),
        # A definition the platform refused is one the requirement cannot be met from.
        (
            DataRefusal.spec_not_registered(
                tool="get_data", spec_id="spec_" + "0" * 32, upstream_code="bad", detail="bad"
            ),
            ReferralKind.REQUIREMENT_UNMEETABLE,
        ),
    ],
    ids=["upstream-failure", "upstream-refusal", "spec-not-registered"],
)
async def test_an_upstream_refusal_of_the_newest_year_read_is_referred_by_whose_it_is(
    served: DataRefusal,
    kind: ReferralKind,
    rolling_draft: Callable[..., Plan],
    source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> None:
    context = _Context(rolling_draft(), source())
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={
            "get_data": [
                refusal(
                    served.code.value,
                    served.retry_mode.value,
                    message=served.message,
                    fix=served.fix,
                )
            ]
        },
    )

    answer = await _propose(context, surface)

    assert answer["code"] == ProblemCode.RUN_WOULD_STOP.value, answer
    assert answer["action"]["arguments"]["kind"] == kind.value


async def test_a_rolling_step_reading_a_left_out_entity_alone_stops_the_translation(
    decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    wide_source: Callable[..., SelectedSource],
    manifest: Callable[..., dict[str, Any]],
    real_schemas: list[ToolSchema],
) -> None:
    """The retrieval holds Kenya's series alone, so Ghana is left out, and the
    rolling filter keeping Ghana's newest year stops the read as the run stops
    (`executor.run._Run._check_left_out_narrowings`), before `resolve_anchor`."""
    dataset = requirement(
        entities=[Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor")],
        period_end_open=True,
    )
    draft = Plan(
        question="What did Ghana pay to service its debt in the newest year?",
        decisions=[decision()],
        evidence_requirements=[
            dataset,
            FilterRequirement(
                id="newest",
                decision_ids=["measure"],
                input_id=dataset.id,
                predicates=(
                    EntityIn(names=("Ghana",)),
                    PeriodThreshold(op="eq", year=2024, rolling=RelativePeriod(offset=0)),
                ),
            ),
        ],
        first_years=[FirstYear(requirement_id=dataset.id, year=2015)],
        status=PlanStatus.DRAFT,
    )
    context = _Context(draft, wide_source())
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={"get_data": [ok(manifest())], "resolve_anchor": [_anchor("2024")]},
    )

    answer = await _propose(context, surface)

    assert answer["code"] == ProblemCode.RUN_WOULD_STOP.value, answer
    detail = answer["detail"]
    assert (detail["code"], detail["step_id"], detail["requirement_id"]) == (
        "entity_no_series",
        "newest",
        "annual_debt_service",
    )
    referral = answer["action"]["arguments"]
    assert (referral["kind"], referral["requirement_id"]) == (
        ReferralKind.REQUIREMENT_UNMEETABLE.value,
        "annual_debt_service",
    )
    assert [name for name, _ in surface.calls] == ["get_data"]
    assert context.plan() == draft


async def test_a_step_reading_a_left_out_entity_stops_a_translation_standing_on_a_held_read(
    decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    wide_source: Callable[..., SelectedSource],
    manifest: Callable[..., dict[str, Any]],
    real_schemas: list[ToolSchema],
) -> None:
    """The retrieval holds Kenya's series alone. The first translation keeps Kenya's
    newest year and compiles. An amendment adds a filter keeping Ghana alone; the
    rolling group is as it was, so its retrieval is not run again, and the Ghana filter
    stops the translation on the entity the held read records as left out."""
    dataset = requirement(
        entities=[Entity(name="Kenya", role="debtor"), Entity(name="Ghana", role="debtor")],
        period_end_open=True,
    )
    newest = FilterRequirement(
        id="newest",
        decision_ids=["measure"],
        input_id=dataset.id,
        predicates=(
            EntityIn(names=("Kenya",)),
            PeriodThreshold(op="eq", year=2024, rolling=RelativePeriod(offset=0)),
        ),
    )
    ghana = FilterRequirement(
        id="ghana",
        decision_ids=["measure"],
        input_id=dataset.id,
        predicates=(EntityIn(names=("Ghana",)),),
    )

    def draft(*derived: FilterRequirement) -> Plan:
        return Plan(
            question="What did Kenya and Ghana pay to service their debt?",
            decisions=[decision()],
            evidence_requirements=[dataset, *derived],
            first_years=[FirstYear(requirement_id=dataset.id, year=2015)],
            status=PlanStatus.DRAFT,
        )

    context = _Context(draft(newest), wide_source())
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={"get_data": [ok(manifest())], "resolve_anchor": [_anchor("2024")]},
    )
    first = await _propose(context, surface)
    assert first["outcome"] == "ok", first

    context.state[PLAN_STATE_KEY] = draft(newest, ghana).model_dump_json()
    answer = await _propose(context, surface)

    assert answer["code"] == ProblemCode.RUN_WOULD_STOP.value, answer
    detail = answer["detail"]
    assert (detail["code"], detail["step_id"]) == ("entity_no_series", "ghana")
    assert [name for name, _ in surface.calls] == ["get_data", "resolve_anchor"]


@pytest.mark.parametrize(
    ("fix", "kind"),
    [
        ({"detail": "no_qualifying_period"}, ReferralKind.REQUIREMENT_UNMEETABLE),
        ({"detail": "populations_unmatched"}, ReferralKind.INTERNAL_FAILURE),
    ],
    ids=["data", "harness"],
)
async def test_a_resolution_refused_at_translation_goes_back_by_whose_stop_it_is(
    rolling_draft: Callable[..., Plan],
    source: Callable[..., SelectedSource],
    manifest: Callable[..., dict[str, Any]],
    real_schemas: list[ToolSchema],
    fix: dict[str, Any],
    kind: ReferralKind,
) -> None:
    """No year half the series hold is the data's, for the user to decide; populations the
    run sent that do not fit its frames are the harness's own fault."""
    draft = rolling_draft()
    context = _Context(draft, source())
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={
            "get_data": [ok(manifest())],
            "resolve_anchor": [refusal("rolling_anchor_unresolved", "do_not_retry", fix=fix)],
        },
    )

    answer = await _propose(context, surface)

    assert answer["code"] == ProblemCode.RUN_WOULD_STOP.value, answer
    referral = answer["action"]["arguments"]
    assert referral["kind"] == kind.value
    assert ("requirement_id" in referral) is (kind is ReferralKind.REQUIREMENT_UNMEETABLE)
    assert context.plan() == draft


async def _times_out(**_kwargs: Any) -> None:
    raise TimeoutError("signed artifact GET timed out")


async def _fails_its_digest(**_kwargs: Any) -> None:
    raise SeriesStatisticsSchemaError("fetched artifact bytes do not hash to the advertised digest")


@pytest.mark.parametrize(
    ("fetch", "held", "stop_code", "kind"),
    [
        (_times_out, "country/KEN", "transport_failed", ReferralKind.SURFACE_UNAVAILABLE),
        (_fails_its_digest, "country/KEN", "step_result_unusable", ReferralKind.INTERNAL_FAILURE),
        (None, "country/UGA", "entity_no_series", ReferralKind.REQUIREMENT_UNMEETABLE),
    ],
    ids=["transport", "malformed", "shortfall"],
)
async def test_a_statistics_check_that_stops_at_translation_goes_back_by_whose_stop_it_is(
    rolling_draft: Callable[..., Plan],
    source: Callable[..., SelectedSource],
    manifest: Callable[..., dict[str, Any]],
    real_schemas: list[ToolSchema],
    monkeypatch: pytest.MonkeyPatch,
    fetch: Callable[..., Any] | None,
    held: str,
    stop_code: str,
    kind: ReferralKind,
) -> None:
    """A statistics artifact that cannot be fetched now is a later try's to get past, and
    one the run cannot trust is the harness's; only statistics that hold no series for
    Kenya are the data's, for the user to decide. The failures are injected at the download helper, so
    `executor.run.default_fetch_series_stats` reads them as production does."""
    if fetch is not None:
        monkeypatch.setattr(
            "harness.pipeline.execution.statistics.fetch_series_statistics_table", fetch
        )
    draft = rolling_draft()
    context = _Context(draft, source())
    retrieved = manifest()
    retrieved["statistics"][0]["entities"][0]["ref"] = held
    surface = ScriptedSurface(schemas=real_schemas, responses={"get_data": [ok(retrieved)]})

    answer = await _propose(context, surface)

    assert answer["code"] == ProblemCode.RUN_WOULD_STOP.value, answer
    referral = answer["action"]["arguments"]
    assert (referral["kind"], referral["stop_code"]) == (kind.value, stop_code)
    assert ("requirement_id" in referral) is (kind is ReferralKind.REQUIREMENT_UNMEETABLE)
    assert [name for name, _ in surface.calls] == ["get_data"]
    assert context.plan() == draft


@pytest.mark.parametrize(
    "refused",
    [
        refusal("entity_ambiguous", "correct_and_retry", fix={"candidates": []}),
        refusal("upstream_version_changed", "refresh_then_retry"),
    ],
    ids=["method-choice", "rediscovery"],
)
async def test_a_read_meeting_a_choice_or_a_stale_source_records_the_plan_as_written(
    rolling_draft: Callable[..., Plan],
    source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
    refused: ToolCallResult,
) -> None:
    """The run asks for the choice, or discovers again, as it does for any plan."""
    context = _Context(rolling_draft(), source())
    surface = ScriptedSurface(schemas=real_schemas, responses={"get_data": [refused]})

    answer = await _propose(context, surface)

    assert answer["outcome"] == "ok", answer
    assert "restated" not in answer
    growth = context.plan().requirement("growth")
    assert isinstance(growth, GrowthRequirement)
    assert (growth.window_start, growth.window_end) == (2019, 2024)


@pytest.mark.parametrize(("time_left", "calls"), [(0.0, []), (0.05, ["get_data"])])
async def test_a_read_past_the_entrys_time_records_the_plan_as_written(
    rolling_draft: Callable[..., Plan],
    source: Callable[..., SelectedSource],
    manifest: Callable[..., dict[str, Any]],
    real_schemas: list[ToolSchema],
    monkeypatch: pytest.MonkeyPatch,
    time_left: float,
    calls: list[str],
) -> None:
    """With no time left the read is not started, and a read the entry's time cuts short is
    dropped; either is recorded on the trace, and the run's own check guards the years."""
    events: list[str] = []
    monkeypatch.setattr(tool, "record_event", lambda name, **_: events.append(name))
    context = _Context(rolling_draft(), source())
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={"get_data": [ok(manifest())], "resolve_anchor": [_anchor("2023")]},
        delays={"get_data": 5.0},
    )
    token = current_discovery_time_left.set(lambda: time_left)
    try:
        answer = await _propose(context, surface)
    finally:
        current_discovery_time_left.reset(token)

    assert answer["outcome"] == "ok", answer
    assert "restated" not in answer
    growth = context.plan().requirement("growth")
    assert isinstance(growth, GrowthRequirement)
    assert (growth.window_start, growth.window_end) == (2019, 2024)
    assert [name for name, _ in surface.calls] == calls
    assert events == ["translation.anchor_read_skipped"]


async def test_the_planner_entry_evals_stand_in_read_records_the_plan_as_written(
    rolling_draft: Callable[..., Plan],
    source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`evals/planner_entry` replays a translation with `entry.no_anchor_read` as its
    newest-year read, called as `propose_operations` calls the served one."""
    # The eval's modules import each other by bare name, as its scripts run with their
    # directory on sys.path; import entry.py the same way.
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[5] / "evals" / "planner_entry")
    entry = importlib.import_module("entry")
    context = _Context(rolling_draft(), source())
    surface = ScriptedSurface(schemas=real_schemas, responses={})
    core = build_translator_core(surface=surface, anchor_read=entry.no_anchor_read)

    answer = await core.propose_operations(
        translation=build_translation(context.plan(), context.specs), state=context.state
    )

    assert answer["outcome"] == "ok", answer
    assert "restated" not in answer
    assert surface.calls == []


async def test_a_restatement_refused_names_the_requirement_whose_move_the_rule_refuses(
    decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    source: Callable[..., SelectedSource],
    gdp_source: Callable[..., SelectedSource],
    manifest_for: Callable[..., dict[str, Any]],
    real_schemas: list[ToolSchema],
) -> None:
    """Both groups count from 2023, GDP's read first. GDP's growth over the last five years
    moves cleanly; debt's from a fixed 2023 to the newest year reads one year, so the issue
    is debt's."""
    debt = requirement(period_end_open=True)
    gdp = requirement(id="annual_gdp", measure="gross domestic product", period_end_open=True)
    draft = Plan(
        question="How have Kenya's debt service and GDP changed?",
        decisions=[decision()],
        evidence_requirements=[
            debt,
            GrowthRequirement(
                id="growth",
                decision_ids=["measure"],
                input_id=debt.id,
                window_start=2023,
                window_end=2024,
                rolling=RollingWindow(window_end=RelativePeriod(offset=0)),
            ),
            gdp,
            GrowthRequirement(
                id="gdp_growth",
                decision_ids=["measure"],
                input_id=gdp.id,
                window_start=2019,
                window_end=2024,
                rolling=LAST_FIVE,
            ),
        ],
        first_years=[FirstYear(requirement_id=r.id, year=2015) for r in (debt, gdp)],
        status=PlanStatus.DRAFT,
    )
    debt_source, gdp_source_ = source(), gdp_source()
    context = _Context(draft, debt_source, gdp_source_)
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={
            "get_data": [ok(manifest_for(debt_source)), ok(manifest_for(gdp_source_))],
            "resolve_anchor": [_anchor("2023")],
        },
    )

    answer = await _propose(context, surface)

    assert answer["code"] == ProblemCode.COMPILE_FAILED.value, answer
    (issue,) = answer["detail"]["issues"]
    assert (issue["code"], issue["requirement_id"]) == (
        CompileIssueCode.ROLLING_ANCHOR_BEHIND.value,
        "growth",
    )
    assert context.plan() == draft
