"""A retrieval asked to sum its family of StatVars must return one StatVar.

apis collapses a summed family into one series under the family's own
ref, so `get_data` declares `stat_var_count == 1` for it. A count above one
means the sum did not happen; the executor refuses `SHAPE_MISMATCH` at the
retrieval rather than letting the aggregate reading it fail as
`stat_var_unresolved`, with a `family_not_summed` payload that stops the turn.
No count at all is a fetch that degraded, and runs on.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from harness.graph.answer import link_evidence_to_terminal_frames
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.execution.classify import Disposition, ExecutorCode, classify_refusal
from harness.pipeline.execution.entry import execute_approved_plan
from harness.pipeline.execution.ledger import InMemoryRunLedger
from harness.pipeline.execution.outcomes import Accepted, RefusalKind, Refused
from harness.pipeline.surface.tool_surface import ToolSchema
from harness.plan.model.decisions import Decision, PlanStatus
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    DatasetRequirement,
    Entity,
    GrowthRequirement,
    Unit,
)
from harness.plan.search.families import member_digest
from harness.plan.terms.operations import (
    AggregateOperation,
    GrowthOperation,
    RetrieveOperation,
    Translation,
)
from harness.plan.terms.records import (
    EvidenceIssueCode,
    GroupBy,
    Period,
    Reduction,
    StatVarReading,
)
from harness.plan.terms.workflow import OpenAxis, ResolvedEntity, SelectedSource

from ...support.plan.requirement_builders import aggregate_of
from .conftest import RESULT_FRAME, ScriptedSurface, ok

PlanFactory = Callable[..., Plan]
ManifestFactory = Callable[..., dict[str, Any]]


@pytest.fixture
def summed_family(source: Callable[..., SelectedSource]) -> SelectedSource:
    """A family of three StatVars open only on a summable axis, which the rule reads `sum`."""
    return source(
        served_count=3,
        shape_member_count=3,
        shape_member_digest=member_digest(["Debt_0", "Debt_1", "Debt_2"]),
        open_axes=(OpenAxis(property="crsPurpose", summable=True),),
    )


async def _run_with_declared_count(
    plan: Plan,
    manifest: dict[str, Any],
    schemas: list[ToolSchema],
    declared: dict[str, Any],
) -> Accepted | Refused | Any:
    surface = ScriptedSurface(
        schemas=schemas,
        responses={"get_data": [ok(manifest | declared)], "aggregate": [ok(RESULT_FRAME)]},
    )
    _finished, outcome = await execute_approved_plan(plan, surface=surface)
    return outcome


async def test_a_summed_retrieval_declaring_one_stat_var_runs(
    approved_plan: PlanFactory,
    summed_family: SelectedSource,
    manifest_for: ManifestFactory,
    real_schemas: list[ToolSchema],
) -> None:
    plan = approved_plan(source=summed_family)
    assert plan.workflow is not None
    assert plan.workflow.steps[0].args["stat_vars"] == "sum"

    retrieved = manifest_for(summed_family)
    outcome = await _run_with_declared_count(plan, retrieved, real_schemas, {"stat_var_count": 1})

    assert isinstance(outcome, Accepted), outcome
    assert [step.stat_var_count for step in outcome.steps] == [1, 1]
    # Each record carries the role keys its result declared, which narration
    # compares to tell a total across recipients (`harness.graph`).
    assert [step.role_keys for step in outcome.steps] == [tuple(retrieved["role_keys"]), ()]


async def test_a_summed_retrieval_declaring_several_stat_vars_is_refused(
    approved_plan: PlanFactory,
    summed_family: SelectedSource,
    manifest_for: ManifestFactory,
    real_schemas: list[ToolSchema],
) -> None:
    outcome = await _run_with_declared_count(
        approved_plan(source=summed_family),
        manifest_for(summed_family),
        real_schemas,
        {"stat_var_count": 3},
    )

    assert isinstance(outcome, Refused), outcome
    assert outcome.refusal is RefusalKind.SHAPE_MISMATCH
    assert outcome.step_id == "debt"
    assert "asked to sum its family" in outcome.detail
    # The same plan draws the same unsummed frame, so the payload classifies
    # as a stop and words the refusal for the user.
    assert outcome.payload is not None
    assert outcome.payload.code == ExecutorCode.FAMILY_NOT_SUMMED
    assert classify_refusal(outcome.payload) is Disposition.STOP
    assert "did not add them up" in outcome.payload.message
    assert outcome.payload.fix["remedy"] not in outcome.payload.message


async def test_a_retrieval_that_does_not_sum_declares_whatever_its_frame_holds(
    approved_plan: PlanFactory,
    manifest: ManifestFactory,
    real_schemas: list[ToolSchema],
) -> None:
    # One StatVar, no reading, so no bound: the count is the frame's own.
    plan = approved_plan()
    assert plan.workflow is not None
    assert "stat_vars" not in plan.workflow.steps[0].args

    outcome = await _run_with_declared_count(plan, manifest(), real_schemas, {})

    assert isinstance(outcome, Accepted), outcome


# The run outcome and run record schemas of the released harness, generated from its
# `harness.pipeline.execution.outcomes.RunOutcome` and `harness.pipeline.execution.ledger.RunRecord`. It reads a stored run
# with `stored_run`, which ignores keys it does not know, and the outcome in it with
# `outcome_from_json`, which rejects them.
_RELEASED = json.loads(
    (
        Path(__file__).parent.parent.parent / "fixtures" / "pipeline" / "released_run_schemas.json"
    ).read_text()
)


async def test_a_run_keeps_the_roots_an_analysis_call_summed_where_the_released_harness_reads_it(
    approved_plan: PlanFactory,
    manifest: ManifestFactory,
    real_schemas: list[ToolSchema],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An `aggregate` over an unsummed retrieval declares one StatVar for its
    frame and names the root it read summed, as dfo-apis does, by the version it
    rendered for the sum. The record keeps the read and leaves out, with a log
    line, an entry it cannot read. The ledger stores the read beside the
    outcome, so the released harness reads the stored run and its outcome, and
    the run driven again hands the read back."""
    read = {"spec_id": "spec_" + "1" * 32, "content_version": "cv_" + "5" * 32, "count": 2}
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={
            "get_data": [ok(manifest())],
            "aggregate": [ok(RESULT_FRAME | {"stat_vars_summed": [read, {"count": "x"}]})],
        },
    )
    ledger = InMemoryRunLedger()
    plan = approved_plan()

    with caplog.at_level(logging.WARNING, logger="harness.pipeline.execution.artifacts"):
        _finished, outcome = await execute_approved_plan(plan, surface=surface, ledger=ledger)
    assert isinstance(outcome, Accepted), outcome
    assert outcome.run_id is not None
    run = await ledger.get(outcome.run_id)
    assert run is not None
    stored = run.model_dump(mode="json")
    _finished, again = await execute_approved_plan(plan, surface=surface, ledger=ledger)

    assert outcome.steps[-1].stat_var_count == 1
    reads = [[summed.model_dump() for summed in step.stat_vars_summed] for step in outcome.steps]
    assert reads == [[], [read]]
    assert [
        record.getMessage().startswith("stat_vars_summed entry")
        for record in caplog.records
        if record.name == "harness.pipeline.execution.artifacts"
    ] == [True]
    jsonschema.validate(stored["outcome"], _RELEASED["outcome"])
    known = _RELEASED["run_record"]["properties"]
    assert set(stored) - set(known) == {"stat_vars_summed", "warnings"}
    jsonschema.validate(
        {key: stored[key] for key in known if key in stored}, _RELEASED["run_record"]
    )
    assert isinstance(again, Accepted), again
    assert again.steps == outcome.steps


_REPORTERS_SUMMED = {
    "code": "reporters_summed",
    "severity": "warning",
    "message": "The value adds the rows of reporting organisations whose accounts may overlap.",
}


@pytest.mark.parametrize(
    ("raised", "codes"),
    [
        pytest.param(
            [
                _REPORTERS_SUMMED,
                {"code": "a_code_this_harness_does_not_name", "severity": "info", "message": "m"},
                _REPORTERS_SUMMED,
                _REPORTERS_SUMMED | {"message": "said of another step"},
                {"code": "no_message"},
            ],
            ["reporters_summed", "a_code_this_harness_does_not_name", "reporters_summed"],
            id="raised",
        ),
        pytest.param(None, [], id="none-raised"),
    ],
)
async def test_a_run_keeps_the_warnings_an_analysis_answer_raised_where_the_released_harness_reads_it(
    approved_plan: PlanFactory,
    manifest: ManifestFactory,
    real_schemas: list[ToolSchema],
    raised: list[dict[str, Any]] | None,
    codes: list[str],
) -> None:
    """The `aggregate` answer's warnings reach its step, each code and message once, a code
    the harness does not name kept and an entry it cannot read left out. The
    ledger stores them beside the outcome, by step id, so the released harness
    still reads the stored run and its outcome, and the run driven again hands
    them back. An answer that raised none leaves the step and the record
    without any. The terminal frame's link carries them to its card."""
    retrieved = manifest(
        warnings=[{"code": "coverage_gap", "severity": "warn", "message": "provisional"}]
    )
    aggregate = RESULT_FRAME | ({"warnings": raised} if raised is not None else {})
    surface = ScriptedSurface(
        schemas=real_schemas,
        responses={"get_data": [ok(retrieved)], "aggregate": [ok(aggregate)]},
    )
    ledger = InMemoryRunLedger()
    plan = approved_plan()

    _finished, outcome = await execute_approved_plan(plan, surface=surface, ledger=ledger)
    assert isinstance(outcome, Accepted), outcome
    assert outcome.run_id is not None
    run = await ledger.get(outcome.run_id)
    assert run is not None
    stored = run.model_dump(mode="json")
    _finished, again = await execute_approved_plan(plan, surface=surface, ledger=ledger)

    # The retrieval's own warnings stay on its manifest, which the card reads.
    assert [[w.code for w in step.warnings] for step in outcome.steps] == [[], codes]
    assert {
        step: [warning["code"] for warning in warnings]
        for step, warnings in stored["warnings"].items()
    } == ({"totals": codes} if codes else {})
    jsonschema.validate(stored["outcome"], _RELEASED["outcome"])
    known = _RELEASED["run_record"]["properties"]
    jsonschema.validate(
        {key: stored[key] for key in known if key in stored}, _RELEASED["run_record"]
    )
    assert isinstance(again, Accepted), again
    assert again.steps == outcome.steps
    linked: list[dict[str, Any]] = []

    class _Linker:
        def link_evidence(self, **kwargs: Any) -> None:
            linked.append(kwargs)

    linker: Any = _Linker()
    link_evidence_to_terminal_frames(linker, again, workflow=plan.workflow)
    assert [[warning["code"] for warning in link["warnings"]] for link in linked] == [codes]


# Aid to Nepal for three purposes, 2015 to 2022: the definition dfo-apis stores for the
# dataset, and `get_data`'s result for the sum of it, from the facts and the definition
# dfo-apis served for the calculation.
_NEPAL = json.loads(
    (
        Path(__file__).parents[2]
        / "fixtures/pipeline/version_results/nepal_health_education_sum.json"
    ).read_text()
)
_NEPAL_AID = _NEPAL["result"]["derived"]["inputs"][0]["dataset_id"]


def _growth_of_the_sum(
    schemas: list[ToolSchema],
    *,
    decision: Callable[..., Decision],
    source: Callable[..., SelectedSource],
    reading: StatVarReading,
) -> Plan:
    """The change in aid to Nepal from 2015 to 2022, approved: a retrieval that reads its
    three purposes by `reading`, the total of each year, and the growth of that."""
    aid = source(
        spec_id=_NEPAL_AID,
        sentence="aid to Nepal for three purposes, 2015 to 2022",
        served_count=3,
        shape_member_count=3,
        shape_member_digest=member_digest(["Aid_110", "Aid_120", "Aid_130"]),
        open_axes=(OpenAxis(property="crsPurpose", summable=True),),
        entities=(ResolvedEntity(role="recipient", ref="country/NPL", label="Nepal"),),
        unit_ref="CurrencyUSD",
        coverage_window=Period(start=2015, end=2022),
        identity=_NEPAL["definition"],
    )
    years: dict[str, Any] = {"window_start": 2015, "window_end": 2022}
    draft = Plan(
        question="How did aid to Nepal change from 2015 to 2022?",
        decisions=[decision()],
        evidence_requirements=[
            DatasetRequirement(
                id="aid",
                decision_ids=["measure"],
                measure="aid",
                entities=[Entity(name="Nepal", role="recipient")],
                period=Period(start=2015, end=2022),
                unit=Unit(currency="USD", prices="current"),
                stat_vars=reading,
                source_spec_id=_NEPAL_AID,
            ),
            aggregate_of("yearly", "aid", GroupBy.PERIOD),
            GrowthRequirement(id="change", decision_ids=["measure"], input_id="yearly", **years),
        ],
        status=PlanStatus.DRAFT,
    )
    translation = Translation(
        operations=[
            RetrieveOperation(id="aid", requirement_id="aid", spec_id=_NEPAL_AID),
            AggregateOperation(
                id="yearly",
                requirement_id="yearly",
                input="aid",
                reduction=Reduction.SUM,
                group_by=(GroupBy.PERIOD,),
            ),
            GrowthOperation(id="change", requirement_id="change", input="yearly", **years),
        ],
        terminal=["change"],
    )
    compiled = compile_plan(
        plan=draft,
        translation=translation,
        schemas={schema.name: schema for schema in schemas},
        discovered={"aid": aid},
    )
    assert compiled.workflow is not None, compiled.issues
    return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
        at=datetime.now(UTC)
    )


async def _run_over(
    plan: Plan, derived: dict[str, Any], schemas: list[ToolSchema], stats: dict[Any, Any]
) -> Any:
    """`plan` run over the recorded sum, whose calculation is as `derived` changes it."""
    result = copy.deepcopy(_NEPAL["result"])
    result["derived"] |= derived
    ref, rows = result["frame_ref"], result["version"]["series"][0]
    stats[ref["spec_id"], ref["content_version"]] = [
        {
            "stat_var": f"dcid:{_NEPAL_AID}",
            "entities": [{"role": "financingRecipient", "ref": "country/NPL"}],
            "facet": {"unit": "CurrencyUSD"},
            "observations": 8,
            "first": rows["first"],
            "latest": rows["latest"],
            "minimum": rows["lowest"],
            "maximum": rows["highest"],
        }
    ]
    surface = ScriptedSurface(
        schemas=schemas,
        responses={
            "get_data": [ok(result)],
            "aggregate": [ok(RESULT_FRAME)],
            "growth": [ok(RESULT_FRAME | {"spec_id": "ops_" + "4" * 32})],
        },
    )
    _finished, outcome = await execute_approved_plan(
        plan, surface=surface, ledger=InMemoryRunLedger()
    )
    return outcome


async def test_the_sum_of_the_approved_dataset_runs_through_to_its_growth(
    decision: Callable[..., Decision],
    source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
    _stats_by_manifest: dict[Any, Any],
) -> None:
    """dfo-apis stores the sum as a dataset of its own, so the version read names another id
    than the approved one. Its evidence, its pin and the run's sealed inputs all take it."""
    plan = _growth_of_the_sum(
        real_schemas, decision=decision, source=source, reading=StatVarReading.SUM
    )

    outcome = await _run_over(plan, {}, real_schemas, _stats_by_manifest)

    assert isinstance(outcome, Accepted), outcome
    assert [step.step_id for step in outcome.steps] == ["aid", "yearly", "change"]
    (evidence,) = outcome.evidence
    assert evidence.citation == "OECD Creditor Reporting System (CRS)"


_STEP = _NEPAL["result"]["derived"]["steps"][0]


@pytest.mark.parametrize(
    ("reading", "derived"),
    [
        pytest.param("sum", {"inputs": [{"dataset_id": "spec_" + "9" * 32}]}, id="another-dataset"),
        pytest.param(
            "sum",
            {"inputs": [{"dataset_id": _NEPAL_AID}, {"dataset_id": "spec_" + "9" * 32}]},
            id="a-second-dataset",
        ),
        pytest.param("sum", {"steps": [_STEP | {"operation": "mean"}]}, id="another-operation"),
        pytest.param("sum", {"steps": [_STEP, _STEP]}, id="a-second-step"),
        pytest.param("sum", {"steps": [_STEP | {"by": ["period"]}]}, id="recipients-pooled"),
        pytest.param(
            "sum",
            {"steps": [_STEP | {"by": ["recipient", {"role": "crsPurpose", "level": 0}]}]},
            id="a-breakdown",
        ),
        pytest.param("sum", {"steps": [_STEP | {"where": []}]}, id="a-member-no-sum-states"),
        pytest.param("sum", {"steps": []}, id="no-operation-stated"),
        pytest.param("separate", {}, id="a-sum-the-plan-did-not-ask-for"),
    ],
)
async def test_any_other_calculation_is_source_drift(
    decision: Callable[..., Decision],
    source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
    _stats_by_manifest: dict[Any, Any],
    reading: str,
    derived: dict[str, Any],
) -> None:
    plan = _growth_of_the_sum(
        real_schemas, decision=decision, source=source, reading=StatVarReading(reading)
    )

    outcome = await _run_over(plan, derived, real_schemas, _stats_by_manifest)

    assert isinstance(outcome, Refused), outcome
    assert (outcome.refusal, outcome.step_id) == (RefusalKind.REQUIREMENT_UNMET, "aid")
    assert EvidenceIssueCode.SOURCE_DRIFT in [issue.code for issue in outcome.issues]
