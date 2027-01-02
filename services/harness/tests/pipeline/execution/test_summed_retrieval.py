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
from collections.abc import Awaitable, Callable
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
    Breakdown,
    BreakdownDimension,
    EvidenceIssueCode,
    GroupBy,
    LeftOut,
    Period,
    Reduction,
    Severity,
    StatVarReading,
)
from harness.plan.terms.workflow import (
    LeftOutNode,
    OpenAxis,
    OpenEntityAxis,
    ResolvedEntity,
    SelectedSource,
)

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
_LEAVES_OUT_FRANCE = {
    "code": "leave_out_notes",
    "severity": "info",
    "message": "The sum leaves out France.",
}
_LEAVES_OUT_ITALY = _LEAVES_OUT_FRANCE | {"message": "The sum leaves out Italy."}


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
        pytest.param(
            [
                {
                    "code": "one_year_members",
                    "severity": "warn",
                    "message": "m",
                    "changes": [
                        {
                            "frame": {
                                "spec_id": "ops_" + "1" * 32,
                                "content_version": "ocv_" + "1" * 32,
                            },
                            "window_start": "2024",
                            "window_end": "2025",
                            "roles": [
                                {
                                    "role": "recipient",
                                    "nouns": ["recipient", "recipients"],
                                    "missing": [{"year": "2025", "others": 1}],
                                }
                            ],
                            "unpublished": False,
                        }
                    ],
                }
            ],
            ["one_year_members"],
            id="holds-changes",
        ),
        pytest.param(
            [_LEAVES_OUT_FRANCE, _LEAVES_OUT_ITALY, _LEAVES_OUT_FRANCE],
            ["leave_out_notes", "leave_out_notes"],
            id="one-for-each-sum",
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
    """The `aggregate` answer's warnings reach its step, each code and message once, so the
    note on each sum that leaves members out stays, a code the harness does not name kept and
    an entry it cannot read left out. The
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


def _recorded(name: str) -> dict[str, Any]:
    path = Path(__file__).parents[2] / "fixtures/pipeline/version_results" / f"{name}.json"
    return json.loads(path.read_text())


# Aid as dfo-apis served it: the stored `definition` of a dataset, and the facts and stored
# steps of a calculation over it, as `get_data`'s `result`. Nepal's three purposes, 2015 to
# 2022, are added up, with the answers of an aggregate and a growth. Kenya's aid in 2022 is
# broken down by sector, with the code of each series in `codes`.
_NEPAL = _recorded("nepal_health_education_sum")
_KENYA = _recorded("kenya_sectors_breakdown")
_BY_SECTOR = Breakdown(dimension=BreakdownDimension.SECTOR, level=0)


def _asked_of(recorded: dict[str, Any]) -> str:
    """The dataset the `recorded` calculation reads."""
    return recorded["result"]["derived"]["inputs"][0]["dataset_id"]


def _recipient_of(recorded: dict[str, Any]) -> str:
    """The recipient whose aid the `recorded` calculation adds up."""
    return recorded.get("recipient") or recorded["definition"]["roles"]["recipient"][0]


def _naming(recorded: dict[str, Any], *roles: str) -> dict[str, Any]:
    """`recorded` over a dataset whose definition names `roles` alone."""
    named = {"provider": ["country/FRA"], "recipient": [_recipient_of(recorded)]}
    definition = {key: value for key, value in recorded["definition"].items() if key != "roles"}
    if roles:
        definition["roles"] = {role: named[role] for role in roles}
    return recorded | {"definition": definition, "recipient": _recipient_of(recorded)}


@pytest.fixture
def aid_plan(
    decision: Callable[..., Decision],
    source: Callable[..., SelectedSource],
    real_schemas: list[ToolSchema],
) -> Callable[..., Plan]:
    """A factory of the approved plan over the dataset of a recorded calculation: a retrieval
    that reads it by `reading` or `breakdown`, and over several years the total of each and
    the growth of that. With `donors` the retrieval reads every donor, that many of them at
    approval, and `grouped` is what the total keeps apart. `without` is a sector a total by
    year leaves out."""

    def plan(
        recorded: dict[str, Any],
        reading: StatVarReading = StatVarReading.SUM,
        breakdown: Breakdown | None = None,
        donors: int | None = None,
        grouped: GroupBy = GroupBy.PERIOD,
        without: LeftOutNode | None = None,
    ) -> Plan:
        spec_id, definition = _asked_of(recorded), recorded["definition"]
        first, last = definition["window"]["from"], definition["window"]["to"]
        place = _recipient_of(recorded)
        aid = source(
            spec_id=spec_id,
            served_count=3,
            shape_member_count=3,
            shape_member_digest=member_digest(["Aid_110", "Aid_120", "Aid_130"]),
            open_axes=(OpenAxis(property="crsPurpose", summable=True),),
            entities=(ResolvedEntity(role="recipient", ref=place, label="The recipient"),),
            open_entity_axes=()
            if donors is None
            else (OpenEntityAxis(column="origin", member_count=donors),),
            unit_ref="CurrencyUSD",
            coverage_window=Period(start=first, end=last),
            identity=definition,
            code_paths={
                code: ("CRSPurposeCode100", code)
                for code in (
                    *definition["shape"]["slots"].get("crsPurpose", {}).get("set", ()),
                    *((without.ref,) if without else ()),
                )
            },
            left_out_nodes=(without,) if without else (),
        )
        requirements: list[Any] = [
            DatasetRequirement(
                id="aid",
                decision_ids=["measure"],
                measure="aid",
                entities=[Entity(name="The recipient", role="recipient")],
                across=() if donors is None else ("donor",),
                period=Period(start=first, end=last),
                unit=Unit(currency="USD", prices="current"),
                stat_vars=reading if breakdown is None else StatVarReading.SEPARATE,
                breakdown=breakdown,
                source_spec_id=spec_id,
            )
        ]
        operations: list[Any] = [RetrieveOperation(id="aid", requirement_id="aid", spec_id=spec_id)]
        if without is not None:
            left_out = (LeftOut(name=without.name, role=without.role),)
            requirements.append(aggregate_of("rest", "aid", GroupBy.PERIOD, without=left_out))
            operations.append(
                AggregateOperation(
                    id="rest",
                    requirement_id="rest",
                    input="aid",
                    reduction=Reduction.SUM,
                    group_by=(GroupBy.PERIOD,),
                    without=left_out,
                )
            )
        elif grouped is not GroupBy.PERIOD:
            requirements.append(aggregate_of("each", "aid", grouped))
            operations.append(
                AggregateOperation(
                    id="each",
                    requirement_id="each",
                    input="aid",
                    reduction=Reduction.SUM,
                    group_by=(grouped,),
                )
            )
        elif last > first:
            years: dict[str, Any] = {"window_start": first, "window_end": last}
            requirements += [
                aggregate_of("yearly", "aid", GroupBy.PERIOD),
                GrowthRequirement(
                    id="change", decision_ids=["measure"], input_id="yearly", **years
                ),
            ]
            operations += [
                AggregateOperation(
                    id="yearly",
                    requirement_id="yearly",
                    input="aid",
                    reduction=Reduction.SUM,
                    group_by=(GroupBy.PERIOD,),
                ),
                GrowthOperation(id="change", requirement_id="change", input="yearly", **years),
            ]
        draft = Plan(
            question="How much aid did the recipient receive?",
            decisions=[decision()],
            evidence_requirements=requirements,
            status=PlanStatus.DRAFT,
        )
        translation = Translation(operations=operations, terminal=[operations[-1].id])
        compiled = compile_plan(
            plan=draft,
            translation=translation,
            schemas={schema.name: schema for schema in real_schemas},
            discovered={"aid": aid},
        )
        assert compiled.workflow is not None, compiled.issues
        return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
            at=datetime.now(UTC)
        )

    return plan


@pytest.fixture
def run_over(
    real_schemas: list[ToolSchema], _stats_by_manifest: dict[Any, Any]
) -> Callable[..., Awaitable[Any]]:
    """Runs a plan over a recorded calculation, its `derived` changed by the keywords given."""

    async def run(plan: Plan, recorded: dict[str, Any], **derived: Any) -> Any:
        result = copy.deepcopy(recorded["result"])
        result["derived"] |= derived
        version, ref = result["version"], result["frame_ref"]
        place = _recipient_of(recorded)
        codes = recorded.get("codes", [None])
        _stats_by_manifest[ref["spec_id"], ref["content_version"]] = [
            {
                "stat_var": f"dcid:{_asked_of(recorded)}",
                "entities": [
                    {"role": "financingRecipient", "ref": place},
                    *([{"role": "stat_var_crsPurpose", "ref": code}] if code else []),
                ],
                "facet": {"unit": "CurrencyUSD"},
                "observations": version["coverage"]["rows"] // len(codes),
                "first": series["first"],
                "latest": series["latest"],
                "minimum": series["lowest"],
                "maximum": series["highest"],
            }
            for code, series in zip(codes, version["series"], strict=True)
        ]
        surface = ScriptedSurface(
            schemas=real_schemas,
            responses={
                "get_data": [ok(result)],
                **{
                    verb: [ok(recorded[verb])]
                    for verb in ("aggregate", "growth")
                    if verb in recorded
                },
            },
        )
        ledger = InMemoryRunLedger()
        _finished, outcome = await execute_approved_plan(plan, surface=surface, ledger=ledger)
        return outcome

    return run


_OTHER = {"dataset_id": "spec_" + "9" * 32}
_CRS_SECTOR = {"role": "crsPurpose", "level": 0}
(_SUM,) = _NEPAL["result"]["derived"]["steps"]
_ROLELESS, _ROLELESS_SECTORS = _naming(_NEPAL), _naming(_KENYA)
_BETWEEN = _naming(_NEPAL, "provider", "recipient")


def _by(*columns: Any) -> dict[str, Any]:
    """A calculation of one step that adds a dataset up by `columns`."""
    return {"steps": [_SUM | {"by": list(columns)}]}


def _sectors(**column: Any) -> dict[str, Any]:
    """The recorded breakdown's step, its code column changed by `column`."""
    return _by(_CRS_SECTOR | column, "recipient")


@pytest.mark.parametrize(
    ("recorded", "breakdown", "derived"),
    [
        pytest.param(_NEPAL, None, {}, id="a-sum-and-its-growth"),
        pytest.param(_KENYA, _BY_SECTOR, {}, id="a-breakdown"),
        pytest.param(_BETWEEN, None, _by("provider", "recipient"), id="a-provider-and-recipient"),
        pytest.param(_ROLELESS, None, _by("place"), id="no-role-by-place"),
        pytest.param(_ROLELESS, None, _by("period"), id="no-role-and-no-place"),
        pytest.param(
            _ROLELESS_SECTORS, _BY_SECTOR, _by("place", _CRS_SECTOR), id="no-role-broken-down"
        ),
        pytest.param(
            _ROLELESS_SECTORS, _BY_SECTOR, _by(_CRS_SECTOR), id="no-role-and-no-place-broken-down"
        ),
    ],
)
async def test_the_calculation_the_plan_asked_of_the_approved_dataset_runs(
    aid_plan: Callable[..., Plan],
    run_over: Callable[..., Awaitable[Any]],
    recorded: dict[str, Any],
    breakdown: Breakdown | None,
    derived: dict[str, Any],
) -> None:
    """dfo-apis stores a calculation as a dataset of its own, so the version read names
    another id than the approved one. Its evidence, its pin and the run's sealed inputs all
    take it."""
    outcome = await run_over(aid_plan(recorded, breakdown=breakdown), recorded, **derived)

    assert isinstance(outcome, Accepted), outcome
    steps = ["aid"] if breakdown else ["aid", "yearly", "change"]
    assert [step.step_id for step in outcome.steps] == steps
    (evidence,) = outcome.evidence
    assert evidence.citation == "OECD Creditor Reporting System (CRS)"


@pytest.mark.parametrize(
    ("recorded", "asked", "derived"),
    [
        pytest.param(_NEPAL, {}, {"inputs": [_OTHER]}, id="another-dataset"),
        pytest.param(
            _NEPAL,
            {},
            {"inputs": [{"dataset_id": _asked_of(_NEPAL)}, _OTHER]},
            id="a-second-dataset",
        ),
        pytest.param(_NEPAL, {}, {"steps": [_SUM | {"operation": "mean"}]}, id="another-operation"),
        pytest.param(_NEPAL, {}, {"steps": [_SUM, _SUM]}, id="a-second-step"),
        pytest.param(_NEPAL, {}, _by("period"), id="recipients-pooled"),
        pytest.param(_BETWEEN, {}, _by("recipient"), id="providers-pooled"),
        pytest.param(_BETWEEN, {}, _by("provider"), id="recipients-of-a-provider-pooled"),
        pytest.param(_ROLELESS, {}, _by("recipient"), id="no-role-by-a-recipient"),
        pytest.param(_NEPAL, {}, {"steps": [_SUM | {"where": []}]}, id="a-filter"),
        pytest.param(_NEPAL, {}, {"steps": []}, id="no-operation-stated"),
        pytest.param(
            _NEPAL, {"reading": StatVarReading.SEPARATE}, {}, id="a-sum-the-plan-did-not-ask-for"
        ),
        pytest.param(_NEPAL, {}, _sectors(), id="a-breakdown-the-plan-did-not-ask-for"),
        pytest.param(_KENYA, {"breakdown": _BY_SECTOR}, {"inputs": [_OTHER]}, id="its-dataset"),
        pytest.param(_KENYA, {"breakdown": _BY_SECTOR}, _sectors(level=1), id="another-level"),
        pytest.param(
            _KENYA,
            {"breakdown": _BY_SECTOR},
            _sectors(role="crsChannel"),
            id="another-code-system",
        ),
        pytest.param(_KENYA, {"breakdown": _BY_SECTOR}, _sectors(only=[]), id="kept-codes"),
        pytest.param(_KENYA, {"breakdown": _BY_SECTOR}, {"steps": [_SUM]}, id="not-broken-down"),
    ],
)
async def test_any_other_calculation_is_source_drift(
    aid_plan: Callable[..., Plan],
    run_over: Callable[..., Awaitable[Any]],
    recorded: dict[str, Any],
    asked: dict[str, Any],
    derived: dict[str, Any],
) -> None:
    outcome = await run_over(aid_plan(recorded, **asked), recorded, **derived)

    assert isinstance(outcome, Refused), outcome
    assert (outcome.refusal, outcome.step_id) == (RefusalKind.REQUIREMENT_UNMET, "aid")
    assert EvidenceIssueCode.SOURCE_DRIFT in [issue.code for issue in outcome.issues]


async def test_a_breakdown_read_deeper_for_a_sector_left_out_is_the_one_asked_for(
    aid_plan: Callable[..., Plan], run_over: Callable[..., Awaitable[Any]]
) -> None:
    """Health (120) is one level below the top sectors the plan names, so the approved step
    reads that level to leave it out."""
    health = LeftOutNode(name="health", role="sector", ref="CRSPurposeCode120")
    plan = aid_plan(_KENYA, breakdown=_BY_SECTOR, without=health)
    assert plan.workflow is not None
    assert plan.workflow.steps[0].args["breakdown"] == {"code_system": "crsPurpose", "level": 1}

    outcome = await run_over(plan, _KENYA | {"aggregate": _NEPAL["aggregate"]}, **_sectors(level=1))

    assert isinstance(outcome, Accepted), outcome


def _donors_added_up(count: int) -> dict[str, Any]:
    return {"added_up": [{"name": "financingProvider", "axis": "origin", "count": count}]}


async def test_a_sum_over_every_donor_answers_a_plan_across_donors(
    aid_plan: Callable[..., Plan], run_over: Callable[..., Awaitable[Any]]
) -> None:
    """The dataset names Nepal alone, so the sum adds its 51 donors up and no row names one."""
    outcome = await run_over(aid_plan(_NEPAL, donors=51), _NEPAL, **_donors_added_up(51))

    assert isinstance(outcome, Accepted), outcome
    assert [step.step_id for step in outcome.steps] == ["aid", "yearly", "change"]


async def test_a_sum_over_one_donor_does_not_answer_a_plan_across_donors(
    aid_plan: Callable[..., Plan], run_over: Callable[..., Awaitable[Any]]
) -> None:
    outcome = await run_over(aid_plan(_NEPAL, donors=51), _NEPAL, **_donors_added_up(1))

    assert isinstance(outcome, Refused), outcome
    assert [issue.code for issue in outcome.issues if issue.severity is Severity.ERROR] == [
        EvidenceIssueCode.OPEN_AXIS_UNRESOLVED
    ]


async def test_a_step_that_reads_each_donor_of_a_sum_over_them_is_refused(
    aid_plan: Callable[..., Plan], run_over: Callable[..., Awaitable[Any]]
) -> None:
    """The sum holds the whole population, and no column to tell its donors apart by."""
    plan = aid_plan(_NEPAL, donors=51, grouped=GroupBy.ENTITY)

    outcome = await run_over(plan, _NEPAL, **_donors_added_up(51))

    assert isinstance(outcome, Refused), outcome
    assert outcome.step_id == "each"
