"""Plan builders and recorded plans for the plan-display and translator tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from harness.plan.model.decisions import Decision, DecisionFixes
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    Entity,
    FilterRequirement,
    RankRequirement,
)
from harness.plan.terms.operations import (
    AggregateOperation,
    FilterOperation,
    RankOperation,
    RetrieveOperation,
    Translation,
)
from harness.plan.terms.records import (
    GroupBy,
    Period,
    PlaceLevel,
    PlaceType,
    RankAmong,
    RankDirection,
    Reduction,
)
from harness.plan.terms.workflow import (
    ArtifactKind,
    Binding,
    EvidenceBinding,
    OpenEntityAxis,
    ResolvedEntity,
    SelectedSource,
    ToolId,
    Workflow,
    WorkflowStep,
)

# The `decision` fixture, from `services/harness/tests/conftest.py`. Annotated
# structurally rather than imported, the same discipline `tests/plan/model/test_plan.py`
# uses, since a test module importing a conftest by name is ambiguous when the
# workspace root has one too.
DecisionFactory = Callable[..., Decision]


SPEC_A = "spec_" + "a" * 32


def population_decision(decision: DecisionFactory, **overrides: object) -> Decision:
    """A `measure` decision that also fixes `among='population'`, for a population rank."""
    return decision(fixes=DecisionFixes(among=RankAmong.POPULATION), **overrides)


def retrieve_then_aggregate_plan(
    decision: DecisionFactory, group_by: tuple[GroupBy, ...] = (GroupBy.PERIOD,)
) -> Plan:
    dataset = DatasetRequirement(
        id="annual_debt_service",
        decision_ids=["measure"],
        measure="external debt service paid",
        entities=[Entity(name="Kenya", role="debtor")],
        period=Period(start=2015, end=2024),
    )
    totals = AggregateRequirement(
        id="annual_totals",
        decision_ids=["measure"],
        input_id="annual_debt_service",
        reduction=Reduction.SUM,
        group_by=group_by,
    )
    draft = Plan(
        question="How much has Kenya paid in debt service each year?",
        decisions=[decision()],
        evidence_requirements=[dataset, totals],
    )
    translation = Translation(
        operations=[
            RetrieveOperation(
                id="annual_debt_service", requirement_id="annual_debt_service", spec_id=SPEC_A
            ),
            AggregateOperation(
                id="annual_totals",
                requirement_id="annual_totals",
                input="annual_debt_service",
                reduction=Reduction.SUM,
                group_by=group_by,
            ),
        ],
        terminal=["annual_totals"],
    )
    workflow = Workflow(
        steps=[
            WorkflowStep(
                id="annual_debt_service",
                operation_id="annual_debt_service",
                tool=ToolId(server="data-mcp", name="get_data"),
                args={"spec_id": SPEC_A},
                input_schema_hash="hash",
            ),
            WorkflowStep(
                id="annual_totals",
                operation_id="annual_totals",
                tool=ToolId(server="analysis-mcp", name="aggregate"),
                args={"aggregation": "sum", "group_by": ["time_period"]},
                bindings={
                    "frame_ref": Binding(
                        from_step="annual_debt_service", output=ArtifactKind.FRAME_REF
                    )
                },
                input_schema_hash="hash",
            ),
        ],
        sources=[
            SelectedSource(spec_id=SPEC_A, sentence="external debt service paid", has_data=True)
        ],
        evidence_bindings=[
            EvidenceBinding(
                requirement_id="annual_debt_service", step_id="annual_debt_service", spec_id=SPEC_A
            )
        ],
        terminal_steps=["annual_totals"],
    )
    return draft.with_translation(translation=translation, workflow=workflow)


_EVERY_COUNTRY = DatasetRequirement(
    id="health_spending",
    decision_ids=["measure"],
    measure="health spending per person",
    across=("country",),
    period=Period(start=2022, end=2022),
)


_COUNTRIES = OpenEntityAxis(column="observationAbout", member_count=193)


# Search's sentence for the health spending source, over every place it holds.
HEALTH_SOURCE_SENTENCE = "Current health expenditure per capita in 193 places, 2022."


def open_axis_rank_plan(
    decision: DecisionFactory,
    dataset: DatasetRequirement = _EVERY_COUNTRY,
    *,
    axis: str | None = None,
    reduction: Reduction | None = None,
    source: dict[str, Any] | None = None,
    level: PlaceType = PlaceType.COUNTRY,
    limit: int | None = None,
) -> Plan:
    """A compiled rank over the party `dataset` covers, its source stating `source`'s fields.

    By default "top countries by health spending per person": no place
    named, over a source that leaves its 193 places open, with a filter
    keeping `level` between the retrieval and the rank. A `dataset` that
    names its places, or covers a flow party, is ranked directly.
    """
    levelled = "country" in dataset.across
    ranks = "kept" if levelled else "health_spending"
    predicates = (PlaceLevel(level=level),)
    rank = RankRequirement(
        id="ranked",
        decision_ids=["measure"],
        input_id=ranks,
        direction=RankDirection.HIGHEST_FIRST,
        among=RankAmong.POPULATION,
        axis=axis,
        reduction=reduction,
        limit=limit,
    )
    keep = FilterRequirement(
        id="kept", decision_ids=["measure"], input_id="health_spending", predicates=predicates
    )
    draft = Plan(
        question="Which countries spend the most on health per person?",
        decisions=[population_decision(decision)],
        evidence_requirements=[dataset, *([keep] if levelled else []), rank],
    )
    keep_operation = FilterOperation(
        id="kept", requirement_id="kept", input="health_spending", predicates=predicates
    )
    translation = Translation(
        operations=[
            RetrieveOperation(
                id="health_spending", requirement_id="health_spending", spec_id=SPEC_A
            ),
            *([keep_operation] if levelled else []),
            RankOperation(
                id="ranked",
                requirement_id="ranked",
                input=ranks,
                direction=RankDirection.HIGHEST_FIRST,
                among=RankAmong.POPULATION,
                axis=axis,
                reduction=reduction,
                limit=limit,
            ),
        ],
        terminal=["ranked"],
    )
    keep_step = WorkflowStep(
        id="kept",
        operation_id="kept",
        tool=ToolId(server="analysis-mcp", name="filter"),
        bindings={"frame_ref": Binding(from_step="health_spending", output=ArtifactKind.FRAME_REF)},
        input_schema_hash="hash",
    )
    workflow = Workflow(
        steps=[
            WorkflowStep(
                id="health_spending",
                operation_id="health_spending",
                tool=ToolId(server="data-mcp", name="get_data"),
                args={"spec_id": SPEC_A},
                input_schema_hash="hash",
            ),
            *([keep_step] if levelled else []),
            WorkflowStep(
                id="ranked",
                operation_id="ranked",
                tool=ToolId(server="analysis-mcp", name="rank"),
                bindings={"frame_ref": Binding(from_step=ranks, output=ArtifactKind.FRAME_REF)},
                input_schema_hash="hash",
            ),
        ],
        sources=[
            SelectedSource(
                spec_id=SPEC_A,
                sentence=HEALTH_SOURCE_SENTENCE,
                has_data=True,
                **({"open_entity_axes": (_COUNTRIES,)} if source is None else source),
            )
        ],
        evidence_bindings=[
            EvidenceBinding(
                requirement_id="health_spending", step_id="health_spending", spec_id=SPEC_A
            )
        ],
        terminal_steps=["ranked"],
    )
    return draft.with_translation(translation=translation, workflow=workflow)


def _among_decision(decision: DecisionFactory) -> DecisionFactory:
    """`decision` with the options a planner writes as `among`'s own values."""

    def _decision(**overrides: Any) -> Decision:
        written = {
            "description": "Whether to rank across all reporting donors or a restricted set.",
            "options": ["population", "named"],
            "chosen": "population",
        }
        return decision(**(written | overrides))

    return _decision


def donor_rank_plan(decision: DecisionFactory) -> Plan:
    """The top donors to Kenya, ranked among every donor DAC2a holds, by a
    decision whose options the planner wrote as `among`'s values."""
    dataset = DatasetRequirement(
        id="health_spending",
        decision_ids=["measure"],
        measure="education aid",
        entities=[Entity(name="Kenya", role="recipient")],
        across=("donor",),
        period=Period(start=2022, end=2022),
    )
    kenya = ResolvedEntity(role="destination", ref="country/KEN", label="Kenya")
    donors = OpenEntityAxis(column="origin", member_count=32)
    return open_axis_rank_plan(
        _among_decision(decision),
        dataset,
        axis="donor",
        reduction=Reduction.SUM,
        source={"entities": (kenya,), "open_entity_axes": (donors,), "published_tables": "DAC2a"},
    )


# Three plans a live harness proposed for US health aid, as the planner node's
# payloads carried them: one retrieval and its total; a health share of all
# US aid; and that share after the user switched its basis to net.
_RECORDED_PLANS = Path(__file__).parents[2] / "fixtures" / "cards" / "plan_card_recorded.json"


def recorded_payload(name: str, *, search_labels: bool = True) -> dict[str, Any]:
    """The planner node's recorded payload `name`. The recording predates Search's
    `concept_label` and `published_tables`, so with `search_labels` each source
    carries them as Search sends them for these CRS sources: the health
    part's sector concept ("health" for ONE's grouping of CRS 120 and 130), the
    total's measure noun and the CRS table. Without, each source is as stored
    before them."""
    payload = json.loads(_RECORDED_PLANS.read_text())[name]
    if search_labels:
        sectors = {
            decision["slot"]
            for decision in payload["decisions"]
            if (decision.get("scope") or {}).get("axis") == "sector"
        }
        sectored = {
            requirement["source_spec_id"]
            for requirement in payload["evidence_requirements"]
            if sectors & set(requirement.get("decision_ids", ()))
        }
        for source in payload["workflow"]["sources"]:
            concept = (
                "health" if source["spec_id"] in sectored else "official development assistance"
            )
            source.update(concept_label=concept, published_tables=CRS_TABLES)
    return payload


def recorded_plan(name: str, *, search_labels: bool = True) -> Plan:
    """The recorded plan `name` (`_recorded_payload`)."""
    payload = recorded_payload(name, search_labels=search_labels)
    return Plan.model_validate(
        {
            key: value
            for key, value in payload.items()
            if key not in ("summary", "revision", "moved")
        }
    )


# The tables Search names for a CRS source (`resolved.published_tables`).
CRS_TABLES = "OECD Creditor Reporting System (CRS)"


def fixing_measure(plan: Plan) -> Plan:
    """`plan` (the scripted Kenya life expectancy plan) with its measure
    decision fixing the measure its dataset reads."""
    dataset = next(r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement))
    return Plan.model_validate(
        {
            **plan.model_dump(),
            "decisions": [
                d.model_copy(update={"fixes": DecisionFixes(measure=dataset.measure)})
                for d in plan.decisions
            ],
        }
    )
