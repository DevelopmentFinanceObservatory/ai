"""Tests for what `harness.graph` says about a summed family of StatVars.

`_carried_retrievals` picks the retrievals whose StatVars a terminal frame
carries, which the card counts its indicators from. `_stat_var_totals`
writes the sentence `plan_done` hands the agent for each summed family an
answer frame carries, and `_dropped_key_sentences` the one for each step
under an answer frame that left keys out.

The plans are compiled by `compile_plan` against the real tool schemas, over
the spec blocks recorded from dev apis in
`tests/fixtures/turn/family_spec_blocks.json` where a test quotes a user question.
Each `get_data` result declares the role keys and coverage dimensions the
live frame declares: a CRS frame keys on `financingProvider` (origin axis) and
`financingRecipient` (destination axis), whatever roles the source resolves.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.materialisation.frame_ref import FrameRef
from common.reading.one_year import (
    OneYearChange,
    OneYearEntities,
    OneYearMember,
    OneYearMissing,
    OneYearRole,
)
from common.reading.period_note import period_note
from data_mcp.server import mcp as data_mcp
from harness.cards.frames.provenance import ProvenanceStore
from harness.graph.answer import (
    _carried_parts,
    _carried_retrievals,
    _dropped_key_sentences,
    _group_column,
    _short_series_sentences,
    _stat_var_totals,
    answer_notes,
    link_evidence_to_terminal_frames,
)
from harness.graph.nodes.execute import _kept_asks
from harness.graph.nodes.plan_done import plan_done_node
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.execution.ledger import InMemoryRunLedger
from harness.pipeline.execution.outcomes import (
    Accepted,
    AnalysisWarning,
    AnchorResult,
    EvidenceRecord,
    StepRecord,
    SummedRead,
)
from harness.pipeline.surface.context import current_conversation_id
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolSchema, ToolSurface
from harness.pipeline.surface.vouched import vouched_executor
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import (
    Decision,
    DecisionDraft,
    DecisionFixes,
    PlanStatus,
    ResolvedBy,
    settle_decisions,
)
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AggregateRequirement,
    AskAnswer,
    ComparisonRequirement,
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    FilterRequirement,
    GrowthRequirement,
    JoinRequirement,
    QuotientRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
)
from harness.plan.search.envelope import source_from_spec_block
from harness.plan.state.plan_slots import ASKS_STATE_KEY
from harness.plan.terms.operations import (
    AggregateOperation,
    CompareOperation,
    FilterOperation,
    GrowthOperation,
    JoinOperation,
    Operation,
    QuotientOfOperation,
    RankOperation,
    RetrieveOperation,
    ShareOfOperation,
    Side,
    SumOfOperation,
    Translation,
)
from harness.plan.terms.records import (
    DenominatorScope,
    EvidenceIssue,
    EvidenceIssueCode,
    GroupBy,
    LeftOut,
    Period,
    PeriodThreshold,
    RankAmong,
    RankDirection,
    Reduction,
    SeriesEntity,
    Severity,
    StatVarReading,
)
from harness.plan.terms.workflow import (
    EvidenceBinding,
    OpenAxis,
    ResolvedEntity,
    ResolvedGroup,
    SelectedSource,
    ToolId,
    Workflow,
    WorkflowStep,
)
from harness.studio.translate.recording import RecordingSurface
from harness.turn.slots.frames import frame_id_for
from harness.turn.slots.keys import ORCHESTRATOR_FRAMES_KEY, ORCHESTRATOR_KEPT_ASKS_KEY

from ..support.agents.planner_host import node_ctx
from ..support.graph.plan_cards import ScriptedExecutor
from ..support.plan.split_plan import FIRST_YEAR, SPEC_DEBT_HISTORY, stored_split_plan

_BLOCKS: dict[str, Any] = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "turn" / "family_spec_blocks.json").read_text()
)
CRS = "OECD Creditor Reporting System (CRS)"
CRS_ROLE_KEYS = ("financingProvider", "financingRecipient")
CRS_DIMENSIONS = (
    {"label": "financingProvider", "count": 1, "axis": "origin"},
    {"label": "financingRecipient", "count": 157, "axis": "destination"},
    {"label": "years", "count": 27},
)
REGIONAL = " They include regional and unallocated flows as well as flows to individual countries."
_WHAT = Decision(
    slot="measure",
    description="Which measure answers the question.",
    options=["the CRS flow", "another source"],
    chosen="the CRS flow",
    resolved_by=ResolvedBy.PLANNER_DEFAULT,
    rationale="The CRS reports the flow by donor and recipient.",
)


@pytest.fixture
async def schemas() -> dict[str, ToolSchema]:
    """The real servers' tool schemas, which the capability table is pinned to."""
    tools = await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=vouched_executor
    ).list_tools()
    return {tool.name: tool for tool in tools}


def _recorded(name: str) -> SelectedSource:
    return source_from_spec_block(_BLOCKS[name]["parts"][0]["spec"])


def _family(spec_char: str, label: str) -> SelectedSource:
    """A Kenya family of three StatVars open on one summable axis, which the rule sums."""
    return SelectedSource(
        spec_id="spec_" + spec_char * 32,
        sentence=f"{label} of Kenya, 2015 to 2024",
        has_data=True,
        served_count=3,
        entities=(ResolvedEntity(role="recipient", ref="country/KEN", label="Kenya"),),
        unit_ref="usd",
        unit_label="US dollars",
        coverage_window=Period(start=2015, end=2024),
        identity={"stat_var_schema": label},
        open_axes=(OpenAxis(property="crsPurpose", summable=True),),
    )


def _single(spec_char: str, stat_var: str) -> SelectedSource:
    """A Kenya source binding one StatVar, which no reading applies to."""
    return _family(spec_char, stat_var).model_copy(
        update={"served_count": 1, "open_axes": (), "identity": {"stat_var": stat_var}}
    )


def _dataset(
    requirement_id: str, entities: Sequence[Entity], period: Period, **fields: Any
) -> DatasetRequirement:
    return DatasetRequirement(
        id=requirement_id,
        decision_ids=fields.pop("decision_ids", ["measure"]),
        measure=fields.pop("measure", "official development assistance"),
        entities=entities,
        period=period,
        **fields,
    )


def _kenya(requirement_id: str, measure: str) -> DatasetRequirement:
    return _dataset(
        requirement_id,
        [Entity(name="Kenya", role="recipient")],
        Period(start=2015, end=2024),
        measure=measure,
    )


def _yearly_total(
    input_id: str, operation_input: str, *, reduction: Reduction = Reduction.SUM
) -> tuple[AggregateRequirement, Operation]:
    requirement = AggregateRequirement(
        id="yearly_total",
        decision_ids=["measure"],
        input_id=input_id,
        reduction=reduction,
        group_by=(GroupBy.PERIOD,),
    )
    operation = AggregateOperation(
        id="yearly_total",
        requirement_id="yearly_total",
        input=operation_input,
        reduction=reduction,
        group_by=(GroupBy.PERIOD,),
    )
    return requirement, operation


def _compiled(
    schemas: Mapping[str, ToolSchema],
    requirements: Sequence[EvidenceRequirement],
    operations: Sequence[Operation],
    *,
    terminal: Sequence[str],
    discovered: Mapping[str, SelectedSource],
    decisions: Sequence[Decision] = (_WHAT,),
    answer_mode: AnswerMode = AnswerMode.COMPUTED,
) -> Plan:
    draft = Plan(
        question="a question about a family of StatVars",
        answer_mode=answer_mode,
        decisions=decisions,
        evidence_requirements=requirements,
        status=PlanStatus.DRAFT,
    )
    translation = Translation(operations=operations, terminal=terminal)
    compiled = compile_plan(
        plan=draft, translation=translation, schemas=dict(schemas), discovered=dict(discovered)
    )
    assert compiled.workflow is not None, compiled.issues
    return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
        at=datetime.now(UTC)
    )


def _digest(step_id: str) -> str:
    return hashlib.sha256(step_id.encode()).hexdigest()[:32]


def _frame(step_id: str) -> FrameRef:
    return FrameRef(spec_id="ops_" + _digest(step_id), content_version="ocv_" + _digest(step_id))


def _retrieved(spec_id: str, step_id: str) -> FrameRef:
    return FrameRef(spec_id=spec_id, content_version="cv_" + _digest(step_id))


def _manifest(
    frame: FrameRef,
    *,
    summed: int | None,
    label: str | None = None,
    role_keys: Sequence[str] = CRS_ROLE_KEYS,
    dimensions: Sequence[Mapping[str, Any]] = CRS_DIMENSIONS,
) -> dict[str, Any]:
    """A `get_data` result as data-mcp returns it, cut to the fields the totals sentences read."""
    return {
        "schema_version": 1,
        "definition": {"schema_version": 1, "spec_id": frame.spec_id, "identity": {}},
        "content_version": frame.content_version,
        "coverage": {"rows": 688, "dimensions": list(dimensions)},
        "citation": {"text": CRS, "sources": []},
        "trace": {},
        "warnings": [],
        "artifacts": [],
        "role_keys": list(role_keys),
        "stat_var_count": 1,
        "summed_stat_var_count": summed,
        "summed_stat_var_label": label,
        "frame_ref": frame.model_dump(),
    }


class _Surface:
    """Answers `retrieval_manifest` from the `get_data` results it was given."""

    def __init__(self, manifests: Sequence[dict[str, Any]]) -> None:
        self.manifests = {
            (manifest["definition"]["spec_id"], manifest["content_version"]): manifest
            for manifest in manifests
        }

    def retrieval_manifest(self, *, frame_ref: Mapping[str, str | None]) -> dict[str, Any] | None:
        return self.manifests.get((frame_ref["spec_id"], frame_ref["content_version"]))


def _run(
    plan: Plan,
    *,
    summed: Mapping[str, int | None],
    role_keys: Mapping[str, tuple[str, ...] | None],
    labels: Mapping[str, str] | None = None,
    retrieval_role_keys: Sequence[str] = CRS_ROLE_KEYS,
) -> tuple[_Surface, Accepted]:
    """The surface and outcome of `plan` having run: each retrieval's `get_data`
    result sums `summed[step_id]` StatVars, and each step declares
    `role_keys[step_id]` (a retrieval its frame's own, `retrieval_role_keys`)."""
    workflow = plan.workflow
    assert workflow is not None
    frames = {
        binding.step_id: _retrieved(binding.spec_id, binding.step_id)
        for binding in workflow.evidence_bindings
    }
    manifests = [
        _manifest(
            frames[step_id],
            summed=summed.get(step_id),
            label=(labels or {}).get(step_id),
            role_keys=retrieval_role_keys,
        )
        for step_id in frames
    ]
    results = {step_id: frames.get(step_id, _frame(step_id)) for step_id in workflow.terminal_steps}
    outcome = Accepted(
        revision="rev",
        evidence=tuple(
            EvidenceRecord(
                requirement_id=binding.requirement_id,
                step_id=binding.step_id,
                frame_ref=frames[binding.step_id],
                spec_id=binding.spec_id,
                stat_vars=(),
                window=None,
                gaps=(),
                citation=CRS,
            )
            for binding in workflow.evidence_bindings
        ),
        steps=tuple(
            StepRecord(
                step_id=step.id,
                tool=step.tool,
                attempts=1,
                frame_ref=frames.get(step.id) or results.get(step.id) or _frame(step.id),
                digest="",
                role_keys=(
                    tuple(retrieval_role_keys) if step.id in frames else role_keys.get(step.id)
                ),
                stat_var_count=1,
            )
            for step in workflow.steps
        ),
        results=results,
    )
    return _Surface(manifests), outcome


def _germany_bilateral_oda(
    schemas: Mapping[str, ToolSchema],
    *,
    then: str = "aggregate",
    reduction: Reduction = Reduction.SUM,
    **dataset_fields: Any,
) -> Plan:
    """ "Chart Germany's bilateral ODA since 2000" over the recorded source,
    which resolves Germany alone, so the compiler predicts the retrieval's
    role keys as `("origin",)`. `then` is the step the answer reads: the
    yearly `reduction` across recipients, or a filter keeping each recipient."""
    source = _recorded("germany_bilateral_oda")
    decisions = dataset_fields.pop("decisions", (_WHAT,))
    oda = _dataset(
        "oda",
        [Entity(name="Germany", role="donor")],
        Period(start=2000, end=2026),
        **dataset_fields,
    )
    retrieve = RetrieveOperation(id="oda_op", requirement_id="oda", spec_id=source.spec_id)
    if then == "aggregate":
        total, total_op = _yearly_total("oda", "oda_op", reduction=reduction)
        return _compiled(
            schemas,
            [oda, total],
            [retrieve, total_op],
            terminal=["yearly_total"],
            discovered={"oda": source},
            decisions=decisions,
        )
    from_2005 = FilterRequirement(
        id="from_2005",
        decision_ids=["measure"],
        input_id="oda",
        predicates=(PeriodThreshold(op="gte", year=2005),),
    )
    return _compiled(
        schemas,
        [oda, from_2005],
        [
            retrieve,
            FilterOperation(
                id="from_2005_op",
                requirement_id="from_2005",
                input="oda_op",
                predicates=(PeriodThreshold(op="gte", year=2005),),
            ),
        ],
        terminal=["from_2005_op"],
        discovered={"oda": source},
        decisions=decisions,
        answer_mode=AnswerMode.SERIES,
    )


def _by_default(count: str, name: str = CRS) -> str:
    return f'By default, the figures for "{name}" are the sum of {count} indicators.'


@pytest.mark.parametrize(
    ("reduction", "regional"),
    [
        (Reduction.SUM, REGIONAL),
        (
            Reduction.MEAN,
            " They are computed from regional and unallocated flows as well as flows to "
            "individual countries.",
        ),
    ],
    ids=["summed", "averaged"],
)
async def test_germany_s_bilateral_oda_totalled_each_year_includes_regional_flows(
    schemas: dict[str, ToolSchema], reduction: Reduction, regional: str
) -> None:
    plan = _germany_bilateral_oda(schemas, reduction=reduction)
    assert plan.workflow is not None
    (retrieval,) = (step for step in plan.workflow.steps if step.id == "oda_op")
    # The compiler predicts only the role Germany resolves under; the frame
    # declares both, and the yearly total keeps neither.
    assert retrieval.expected_role_keys == ("origin",)
    assert retrieval.args["stat_vars"] == "sum"

    surface, outcome = _run(plan, summed={"oda_op": 1554}, role_keys={"yearly_total": ()})

    assert _stat_var_totals(surface, outcome, plan=plan) == [_by_default("1,554") + regional]


async def test_a_filter_keeping_each_recipient_states_the_family_count_alone(
    schemas: dict[str, ToolSchema],
) -> None:
    plan = _germany_bilateral_oda(schemas, then="filter")

    surface, outcome = _run(plan, summed={"oda_op": 74}, role_keys={"from_2005_op": CRS_ROLE_KEYS})

    assert _stat_var_totals(surface, outcome, plan=plan) == [_by_default("74")]


async def test_germany_s_oda_to_kenya_names_its_recipient_and_states_no_regional_flows(
    schemas: dict[str, ToolSchema],
) -> None:
    source = _recorded("germany_oda_to_kenya")
    oda = _dataset(
        "oda",
        [Entity(name="Germany", role="donor"), Entity(name="Kenya", role="recipient")],
        Period(start=2000, end=2024),
    )
    total, total_op = _yearly_total("oda", "oda_op")
    plan = _compiled(
        schemas,
        [oda, total],
        [RetrieveOperation(id="oda_op", requirement_id="oda", spec_id=source.spec_id), total_op],
        terminal=["yearly_total"],
        discovered={"oda": source},
    )

    surface, outcome = _run(plan, summed={"oda_op": 12}, role_keys={"yearly_total": ()})

    assert _stat_var_totals(surface, outcome, plan=plan) == [_by_default("12")]


async def test_a_reading_the_user_settled_says_so_and_the_planners_own_says_nothing(
    schemas: dict[str, ToolSchema],
) -> None:
    """The user's decision is built as `propose_plan` builds it: the draft
    names `stat_vars` and its value comes off the requirement citing it."""
    draft = DecisionDraft(
        slot="reading",
        description="Read the aid family summed or as separate series",
        options=["sum", "separate"],
        chosen="sum",
        resolved_by=ResolvedBy.USER,
        rationale="The user asked for one total",
        fixes=("stat_vars",),
    )
    citing = _dataset(
        "oda",
        [Entity(name="Germany", role="donor")],
        Period(start=2000, end=2026),
        decision_ids=["measure", "reading"],
        stat_vars=StatVarReading.SUM,
    )
    (settled,) = settle_decisions([draft], [citing])
    user_plan = _germany_bilateral_oda(
        schemas,
        decision_ids=["measure", "reading"],
        stat_vars=StatVarReading.SUM,
        decisions=(_WHAT, settled),
    )
    planner_plan = _germany_bilateral_oda(schemas, stat_vars=StatVarReading.SUM)

    for plan, expected in (
        (user_plan, f'As you asked, the figures for "{CRS}" are the sum of 74 indicators.'),
        (planner_plan, f'The figures for "{CRS}" are the sum of 74 indicators.'),
    ):
        surface, outcome = _run(plan, summed={"oda_op": 74}, role_keys={"yearly_total": ()})
        assert _stat_var_totals(surface, outcome, plan=plan) == [expected + REGIONAL]


def _two_sided(
    schemas: Mapping[str, ToolSchema], kind: str, left: SelectedSource, right: SelectedSource
) -> Plan:
    """`left` and `right` retrieved for Kenya and read by one `kind` step, `combined`."""
    left_req, right_req = _kenya("left", "grants"), _kenya("right", "loans")
    derived: EvidenceRequirement
    operation: Operation
    match kind:
        case "join":
            derived = JoinRequirement(
                id="combined", decision_ids=["measure"], left_id="left", right_id="right"
            )
            operation = JoinOperation(
                id="combined", requirement_id="combined", left="left_op", right="right_op"
            )
        case "compare":
            derived = ComparisonRequirement(
                id="combined",
                decision_ids=["measure"],
                minuend=RequirementSide(input_id="right"),
                subtrahend=RequirementSide(input_id="left"),
            )
            operation = CompareOperation(
                id="combined",
                requirement_id="combined",
                left=Side(input="left_op"),
                right=Side(input="right_op"),
            )
        case "sum_of":
            derived = SumOfRequirement(
                id="combined",
                decision_ids=["measure"],
                left=RequirementSide(input_id="left"),
                right=RequirementSide(input_id="right"),
            )
            operation = SumOfOperation(
                id="combined",
                requirement_id="combined",
                left=Side(input="left_op"),
                right=Side(input="right_op"),
            )
        case "share_of":
            derived = ShareOfRequirement(
                id="combined",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="left"),
                denominator=RequirementSide(input_id="right"),
            )
            operation = ShareOfOperation(
                id="combined",
                requirement_id="combined",
                numerator=Side(input="left_op"),
                denominator=Side(input="right_op"),
            )
        case _:
            raise AssertionError(kind)
    return _compiled(
        schemas,
        [left_req, right_req, derived],
        [
            RetrieveOperation(id="left_op", requirement_id="left", spec_id=left.spec_id),
            RetrieveOperation(id="right_op", requirement_id="right", spec_id=right.spec_id),
            operation,
        ],
        terminal=["combined"],
        discovered={"left": left, "right": right},
    )


KENYA_ROLE_KEYS = ("financingRecipient",)
KENYA_DIMENSIONS = ({"label": "financingRecipient", "count": 1, "axis": "destination"},)


@pytest.mark.parametrize("kind", ["join", "share_of", "compare"])
async def test_two_summed_families_on_both_sides_get_one_sentence_each_naming_its_family(
    schemas: dict[str, ToolSchema], kind: str
) -> None:
    """A join, a share and a compare carry both sides' StatVars, so each
    summed side's family gets its own sentence."""
    plan = _two_sided(schemas, kind, _family("a", "Grants"), _family("b", "Loans"))

    surface, outcome = _run(
        plan,
        summed={"left_op": 3, "right_op": 5},
        labels={"left_op": "Grants to Kenya", "right_op": "Loans to Kenya"},
        role_keys={"combined": KENYA_ROLE_KEYS},
        retrieval_role_keys=KENYA_ROLE_KEYS,
    )

    assert _stat_var_totals(surface, outcome, plan=plan) == [
        _by_default("3", "Grants to Kenya"),
        _by_default("5", "Loans to Kenya"),
    ]


async def test_two_retrievals_of_one_spec_each_state_their_own_reading(
    schemas: dict[str, ToolSchema],
) -> None:
    """One family read twice, once by the rule and once as the plan asked:
    each retrieval's sentence names who set its own reading."""
    family = _family("a", "Grants")
    by_rule = _kenya("by_rule", "grants")
    by_plan = _dataset(
        "by_plan",
        [Entity(name="Kenya", role="recipient")],
        Period(start=2015, end=2024),
        measure="grants",
        stat_vars=StatVarReading.SUM,
    )
    plan = _compiled(
        schemas,
        [by_rule, by_plan],
        [
            RetrieveOperation(id="by_rule_op", requirement_id="by_rule", spec_id=family.spec_id),
            RetrieveOperation(id="by_plan_op", requirement_id="by_plan", spec_id=family.spec_id),
        ],
        terminal=["by_rule_op", "by_plan_op"],
        discovered={"by_rule": family, "by_plan": family},
        answer_mode=AnswerMode.SERIES,
    )

    surface, outcome = _run(
        plan,
        summed={"by_rule_op": 3, "by_plan_op": 3},
        role_keys={},
        retrieval_role_keys=KENYA_ROLE_KEYS,
    )

    # Steps run in canonical order, `by_plan_op` first.
    assert _stat_var_totals(surface, outcome, plan=plan) == [
        f'The figures for "{CRS}" are the sum of 3 indicators.',
        _by_default("3"),
    ]


async def test_a_retrieval_that_summed_nothing_states_nothing(
    schemas: dict[str, ToolSchema],
) -> None:
    plan = _germany_bilateral_oda(schemas)
    surface, outcome = _run(plan, summed={}, role_keys={"yearly_total": ()})

    assert _stat_var_totals(surface, outcome, plan=plan) == []
    assert _stat_var_totals(None, outcome, plan=plan) == []


_G7_MEMBERS = (("country/FRA", "France"), ("country/JPN", "Japan"))


async def test_a_sum_of_a_group_without_a_member_says_who_it_leaves_out(
    schemas: dict[str, ToolSchema],
) -> None:
    source = _single("c", "Oda").model_copy(
        update={
            "entities": (
                *(ResolvedEntity(role="origin", ref=ref, label=name) for ref, name in _G7_MEMBERS),
                ResolvedEntity(role="destination", ref="country/KEN", label="Kenya"),
            ),
            "groups": (ResolvedGroup(role="origin", label="G7", sum_differs=True),),
        }
    )
    oda = _dataset(
        "oda",
        [Entity(name="G7", role="donor", members=True), Entity(name="Kenya", role="recipient")],
        Period(start=2015, end=2024),
    )
    without = (LeftOut(name="France", role="donor"),)
    yearly, yearly_op = _yearly_total("oda", "oda_op")
    plan = _compiled(
        schemas,
        [oda, yearly.model_copy(update={"without": without})],
        [
            RetrieveOperation(id="oda_op", requirement_id="oda", spec_id=source.spec_id),
            yearly_op.model_copy(update={"without": without}),
        ],
        terminal=["yearly_total"],
        discovered={"oda": source},
    )
    surface, outcome = _run(plan, summed={}, role_keys={"yearly_total": ()})

    assert answer_notes(surface, outcome, plan=plan) == [
        "The figure for G7 without France adds up its other members' figures."
    ]


@pytest.mark.parametrize(
    ("donors", "total", "answer_role_keys", "notes", "reduction"),
    [
        (
            (("GroupOfSeven", "G7 countries, Total"),),
            "GroupOfSeven",
            (),
            [
                "The figures for G7 are the total the source publishes for the group as a whole "
                "(G7 countries, Total), not its members' figures added up."
            ],
            Reduction.SUM,
        ),
        (
            _G7_MEMBERS,
            None,
            (),
            ["The figure for G7 adds up its members' figures."],
            Reduction.SUM,
        ),
        (
            _G7_MEMBERS,
            None,
            (),
            ["The figure for G7 is computed from its members' figures."],
            Reduction.MEAN,
        ),
        (
            _G7_MEMBERS,
            None,
            ("financingProvider",),
            ["The figures for G7 are its members' figures, each on its own."],
            Reduction.SUM,
        ),
        (
            _G7_MEMBERS,
            None,
            None,
            ["The figures for G7 come from its members' figures."],
            Reduction.SUM,
        ),
    ],
    ids=["total", "members-summed", "members-averaged", "members-each", "members-unknown-answer"],
)
async def test_a_retrieval_of_a_named_group_states_how_it_reads_the_group(
    schemas: dict[str, ToolSchema],
    donors: tuple[tuple[str, str], ...],
    total: str | None,
    answer_role_keys: tuple[str, ...] | None,
    notes: list[str],
    reduction: Reduction,
) -> None:
    source = _single("c", "Oda").model_copy(
        update={
            "entities": (
                *(ResolvedEntity(role="origin", ref=ref, label=label) for ref, label in donors),
                ResolvedEntity(role="destination", ref="country/KEN", label="Kenya"),
            ),
            # Search names no residual for the G7, which has no published total
            # its members leave anything out of.
            "groups": (ResolvedGroup(role="origin", label="G7", total=total),),
        }
    )
    oda = _dataset(
        "oda",
        [Entity(name="G7", role="donor"), Entity(name="Kenya", role="recipient")],
        Period(start=2015, end=2024),
    )
    retrieve = RetrieveOperation(id="oda_op", requirement_id="oda", spec_id=source.spec_id)
    yearly, yearly_op = _yearly_total("oda", "oda_op", reduction=reduction)
    plan = _compiled(
        schemas,
        [oda, yearly],
        [retrieve, yearly_op],
        terminal=["yearly_total"],
        discovered={"oda": source},
    )
    surface, outcome = _run(plan, summed={}, role_keys={"yearly_total": answer_role_keys})

    assert answer_notes(surface, outcome, plan=plan) == notes


@pytest.mark.parametrize(
    ("role", "role_keys", "column"),
    [
        ("origin", CRS_ROLE_KEYS, "financingProvider"),
        ("origin", ("financingExtender", "financingExtender_party_kind"), "financingExtender"),
        ("origin", ("financingRecipient",), None),
        ("place", ("observationAbout", "observationAbout_type"), "observationAbout"),
        ("place", ("observationAbout", "sector"), None),
        ("place", None, None),
    ],
    ids=[
        "flow-side",
        "iati-extender-side",
        "flow-side-absent",
        "lone-place",
        "two-columns",
        "unknown",
    ],
)
def test_a_group_sits_on_its_flow_side_or_the_frames_one_role_column(
    role: str, role_keys: tuple[str, ...] | None, column: str | None
) -> None:
    group = ResolvedGroup(role=role, label="Africa")

    assert _group_column(group, role_keys) == column


_EAST_AFRICA = ("Kenya", "Uganda", "Tanzania")
_AMONG = _WHAT.model_copy(
    update={
        "slot": "among",
        "description": "Who the ranking compares.",
        "options": ("every recipient the source reports", "the three named"),
        "chosen": "every recipient the source reports",
        "rationale": "The question asks who received the most.",
        "fixes": DecisionFixes(among=RankAmong.POPULATION),
    }
)
_POOLED = _WHAT.model_copy(
    update={
        "slot": "pooled",
        "description": "Whose total each share divides by.",
        "options": ("all aid the three received together", "each one's own"),
        "chosen": "all aid the three received together",
        "rationale": "The question asks for each one's share of the whole.",
        "fixes": DecisionFixes(denominator_scope=DenominatorScope.POOLED),
    }
)


def _east_africa(spec_char: str, stat_var: str, role: str, unit_ref: str | None) -> SelectedSource:
    """A source binding one StatVar for three countries under `role`."""
    return _single(spec_char, stat_var).model_copy(
        update={
            "entities": tuple(
                ResolvedEntity(role=role, ref=f"country/{name[:3].upper()}", label=name)
                for name in _EAST_AFRICA
            ),
            "unit_ref": unit_ref,
            "unit_label": "US dollars" if unit_ref else None,
        }
    )


def _aid_per_head(
    schemas: Mapping[str, ToolSchema], *, ranked: bool = False, share: bool = False
) -> Plan:
    """Aid to three recipients divided by each one's population, the
    quotient step `per_head` keyed by `recipient` against the population's
    `country`, or, when `share`, a share step of that name keyed by
    `recipient` over all aid each one received, and read by the rank `ranked_op`
    when `ranked`."""
    period = Period(start=2015, end=2024)
    aid = _dataset(
        "aid",
        [Entity(name=name, role="recipient") for name in _EAST_AFRICA],
        period,
        measure="aid received",
    )
    population = _dataset(
        "population",
        [Entity(name=name, role="recipient" if share else "country") for name in _EAST_AFRICA],
        period,
        measure="all aid" if share else "population",
    )
    keys: dict[str, Any] = (
        {"axis": "recipient", "denominator_scope": DenominatorScope.PER_AXIS}
        if share
        else {"axis": "recipient", "denominator_axis": "country"}
    )
    requirement_type = ShareOfRequirement if share else QuotientRequirement
    operation_type = ShareOfOperation if share else QuotientOfOperation
    requirements: list[EvidenceRequirement] = [
        aid,
        population,
        requirement_type(
            id="per_head",
            decision_ids=["measure"],
            numerator=RequirementSide(input_id="aid"),
            denominator=RequirementSide(input_id="population"),
            **keys,
        ),
    ]
    operations: list[Operation] = [
        RetrieveOperation(id="aid_op", requirement_id="aid", spec_id="spec_" + "a" * 32),
        RetrieveOperation(
            id="population_op", requirement_id="population", spec_id="spec_" + "b" * 32
        ),
        operation_type(
            id="per_head",
            requirement_id="per_head",
            numerator=Side(input="aid_op"),
            denominator=Side(input="population_op"),
            **keys,
        ),
    ]
    if ranked:
        order: dict[str, Any] = {
            "direction": RankDirection.HIGHEST_FIRST,
            "among": RankAmong.POPULATION,
            "reduction": Reduction.MEAN,
        }
        requirements.append(
            RankRequirement(
                id="ranked", decision_ids=["measure", "among"], input_id="per_head", **order
            )
        )
        operations.append(
            RankOperation(id="ranked_op", requirement_id="ranked", input="per_head", **order)
        )
    return _compiled(
        schemas,
        requirements,
        operations,
        terminal=["ranked_op" if ranked else "per_head"],
        decisions=(_WHAT, _AMONG) if ranked else (_WHAT,),
        discovered={
            "aid": _east_africa("a", "Aid", "recipient", "usd"),
            "population": (
                _east_africa("b", "AllAid", "recipient", "usd")
                if share
                else _east_africa("b", "Population", "country", None)
            ),
        },
    )


def _pooled_share(schemas: Mapping[str, ToolSchema]) -> Plan:
    """Each of three recipients' share, `share`, of all aid the three received
    together, retrieved apart and summed each year by `yearly_total`."""
    period = Period(start=2015, end=2024)
    recipients = [Entity(name=name, role="recipient") for name in _EAST_AFRICA]
    aid = _dataset("aid", recipients, period, measure="aid received")
    all_aid = _dataset("all_aid", recipients, period, measure="all aid")
    total, total_op = _yearly_total("all_aid", "all_aid_op")
    keys: dict[str, Any] = {"axis": "recipient", "denominator_scope": DenominatorScope.POOLED}
    share = ShareOfRequirement(
        id="share",
        decision_ids=["measure", "pooled"],
        numerator=RequirementSide(input_id="aid"),
        denominator=RequirementSide(input_id="yearly_total"),
        **keys,
    )
    share_op = ShareOfOperation(
        id="share",
        requirement_id="share",
        numerator=Side(input="aid_op"),
        denominator=Side(input="yearly_total"),
        **keys,
    )
    return _compiled(
        schemas,
        [aid, all_aid, total, share],
        [
            RetrieveOperation(id="aid_op", requirement_id="aid", spec_id="spec_" + "a" * 32),
            RetrieveOperation(
                id="all_aid_op", requirement_id="all_aid", spec_id="spec_" + "b" * 32
            ),
            total_op,
            share_op,
        ],
        terminal=["share"],
        decisions=(_WHAT, _POOLED),
        discovered={
            "aid": _east_africa("a", "Aid", "recipient", "usd"),
            "all_aid": _east_africa("b", "AllAid", "recipient", "usd"),
        },
    )


def _with_dropped_keys(outcome: Accepted, **dropped: int) -> Accepted:
    """`outcome` with each named step's record declaring that many dropped keys."""
    return outcome.model_copy(
        update={
            "steps": tuple(
                record.model_copy(update={"dropped_key_count": dropped.get(record.step_id, 0)})
                for record in outcome.steps
            )
        }
    )


@pytest.mark.parametrize(
    ("step_id", "count", "stated", "share"),
    [
        pytest.param("per_head", 0, (), False, id="none"),
        pytest.param("per_head", 1, ("1 recipient entry", "population", "was"), False, id="one"),
        pytest.param(
            "per_head",
            1204,
            ("1,204 recipient entries", "population", "were"),
            False,
            id="several",
        ),
        pytest.param(
            "per_head", 2, ("2 recipient entries", "no all aid figure", "were"), True, id="share"
        ),
        # A step the plan gives no quotient's or share's words for counts
        # plain entries.
        pytest.param("aid_op", 2, ("2 entries", "were"), False, id="no-nouns"),
    ],
)
async def test_a_step_that_left_keys_out_states_how_many_in_the_plans_words(
    schemas: dict[str, ToolSchema],
    step_id: str,
    count: int,
    stated: tuple[str, ...],
    share: bool,
) -> None:
    plan = _aid_per_head(schemas, share=share)
    _surface, outcome = _run(plan, summed={}, role_keys={})

    sentences = _dropped_key_sentences(_with_dropped_keys(outcome, **{step_id: count}), plan=plan)

    assert len(sentences) == bool(count)
    for sentence in sentences:
        assert all(words in sentence for words in stated), sentence


def _sides_read(
    plan: Plan,
    *,
    measure: str | None,
    entities: tuple[str, str] | None,
    right_unmeasured: bool = False,
) -> Plan:
    """`plan` with its right side's dataset measuring `measure` when given, and
    its `combined` step's two sides narrowed to `entities` when given. Under
    `right_unmeasured` the step's second side reads no dataset requirement, so
    it states no measure. The answer notes read the plan's requirements alone,
    so nothing recompiles."""

    def read(requirement: EvidenceRequirement) -> EvidenceRequirement:
        if requirement.id == "right" and measure is not None:
            return requirement.model_copy(update={"measure": measure})
        if requirement.id == "combined" and (entities is not None or right_unmeasured):
            names = (
                ("subtrahend", "minuend") if requirement.kind == "comparison" else ("left", "right")
            )
            updates: list[dict[str, str]] = (
                [{"entity": entity} for entity in entities] if entities else [{}, {}]
            )
            if right_unmeasured:
                updates[1]["input_id"] = "unread"
            return requirement.model_copy(
                update={
                    name: getattr(requirement, name).model_copy(update=update)
                    for name, update in zip(names, updates, strict=True)
                }
            )
        return requirement

    requirements = [read(requirement) for requirement in plan.evidence_requirements]
    return plan.model_copy(update={"evidence_requirements": tuple(requirements)})


_BY_POSITION = [
    "2 entries had no figure on the other side for any year they cover and were left out.",
    "1 entry had no figure on the other side for any year it covers and was left out.",
]


@pytest.mark.parametrize("kind", ["compare", "sum_of"])
@pytest.mark.parametrize(
    ("measure", "entities", "right_unmeasured", "expected"),
    [
        pytest.param(
            None,
            None,
            False,
            [
                "2 entries had no loans figure for the same year as their grants and were "
                "left out.",
                "1 entry had no grants figure for the same year as its loans and was left out.",
            ],
            id="measures-differ",
        ),
        pytest.param(
            "grants",
            ("United States", "United Kingdom"),
            False,
            [
                "2 entries had no United Kingdom grants figure for the same year as their "
                "United States grants and were left out.",
                "1 entry had no United States grants figure for the same year as its "
                "United Kingdom grants and was left out.",
            ],
            id="one-measure-two-entities",
        ),
        pytest.param("grants", None, False, _BY_POSITION, id="sides-alike"),
        # Entities alone would name one side by its entity and measure and the
        # other by its entity, two names that are not parallel.
        pytest.param(
            None,
            ("United States", "United Kingdom"),
            True,
            _BY_POSITION,
            id="one-side-measured-two-entities",
        ),
    ],
)
async def test_a_paired_step_that_left_members_out_states_each_side(
    schemas: dict[str, ToolSchema],
    kind: str,
    measure: str | None,
    entities: tuple[str, str] | None,
    right_unmeasured: bool,
    expected: list[str],
) -> None:
    """A paired `compare` or `sum_of` declares the members it left out on
    each side, grants on the left, and each side gets its own sentence,
    naming the sides by their measures, by their entities when they share a
    measure or neither states one, and by position otherwise. Each side pins its own StatVar, so the sum cannot count a
    value twice."""

    def pinned(spec_char: str, stat_var: str) -> SelectedSource:
        identity = {"shape": {"kind": "stat_var", "id": stat_var}}
        return _single(spec_char, stat_var).model_copy(update={"identity": identity})

    plan = _two_sided(schemas, kind, pinned("a", "Grants"), pinned("b", "Loans"))
    _surface, outcome = _run(plan, summed={}, role_keys={})
    outcome = outcome.model_copy(
        update={
            "steps": tuple(
                record.model_copy(update={"dropped_key_count": 2, "right_dropped_key_count": 1})
                if record.step_id == "combined"
                else record
                for record in outcome.steps
            )
        }
    )
    plan = _sides_read(plan, measure=measure, entities=entities, right_unmeasured=right_unmeasured)

    assert _dropped_key_sentences(outcome, plan=plan) == expected


async def test_a_rank_over_a_quotient_that_left_keys_out_still_says_so(
    schemas: dict[str, ToolSchema],
) -> None:
    """The rank's frame is the answer and the quotient under it lost two of
    its keys: the sentence travels with the family totals and is confined to
    the terminals it sits under."""
    plan = _aid_per_head(schemas, ranked=True)
    surface, outcome = _run(plan, summed={"aid_op": 3}, role_keys={})
    outcome = _with_dropped_keys(outcome, per_head=2)

    notes = answer_notes(surface, outcome, plan=plan)

    assert len(notes) == 2
    assert notes[:-1] == _stat_var_totals(surface, outcome, plan=plan)
    assert "2 recipient entries" in notes[-1]
    assert answer_notes(surface, outcome, plan=plan, terminals=["ranked_op"]) == notes
    assert answer_notes(surface, outcome, plan=plan, terminals=[]) == []


def _with_gaps(
    outcome: Accepted, step_id: str, *gaps: EvidenceIssue, window: Period | None
) -> Accepted:
    """`outcome` with retrieval `step_id`'s evidence holding `gaps` over `window`."""
    return outcome.model_copy(
        update={
            "evidence": tuple(
                record.model_copy(update={"gaps": gaps, "window": window})
                if record.step_id == step_id
                else record
                for record in outcome.evidence
            )
        }
    )


def _finding(code: EvidenceIssueCode, required: str) -> EvidenceIssue:
    return EvidenceIssue(
        code=code,
        severity=Severity.WARNING,
        requirement_id="aid",
        detail="",
        required=required,
    )


@pytest.mark.parametrize(
    ("code", "window", "stated"),
    [
        pytest.param(
            EvidenceIssueCode.ENTITY_NO_SERIES,
            Period(start=2015, end=2024),
            ["Uganda has no data from 2015 to 2024 and was left out."],
            id="span",
        ),
        pytest.param(
            EvidenceIssueCode.ENTITY_NO_SERIES,
            Period(start=2024, end=2024),
            ["Uganda has no data in 2024 and was left out."],
            id="one-year",
        ),
        pytest.param(
            EvidenceIssueCode.ENTITY_NO_SERIES,
            None,
            ["Uganda has no data in the years retrieved and was left out."],
            id="no-window",
        ),
        pytest.param(
            EvidenceIssueCode.ENTITY_MISSING,
            Period(start=2015, end=2024),
            ["Uganda has no data from 2015 to 2024 and was left out."],
            id="stored-entity-missing-warning",
        ),
        pytest.param(EvidenceIssueCode.WINDOW_SHORT, None, [], id="other-gap"),
    ],
)
async def test_an_entity_a_retrieval_left_out_is_named_under_every_answer_it_feeds(
    schemas: dict[str, ToolSchema],
    code: EvidenceIssueCode,
    window: Period | None,
    stated: list[str],
) -> None:
    """The rank over the quotient rests on the aid retrieval, which held no
    series for Uganda: the note names it beside the rank's other notes, and
    is confined to the terminals it sits under."""
    plan = _aid_per_head(schemas, ranked=True)
    surface, outcome = _run(plan, summed={}, role_keys={})
    aid = next(record.step_id for record in outcome.evidence if record.requirement_id == "aid")
    outcome = _with_gaps(outcome, aid, _finding(code, "Uganda"), window=window)

    assert answer_notes(surface, outcome, plan=plan) == stated
    assert answer_notes(surface, outcome, plan=plan, terminals=[]) == []


def _short(
    *names: str | None,
    reach: tuple[int, int] | None = None,
    observations: tuple[int, int] | None = None,
    asked: tuple[int, int] = (2015, 2024),
    stat_var: str = "Aid",
    size: float | None = None,
) -> EvidenceIssue:
    """The `window_short` finding on the `stat_var` series of the entities
    `names` label, `None` for one labelled none, reaching over `reach`, or
    the `coverage_gaps` one counting `observations` across a span. `size` is
    the series' largest absolute value."""
    entities = tuple(
        SeriesEntity(role="recipient", ref=f"country/{name or index}", label=name)
        for index, name in enumerate(names)
    )
    if reach is not None:
        return EvidenceIssue(
            code=EvidenceIssueCode.WINDOW_SHORT,
            severity=Severity.WARNING,
            requirement_id="aid",
            detail="",
            found=Period(start=reach[0], end=reach[1]).model_dump(),
            required=Period(start=asked[0], end=asked[1]).model_dump(),
            stat_var=stat_var,
            entities=entities,
            magnitude=size,
        )
    assert observations is not None
    return EvidenceIssue(
        code=EvidenceIssueCode.COVERAGE_GAPS,
        severity=Severity.WARNING,
        requirement_id="aid",
        detail="",
        found=observations[0],
        required=observations[1],
        stat_var=stat_var,
        entities=entities,
        magnitude=size,
    )


_ASKED = Period(start=2015, end=2024)


def _two_changes(schemas: Mapping[str, ToolSchema], *, measures: tuple[str, str]) -> Plan:
    """The change of two yearly totals over one pair of years, each total read apart and
    the first of them an answer too."""
    requirements: list[EvidenceRequirement] = []
    operations: list[Operation] = []
    recipients = [Entity(name=name, role="recipient") for name in _EAST_AFRICA]
    for name, measure, char in zip(("aid", "all_aid"), measures, "ab", strict=True):
        total: dict[str, Any] = {"reduction": Reduction.SUM, "group_by": (GroupBy.PERIOD,)}
        window: dict[str, Any] = {"window_start": 2015, "window_end": 2024}
        requirements += [
            _dataset(name, recipients, _ASKED, measure=measure),
            AggregateRequirement(
                id=f"{name}_total", decision_ids=["measure"], input_id=name, **total
            ),
            GrowthRequirement(
                id=f"{name}_change", decision_ids=["measure"], input_id=f"{name}_total", **window
            ),
        ]
        operations += [
            RetrieveOperation(id=f"{name}_op", requirement_id=name, spec_id="spec_" + char * 32),
            AggregateOperation(
                id=f"{name}_total", requirement_id=f"{name}_total", input=f"{name}_op", **total
            ),
            GrowthOperation(
                id=f"{name}_change",
                requirement_id=f"{name}_change",
                input=f"{name}_total",
                **window,
            ),
        ]
    return _compiled(
        schemas,
        requirements,
        operations,
        terminal=["aid_total", "aid_change", "all_aid_change"],
        discovered={
            "aid": _east_africa("a", "Aid", "recipient", "usd"),
            "all_aid": _east_africa("b", "AllAid", "recipient", "usd"),
        },
    )


def _stating(
    outcome: Accepted,
    *steps: str,
    role: str = "recipient",
    year: str = "2024",
    named: str | None = None,
    entity: str | None = None,
    entities: OneYearEntities | None = None,
) -> Accepted:
    """`outcome` with each of `steps`, a change `{name}_change` of the total `{name}_total`,
    raising that two members of `role`, neither named, have no figure for `year`, or that
    the one `named` has none, of the change of `entity` or of several `entities`."""
    missing = (
        OneYearMissing(year=year, others=2)
        if named is None
        else OneYearMissing(year=year, members=(OneYearMember(name=named),))
    )

    def warning(step_id: str) -> AnalysisWarning:
        change = OneYearChange(
            frame=_frame(step_id.replace("_change", "_total")),
            window_start="2015",
            window_end="2024",
            entity=entity,
            change="-US$1",
            roles=(
                OneYearRole(
                    role=role,
                    nouns=("recipient", "recipients"),
                    missing=(missing,),
                    set_aside="-US$0.50",
                    entities=entities,
                ),
            ),
            unpublished=False,
        )
        return AnalysisWarning(
            code="one_year_members", severity="warn", message="", changes=(change,)
        )

    return outcome.model_copy(
        update={
            "steps": tuple(
                step.model_copy(update={"warnings": (warning(step.step_id),)})
                if step.step_id in steps
                else step
                for step in outcome.steps
            )
        }
    )


@pytest.mark.parametrize(
    ("measures", "steps", "names"),
    [
        pytest.param(("aid", "debt"), ["aid_change"], [""], id="one-change"),
        pytest.param(
            ("aid", "debt"), ["aid_change", "all_aid_change"], [" in aid", " in debt"], id="two"
        ),
    ],
)
async def test_each_change_of_an_answer_opens_the_notes_under_the_plans_name_for_it(
    schemas: dict[str, ToolSchema], measures: tuple[str, str], steps: list[str], names: list[str]
) -> None:
    plan = _two_changes(schemas, measures=measures)
    surface, outcome = _run(plan, summed={}, role_keys={})
    outcome = _stating(outcome, *steps)

    notes = answer_notes(surface, outcome, plan=plan)

    assert notes == [
        f"headline: The change from 2015 to 2024{name} is -US$1, with every figure counted. "
        "2 recipients have no figure for 2024. With these 2 recipients set aside in both years, "
        "the change is -US$0.50."
        for name in names
    ]
    assert answer_notes(surface, outcome, plan=plan, terminals=[]) == []


_SEVERAL = OneYearEntities(
    count=7,
    at_least=False,
    of=20,
    nouns=("provider", "providers"),
    names=(),
    in_result=False,
    share_of_change="10%",
    share_of_start="1%",
)


@pytest.mark.parametrize(
    ("retrieval", "reach", "stated", "note"),
    [
        pytest.param("aid_op", (2015, 2023), {}, None, id="counted-member"),
        pytest.param("aid_op", (2016, 2024), {"year": "2015"}, None, id="start-year"),
        pytest.param("aid_op", (2015, 2021), {}, "ends in 2021", id="ends-earlier"),
        pytest.param("aid_op", (2016, 2023), {}, "2023", id="lacks-another-year"),
        pytest.param("aid_op", (2016, 2024), {}, "starts in 2016", id="the-other-year"),
        pytest.param("aid_op", (2015, 2023), {"role": "donor"}, "ends in 2023", id="another-role"),
        pytest.param("all_aid_op", (2015, 2023), {}, "ends in 2023", id="another-read"),
        pytest.param("aid_op", (2015, 2023), {"named": "Uganda"}, None, id="named-member"),
        pytest.param(
            "aid_op", (2015, 2023), {"named": "Kenya"}, "ends in 2023", id="another-member"
        ),
        pytest.param(
            "aid_op", (2015, 2023), {"entity": "France"}, "ends in 2023", id="another-change"
        ),
        pytest.param(
            "aid_op",
            (2015, 2023),
            {"named": "Kenya", "entities": _SEVERAL},
            "ends in 2023",
            id="past-the-chief-members",
        ),
    ],
)
async def test_a_note_on_a_series_gives_way_to_the_headline_line_on_its_year(
    schemas: dict[str, ToolSchema],
    retrieval: str,
    reach: tuple[int, int],
    stated: dict[str, Any],
    note: str | None,
) -> None:
    """The total beside its change is an answer frame of its own, which raises no warning."""
    plan = _two_changes(schemas, measures=("aid", "debt"))
    surface, outcome = _run(plan, summed={}, role_keys={})
    outcome = _with_gaps(outcome, retrieval, _short("Uganda", reach=reach), window=_ASKED)

    _, *notes = answer_notes(surface, _stating(outcome, "aid_change", **stated), plan=plan)

    assert len(notes) == (note is not None)
    assert all((note or "") in one for one in notes)


async def test_an_ask_kept_from_an_earlier_run_still_says_who_its_total_leaves_out(
    schemas: dict[str, ToolSchema],
) -> None:
    """Its frames keep who they leave out and which frame each is the change of."""
    plan = _two_changes(schemas, measures=("aid", "debt"))
    without = (LeftOut(name="Kenya", role="recipient"),)
    plan = plan.model_copy(
        update={
            "asks": ("aid without Kenya",),
            "answered": (AskAnswer(ask=0, outputs=("aid_total", "aid_change")),),
            "evidence_requirements": tuple(
                step.model_copy(update={"without": without}) if step.id == "aid_total" else step
                for step in plan.evidence_requirements
            ),
        }
    )
    surface, outcome = _run(plan, summed={}, role_keys={})
    stopped: Any = outcome
    kept = _kept_asks(None, cast("ToolSurface", surface), stopped, plan=plan, revision="rev")
    ctx = node_ctx(state={ASKS_STATE_KEY: list(plan.asks), ORCHESTRATOR_KEPT_ASKS_KEY: kept})
    plan_done = plan_done_node(executor=ScriptedExecutor(), run_ledger=InMemoryRunLedger())

    await plan_done.run(ctx, {"text": "no plan avoids the failure", "final": True})

    total, change = ctx.state[ORCHESTRATOR_FRAMES_KEY].values()
    assert (total["left_out"], change["left_out"]) == ("without Kenya", "without Kenya")
    assert change["change_of"] == frame_id_for(total["ref"])


async def test_the_card_of_a_total_states_the_members_its_change_rests_on(
    schemas: dict[str, ToolSchema],
) -> None:
    plan = _two_changes(schemas, measures=("aid", "debt"))
    _, outcome = _run(plan, summed={}, role_keys={})
    linked: list[dict[str, Any]] = []

    class _Linker:
        def link_evidence(self, **kwargs: Any) -> None:
            linked.append(kwargs)

    assert plan.workflow is not None
    linker: Any = _Linker()
    link_evidence_to_terminal_frames(
        linker, _stating(outcome, "aid_change"), workflow=plan.workflow, plan=plan
    )

    total, change, other = (link["warnings"] for link in linked)
    assert [set(warning) for warning in total] == [{"code", "severity", "message"}]
    assert total == change
    assert "2 recipients have no figure for 2024." in total[0]["message"]
    assert other == []


async def test_a_pooled_share_states_the_year_a_recipients_series_ends(
    schemas: dict[str, ToolSchema],
) -> None:
    """Uganda's series ends in 2021. The pooled share keeps its row, summed
    over the years it holds, so no key is dropped, and the note states where
    its series ends."""
    plan = _pooled_share(schemas)
    surface, outcome = _run(plan, summed={}, role_keys={})
    outcome = _with_gaps(outcome, "aid_op", _short("Uganda", reach=(2015, 2021)), window=_ASKED)

    assert answer_notes(surface, outcome, plan=plan) == ["Uganda's series ends in 2021."]
    assert answer_notes(surface, outcome, plan=plan, terminals=[]) == []


@pytest.mark.parametrize(
    ("gaps", "stated"),
    [
        pytest.param(
            [_short("Uganda", reach=(2018, 2024))],
            ["Uganda's series starts in 2018."],
            id="starts-late",
        ),
        pytest.param(
            [_short("Uganda", reach=(2018, 2018))],
            ["Uganda's series covers only 2018."],
            id="one-year-inside",
        ),
        pytest.param(
            [_short("Uganda", "Germany", reach=(2016, 2021))],
            ["Uganda and Germany's series covers only 2016 to 2021."],
            id="series-of-two-entities",
        ),
        pytest.param(
            [_short("Philippines", reach=(2015, 2021))],
            ["Philippines' series ends in 2021."],
            id="name-ending-in-s",
        ),
        # Series of no size stated are named in the order of their refs.
        pytest.param(
            [_short("Uganda", reach=(2015, 2021)), _short("Kenya", reach=(2015, 2019))],
            ["Kenya's series ends in 2019 and Uganda's series ends in 2021."],
            id="two",
        ),
        pytest.param(
            [
                _short(name, reach=(2015, 2020), size=size)
                for name, size in (("A", 1.0), ("B", 4.0), ("C", None), ("D", 2.0), ("E", 4.0))
            ],
            [
                "B's series ends in 2020, E's series ends in 2020, D's series ends in 2020, "
                "and 2 other series end before 2024."
            ],
            id="the-largest-named-first",
        ),
        pytest.param(
            [_short(name, reach=(2015, 2020)) for name in ("A", "B", "C", "D")],
            [
                "A's series ends in 2020, B's series ends in 2020, C's series ends in 2020, "
                "and D's series ends in 2020."
            ],
            id="a-lone-fourth-is-named-not-counted",
        ),
        pytest.param(
            [_short(name, reach=(2015, 2020)) for name in ("A", "B", "C", "D", "E")],
            [
                "A's series ends in 2020, B's series ends in 2020, C's series ends in 2020, "
                "and 2 other series end before 2024."
            ],
            id="several-counted",
        ),
        pytest.param(
            [
                *(_short(name, reach=(2015, 2020)) for name in ("A", "B", "C", "D")),
                *(_short(name, reach=(2017, 2024)) for name in ("E", "F")),
                _short("G", reach=(2017, 2020)),
            ],
            [
                "A's series ends in 2020, B's series ends in 2020, C's series ends in 2020, "
                "2 other series start after 2015, 1 other series ends before 2024, "
                "and 1 other series starts after 2015 and ends before 2024."
            ],
            id="counted-short-in-different-ways",
        ),
        pytest.param(
            [
                _short(None, reach=(2015, 2020)),
                *(_short(None, reach=(2018, 2024), stat_var=f"Aid{n}") for n in range(2)),
            ],
            ["2 series start after 2015 and 1 series ends before 2024."],
            id="counted-by-how-each-falls-short",
        ),
        pytest.param(
            [_short(None, reach=(2017, 2021), stat_var=f"Aid{n}") for n in range(3)],
            ["3 series start after 2015 and end before 2024."],
            id="counted-short-at-both-ends",
        ),
        pytest.param(
            [_short("Uganda", observations=(8, 10)), _short("Kenya", reach=(2015, 2021))],
            [
                "Kenya's series ends in 2021.",
                "Uganda's series has no data for 2 of its 10 years.",
            ],
            id="missing-years-in-a-note-of-their-own",
        ),
        pytest.param([_short(reach=(2015, 2021))], [], id="a-finding-naming-no-series"),
        pytest.param(
            [_short("Uganda", None, reach=(2015, 2021))],
            ["1 series ends before 2024."],
            id="an-unlabelled-entity-is-counted",
        ),
        pytest.param(
            [
                _short(None, reach=(2015, 2020)),
                *(_short(name, reach=(2015, 2020)) for name in ("A", "B", "C")),
            ],
            [
                "A's series ends in 2020, B's series ends in 2020, C's series ends in 2020, "
                "and 1 other series ends before 2024."
            ],
            id="labelled-series-are-named-before-an-unlabelled-one",
        ),
    ],
)
async def test_a_series_short_of_the_users_window_is_named_up_to_three_a_note(
    schemas: dict[str, ToolSchema], gaps: list[EvidenceIssue], stated: list[str]
) -> None:
    plan = _aid_per_head(schemas, ranked=True)
    _surface, outcome = _run(plan, summed={}, role_keys={})

    assert (
        _short_series_sentences(_with_gaps(outcome, "aid_op", *gaps, window=_ASKED), plan=plan)
        == stated
    )


@pytest.mark.parametrize(
    ("debt", "history", "stated"),
    [
        # `total` reads `debt` over 2015-2024 and `last_five` reads its copy
        # from 2000: both read Kenya's series, which ends in 2021.
        pytest.param(
            [_short("Kenya", reach=(2015, 2021))],
            [_short("Kenya", reach=(2000, 2021))],
            ["Kenya's series ends in 2021."],
            id="one-series-read-twice-is-stated-once",
        ),
        # From 2000 the series starts late, but it covers the 2015-2024 the
        # model wrote.
        pytest.param(
            [],
            [_short("Kenya", reach=(2005, 2024), asked=(2000, 2024))],
            [],
            id="a-whole-history-read-the-series-starts-after",
        ),
        # Missing years in 2000-2024 may lie before 2015.
        pytest.param(
            [],
            [_short("Kenya", observations=(20, 25))],
            [],
            id="missing-years-of-a-whole-history-read",
        ),
        pytest.param(
            [_short("Kenya", observations=(8, 10))],
            [],
            ["Kenya's series has no data for 2 of its 10 years."],
            id="missing-years-inside-the-users-window",
        ),
    ],
)
def test_a_series_is_held_to_the_window_the_model_wrote(
    decision: Callable[..., Decision],
    debt: list[EvidenceIssue],
    history: list[EvidenceIssue],
    stated: list[str],
) -> None:
    plan = stored_split_plan(decision)
    _surface, outcome = _run(plan, summed={}, role_keys={})
    outcome = _with_gaps(outcome, "debt", *debt, window=_ASKED)
    outcome = _with_gaps(
        outcome, "debt_history", *history, window=Period(start=FIRST_YEAR, end=2024)
    )

    assert _short_series_sentences(outcome, plan=plan) == stated


@pytest.mark.parametrize(
    ("newest", "stated"),
    [
        # Uganda's series reaches 2023, the newest year read, and Kenya's
        # stops two years before it.
        pytest.param(2023, ["Kenya's series ends in 2021."], id="open-end-at-the-newest-year"),
        pytest.param(
            2024,
            ["Kenya's series ends in 2021 and Uganda's series ends in 2023."],
            id="open-end-a-year-on",
        ),
    ],
)
def test_a_period_open_to_the_newest_data_ends_at_the_newest_year_read(
    decision: Callable[..., Decision], newest: int, stated: list[str]
) -> None:
    """`debt` states 2015-2024 with `period_end_open`, and both its series
    fall short of 2024. The user asked to the newest year, so only a series
    ending before the newest year its retrieval read is named."""
    plan = stored_split_plan(decision)
    _surface, outcome = _run(plan, summed={}, role_keys={})
    gaps = (_short("Uganda", reach=(2015, 2023)), _short("Kenya", reach=(2015, 2021)))
    outcome = _with_gaps(outcome, "debt", *gaps, window=Period(start=2015, end=newest))

    assert _short_series_sentences(outcome, plan=plan, terminals=["total"]) == stated


def _anchored(outcome: Accepted, year: int) -> Accepted:
    """`outcome` with `last_five` over every series of `debt_history` standing on `year`."""
    anchor = AnchorResult(
        anchor_key="rak_" + "7" * 32,
        period=str(year),
        steps=("last_five",),
        roots=("debt_history",),
        populations=({"spec_id": SPEC_DEBT_HISTORY, "bindings": {}},),
    )
    return outcome.model_copy(update={"anchors": (anchor,)})


@pytest.mark.parametrize(
    ("anchor", "stated"),
    [
        # Seven of ten series end in 2023, so the anchor is 2023, and
        # `last_five` covers 2018-2023 on every one of them.
        pytest.param(2023, [], id="the-series-the-anchor-stands-on"),
        pytest.param(
            None,
            [
                "A's series ends in 2023, B's series ends in 2023, C's series ends in 2023, "
                "and 4 other series end before 2024."
            ],
            id="no-anchor-reads-the-newest-year-held",
        ),
    ],
)
def test_an_open_period_under_rolling_steps_ends_at_their_anchor(
    decision: Callable[..., Decision], anchor: int | None, stated: list[str]
) -> None:
    plan = stored_split_plan(decision)
    _surface, outcome = _run(plan, summed={}, role_keys={})
    gaps = [_short(name, reach=(FIRST_YEAR, 2023)) for name in "ABCDEFG"]
    outcome = _with_gaps(outcome, "debt_history", *gaps, window=Period(start=FIRST_YEAR, end=2024))
    if anchor is not None:
        outcome = _anchored(outcome, anchor)

    assert _short_series_sentences(outcome, plan=plan, terminals=["last_five"]) == stated


def test_an_anchor_after_the_stated_end_holds_a_series_to_it(
    decision: Callable[..., Decision],
) -> None:
    """Most series reach 2025, past the 2024 `debt` states, so `last_five`
    ends in 2025, and Kenya's series, ending in 2024, falls short of it."""
    plan = stored_split_plan(decision)
    _surface, outcome = _run(plan, summed={}, role_keys={})
    gap = _short("Kenya", reach=(FIRST_YEAR, 2024), asked=(2015, 2025))
    outcome = _with_gaps(outcome, "debt_history", gap, window=Period(start=FIRST_YEAR, end=2025))
    outcome = _anchored(outcome, 2025)

    assert _short_series_sentences(outcome, plan=plan, terminals=["last_five"]) == [
        "Kenya's series ends in 2024."
    ]


@pytest.mark.parametrize(
    ("left", "right", "stated", "right_source"),
    [
        pytest.param(
            [_short("Kenya", reach=(2015, 2022))],
            [_short("Kenya", reach=(2015, 2019))],
            ["Kenya's series for grants ends in 2022 and Kenya's series for loans ends in 2019."],
            "b",
            id="one-entity-in-two-datasets",
        ),
        # The model wrote two requirements over one source, as a share's
        # numerator and its total can be: each series is stated once.
        pytest.param(
            [_short("Kenya", reach=(2015, 2022))],
            [_short("Kenya", reach=(2015, 2022))],
            ["Kenya's series ends in 2022."],
            "a",
            id="one-source-under-two-requirements",
        ),
        # A family read `StatVarReading.SEPARATE` holds a series per StatVar
        # for Kenya; one name cannot tell them apart, so they are counted as
        # Kenya's indicators, the noun the plan counts the family in.
        pytest.param(
            [
                _short("Kenya", reach=(2015, 2022), stat_var="Grants"),
                _short("Kenya", reach=(2015, 2019), stat_var="Loans"),
            ],
            [],
            ["2 of Kenya's indicators end before 2024."],
            "b",
            id="one-entity-in-each-statvar-of-a-separate-family",
        ),
    ],
)
async def test_each_series_of_one_entity_is_stated(
    schemas: dict[str, ToolSchema],
    left: list[EvidenceIssue],
    right: list[EvidenceIssue],
    stated: list[str],
    right_source: str,
) -> None:
    plan = _two_sided(schemas, "join", _family("a", "Grants"), _family(right_source, "Loans"))
    _surface, outcome = _run(plan, summed={}, role_keys={})
    outcome = _with_gaps(outcome, "left_op", *left, window=_ASKED)
    outcome = _with_gaps(outcome, "right_op", *right, window=_ASKED)

    assert _short_series_sentences(outcome, plan=plan) == stated


async def test_a_closed_period_holds_a_series_to_its_stated_end(
    schemas: dict[str, ToolSchema],
) -> None:
    """`aid` states 2015-2024 closed: a series reaching 2023, the newest
    year its retrieval read, still ends before the year asked."""
    plan = _aid_per_head(schemas)
    _surface, outcome = _run(plan, summed={}, role_keys={})
    outcome = _with_gaps(
        outcome,
        "aid_op",
        _short("Uganda", reach=(2015, 2023)),
        window=Period(start=2015, end=2023),
    )

    assert _short_series_sentences(outcome, plan=plan) == ["Uganda's series ends in 2023."]


async def test_a_rank_states_the_period_note_of_the_retrieval_under_it(
    schemas: dict[str, ToolSchema],
) -> None:
    """The rank's frame is an analysis output with no manifest of its own.
    The note comes from the manifest of each retrieval that feeds it, once
    per distinct sentence, and is confined to the terminals it sits under.
    The captured manifest states no noun for its dimensions, so the note
    counts members."""
    plan = _aid_per_head(schemas, ranked=True)
    surface, outcome = _run(plan, summed={}, role_keys={})
    coverage = json.loads(
        (
            Path(__file__).parents[1] / "fixtures" / "studio" / "mint_manifest_recent_years.json"
        ).read_text()
    )["coverage"]
    assert answer_notes(surface, outcome, plan=plan) == []
    for manifest in surface.manifests.values():
        manifest["coverage"] = coverage

    notes = answer_notes(surface, outcome, plan=plan)

    assert len(surface.manifests) == 2
    assert notes == [period_note(coverage)]
    assert all(stated in notes[0] for stated in ("2024", "8 members", "2025", "2 members"))
    assert answer_notes(surface, outcome, plan=plan, terminals=["ranked_op"]) == notes
    assert answer_notes(surface, outcome, plan=plan, terminals=[]) == []


_CRS_PARTIAL_2024 = {
    "kind": "partial",
    "source": "dfo/crs",
    "source_name": "OECD CRS",
    "start_year": 2024,
    "end_year": 2024,
    "reported_share": {"basis": "value", "share": 0.001, "against": 2023},
}


async def test_a_served_partial_year_is_noted_once_in_place_of_the_series_ending_before_it(
    schemas: dict[str, ToolSchema],
) -> None:
    """`aid` reads 2015-2024 and its retrieval holds 2024 partly reported.
    Uganda's series ends in 2023, the year before, which the partial note
    explains. Kenya's ends in 2021, which it does not. Rwanda's runs 2018 to
    2023, so its end is explained and its late start is not."""
    plan = _aid_per_head(schemas, ranked=True)
    surface, outcome = _run(plan, summed={}, role_keys={})
    for manifest in surface.manifests.values():
        manifest["coverage"]["held_back"] = [{**_CRS_PARTIAL_2024, "served": True}]
        manifest["incomplete_after"] = [
            {
                "provenance": "dfo/crs",
                "stat_vars": ["dcid:Aid"],
                "source": "dfo/crs",
                "status": "partial",
                "partial_period": "2024",
                "reported_share": {"basis": "value", "share": 0.001, "against": 2023},
            }
        ]
    outcome = _with_gaps(
        outcome,
        "aid_op",
        _short("Uganda", reach=(2015, 2023)),
        _short("Kenya", reach=(2015, 2021)),
        _short("Rwanda", reach=(2018, 2023)),
        window=_ASKED,
    )

    assert answer_notes(surface, outcome, plan=plan) == [
        "Kenya's series ends in 2021 and Rwanda's series starts in 2018.",
        "held: 2024 partial, 0.1% of 2023 value reported, served",
    ]


async def test_a_partial_run_one_retrieval_drew_and_another_left_out_is_noted_once_as_drawn(
    schemas: dict[str, ToolSchema],
) -> None:
    """One retrieval reads 2024 and is served the partly reported year. The
    other reads to 2023 and reaches it left out. The answer notes state the
    run once, as drawn, as the card does."""
    plan = _aid_per_head(schemas, ranked=True)
    surface, outcome = _run(plan, summed={}, role_keys={})
    drew, left_out = surface.manifests.values()
    drew["coverage"]["held_back"] = [{**_CRS_PARTIAL_2024, "served": True}]
    left_out["coverage"]["window"] = {"kind": "range", "start_year": 2015, "end_year": 2023}
    left_out["coverage"]["held_back"] = [_CRS_PARTIAL_2024]

    assert answer_notes(surface, outcome, plan=plan) == [
        "held: 2024 partial, 0.1% of 2023 value reported, served"
    ]


async def test_an_ask_about_the_future_over_no_projections_hands_the_model_no_note(
    schemas: dict[str, ToolSchema],
) -> None:
    """A plan carrying a projection ask, which may be an earlier turn's, over
    manifests stating no projected run hands the model no "no projections"
    note. The reply's closing line says it, on a turn whose own words asked."""
    plan = _aid_per_head(schemas, ranked=True)
    surface, outcome = _run(plan, summed={}, role_keys={})
    for manifest in surface.manifests.values():
        manifest["definition"]["identity"]["requested_window"] = {
            "kind": "range",
            "start_year": 2010,
            "end_year": 2015,
        }
    asked = plan.model_copy(update={"projection_asked": True})

    assert answer_notes(surface, outcome, plan=asked) == []


async def test_held_back_projections_are_noted_and_an_ask_over_them_says_no_more(
    schemas: dict[str, ToolSchema],
) -> None:
    plan = _aid_per_head(schemas, ranked=True)
    surface, outcome = _run(plan, summed={}, role_keys={})
    asked = plan.model_copy(update={"projection_asked": True})
    for manifest in surface.manifests.values():
        manifest["coverage"]["held_back"] = [
            {
                "kind": "projected",
                "source": "dfo/ids",
                "source_name": "World Bank IDS",
                "start_year": 2026,
                "end_year": 2030,
            }
        ]

    stated = ["held: 2026-2030 projected (World Bank IDS), left out"]
    assert answer_notes(surface, outcome, plan=plan) == stated
    assert answer_notes(surface, outcome, plan=asked) == stated
    assert answer_notes(surface, outcome, plan=asked, terminals=[]) == []


def _step(step_id: str, tool: str, *, frame_bindings: dict[str, str] | None = None) -> WorkflowStep:
    return WorkflowStep(
        id=step_id,
        operation_id=step_id,
        tool=ToolId(server="data-mcp" if tool == "get_data" else "analysis-mcp", name=tool),
        bindings={
            name: {"from_step": source, "output": "frame_ref"}
            for name, source in (frame_bindings or {}).items()
        },
        input_schema_hash="sha256:" + "0" * 64,
    )


def test_a_join_sum_or_compare_carries_both_sides() -> None:
    """A compare writes a StatVar of its own, so a frame over it carries that
    one StatVar in place of the retrievals under its sides."""
    steps = {
        step.id: step
        for step in (
            _step("left", "get_data"),
            _step("right", "get_data"),
            _step(
                "joined", "join", frame_bindings={"frame_ref": "left", "right_frame_ref": "right"}
            ),
            _step(
                "compared",
                "compare",
                frame_bindings={"frame_ref": "left", "right_frame_ref": "right"},
            ),
            _step("yearly", "aggregate", frame_bindings={"frame_ref": "compared"}),
            _step(
                "summed", "sum_of", frame_bindings={"frame_ref": "left", "right_frame_ref": "right"}
            ),
        )
    }

    def carried(step_id: str) -> frozenset[str]:
        return _carried_retrievals(
            step_id, steps_by_id=steps, retrieval_step_ids=frozenset({"left", "right"})
        )

    assert carried("joined") == {"left", "right"}
    assert carried("summed") == {"left", "right"}
    assert carried("compared") == {"left", "right"}
    assert carried("yearly") == {"left", "right"}
    assert carried("right") == {"right"}
    assert _carried_parts(
        "yearly",
        steps_by_id=steps,
        retrieval_step_ids=frozenset({"left", "right"}),
        records={},
        memo={},
    ) == ({}, frozenset({"compared"}))


def test_a_quotient_and_a_share_carry_both_sides() -> None:
    """A quotient and a share name their denominator's frame under
    `denominator_frame_ref` and carry its StatVars."""
    two_frames = {"frame_ref": "left", "denominator_frame_ref": "right"}
    steps = {
        step.id: step
        for step in (
            _step("left", "get_data"),
            _step("right", "get_data"),
            _step("divided", "quotient_of", frame_bindings=two_frames),
            _step("one_frame", "quotient_of", frame_bindings={"frame_ref": "left"}),
            _step("yearly", "aggregate", frame_bindings={"frame_ref": "divided"}),
            _step("shared", "share_of", frame_bindings=two_frames),
        )
    }

    def carried(step_id: str) -> frozenset[str]:
        return _carried_retrievals(
            step_id, steps_by_id=steps, retrieval_step_ids=frozenset({"left", "right"})
        )

    assert carried("divided") == {"left", "right"}
    assert carried("yearly") == {"left", "right"}
    assert carried("one_frame") == {"left"}
    assert carried("shared") == {"left", "right"}


_ODA_FAMILY = tuple(f"ODA_{index}" for index in range(12))


@pytest.mark.parametrize(
    ("left", "right", "terminal", "counted"),
    [
        # A twelve-member family summed by its retrieval, plus a singleton.
        ((_ODA_FAMILY, 12), (("Imputed_ODA",), None), "summed", 13),
        # A verb over the sum, and a compare whose left side is the sum.
        ((_ODA_FAMILY, 12), (("Imputed_ODA",), None), "yearly", 13),
        ((_ODA_FAMILY, 12), (("Imputed_ODA",), None), "compared", 13),
        # A sum of two slices of the family's one frame.
        ((_ODA_FAMILY, 12), (("Imputed_ODA",), None), "one_frame", 12),
        # One StatVar retrieved for two places and summed.
        ((("ODA",), None), (("ODA",), None), "summed", 1),
        ((("ODA",), None), (("ODA",), None), "yearly", 1),
        # A quotient of the family over a singleton, a verb over it, and a
        # quotient of two slices of the family's one frame.
        ((_ODA_FAMILY, 12), (("Population",), None), "divided", 13),
        ((_ODA_FAMILY, 12), (("Population",), None), "divided_yearly", 13),
        ((_ODA_FAMILY, 12), (("Population",), None), "one_frame_divided", 12),
        # A share of the family in a singleton.
        ((_ODA_FAMILY, 12), (("GDP",), None), "shared", 13),
    ],
)
def test_a_card_over_a_sum_counts_the_distinct_stat_vars_under_both_sides(
    left: tuple[tuple[str, ...], int | None],
    right: tuple[tuple[str, ...], int | None],
    terminal: str,
    counted: int,
) -> None:
    """A sum or a quotient declares one StatVar of its own; the card counts
    the distinct StatVars under its two sides, read from each retrieval's
    trace."""
    workflow_steps = (
        _step("left", "get_data"),
        _step("right", "get_data"),
        _step("summed", "sum_of", frame_bindings={"frame_ref": "left", "right_frame_ref": "right"}),
        _step("yearly", "aggregate", frame_bindings={"frame_ref": "summed"}),
        _step(
            "compared",
            "compare",
            frame_bindings={"frame_ref": "summed", "right_frame_ref": "right"},
        ),
        _step("one_frame", "sum_of", frame_bindings={"frame_ref": "left"}),
        _step(
            "divided",
            "quotient_of",
            frame_bindings={"frame_ref": "left", "denominator_frame_ref": "right"},
        ),
        _step("divided_yearly", "aggregate", frame_bindings={"frame_ref": "divided"}),
        _step("one_frame_divided", "quotient_of", frame_bindings={"frame_ref": "left"}),
        _step(
            "shared",
            "share_of",
            frame_bindings={"frame_ref": "left", "denominator_frame_ref": "right"},
        ),
    )

    assert _linked_count(workflow_steps, left=left, right=right, terminal=terminal) == counted


# The version dfo-apis renders for an implied sum of the left retrieval's StatVars, which
# an analysis answer's `stat_vars_summed` names in place of the version the call read
# (dfo-apis' local-stack smoke script, `check_summed`).
_LEFT_SUMMED = SummedRead(spec_id="spec_" + "a" * 32, content_version="cv_" + "5" * 32, count=2)
# A rolling call's anchor root of the left retrieval's dataset, read under another selection.
_ANCHOR_SUMMED = _LEFT_SUMMED.model_copy(update={"content_version": "cv_" + "6" * 32, "count": 12})


@pytest.mark.parametrize(
    ("terminal", "declared", "counted"),
    [
        # The aggregate that summed the retrieval, and a filter over it.
        ("added", 1, 2),
        ("added_later", 1, 2),
        # The aggregate's call also read an anchor root of the dataset summed over
        # twelve. The reads disagree, so neither is matched.
        ("anchored", 1, 1),
        # The sum beside the right retrieval's one StatVar.
        ("added_beside", 2, 3),
        # The sum joined to the retrieval kept unsummed by a filter, which dfo-apis
        # reads without summing: the frame carries A and B as retrieved beside the
        # sum's ref, so the retrieval counts as retrieved.
        ("added_and_kept", 3, 3),
        # A join of a compare over the sum with the retrieval itself. dfo-apis sums
        # the retrieval under the join too, so the frame carries the compare's ref
        # and the sum's, and declares 2. The join's read of the retrieval cannot be
        # told from the one under the compare, so it is left unmatched by design.
        # The parts then cannot be named, and the count keeps the two refs the
        # frame declares, short of A, B and X.
        ("rejoined", 2, 2),
    ],
)
def test_a_card_counts_a_retrieval_an_analysis_call_summed_where_its_sum_reaches(
    terminal: str, declared: int, counted: int
) -> None:
    """The left retrieval holds StatVars A and B unsummed, and the aggregate
    over it reads it summed into one series. Each call over the retrieval or
    over a frame computed from it states that read in dfo-apis' form, naming
    the version rendered for the sum (`stat_vars_summed`). The card counts the
    retrieval as the two StatVars the sum added only where the frame carries
    the sum alone."""
    workflow_steps = (
        _step("left", "get_data"),
        _step("right", "get_data"),
        _step("added", "aggregate", frame_bindings={"frame_ref": "left"}),
        _step("added_later", "filter", frame_bindings={"frame_ref": "added"}),
        _step("anchored", "growth", frame_bindings={"frame_ref": "left"}),
        _step(
            "added_beside",
            "join",
            frame_bindings={"frame_ref": "added", "right_frame_ref": "right"},
        ),
        _step(
            "compared", "compare", frame_bindings={"frame_ref": "added", "right_frame_ref": "right"}
        ),
        _step(
            "rejoined", "join", frame_bindings={"frame_ref": "compared", "right_frame_ref": "left"}
        ),
        _step("kept", "filter", frame_bindings={"frame_ref": "left"}),
        _step(
            "added_and_kept",
            "join",
            frame_bindings={"frame_ref": "added", "right_frame_ref": "kept"},
        ),
    )

    assert (
        _linked_count(
            workflow_steps,
            left=(("A", "B"), None),
            right=(("X",), None),
            terminal=terminal,
            declared=declared,
            # Every call that reads the retrieval under a step other than a filter
            # reads it summed, itself or through the derived input it computes again.
            reads={
                step.id: (_LEFT_SUMMED, _ANCHOR_SUMMED)
                if step.id == "anchored"
                else (_LEFT_SUMMED,)
                for step in workflow_steps[2:]
                if step.id != "kept"
            },
        )
        == counted
    )


def _linked_count(
    workflow_steps: Sequence[WorkflowStep],
    *,
    left: tuple[tuple[str, ...], int | None],
    right: tuple[tuple[str, ...], int | None],
    terminal: str,
    declared: int = 1,
    reads: Mapping[str, tuple[SummedRead, ...]] | None = None,
) -> int | None:
    """The StatVars the card over `terminal` counts once its frame is linked.
    The retrievals `left` and `right` each list their StatVars and the count
    they summed, every step's frame declares one StatVar but `terminal`'s,
    which declares `declared`, and each step in `reads` states the roots its
    call read summed."""
    sources = {
        step_id: SelectedSource(
            spec_id="spec_" + spec_char * 32,
            sentence="Aid to Kenya",
            has_data=True,
            served_count=len(stat_vars),
        )
        for step_id, spec_char, (stat_vars, _) in (("left", "a", left), ("right", "b", right))
    }
    frames = {
        **{step_id: _retrieved(source.spec_id, step_id) for step_id, source in sources.items()},
        **{step.id: _frame(step.id) for step in workflow_steps[2:]},
    }
    store = ProvenanceStore()
    for step_id, (stat_vars, summed) in (("left", left), ("right", right)):
        store.put(
            conversation=current_conversation_id.get(),
            spec_id=frames[step_id].spec_id,
            content_version=frames[step_id].content_version,
            manifest={
                "trace": {
                    "resolved_stat_vars": [
                        {"ref": ref, "observation_count": 5} for ref in stat_vars
                    ]
                },
                "summed_stat_var_count": summed,
            },
        )
    outcome = Accepted(
        revision="r",
        evidence=tuple(
            EvidenceRecord(
                requirement_id=step_id,
                step_id=step_id,
                frame_ref=frames[step_id],
                spec_id=frames[step_id].spec_id,
                stat_vars=(),
                window=None,
                gaps=(),
                citation="c",
            )
            for step_id in sources
        ),
        steps=tuple(
            StepRecord(
                step_id=step.id,
                tool=step.tool,
                attempts=1,
                frame_ref=frames[step.id],
                digest="d",
                stat_var_count=declared if step.id == terminal else 1,
                stat_vars_summed=(reads or {}).get(step.id, ()),
            )
            for step in workflow_steps
        ),
        results={terminal: frames[terminal]},
    )
    workflow = Workflow(
        steps=list(workflow_steps),
        sources=list(sources.values()),
        evidence_bindings=[
            EvidenceBinding(requirement_id=step_id, step_id=step_id, spec_id=source.spec_id)
            for step_id, source in sources.items()
        ],
        terminal_steps=[terminal],
    )

    link_evidence_to_terminal_frames(
        RecordingSurface(cast("ToolSurface", None), provenance=store), outcome, workflow=workflow
    )

    return store.stat_var_count(
        conversation=current_conversation_id.get(),
        spec_id=frames[terminal].spec_id,
        content_version=frames[terminal].content_version,
    )


def test_a_retrieval_s_source_is_the_one_at_its_binding_s_position() -> None:
    """Two retrievals of one spec, read differently: each step's source is
    its own, and a workflow listing one source for both names it by spec."""
    family = _family("a", "Grants")
    steps = [_step("one", "get_data"), _step("two", "get_data")]
    bindings = [
        EvidenceBinding(requirement_id="one", step_id="one", spec_id=family.spec_id),
        EvidenceBinding(requirement_id="two", step_id="two", spec_id=family.spec_id),
    ]
    summed = family.model_copy(update={"stat_var_reading": StatVarReading.SUM})
    separate = family.model_copy(update={"stat_var_reading": StatVarReading.SEPARATE})

    paired = Workflow(
        steps=steps, sources=[summed, separate], evidence_bindings=bindings, terminal_steps=["one"]
    )
    shared = Workflow(
        steps=steps, sources=[summed], evidence_bindings=bindings, terminal_steps=["one"]
    )

    assert paired.source_of("one") is summed
    assert paired.source_of("two") is separate
    assert shared.source_of("two") is summed
    assert paired.source_of("absent") is None
