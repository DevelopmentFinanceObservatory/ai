"""Tests for `harness.pipeline.translation.mechanical` -- the discover-then-compile loop as code.

`build_translation` is exercised first, on its own: the claim under test is
that it is a pure, deterministic function of a plan's own requirements (plus
the sources discovery found), never a fresh choice. `run_translate` is then
driven end to end through `harness.agents.planner.translate.core.build_translator_core`, against
an `ParentSurface` combining the shared canned `data_server` (data-mcp's
`search`/`describe`, so `discover_source` answers stay under this suite's
control) with the real `get_data` tool object (`data_mcp.server`, added onto
the same server so its capability schema matches production and
`propose_operations` compiles for real) and the real `analysis_mcp` app
(every verb's own real capability schema). Nothing here calls `get_data`:
`harness.agents.planner.translate.tool`'s module docstring states translation retrieves no
observations, so only its schema, never its implementation, has to be real.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Callable
from typing import Any, cast

import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.mcp.search_gap import UNREAD_IN_FULL, Gap
from data_mcp.server import mcp as real_data_mcp
from data_mcp.upstream import resolution
from data_mcp.upstream.errors import UpstreamError
from fastmcp import FastMCP
from harness.agents.host.surface import child_executor
from harness.agents.planner.entry_ends import not_ready
from harness.agents.planner.prompt.refusals import no_series_words, translation_problems
from harness.agents.planner.translate.core import build_translator_core
from harness.agents.planner.translate.tool import build_translate
from harness.cards.plan_card.sentence_tables import refusal_sentence
from harness.pipeline.results import ProblemCode
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolSurfaceUnavailableError
from harness.pipeline.translation import mechanical
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.pipeline.translation.discovery.discover_source import (
    DISCOVERY_CALL_BUDGET_PER_REQUIREMENT,
)
from harness.pipeline.translation.discovery.log import DiscoveryRecord, load_log, save_log
from harness.pipeline.translation.mechanical import (
    _BUILDERS,
    TranslatorCore,
    _operation_for,
    _unsupported_requirement,
    build_translation,
    run_translate,
)
from harness.pipeline.translation.referral import (
    Referral,
    ReferralKind,
    clear_referral,
    load_referral,
    save_referral,
)
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import Decision, DecisionFixes, PlanStatus
from harness.plan.model.plan import Plan, plan_revision
from harness.plan.model.proof import mismatches
from harness.plan.model.requirements import (
    AggregateRequirement,
    AskAnswer,
    DatasetRequirement,
    Entity,
    GrowthRequirement,
    JoinRequirement,
    RankRequirement,
    RequirementSide,
    SumOfRequirement,
)
from harness.plan.search.envelope import DiscoveryStatus
from harness.plan.state.held_plan import load_plan, save_plan
from harness.plan.state.plan_slots import PIN_SOURCES_SLOT, PinSource

# The key set and the walker that hold the model-facing boundary, shared
# with the module that established it on the discovery and refusal paths.
from harness.plan.terms.operations import (
    FilterOperation,
    JoinOperation,
    QuotientOfOperation,
    RankOperation,
    ShareOfOperation,
    Side,
    Translation,
)
from harness.plan.terms.records import (
    DenominatorScope,
    EntityIn,
    RankAmong,
    RankDirection,
    Reduction,
    RelativePeriod,
    RollingWindow,
)
from harness.plan.terms.workflow import SelectedSource

from ...support.pipeline.tool_result_keys import ENVELOPE_KEYS, flat_keys
from ...support.pipeline.unreachable_surface import unreachable_surface
from ...support.plan.requirement_builders import (
    aggregate_of,
    filter_of,
    growth_of,
    quotient_of,
    share_of,
)
from .conftest import DEFINITION, FakeCall, held_block

RequirementFactory = Callable[..., DatasetRequirement]
DerivedRequirementFactory = Callable[..., AggregateRequirement]

DraftFactory = Callable[..., Plan]
DecisionFactory = Callable[..., Decision]
PinningDecisionFactory = Callable[..., Decision]
ContextHolding = Callable[[Plan], Any]
SourceFactory = Callable[..., SelectedSource]

SPEC_KENYA = "spec_" + "a" * 32
SPEC_OTHER = "spec_" + "b" * 32
SPEC_THIRD = "spec_" + "c" * 32


@pytest.fixture
async def combined_surface(data_server: FastMCP) -> ParentSurface:
    """The canned `data_server` (search, describe) plus the real `get_data` and
    `resolve_definition` tool objects.

    `discover_source` answers from `data_server`'s canned `search`, and reads
    a pin's copy over a plan's period through the real `resolve_definition`,
    over the Search API a test installs (`search_api`);
    `propose_operations` needs `get_data`'s and every analysis-mcp verb's
    real capability schema to compile, or every attempt reports
    `capability_schema_drift` against a stand-in schema no real deploy would
    ever serve.
    """
    data_server.local_provider.remove_tool("get_data")
    data_server.add_tool(await real_data_mcp.get_tool("get_data"))
    data_server.add_tool(await real_data_mcp.get_tool("resolve_definition"))
    return ParentSurface(servers=(data_server, analysis_mcp), executor=child_executor)


@pytest.fixture
def core(combined_surface: ParentSurface) -> TranslatorCore:
    return build_translator_core(surface=combined_surface)


# --- build_translation: a pure function of the plan, never a fresh choice ---


def test_build_translation_matches_a_retrieve_and_aggregate_pair(draft: DraftFactory) -> None:
    plan = draft()

    translation = build_translation(plan, {"annual_debt_service": SPEC_KENYA})

    assert translation.model_dump(mode="json") == {
        "operations": [
            {
                "kind": "retrieve",
                "id": "annual_debt_service",
                "requirement_id": "annual_debt_service",
                "spec_id": SPEC_KENYA,
            },
            {
                "kind": "aggregate",
                "id": "annual_totals",
                "requirement_id": "annual_totals",
                "input": "annual_debt_service",
                "reduction": "sum",
                "group_by": ["period"],
            },
        ],
        "terminal": ["annual_totals"],
    }


@pytest.mark.parametrize(
    "requirement,expected",
    [
        pytest.param(
            RankRequirement(
                id="rank_by_debt",
                decision_ids=["measure"],
                input_id="annual_debt_service",
                direction=RankDirection.HIGHEST_FIRST,
                among=RankAmong.NAMED,
                axis="debtor",
            ),
            RankOperation(
                id="rank_by_debt",
                requirement_id="rank_by_debt",
                input="annual_debt_service",
                direction=RankDirection.HIGHEST_FIRST,
                among=RankAmong.NAMED,
                axis="debtor",
            ),
            id="rank",
        ),
        pytest.param(
            RankRequirement(
                id="top_three",
                decision_ids=["measure"],
                input_id="annual_debt_service",
                direction=RankDirection.LOWEST_FIRST,
                among=RankAmong.POPULATION,
                axis="debtor",
                per_period=True,
                limit=3,
            ),
            RankOperation(
                id="top_three",
                requirement_id="top_three",
                input="annual_debt_service",
                direction=RankDirection.LOWEST_FIRST,
                among=RankAmong.POPULATION,
                axis="debtor",
                per_period=True,
                limit=3,
            ),
            id="rank_with_limit",
        ),
        pytest.param(
            share_of(
                "share",
                RequirementSide(input_id="a", entity="Kenya"),
                "b",
                axis="debtor",
                denominator_scope=DenominatorScope.PER_AXIS,
            ),
            ShareOfOperation(
                id="share",
                requirement_id="share",
                numerator=Side(input="a", entity="Kenya"),
                denominator=Side(input="b"),
                axis="debtor",
                denominator_scope=DenominatorScope.PER_AXIS,
            ),
            id="share_of",
        ),
        pytest.param(
            quotient_of(
                "per_head",
                RequirementSide(input_id="a", entity="Kenya"),
                RequirementSide(input_id="b", entity="Uganda"),
                axis="recipient",
                denominator_axis="country",
            ),
            QuotientOfOperation(
                id="per_head",
                requirement_id="per_head",
                numerator=Side(input="a", entity="Kenya"),
                denominator=Side(input="b", entity="Uganda"),
                axis="recipient",
                denominator_axis="country",
            ),
            id="quotient_of",
        ),
        pytest.param(
            JoinRequirement(id="joined", decision_ids=["measure"], left_id="a", right_id="b"),
            JoinOperation(id="joined", requirement_id="joined", left="a", right="b"),
            id="join",
        ),
        pytest.param(
            filter_of("filtered", "a", EntityIn(names=("Kenya",))),
            FilterOperation(
                id="filtered",
                requirement_id="filtered",
                input="a",
                predicates=(EntityIn(names=("Kenya",)),),
            ),
            id="filter",
        ),
    ],
)
def test_operation_for_copies_every_derived_kind_verbatim(
    requirement: object, expected: object
) -> None:
    """Every derived requirement kind builds the one operation `harness.plan.model.proof.mismatches`
    would accept for it, with no field a plan did not already state."""
    built = _operation_for(requirement, {})  # type: ignore[arg-type]

    assert built == expected


# "The last five years": both bounds follow the newest period.
_LAST_FIVE = RollingWindow(
    window_start=RelativePeriod(offset=-5), window_end=RelativePeriod(offset=0)
)
# "Since 2019": the start is fixed and the end follows the newest period.
_SINCE = RollingWindow(window_end=RelativePeriod(offset=0))


def _rolling_growth(rolling: RollingWindow) -> GrowthRequirement:
    return growth_of("growth", "a", 2019, 2024, rolling=rolling)


def _rolling_rank(rolling: RollingWindow) -> RankRequirement:
    return RankRequirement(
        id="ranked",
        decision_ids=["measure"],
        input_id="a",
        direction=RankDirection.HIGHEST_FIRST,
        among=RankAmong.POPULATION,
        reduction=Reduction.SUM,
        window_start=2019,
        window_end=2024,
        rolling=rolling,
    )


@pytest.mark.parametrize(
    "requirement",
    [
        pytest.param(_rolling_growth(_LAST_FIVE), id="growth-last-five"),
        pytest.param(_rolling_growth(_SINCE), id="growth-since"),
        pytest.param(_rolling_rank(_LAST_FIVE), id="rank-last-five"),
        pytest.param(_rolling_rank(_SINCE), id="rank-since"),
    ],
)
def test_operation_for_carries_a_rolling_window_the_proof_accepts(requirement: object) -> None:
    """A growth or rank that follows the newest data ("since 2019", "the last five
    years") builds an operation with the same `rolling`, so `harness.plan.model.proof.mismatches`
    finds nothing to refuse."""
    built = _operation_for(requirement, {})  # type: ignore[arg-type]

    assert built.rolling == requirement.rolling  # type: ignore[union-attr]
    assert mismatches(requirement, built, {"a": "a"}) == []  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("answered", "terminal"),
    [((), ("growth_a",)), (("totals_a",), ("totals_a", "growth_a"))],
    ids=["leaf", "answered-intermediate"],
)
def test_build_translation_covers_a_two_level_derived_chain(
    requirement: RequirementFactory,
    decision: DecisionFactory,
    answered: tuple[str, ...],
    terminal: tuple[str, ...],
) -> None:
    """`growth_a` reads `totals_a`'s own output, not the dataset directly --
    the chain shape the prototype never exercised. Both operations still
    build from their own requirement's fields alone, whichever requirement
    they read."""
    dataset = requirement(id="dataset_a")
    totals = aggregate_of("totals_a", "dataset_a", "period", reduction="sum")
    growth = growth_of("growth_a", "totals_a", 2016, 2020)
    plan = Plan(
        question="Kenya's debt service growth",
        decisions=[decision()],
        evidence_requirements=[dataset, totals, growth],
        asks=["Kenya's debt service and its growth"],
        answered=[AskAnswer(ask=0, outputs=("growth_a", *answered))],
    )

    translation = build_translation(plan, {"dataset_a": SPEC_KENYA})

    ids = {op.id: op for op in translation.operations}
    assert ids["growth_a"].input == "totals_a"  # reads the aggregate's own operation id
    assert ids["totals_a"].input == "dataset_a"
    # growth_a is the leaf, and totals_a feeds it and is terminal only when an ask names it.
    assert translation.terminal == terminal


def test_build_translation_names_an_unread_dataset_requirement_its_own_terminal(
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
) -> None:
    """A dataset requirement no calculation reads is a terminal answer in
    its own right, and a plan may state any number of them. This plan
    pairs one calculation over one dataset requirement with a second,
    separate dataset requirement nothing reads, and both the aggregate
    and the lone retrieval come back as terminal."""
    population = requirement(id="population", measure="population")
    plan = Plan(
        question="How much does Kenya pay to service its debt, and what is its population?",
        answer_mode=AnswerMode.SERIES,
        decisions=[decision()],
        evidence_requirements=[requirement(), derived_requirement(), population],
    )

    translation = build_translation(
        plan, {"annual_debt_service": SPEC_KENYA, "population": SPEC_OTHER}
    )

    assert translation.terminal == ("annual_totals", "population")


# --- run_translate: the whole loop, no model turn --------------------------


async def test_a_compiled_plan_reaches_the_model_carrying_no_upstream_envelope(
    draft: DraftFactory, core: TranslatorCore, context_holding: ContextHolding
) -> None:
    """A successful compile answers the model with the same typed shape a
    referral does.

    `tests/pipeline/translation/test_model_facing_tool_results.py` holds this boundary
    on the discovery and refusal paths. A compile runs the most upstream
    calls of any path (`search` and `describe` per requirement, then every
    capability schema `propose_operations` reads), so it is the path with
    the most envelopes to leak, and it is checked on the same key set.
    """
    context = context_holding(draft())

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "ok", result
    assert result["status"] == PlanStatus.PENDING_APPROVAL.value
    assert flat_keys(result) & ENVELOPE_KEYS == set()


async def _planner_reads(
    plan: Plan, surface: ParentSurface, context_holding: ContextHolding
) -> dict[str, Any]:
    """The verdict translation answers for `plan`, which `propose_plan` hands the
    planner's model under `translation`."""
    return await build_translate(surface=surface)(FakeCall(context_holding(plan).state))


def _ranking_plan(
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
    *,
    measure: str,
) -> Plan:
    dataset = requirement(id="gdp_gtm", measure=measure)
    return Plan(
        question="aid to guatemala",
        decisions=[decision()],
        evidence_requirements=[dataset, derived_requirement(id="gdp_total", input_id="gdp_gtm")],
        status=PlanStatus.DRAFT,
    )


async def test_a_referral_reaches_the_caller_with_its_outcome_and_candidates(
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
    combined_surface: ParentSurface,
    context_holding: ContextHolding,
) -> None:
    """Translation answers with the referral itself, its `outcome` on top.

    Each candidate renders as `compact_source` does, with the `spec_id` the
    requirement may pin.
    """
    plan = _ranking_plan(requirement, derived_requirement, decision, measure="aid disbursed")

    answer = await _planner_reads(plan, combined_surface, context_holding)

    assert answer["outcome"] == "choice_required"
    assert answer["kind"] == "source_ambiguous"
    assert answer["requirement_id"] == "gdp_gtm"
    assert {c["spec_id"] for c in answer["candidates"]} == {SPEC_OTHER, SPEC_THIRD}


async def test_a_no_data_referral_reaches_the_caller_with_its_nearest_sources_unnamed(
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
    combined_surface: ParentSurface,
    context_holding: ContextHolding,
) -> None:
    plan = _ranking_plan(requirement, derived_requirement, decision, measure="nearly aid")

    answer = await _planner_reads(plan, combined_surface, context_holding)

    assert answer["outcome"] == "invalid_input"
    assert answer["kind"] == "no_data"
    assert answer["no_data_reason"] == "no_observations"
    (nearest,) = answer["candidates"]
    assert "spec_id" not in nearest


@pytest.mark.parametrize(
    ("measure", "gap"),
    [
        ("nearly aid", "no_data"),
        ("unicorn horns", "place_not_found"),
        ("slow ask", "timed_out"),
        ("unread ask", "unread"),
        ("withheld ask", "withheld"),
    ],
)
async def test_a_no_data_referral_says_why_search_gave_no_series(
    measure: str,
    gap: str,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
    combined_surface: ParentSurface,
    context_holding: ContextHolding,
) -> None:
    """The planner's problem and the plan card's sentence claim there is no data only where
    Search read it all, and Search's own words that none has data reach neither."""
    plan = _ranking_plan(requirement, derived_requirement, decision, measure=measure)

    referral = await _planner_reads(plan, combined_surface, context_holding)

    assert (referral["kind"], referral["gap"]) == ("no_data", gap)
    [problem] = translation_problems(referral, ("gdp_gtm",))
    ended = refusal_sentence(not_ready(referral))
    assert problem["say"].startswith(no_series_words(Gap(gap)))
    assert ("no data" in problem["say"], "no data" in ended) == (gap == "no_data",) * 2
    if gap in UNREAD_IN_FULL:
        assert not any(said in problem["say"] for said in ("none has data", "no_data"))


async def test_a_compiled_plan_answers_the_outcome_alone(
    draft: DraftFactory, combined_surface: ParentSurface, context_holding: ContextHolding
) -> None:
    """The version, revision and warnings are `declare_ready`'s to answer, and
    the sources and steps are on the approval card, so the caller reads
    `ok` and nothing else."""
    plan = draft()

    answer = await _planner_reads(plan, combined_surface, context_holding)

    assert answer == {"outcome": "ok"}


async def test_run_translate_compiles_a_two_level_derived_chain(
    requirement: RequirementFactory,
    decision: DecisionFactory,
    core: TranslatorCore,
    context_holding: ContextHolding,
) -> None:
    dataset = requirement(id="dataset_a")
    totals = aggregate_of("totals_a", "dataset_a", "period", reduction="sum")
    growth = growth_of("growth_a", "totals_a", 2016, 2020)
    plan = Plan(
        question="Kenya's debt service growth",
        decisions=[decision()],
        evidence_requirements=[dataset, totals, growth],
        status=PlanStatus.DRAFT,
    )
    context = context_holding(plan)

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "ok", result
    assert [s["tool"] for s in result["steps"]] == [
        "data-mcp.get_data",
        "analysis-mcp.aggregate",
        "analysis-mcp.growth",
    ]


async def test_run_translate_closes_an_ambiguous_requirement_on_its_candidates(
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
    core: TranslatorCore,
    context_holding: ContextHolding,
) -> None:
    """A Guatemala-shaped plan: one requirement resolves `definite`, the other `candidates`.

    `population_gtm` resolves clean, `gdp_gtm` comes back with two
    candidates and no pin. The one translation closes on a
    `choice_required` referral carrying both, each with the spec_id and
    sentence the planner chooses by (a route 4 candidate states no coverage), and
    nothing ranks them.
    """
    population = requirement(id="population_gtm", measure="population total")
    population_total = derived_requirement(id="population_total", input_id="population_gtm")
    gdp = requirement(id="gdp_gtm", measure="aid disbursed")
    gdp_total = derived_requirement(id="gdp_total", input_id="gdp_gtm")
    plan = Plan(
        question="What is Guatemala's population and aid received?",
        decisions=[decision()],
        evidence_requirements=[population, population_total, gdp, gdp_total],
        status=PlanStatus.DRAFT,
    )
    context = context_holding(plan)

    referred = await run_translate(context.state, core=core)

    assert referred["outcome"] == "referred", referred
    referral = referred["referral"]
    assert (referral["kind"], referral["outcome"], referral["requirement_id"]) == (
        "source_ambiguous",
        "choice_required",
        "gdp_gtm",
    )
    assert {c["spec_id"] for c in referral["candidates"]} == {SPEC_OTHER, SPEC_THIRD}
    assert {c["sentence"] for c in referral["candidates"]} == {"aid from France", "aid to Togo"}
    assert "recommendation" not in referral


async def test_run_translate_refers_a_timed_out_search_as_discovery_unavailable(
    draft: DraftFactory, context_holding: ContextHolding
) -> None:
    """A `search` that never reaches the server ends translation on a
    transient `discovery_unavailable` referral, the same typed shape every
    other stopping path produces, and never on `discover_source`'s own raw
    refusal handed back unwrapped.
    """
    unreachable = unreachable_surface()
    core = build_translator_core(surface=unreachable)
    context = context_holding(draft())

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "referred", result
    referral = result["referral"]
    assert referral["kind"] == "discovery_unavailable"
    assert referral["requirement_id"] == "annual_debt_service"
    assert "could not call 'search'" in referral["reason"]
    assert load_referral(context.state).kind is ReferralKind.DISCOVERY_UNAVAILABLE


async def test_a_budget_spent_on_timed_out_searches_stays_a_transient_referral(
    draft: DraftFactory, context_holding: ContextHolding
) -> None:
    # Each transient referral is retried by proposing the plan again, which
    # clears the referral, and each retry spends one search on the same
    # revision, until the requirement's share of the budget is gone. The
    # refusals that follow name the outage, not a plan too big, and are
    # marked so the planner entry ends on them.
    unreachable = unreachable_surface()
    core = build_translator_core(surface=unreachable)
    plan = draft()
    context = context_holding(plan)

    async def proposed_again() -> dict[str, Any]:
        clear_referral(context.state)
        return cast("dict[str, Any]", (await run_translate(context.state, core=core))["referral"])

    retried = [await proposed_again() for _ in range(DISCOVERY_CALL_BUDGET_PER_REQUIREMENT)]

    spent = [await proposed_again() for _ in range(2)]

    assert ["budget_spent" in r for r in retried] == [False] * len(retried)
    for referral in spent:
        assert (
            referral["kind"],
            referral["outcome"],
            referral["requirement_id"],
            referral["budget_spent"],
        ) == ("discovery_unavailable", "transient", "annual_debt_service", True)
    assert (
        load_log(context.state).requirement_calls(plan_revision(plan), "annual_debt_service")
        == DISCOVERY_CALL_BUDGET_PER_REQUIREMENT
    )


async def test_run_translate_refuses_an_unmodeled_requirement_kind_rather_than_raising(
    requirement: RequirementFactory,
    decision: DecisionFactory,
    core: TranslatorCore,
    context_holding: ContextHolding,
    monkeypatch: pytest.MonkeyPatch,
    search_calls: list[dict[str, Any]],
) -> None:
    """A requirement kind no builder covers refers the plan back as a
    capability gap, `no_operation_covers` with an `unsupported` outcome,
    before any discovery call -- never a bare `KeyError` out of
    `build_translation`.

    `JoinRequirement` is dropped from `_BUILDERS` for this test alone, since
    every kind `harness.plan.model.requirements` actually defines is covered today; this is
    the shape a *future* uncovered kind takes, not a live gap.
    """
    monkeypatch.delitem(_BUILDERS, JoinRequirement)
    dataset_a = requirement(id="dataset_a")
    dataset_b = requirement(id="dataset_b", measure="government revenue")
    joined = JoinRequirement(
        id="joined", decision_ids=["measure"], left_id="dataset_a", right_id="dataset_b"
    )
    plan = Plan(
        question="joined",
        decisions=[decision()],
        evidence_requirements=[dataset_a, dataset_b, joined],
        status=PlanStatus.DRAFT,
    )
    context = context_holding(plan)

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "referred", result
    referral = result["referral"]
    assert (referral["kind"], referral["outcome"]) == ("no_operation_covers", "unsupported")
    assert referral["requirement_id"] == "joined"
    unsupported = _unsupported_requirement(plan)
    assert unsupported is not None
    assert unsupported.id == "joined"
    assert search_calls == []


async def test_run_translate_gives_up_after_max_rounds(
    draft: DraftFactory, context_holding: ContextHolding
) -> None:
    """A `propose_operations` that keeps naming the same `discover_source`
    retry forever is bounded by `MAX_ROUNDS`, and ends as an internal failure."""

    async def discover_source(*, requirement_id: str, state: Any) -> dict[str, object]:
        del state
        return {
            "outcome": "ok",
            "requirement_id": requirement_id,
            "status": "definite",
            "sources": [{"spec_id": SPEC_KENYA}],
        }

    async def propose_operations(
        *, translation: object, state: Any, schemas: object
    ) -> dict[str, object]:
        del translation, state, schemas
        return {
            "outcome": "invalid_input",
            "code": "compile_failed",
            "message": "never compiles",
            "action": {
                "call": "discover_source",
                "arguments": {"requirement_id": "annual_debt_service"},
            },
        }

    referred: list[dict[str, object]] = []

    def return_to_planner(**kwargs: object) -> dict[str, object]:
        referred.append(kwargs)
        return {"outcome": "referred"}

    core = TranslatorCore(
        discover_source=discover_source,
        propose_operations=propose_operations,
        return_to_planner=return_to_planner,
        list_tools=_no_tools,
    )
    context = context_holding(draft())

    await run_translate(context.state, core=core)

    (stop,) = referred
    assert stop["kind"] is ReferralKind.INTERNAL_FAILURE
    assert "4" in str(stop["reason"])


async def _no_tools() -> list[Any]:
    """A `TranslatorCore.list_tools` for a core whose fakes read no schema."""
    return []


def _compile_failure_core(
    core: TranslatorCore, failures: list[dict[str, object]]
) -> TranslatorCore:
    """`core` with a definite source for every requirement and a
    `propose_operations` answering each of `failures` in turn, keeping the
    real `return_to_planner`."""

    async def discover_source(*, requirement_id: str, state: Any) -> dict[str, object]:
        del state
        return _ok_answer(requirement_id, SPEC_KENYA)

    answers = iter(failures)

    async def propose_operations(
        *, translation: object, state: Any, schemas: object
    ) -> dict[str, object]:
        del translation, state, schemas
        return next(answers)

    return dataclasses.replace(
        core, discover_source=discover_source, propose_operations=propose_operations
    )


async def test_every_proposal_round_compiles_against_one_listing_of_the_surface(
    draft: DraftFactory, core: TranslatorCore, context_holding: ContextHolding
) -> None:
    """A first round that discovers a source again and a second that compiles both
    read the one list of tools the translation took before its first round."""
    discover_again: dict[str, object] = {
        "outcome": "invalid_input",
        "code": "compile_failed",
        "message": "discover it again",
        "action": {
            "call": "discover_source",
            "arguments": {"requirement_id": "annual_debt_service"},
        },
    }
    compiled: dict[str, object] = {"outcome": "ok"}
    answers = iter([discover_again, compiled])
    listed: list[list[Any]] = []
    read: list[object] = []

    async def list_tools() -> list[Any]:
        listed.append([object()])
        return listed[-1]

    async def propose_operations(
        *, translation: object, state: Any, schemas: object
    ) -> dict[str, object]:
        del translation, state
        read.append(schemas)
        return next(answers)

    core = dataclasses.replace(
        _compile_failure_core(core, []),
        propose_operations=propose_operations,
        list_tools=list_tools,
    )

    result = await run_translate(context_holding(draft()).state, core=core)

    assert result == {"outcome": "ok"}
    assert len(listed) == 1
    assert read == [listed[0], listed[0]]


@pytest.mark.parametrize(
    ("retryable", "kind", "outcome"),
    [(True, "surface_unavailable", "transient"), (False, "internal_failure", "internal")],
)
async def test_a_surface_that_cannot_be_listed_refers_the_plan_as_its_error_says(
    retryable: bool,
    kind: str,
    outcome: str,
    draft: DraftFactory,
    core: TranslatorCore,
    context_holding: ContextHolding,
) -> None:
    async def list_tools() -> list[Any]:
        raise ToolSurfaceUnavailableError("data-mcp did not answer", retryable=retryable)

    core = dataclasses.replace(_compile_failure_core(core, []), list_tools=list_tools)

    referral = cast(
        "dict[str, object]",
        (await run_translate(context_holding(draft()).state, core=core))["referral"],
    )

    assert (referral["kind"], referral["outcome"]) == (kind, outcome)


async def test_a_surface_that_is_down_refers_the_plan_as_transient(
    draft: DraftFactory, core: TranslatorCore, context_holding: ContextHolding
) -> None:
    core = dataclasses.replace(
        _compile_failure_core(core, []), list_tools=unreachable_surface().list_tools
    )

    referral = cast(
        "dict[str, object]",
        (await run_translate(context_holding(draft()).state, core=core))["referral"],
    )

    assert (referral["kind"], referral["outcome"]) == ("surface_unavailable", "transient")


def _needs_repair(code: str) -> dict[str, object]:
    return {
        "outcome": "invalid_input",
        "code": "compile_failed",
        "message": "did not compile",
        "action": {
            "call": "return_to_planner",
            "arguments": {
                "kind": "requirement_needs_repair",
                "requirement_id": "annual_debt_service",
                "reason": "r",
                "constraint": code,
                "repair": "name the entity",
            },
        },
        "detail": {"issues": [{"code": code, "reason": "r"}], "warnings": []},
    }


async def test_a_translation_failing_the_same_way_again_is_referred_as_repeated(
    draft: DraftFactory, core: TranslatorCore, context_holding: ContextHolding
) -> None:
    """The guard keys on the translation plus its issues, in session
    state: the second identical failure, after `propose_plan` cleared the
    first referral, is marked `repeated`; a different issue on the same
    translation is not."""
    core = _compile_failure_core(
        core,
        [
            _needs_repair("entity_required"),
            _needs_repair("entity_required"),
            _needs_repair("rank_axis_required"),
        ],
    )
    context = context_holding(draft())

    first = await run_translate(context.state, core=core)
    clear_referral(context.state)
    second = await run_translate(context.state, core=core)
    clear_referral(context.state)
    other = await run_translate(context.state, core=core)

    assert (first["referral"]["outcome"], first["referral"]["repeated"]) == (
        "invalid_input",
        False,
    )
    assert second["referral"]["repeated"] is True
    assert other["referral"]["repeated"] is False
    assert len(context.state[mechanical.COMPILE_FAILURES_STATE_KEY]) == 2


def _source_unusable(entity: str) -> dict[str, object]:
    """The G7 turn's compile failure: the pinned source resolves no entity named `entity`."""
    reason = (
        "source spec_4ba8cec3a9a2e45d971080daaa39db6a cannot serve requirement "
        f"'annual_debt_service': the source resolves no entity named {entity!r}"
    )
    return {
        "outcome": "invalid_input",
        "code": "compile_failed",
        "message": "did not compile",
        "action": {
            "call": "return_to_planner",
            "arguments": {
                "kind": "requirement_unmeetable",
                "requirement_id": "annual_debt_service",
                "reason": reason,
            },
        },
        "detail": {
            "issues": [
                {
                    "code": "source_unusable",
                    "reason": reason,
                    "operation_id": "annual_debt_service",
                    "requirement_id": "annual_debt_service",
                    "finding": "entity_missing",
                }
            ],
            "warnings": [],
        },
    }


async def test_a_failure_whose_reason_moved_within_one_code_is_not_repeated(
    draft: DraftFactory, core: TranslatorCore, context_holding: ContextHolding
) -> None:
    """The G7 turn: the retry named the members, and the same `source_unusable`
    code came back about "United States" where it had been about "G7". The
    reason moved, so the plan changed where it failed and the guard lets the
    planner go on."""
    core = _compile_failure_core(core, [_source_unusable("G7"), _source_unusable("United States")])
    context = context_holding(draft())

    first = await run_translate(context.state, core=core)
    clear_referral(context.state)
    second = await run_translate(context.state, core=core)

    assert first["referral"]["repeated"] is False
    assert second["referral"]["repeated"] is False


async def test_a_transient_failure_proposed_again_is_retried_and_may_repeat_unmarked(
    draft: DraftFactory, core: TranslatorCore, context_holding: ContextHolding
) -> None:
    """A transient referral is retried by proposing the unchanged plan again,
    which clears the referral: the second translation reaches the surface
    again, and the repeat is not marked `repeated`."""
    unavailable = {
        "outcome": "refused",
        "code": "surface_unavailable",
        "message": "the tool surface could not be listed",
    }
    failures = [unavailable, unavailable]
    proposed: list[object] = []
    core = _compile_failure_core(core, failures)
    propose = core.propose_operations

    async def counting(*, translation: object, state: Any, schemas: object) -> dict[str, object]:
        proposed.append(translation)
        return await propose(translation=translation, state=state, schemas=schemas)

    core = dataclasses.replace(core, propose_operations=counting)
    context = context_holding(draft())

    first = await run_translate(context.state, core=core)
    clear_referral(context.state)
    second = await run_translate(context.state, core=core)

    assert len(proposed) == 2
    for result in (first, second):
        assert result["referral"]["kind"] == "surface_unavailable"
        assert result["referral"]["outcome"] == "transient"
        assert result["referral"]["repeated"] is False
    assert mechanical.COMPILE_FAILURES_STATE_KEY not in context.state


async def test_a_read_of_the_newest_year_that_stopped_closes_on_the_referral_it_names(
    draft: DraftFactory, core: TranslatorCore, context_holding: ContextHolding
) -> None:
    stopped = {
        "outcome": "refused",
        "code": ProblemCode.RUN_WOULD_STOP.value,
        "message": "stopped where the run would",
        "action": {
            "call": "return_to_planner",
            "arguments": {
                "kind": "requirement_unmeetable",
                "requirement_id": "annual_debt_service",
                "reason": "no data",
                "stop_code": "no_data_at_source",
            },
        },
    }
    core = _compile_failure_core(core, [stopped])

    result = await run_translate(context_holding(draft()).state, core=core)

    referral = result["referral"]
    assert (referral["kind"], referral["requirement_id"], referral["stop_code"]) == (
        "requirement_unmeetable",
        "annual_debt_service",
        "no_data_at_source",
    )


# --- _resolve_dataset_sources: a settled requirement is not re-spent -------


def _seed_settled(
    state: Any,
    plan: Plan,
    requirement: DatasetRequirement,
    source: SelectedSource,
    *,
    status: DiscoveryStatus,
    spec_ids: tuple[str, ...],
) -> None:
    """Seed the log with a settled record for `requirement`, as a real
    `discover_source` call would have left it: `source`'s own `spec_id`
    among `spec_ids`, keyed by `requirement`'s own `requirement_revision`
    so `selectable` matches it regardless of `plan`'s revision.
    """
    record = DiscoveryRecord(
        revision=plan_revision(plan),
        tool="search",
        requirement_id=requirement.id,
        requirement_key=requirement_revision(requirement),
        status=status,
        spec_ids=spec_ids,
    )
    save_log(state, load_log(state).with_record(record, (source,)))


def _spying_core(
    *, discover_source: Callable[..., Any], captured: list[Translation]
) -> TranslatorCore:
    """A `TranslatorCore` whose `propose_operations` records the `Translation`
    it was built with, and always reports `ok` -- `_resolve_dataset_sources`
    is what these tests exercise, not compilation.
    """

    async def propose_operations(
        *, translation: Translation, state: Any, schemas: object
    ) -> dict[str, object]:
        del state, schemas
        captured.append(translation)
        return {"outcome": "ok"}

    def return_to_planner(**kwargs: object) -> dict[str, object]:
        raise AssertionError("not exercised by this test")

    return TranslatorCore(
        discover_source=discover_source,
        propose_operations=propose_operations,
        return_to_planner=return_to_planner,
        list_tools=_no_tools,
    )


def _retrieved_spec_id(translation: Translation, requirement_id: str) -> str | None:
    (op,) = [o for o in translation.operations if o.requirement_id == requirement_id]
    assert op.kind == "retrieve"
    return cast(Any, op).spec_id


async def test_a_settled_requirement_is_not_rediscovered_on_a_later_round(
    draft: DraftFactory, source: SourceFactory, context_holding: ContextHolding
) -> None:
    """A dataset requirement discovery already settled -- a `DEFINITE`
    record `DiscoveryLog.selectable` can hand back -- costs
    `_resolve_dataset_sources` no fresh `discover_source` call, the same
    reuse `propose_operations` already gets from `selectable`. Confirmed
    against the unfixed `_resolve_dataset_sources` (which called
    `discover_source` unconditionally, for every requirement, every time)
    that this test fails there: `discover_source` is called and the spy
    below raises.
    """
    plan = draft()
    requirement = cast(DatasetRequirement, plan.evidence_requirements[0])
    context = context_holding(plan)
    _seed_settled(
        context.state,
        plan,
        requirement,
        source(spec_id=SPEC_OTHER),
        status=DiscoveryStatus.DEFINITE,
        spec_ids=(SPEC_OTHER,),
    )

    async def discover_source(**kwargs: object) -> dict[str, object]:
        raise AssertionError(
            f"discover_source must not be called for a settled requirement: {kwargs}"
        )

    captured: list[Translation] = []
    core = _spying_core(discover_source=discover_source, captured=captured)

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "ok", result
    assert len(captured) == 1
    assert _retrieved_spec_id(captured[0], requirement.id) == SPEC_OTHER


@pytest.mark.parametrize(
    ("entity", "node", "compiles"),
    [("Kenya", "country/KEN", True), ("Ghana", "country/GHA", False)],
    ids=["Kenya-True", "Ghana-False"],
)
async def test_a_reused_block_whose_entities_miss_the_requirement_is_refused_at_compile(
    draft: DraftFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    pinning_decision: PinningDecisionFactory,
    core: TranslatorCore,
    context_holding: ContextHolding,
    search_calls: list[dict[str, Any]],
    entity: str,
    node: str,
    compiles: bool,
) -> None:
    """Reuse checks no entity: compiling refuses a shown block resolving
    another country than the Kenya requirement names (the evidence check's
    `entity_missing`), and the requirement is referred back as unmeetable.
    The Kenya row is the control, compiled from the same block with no search."""
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_KENYA)],
            evidence_requirements=[requirement(source_spec_id=SPEC_KENYA), derived_requirement()],
        )
    )
    block = held_block(
        SPEC_KENYA,
        f"debt service paid by {entity}",
        years=(2015, 2024),
        places=[(entity, node)],
    )
    PIN_SOURCES_SLOT.write(
        context.state,
        {SPEC_KENYA: PinSource(block=block, definition=DEFINITION, settled=True)},
    )

    result = await run_translate(context.state, core=core)

    assert search_calls == []
    if compiles:
        assert result["outcome"] == "ok", result
    else:
        assert result["outcome"] == "referred", result
        assert result["referral"]["kind"] == ReferralKind.REQUIREMENT_UNMEETABLE.value
        assert result["referral"]["requirement_id"] == "annual_debt_service"


async def test_a_pin_listing_a_shared_code_ends_in_the_refusal_the_code_search_returns(
    draft: DraftFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    pinning_decision: PinningDecisionFactory,
    core: TranslatorCore,
    context_holding: ContextHolding,
    search_calls: list[dict[str, Any]],
) -> None:
    """The dataset lists the code but is not that series, so the pin confirms
    nothing and the code is searched; Search's refusal of the code reaches the
    caller, not a claim that the pin was not found."""
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_KENYA)],
            evidence_requirements=[
                requirement(source_code="DT.NFL.MIDA.CD", source_spec_id=SPEC_KENYA),
                derived_requirement(),
            ],
        )
    )
    block = held_block(
        SPEC_KENYA,
        "debt service paid by Kenya",
        years=(2015, 2024),
        names=[
            {"kind": "code", "origin": "served", "text": "DT.NFL.MIDA.CD"},
            {"kind": "code", "origin": "served", "text": "DT.NFL.IMFC.CD"},
        ],
    )
    PIN_SOURCES_SLOT.write(
        context.state,
        {SPEC_KENYA: PinSource(block=block, definition=DEFINITION, settled=True)},
    )

    result = await run_translate(context.state, core=core)

    assert [call["parts"][0]["source_code"] for call in search_calls] == ["DT.NFL.MIDA.CD"]
    assert result["outcome"] == "referred", result
    assert result["referral"]["kind"] == ReferralKind.NO_DATA.value
    assert result["referral"]["no_data_reason"] == "source_code_shares_variable"


async def test_a_name_the_block_labels_otherwise_compiles_by_the_ref_the_graph_resolves_it_to(
    draft: DraftFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    pinning_decision: PinningDecisionFactory,
    core: TranslatorCore,
    context_holding: ContextHolding,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The block labels Kenya "Republic of Kenya", so the requirement's
    "Kenya" matches no label until the graph resolves it to the block's ref;
    the approved source carries that ref for the run-time check."""

    async def resolve(scope: dict[str, list[str]]) -> dict[str, dict[str, object]]:
        found = resolution.ResolvedEntity(dcid="country/KEN", name="Kenya", entity_type="Country")
        return {role: dict.fromkeys(names, found) for role, names in scope.items()}

    monkeypatch.setattr(resolution, "resolve_entities", resolve)
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_KENYA)],
            evidence_requirements=[requirement(source_spec_id=SPEC_KENYA), derived_requirement()],
        )
    )
    block = held_block(
        SPEC_KENYA,
        "debt service paid by the Republic of Kenya",
        years=(2015, 2024),
        places=[("Republic of Kenya", "country/KEN")],
    )
    PIN_SOURCES_SLOT.write(
        context.state,
        {SPEC_KENYA: PinSource(block=block, definition=DEFINITION, settled=True)},
    )

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "ok", result
    workflow = load_plan(context.state).workflow
    assert workflow is not None
    assert [source.entity_refs for source in workflow.sources] == [{"kenya": "country/KEN"}]


_TWO_OF_AFRICA = frozenset({"country/KEN", "country/NGA"})
_ALL_COUNTRIES = _TWO_OF_AFRICA | {"country/IND"}


@pytest.mark.parametrize(
    ("other", "listed", "every_country", "of_all", "refused"),
    [
        (("India", "country/IND"), _TWO_OF_AFRICA, _ALL_COUNTRIES, False, None),
        (("India", "country/IND"), _TWO_OF_AFRICA, _ALL_COUNTRIES, True, None),
        (("Kenya", "country/KEN"), _TWO_OF_AFRICA, _ALL_COUNTRIES, False, "sum_sides_overlap"),
        (("Kosovo", "country/XKS"), _TWO_OF_AFRICA, _ALL_COUNTRIES, False, "sum_members_unstated"),
        (("India", "country/IND"), frozenset(), _ALL_COUNTRIES, False, "sum_members_unstated"),
        (("India", "country/IND"), _TWO_OF_AFRICA, frozenset(), False, "sum_members_unstated"),
        (("India", "country/IND"), None, _ALL_COUNTRIES, False, "sum_members_unstated"),
    ],
    ids=[
        "outside",
        "of-every-recipient",
        "inside",
        "on-no-list",
        "region-lists-none",
        "un-lists-none",
        "unread",
    ],
)
async def test_a_regions_share_of_itself_and_a_country_compiles_where_the_country_is_outside(
    draft: DraftFactory,
    requirement: RequirementFactory,
    decision: DecisionFactory,
    core: TranslatorCore,
    context_holding: ContextHolding,
    monkeypatch: pytest.MonkeyPatch,
    other: tuple[str, str],
    listed: frozenset[str] | None,
    every_country: frozenset[str],
    of_all: bool,
    refused: str | None,
) -> None:
    """Of the aid to Africa and one country, the share to Africa: two datasets of one family,
    Africa's read as its published total. Search lists no member of the total, so the graph's
    list of the region's countries shows whether the sum counts a flow twice. A share of the
    aid to every recipient (`of_all`) reads a third total, which the graph lists no countries
    for and no sum adds, so it is not asked for."""

    async def countries(nodes: list[str]) -> dict[str, frozenset[str]]:
        if set(nodes) != {"africa", "groups/UN"}:
            raise UpstreamError(status=400, code="request_invalid", detail="no list")
        if listed is None:
            raise resolution_error
        return {"africa": listed, "groups/UN": every_country}

    resolution_error = UpstreamError(status=None, code=None, detail="the graph door timed out")
    monkeypatch.setattr(resolution, "list_countries", countries)
    name, node = other
    bound = {
        SPEC_KENYA: "DACAfrica",
        SPEC_OTHER: node,
        SPEC_THIRD: "DACDevelopingCountries",
    }
    pins = [
        decision(slot=slot, fixes=DecisionFixes(source_spec_id=spec))
        for slot, spec in (
            ("africa_source", SPEC_KENYA),
            ("other_source", SPEC_OTHER),
            *([("all_source", SPEC_THIRD)] if of_all else []),
        )
    ]
    reads = [
        requirement(
            id=id_,
            decision_ids=("measure", slot),
            entities=[Entity(name=place, role="recipient")],
            source_spec_id=spec,
        )
        for id_, slot, place, spec in (
            ("africa", "africa_source", "Africa (DAC)", SPEC_KENYA),
            ("other", "other_source", name, SPEC_OTHER),
            *([("all", "all_source", "Developing countries", SPEC_THIRD)] if of_all else []),
        )
    ]
    total = SumOfRequirement(
        id="total",
        decision_ids=("measure",),
        left=RequirementSide(input_id="africa"),
        right=RequirementSide(input_id="other"),
    )
    context = context_holding(
        draft(
            decisions=[decision(), *pins],
            evidence_requirements=[
                *reads,
                total,
                share_of("share", *(("total", "all") if of_all else ("africa", "total"))),
            ],
        )
    )
    africa = [
        {
            "about": "where:",
            "kind": "recipient",
            "label": "Africa (DAC)",
            "node": "DACAfrica",
            "origin": "asked",
            "total_of": "africa",
        },
        {"kind": "recipient", "label": "Africa (DAC)", "node": "africa", "origin": "asked"},
    ]
    named = {
        "kind": "recipient",
        "label": "Developing countries",
        "node": "DACDevelopingCountries",
        "origin": "asked",
    }
    every = [{**named, "about": "where:", "total_of": "DACDevelopingCountries"}, named]
    blocks = {
        SPEC_KENYA: held_block(
            SPEC_KENYA, "aid to Africa", years=(2015, 2024), places=(), names=africa
        ),
        SPEC_OTHER: held_block(SPEC_OTHER, f"aid to {name}", years=(2015, 2024), places=[other]),
        SPEC_THIRD: held_block(
            SPEC_THIRD, "aid to all", years=(2015, 2024), places=(), names=every
        ),
    }
    PIN_SOURCES_SLOT.write(
        context.state,
        {
            spec: PinSource(
                block=block,
                definition={**DEFINITION, "roles": {"recipient": [bound[spec]]}},
                settled=True,
            )
            for spec, block in blocks.items()
        },
    )

    result = await run_translate(context.state, core=core)

    [read] = [r for r in load_log(context.state).records if r.tool == "outsiders"]
    assert read.transport_failed is (listed is None or not every_country)
    if refused is None:
        assert result["outcome"] == "ok", result
        return
    assert result["referral"]["kind"] == ReferralKind.REQUIREMENT_NEEDS_REPAIR.value, result
    assert result["referral"]["constraint"] == refused
    [told] = translation_problems(result["referral"])
    assert told["say"].endswith(".")
    assert (f"whether Africa (DAC) holds {name}" in told["say"]) is (
        refused == "sum_members_unstated"
    )


@pytest.mark.parametrize(
    "change",
    [{"measure": "a different ask, never searched before"}, {"across": ["creditor"]}],
    ids=["measure", "across-opening-a-role"],
)
async def test_a_requirement_whose_searched_content_changed_is_rediscovered(
    draft: DraftFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
    change: dict[str, str],
) -> None:
    """A settled record only covers the requirement's own searched content
    (`requirement_revision`): a requirement sharing the same id but asking
    about a different `measure`, or for an open role through `across`, earns
    a fresh `discover_source` call rather than reusing a record settled for
    the old content.
    """
    stale = requirement()
    plan = draft(evidence_requirements=[stale, derived_requirement()])
    context = context_holding(plan)
    _seed_settled(
        context.state,
        plan,
        stale,
        source(spec_id=SPEC_OTHER),
        status=DiscoveryStatus.DEFINITE,
        spec_ids=(SPEC_OTHER,),
    )

    changed = requirement(**change)
    save_plan(context.state, draft(evidence_requirements=[changed, derived_requirement()]))

    calls: list[str] = []

    async def discover_source(*, requirement_id: str, state: Any) -> dict[str, object]:
        del state
        calls.append(requirement_id)
        return {
            "outcome": "ok",
            "requirement_id": requirement_id,
            "status": "definite",
            "sources": [{"spec_id": SPEC_KENYA}],
        }

    captured: list[Translation] = []
    core = _spying_core(discover_source=discover_source, captured=captured)

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "ok", result
    assert calls == [changed.id]
    assert _retrieved_spec_id(captured[0], changed.id) == SPEC_KENYA


@pytest.mark.parametrize(
    ("recorded_axes", "rediscovered"),
    [(None, True), ((), False)],
    ids=["axes-never-read", "axes-read-none-open"],
)
async def test_a_requirement_stating_across_rediscovers_a_source_recorded_without_its_open_axes(
    draft: DraftFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
    recorded_axes: tuple[()] | None,
    rediscovered: bool,
) -> None:
    """An `across` naming no side of a flow whole opens no role, so it is no
    part of `requirement_revision`, and a record settled for the same searched
    content matches a requirement that states it. A source whose open entity axes
    were never read cannot answer `across`, so it is discovered again. A
    source that read them and found none open is reused: the compiler refuses
    it with what it states.
    """
    across = requirement(across=("bilateral creditor",))
    plan = draft(evidence_requirements=[across, derived_requirement()])
    context = context_holding(plan)
    _seed_settled(
        context.state,
        plan,
        across,
        source(spec_id=SPEC_OTHER, open_entity_axes=recorded_axes),
        status=DiscoveryStatus.DEFINITE,
        spec_ids=(SPEC_OTHER,),
    )
    assert requirement_revision(across) == requirement_revision(requirement())
    calls: list[str] = []

    async def discover_source(*, requirement_id: str, state: Any) -> dict[str, object]:
        del state
        calls.append(requirement_id)
        return _ok_answer(requirement_id, SPEC_KENYA)

    captured: list[Translation] = []
    core = _spying_core(discover_source=discover_source, captured=captured)

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "ok", result
    assert calls == ([across.id] if rediscovered else [])
    assert _retrieved_spec_id(captured[0], across.id) == (
        SPEC_KENYA if rediscovered else SPEC_OTHER
    )


async def test_a_pinned_requirement_resolves_through_the_pin_path(
    draft: DraftFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    pinning_decision: PinningDecisionFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    """A requirement pinned to a `spec_id` a settled `CANDIDATES` record
    named resolves through `selectable`'s pin branch -- honoured out of a
    `CANDIDATES` record naming the pinned `spec_id`, not the `DEFINITE`-only
    branch -- without spending a fresh `discover_source` call.
    """
    pinned = requirement(source_spec_id=SPEC_THIRD)
    plan = draft(
        decisions=[pinning_decision(SPEC_THIRD)],
        evidence_requirements=[pinned, derived_requirement()],
    )
    context = context_holding(plan)
    _seed_settled(
        context.state,
        plan,
        pinned,
        source(spec_id=SPEC_THIRD),
        status=DiscoveryStatus.CANDIDATES,
        spec_ids=(SPEC_OTHER, SPEC_THIRD),
    )

    async def discover_source(**kwargs: object) -> dict[str, object]:
        raise AssertionError(
            f"discover_source must not be called for a settled, pinned requirement: {kwargs}"
        )

    captured: list[Translation] = []
    core = _spying_core(discover_source=discover_source, captured=captured)

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "ok", result
    assert _retrieved_spec_id(captured[0], pinned.id) == SPEC_THIRD


# --- _resolve_dataset_sources: every unsettled requirement discovers at once


def _two_requirement_plan(
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
) -> Plan:
    """A draft plan with two independent dataset requirements, `req_a` and `req_b`."""
    first = requirement(id="req_a")
    second = requirement(id="req_b")
    return Plan(
        question="How much does Kenya pay to service its debt, and how much does it borrow?",
        decisions=[decision()],
        evidence_requirements=[
            first,
            derived_requirement(id="req_a_total", input_id="req_a"),
            second,
            derived_requirement(id="req_b_total", input_id="req_b"),
        ],
        status=PlanStatus.DRAFT,
    )


def _ok_answer(requirement_id: str, spec_id: str) -> dict[str, object]:
    return {
        "outcome": "ok",
        "requirement_id": requirement_id,
        "status": "definite",
        "sources": [{"spec_id": spec_id}],
    }


async def test_unsettled_requirements_discover_concurrently(
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
    context_holding: ContextHolding,
) -> None:
    """Both unsettled requirements' `discover_source` calls are in flight together.

    Against a sequential loop, `in_flight` never rises past 1, since the
    second call is not started until the first has already returned; this
    test would fail there.
    """
    plan = _two_requirement_plan(requirement, derived_requirement, decision)
    context = context_holding(plan)
    in_flight = 0
    peak_in_flight = 0

    async def discover_source(*, requirement_id: str, state: Any) -> dict[str, object]:
        nonlocal in_flight, peak_in_flight
        del state
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return _ok_answer(requirement_id, SPEC_KENYA)

    captured: list[Translation] = []
    core = _spying_core(discover_source=discover_source, captured=captured)

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "ok", result
    assert peak_in_flight == 2


async def test_a_later_requirements_stop_wins_over_an_earlier_ones_resolution(
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
    context_holding: ContextHolding,
) -> None:
    """`req_b`'s stop is what `run_translate` returns, in requirement order,
    even though `req_b`'s own call answers before `req_a`'s slower one resolves.
    """
    plan = _two_requirement_plan(requirement, derived_requirement, decision)
    context = context_holding(plan)

    async def discover_source(*, requirement_id: str, state: Any) -> dict[str, object]:
        del state
        if requirement_id == "req_a":
            await asyncio.sleep(0.05)
            return _ok_answer(requirement_id, SPEC_KENYA)
        # Answers at once, with no action and no single source: the shape
        # `_discover_one` cannot resolve on its own, so it stops on an
        # internal failure rather than guessing.
        return {"outcome": "candidates", "requirement_id": requirement_id}

    captured: list[Translation] = []
    referred: list[dict[str, object]] = []
    core = dataclasses.replace(
        _spying_core(discover_source=discover_source, captured=captured),
        return_to_planner=lambda **kwargs: referred.append(kwargs) or {"outcome": "referred"},
    )

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "referred", result
    (stop,) = referred
    assert stop["kind"] is ReferralKind.INTERNAL_FAILURE
    assert "'req_b'" in str(stop["reason"])
    assert not captured


async def test_a_stop_on_the_first_requirement_leaves_the_seconds_record_in_the_log(
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    """`req_a`'s referral is what `run_translate` returns, but `req_b`'s own
    sibling call has already written its record and sources to the log by
    then -- the same log `discover_source` itself writes to, in production
    -- so a later re-entry finds `req_b` `selectable` and spends no fresh
    call on it.
    """
    plan = _two_requirement_plan(requirement, derived_requirement, decision)
    second = cast(DatasetRequirement, plan.requirement("req_b"))
    context = context_holding(plan)

    def return_to_planner(**kwargs: object) -> dict[str, object]:
        return {"outcome": "referred", "referral": kwargs}

    async def discover_source(*, requirement_id: str, state: Any) -> dict[str, object]:
        if requirement_id == "req_a":
            return {
                "outcome": "no_data",
                "code": ProblemCode.SURFACE_UNAVAILABLE.value,
                "message": "the data service timed out",
            }
        _seed_settled(
            state,
            plan,
            second,
            source(spec_id=SPEC_OTHER),
            status=DiscoveryStatus.DEFINITE,
            spec_ids=(SPEC_OTHER,),
        )
        return _ok_answer(requirement_id, SPEC_OTHER)

    async def propose_operations(**kwargs: object) -> dict[str, object]:
        raise AssertionError(f"not exercised: {kwargs!r} -- req_a's referral stops the loop first")

    core = TranslatorCore(
        discover_source=discover_source,
        propose_operations=propose_operations,
        return_to_planner=return_to_planner,
        list_tools=_no_tools,
    )

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "referred", result
    assert result["referral"]["requirement_id"] == "req_a"

    log = load_log(context.state)
    settled = log.selectable(requirement_keys={"req_b": requirement_revision(second)}, pinned={})
    assert "req_b" in settled
    assert settled["req_b"].spec_id == SPEC_OTHER


def _spying_return_to_planner(
    calls: list[dict[str, object]],
) -> Callable[..., dict[str, object]]:
    """A `return_to_planner` fake that records every call and saves the referral for real."""

    def return_to_planner(*, state: Any, **kwargs: object) -> dict[str, object]:
        calls.append(kwargs)
        referral = Referral(**kwargs)
        save_referral(state, referral)
        return {"outcome": "referred", "referral": referral.model_dump(mode="json")}

    return return_to_planner


async def test_two_referrals_settle_only_the_first_ones_requirement(
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
    context_holding: ContextHolding,
) -> None:
    """`req_a` and `req_b` both answer with a complete `return_to_planner`
    action, of different referral kinds. Only `req_a`'s -- the first in
    requirement order -- is ever settled: `return_to_planner` is called once,
    for `req_a`, and the referral saved to state names `req_a`, never
    whichever of the two sibling `discover_source` calls happened to settle
    last.
    """
    plan = _two_requirement_plan(requirement, derived_requirement, decision)
    context = context_holding(plan)

    async def discover_source(*, requirement_id: str, state: Any) -> dict[str, object]:
        del state
        kind = "no_data" if requirement_id == "req_a" else "unsupported_ask"
        return {
            "action": {
                "call": "return_to_planner",
                "arguments": {
                    "kind": kind,
                    "reason": f"{requirement_id} cannot be met",
                    "requirement_id": requirement_id,
                },
            }
        }

    async def propose_operations(**kwargs: object) -> dict[str, object]:
        raise AssertionError(f"not exercised: {kwargs!r} -- a referral stops the loop first")

    calls: list[dict[str, object]] = []
    core = TranslatorCore(
        discover_source=discover_source,
        propose_operations=propose_operations,
        return_to_planner=_spying_return_to_planner(calls),
        list_tools=_no_tools,
    )

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "referred", result
    assert result["referral"]["requirement_id"] == "req_a"
    assert len(calls) == 1, calls
    assert calls[0]["requirement_id"] == "req_a"

    referral = load_referral(context.state)
    assert referral is not None
    assert referral.requirement_id == "req_a"


async def test_two_ambiguities_refer_only_the_first_ones_candidates(
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    decision: DecisionFactory,
    source: SourceFactory,
    core: TranslatorCore,
    context_holding: ContextHolding,
) -> None:
    """`req_a` and `req_b` both answer `source_ambiguous`. Only `req_a`'s --
    the first in requirement order -- is referred, carrying `req_a`'s own
    candidates, never whichever of the two sibling `discover_source` calls
    happened to settle last.
    """
    plan = _two_requirement_plan(requirement, derived_requirement, decision)
    context = context_holding(plan)
    for requirement_id, spec_ids in (
        ("req_a", (SPEC_OTHER, SPEC_THIRD)),
        ("req_b", (SPEC_KENYA, SPEC_THIRD)),
    ):
        ambiguous = cast(DatasetRequirement, plan.requirement(requirement_id))
        record = DiscoveryRecord(
            revision=plan_revision(plan),
            tool="search",
            requirement_id=ambiguous.id,
            requirement_key=requirement_revision(ambiguous),
            status=DiscoveryStatus.CANDIDATES,
            spec_ids=spec_ids,
        )
        candidates = tuple(source(spec_id=spec_id, served_count=None) for spec_id in spec_ids)
        save_log(context.state, load_log(context.state).with_record(record, candidates))

    async def discover_source(*, requirement_id: str, state: Any) -> dict[str, object]:
        del state
        return {
            "action": {
                "call": "return_to_planner",
                "arguments": {
                    "kind": "source_ambiguous",
                    "requirement_id": requirement_id,
                    "reason": f"{requirement_id} is ambiguous",
                },
            }
        }

    async def propose_operations(**kwargs: object) -> dict[str, object]:
        raise AssertionError(f"not exercised: {kwargs!r} -- a referral stops the loop first")

    core = dataclasses.replace(
        core, discover_source=discover_source, propose_operations=propose_operations
    )

    result = await run_translate(context.state, core=core)

    assert result["outcome"] == "referred", result
    assert result["referral"]["requirement_id"] == "req_a"
    referral = load_referral(context.state)
    assert referral is not None
    assert (referral.requirement_id, [c.spec_id for c in referral.candidates]) == (
        "req_a",
        [SPEC_OTHER, SPEC_THIRD],
    )
