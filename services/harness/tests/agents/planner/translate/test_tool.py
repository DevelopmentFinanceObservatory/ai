"""Tests for `harness.agents.planner.translate.tool`: proposing, referring, and the translation
`propose_plan` runs.

`propose_operations` and `return_to_planner` are exercised directly, through
`harness.agents.planner.translate.core.build_translator_core`, against a fake tool context: they
are not model-facing tools in their own right, but the same functions
translation (`harness.pipeline.translation.mechanical.run_translate`) drives, and this is what
belongs to this package -- the logic each one runs, independent of who
calls it. Translation's own loop has its own suite,
`tests/pipeline/translation/test_mechanical.py`; the compiler's own checks have
theirs.

Every assertion reads `result["outcome"]`, `result["code"]` or
`result["action"]` -- the typed shape `harness.pipeline.results` defines -- never
a message substring, since the message is prose for a model to read, not a
contract a test pins.

There is no confirmation gate to test here. The translator discovers and
compiles; it retrieves and computes nothing, so the gate stays in the harness
graph, outside this package.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import harness.agents.planner.translate.tool
import harness.pipeline.translation.discovery.discover_source
import harness.pipeline.translation.discovery.groups
import pytest
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.upstream import resolution
from harness.agents.planner import authored as authored_
from harness.agents.planner.authored import authored_answer
from harness.agents.planner.entry_ends import not_ready
from harness.agents.planner.prompt.refusals import translation_problems
from harness.agents.planner.reads.source_reads import compile_on_basis
from harness.agents.planner.submit.alignment.pins import Realignment, save_aligned_pin
from harness.agents.planner.translate import core as core_
from harness.agents.planner.translate.core import (
    ANCHOR_READS_STATE_KEY,
    build_translator_core,
    held_anchor_reads,
)
from harness.agents.planner.translate.repairs import (
    IssueResolution,
    _compile_failure_action,
    issue_resolution,
    permitted_repair,
    referral_payload,
)
from harness.agents.planner.translate.tool import build_translate
from harness.cards.plan_card.sentence_tables import refusal_sentence
from harness.pipeline.compilation.issues import CompileIssue, CompileIssueCode, CompileResult
from harness.pipeline.evidence.entities import resolve_group
from harness.pipeline.results import Outcome, referred
from harness.pipeline.surface.tool_surface import (
    FixtureSurface,
    ProgressCallback,
    ToolCallResult,
    ToolSchema,
    ToolSurfaceUnavailableError,
)
from harness.pipeline.translation.discovery.describe import requirement_revision
from harness.pipeline.translation.discovery.discover_source import build_discover_source
from harness.pipeline.translation.discovery.groups import NamedGroup, name_pinned_groups
from harness.pipeline.translation.discovery.log import DiscoveryRecord, load_log, save_log
from harness.pipeline.translation.mechanical import TranslatorCore
from harness.pipeline.translation.referral import (
    ENTITY_CHOICE_REPAIR,
    Referral,
    ReferralKind,
    load_referral,
    save_referral,
)
from harness.plan.model.decisions import DecisionFixes, PlanStatus
from harness.plan.model.plan import Plan, authored, plan_revision, split_of
from harness.plan.model.requirements import (
    AggregateRequirement,
    AlignedInput,
    AskAnswer,
    Coverage,
    DatasetRequirement,
    Entity,
    FilterRequirement,
    FirstYear,
    GrowthRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    Unit,
    UnsupportedOperation,
    WholeOf,
)
from harness.plan.search.alternatives import DatasetWhole
from harness.plan.search.answer import ANSWER_ENTRY_KEY, outcome_from_answer
from harness.plan.search.envelope import (
    DiscoveryOutcome,
    DiscoveryStatus,
    source_from_spec_block,
)
from harness.plan.shapes.roles import pooling_remedy
from harness.plan.state.plan_slots import (
    ALIGNMENTS_SLOT,
    OPTIONAL_DECLINES_SLOT,
    PIN_SOURCES_SLOT,
    PLAN_STATE_KEY,
    UNSUPPORTED_SLOT,
    WINDOWED_PINS_SLOT,
    AlignedPin,
    PinSource,
    WindowedPin,
    aligned_pins,
    current_discovery_time_left,
    period_window,
)
from harness.plan.state.source_saves import save_read_sources, save_searched_sources
from harness.plan.state.standing import save_found_sources
from harness.plan.terms.operations import Translation
from harness.plan.terms.records import (
    AmbiguousEntityReading,
    AmbiguousSourceReading,
    EntityCandidate,
    EntityKey,
    GroupBy,
    LeftOut,
    MemberIn,
    Period,
    RankAmong,
    RankDirection,
    Reduction,
    RelativePeriod,
    RollingWindow,
    SourceNameCandidate,
)
from harness.plan.terms.workflow import BoundEntity, OpenEntityAxis, SelectedSource

from ....pipeline.translation import conftest as translation_fixtures
from ....pipeline.translation.conftest import FakeCall
from ....support.agents.planner_translation import (
    GOOD_TRANSLATION,
    SPEC_KENYA,
    SPEC_OTHER,
    SPEC_THIRD,
)
from ....support.agents.route5_wholes import (
    block_open_axes,
    compiled_answer,
    described,
    held_part,
    through_route5,
)
from ....support.pipeline.unreachable_surface import unreachable_surface
from ....support.plan.split_plan import SPEC_DEBT_HISTORY, split_draft
from ....support.search_requests import RECORDED_SEARCH_PARTS

DraftFactory = Callable[..., Plan]
RequirementFactory = Callable[..., DatasetRequirement]
DerivedRequirementFactory = Callable[..., AggregateRequirement]
SourceFactory = Callable[..., SelectedSource]

# Fixtures from this suite's conftest, annotated structurally.
ContextHolding = Callable[[Plan], Any]

# The translation tests' fixtures these tests take, found by name.
context_holding = translation_fixtures.context_holding
draft = translation_fixtures.draft
empty_context = translation_fixtures.empty_context
real_schemas = translation_fixtures.real_schemas


class _UnreadableSurface(FixtureSurface):
    def __init__(self, *, retryable: bool = True, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._retryable = retryable

    async def list_tools(self) -> list[ToolSchema]:
        raise ToolSurfaceUnavailableError(
            "could not read the tool surface at 'data-mcp'", retryable=self._retryable
        )


def _grouped(block: dict[str, Any]) -> dict[str, Any]:
    """`block`, a spec block, keeping the `/v2` part route 4 describes its dataset with
    (`described`, stating the axes its family varies along) under
    `ANSWER_ENTRY_KEY`, with the member count of each entity axis it
    leaves open (`block_open_axes`), and naming each set `block` reads as dfo-apis does:
    the set's node (its `ref`, else its registry id), asked for on its column under the
    node's name (`_NODE_NAMES`, else the set's label), the name of the set's published
    total stating `total_of` that node, and each other name on the set's column
    `member_of` it."""
    part = described(block)
    resolved = block.get("resolved") or {}
    part["entity_axes"] = part["entity_axes"] or [
        {"role": _PUBLIC_ROLES.get(axis.column, axis.column), "members": axis.member_count}
        for axis in block_open_axes(resolved)
        if axis.member_count is not None
    ]
    groups = {
        column: {**group, "node": group.get("ref") or group.get("group_id")}
        for column, group in (resolved.get("entity_groups") or {}).items()
        if group.get("ref") or group.get("group_id")
    }
    for name in part["names"]:
        column = str(name.get("about") or "").partition(":")[0]
        group = groups.get(column)
        if group is None:
            continue
        if name["node"] == group.get("total"):
            name["total_of"] = group["node"]
        elif name["node"] != group["node"]:
            name["member_of"] = group["node"]
    named = {name.get("node") for name in part["names"]}
    part["names"].extend(
        {
            "kind": _SET_KINDS.get(column, "place"),
            "about": f"{column}:",
            "node": group["node"],
            "label": _NODE_NAMES.get(group["node"]) or group.get("label") or group["node"],
            "origin": "asked",
        }
        for column, group in groups.items()
        if group["node"] not in named
    )
    return {**block, ANSWER_ENTRY_KEY: part}


# The label dev dfo-apis gives the node of each set the recorded parts read
# (`services/data-mcp/tests/fixtures-v2`, the `series-france-oda-africa` and
# `rank-dac-humanitarian-2023` searches): the graph's name of the node, where a spec
# block labels a set by its published total ("Africa (DAC)") or its registry entry.
_NODE_NAMES = {
    "africa": "Africa",
    "groups/OECD.DAC": "the 32 OECD Development Assistance Committee members",
}

# The kind of a `/v2` name on each role column of a spec block.
_SET_KINDS = {"origin": "provider", "destination": "recipient"}

# The public role of each role column of a spec block a `/v2` part's entity axis states.
_PUBLIC_ROLES = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}


def _described(block: dict[str, Any], definitions: dict[str, dict[str, Any]]) -> ToolCallResult:
    """data-mcp's `resolve_definition` answer to `{spec_id}` for the dataset of `block`, a
    spec block: the route 4 part describing it with its sets named (`_grouped`,
    `compiled_answer`), with the definition route 6 serves for it held in `definitions`,
    which `route5_wholes` serves from a surface holding them."""
    return compiled_answer(_grouped(block), definitions)


def _held(block: dict[str, Any]) -> PinSource:
    """The pin source of `block`'s dataset held as the `/v2` part describing it with its
    sets named (`_grouped`, `held_part`)."""
    return held_part(_grouped(block))


class _CountingSurface(FixtureSurface):
    """A `FixtureSurface` that counts each tool it was asked to call, and each list."""

    def __init__(
        self, *, definitions: dict[str, dict[str, Any]] | None = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.calls: dict[str, int] = {}
        self.listed = 0
        # The definition route 6 serves for each dataset (`route5_wholes`).
        self.definitions = definitions if definitions is not None else {}

    async def list_tools(self) -> list[ToolSchema]:
        self.listed += 1
        return await super().list_tools()

    async def call_tool(
        self,
        *,
        op: str,
        arguments: dict[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        self.calls[op] = self.calls.get(op, 0) + 1
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


def _core(real_schemas: list[ToolSchema]) -> TranslatorCore:
    surface = FixtureSurface(schemas=real_schemas)
    return build_translator_core(surface=surface)


def _discovered(
    context: Any,
    *sources: SelectedSource,
    status: DiscoveryStatus,
    requirement_id: str = "annual_debt_service",
    variable_sent: str | None = None,
    reason: str | None = None,
) -> None:
    """Seed the log as a discovery answer of `status` naming `sources` would have.

    Each source is stamped `searched_as=variable_sent`, as `discover_source` does.
    """
    plan = Plan.model_validate_json(context.state[PLAN_STATE_KEY])
    requirement = plan.requirement(requirement_id)
    assert isinstance(requirement, DatasetRequirement)
    record = DiscoveryRecord(
        revision=plan_revision(plan),
        tool="search",
        requirement_id=requirement_id,
        requirement_key=requirement_revision(requirement),
        status=status,
        spec_ids=tuple(s.spec_id for s in sources),
        variable_sent=variable_sent,
        reason=reason,
    )
    stamped = tuple(s.model_copy(update={"searched_as": variable_sent}) for s in sources)
    save_log(context.state, load_log(context.state).with_record(record, stamped))


def _stored(context: Any) -> Plan:
    return Plan.model_validate_json(context.state[PLAN_STATE_KEY])


def _spec(spec_id: str, sentence: str, **resolved: Any) -> dict[str, Any]:
    """A spec block in the resolve envelope's shape for the dataset `spec_id`, read as
    `sentence` over Kenya in US dollars, 2010 to 2024, unless `resolved` states
    otherwise. The `/v2` part route 4 describes it with, and the definition route 6
    stores for it, derive from it (`_held`, `_described`)."""
    fields: dict[str, Any] = {
        "rendered_sentence": sentence,
        "confidence": "high",
        "coverage": {
            "kind": "exact",
            "has_data": True,
            "window": {"start_year": 2010, "end_year": 2024},
        },
        "stat_vars": {"member_count": 1, "member_count_exact": True, "served_count": 1},
        "entities": [{"role": "recipient", "label": "Kenya", "ref": "country/KEN"}],
        "facets": {"unit": {"basis": "declared_default", "ref": "usd", "label": "US dollars"}},
    }
    return {
        "spec_id": spec_id,
        "resolved": fields | resolved,
        "definition": {
            "schema_version": 1,
            "spec_id": spec_id,
            "identity": {"shape": {"kind": "stat_var", "id": "DebtServicePaid"}},
        },
    }


@pytest.mark.parametrize(
    ("kind", "recorded"),
    [
        (ReferralKind.NO_OPERATION_COVERS, {UnsupportedOperation.NO_OPERATION_COVERS}),
        (ReferralKind.UNSUPPORTED_ASK, {UnsupportedOperation.UNSUPPORTED_ASK}),
        (ReferralKind.NO_DATA, set()),
    ],
)
async def test_translate_records_an_unsupported_referral_the_plan_must_decline(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    context_holding: ContextHolding,
    monkeypatch: pytest.MonkeyPatch,
    kind: ReferralKind,
    recorded: set[UnsupportedOperation],
) -> None:
    referral = Referral(kind=kind, reason="r", requirement_id="annual_debt_service")

    async def run_translate(state: Any, *, core: TranslatorCore) -> dict[str, object]:
        return referred(referral_payload(referral))

    monkeypatch.setattr(harness.agents.planner.translate.tool, "run_translate", run_translate)
    context = context_holding(draft())

    answer = await build_translate(surface=FixtureSurface(schemas=real_schemas))(
        FakeCall(context.state)
    )

    assert answer["kind"] == kind.value
    assert UNSUPPORTED_SLOT.read(context.state) == recorded


async def test_propose_operations_compiles_and_moves_the_plan_to_pending_approval(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(draft())
    _discovered(
        context,
        source(),
        status=DiscoveryStatus.DEFINITE,
        variable_sent="external debt service paid",
    )

    result = await _core(real_schemas).propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    assert result["outcome"] == "ok", result
    assert result["status"] == PlanStatus.PENDING_APPROVAL.value
    assert result["version"] == 1
    assert len(result["revision"]) == 64
    (only_source,) = result["sources"]
    assert only_source["spec_id"] == SPEC_KENYA
    # Always shown, own words or not: the workflow is the record of what was approved.
    assert only_source["searched_as"] == "external debt service paid"
    assert [s["tool"] for s in result["steps"]] == ["data-mcp.get_data", "analysis-mcp.aggregate"]

    stored = _stored(context)
    assert stored.status == PlanStatus.PENDING_APPROVAL
    assert stored.workflow is not None
    assert stored.workflow.sources[0].searched_as == "external debt service paid"
    assert stored.workflow.steps[1].bindings["frame_ref"].from_step == "debt"


@pytest.mark.parametrize("kept_too", [False, True], ids=["left-out", "left-out-and-kept"])
async def test_a_left_out_name_that_fits_several_nodes_is_referred_with_what_it_could_be(
    kept_too: bool,
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    async def resolve(scope: Any) -> Any:
        assert scope == {"names": ["World Bank"]}
        nodes = [
            resolution.AmbiguousCandidate(dcid=dcid, name=name, entity_type="organisation")
            for dcid, name in (("org/IBRD", "World Bank IBRD"), ("org/IDA", "World Bank IDA"))
        ]
        return {"names": {"World Bank": resolution.Ambiguous(candidates=nodes)}}

    plan = draft()
    read, total = plan.evidence_requirements
    without = (LeftOut(name="World Bank", role="donor"),)
    read = read.model_copy(update={"across": ("donor",)})
    total = total.model_copy(update={"without": without})
    steps = (read, total)
    if kept_too:
        kept = (MemberIn(members=without),)
        steps += (FilterRequirement(id="kept", input_id=read.id, predicates=kept),)
    context = context_holding(plan.model_copy(update={"evidence_requirements": steps}))
    _discovered(
        context,
        source(open_entity_axes=(OpenEntityAxis(column="origin", member_count=30),)),
        status=DiscoveryStatus.DEFINITE,
    )
    core = build_translator_core(
        surface=FixtureSurface(schemas=real_schemas), resolve_entities=resolve
    )

    refused = await core.propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )
    action = cast("dict[str, Any]", refused["action"])
    answer = core.return_to_planner(state=context.state, **action["arguments"])

    [said] = translation_problems(cast("dict[str, Any]", answer["referral"]), (total.id,))
    assert (said["step"], said["code"]) == (total.id, "entity_name_ambiguous")
    assert said["fix"] == [
        {
            "name": "World Bank",
            "could_be": [
                {
                    "spec_id": f"{total.id}|donor|World Bank|{refs}",
                    "label": label,
                }
                for refs, label in (
                    ("org/IBRD", "World Bank IBRD"),
                    ("org/IDA", "World Bank IDA"),
                    ("org/IBRD|org/IDA", "Both: World Bank IBRD and World Bank IDA"),
                )
            ],
        }
    ]
    assert "ask" in said["say"]


_TOWN = resolution.ResolvedEntity(dcid="geoId/1724166", name="Energy", entity_type="place_other")


@pytest.mark.parametrize(
    ("name", "found", "node"),
    [
        (
            "United States",
            resolution.ResolvedEntity(
                dcid="country/USA", name="United States", entity_type="country"
            ),
            "country/USA",
        ),
        (
            "Global Fund",
            resolution.Ambiguous(
                candidates=[
                    resolution.AmbiguousCandidate(dcid=dcid, name="Global Fund", entity_type=kind)
                    for dcid, kind in (("org/GF", "organisation"), ("geoId/1", "place_other"))
                ]
            ),
            "org/GF",
        ),
        (
            "Health",
            resolution.NotFound(
                near_matches=[resolution.NearMatch(name="Clinton Health Access Initiative")]
            ),
            None,
        ),
        ("Energy", _TOWN, None),
        (
            "Ohio",
            resolution.Ambiguous(
                candidates=[
                    resolution.AmbiguousCandidate(dcid=dcid, name="Ohio", entity_type="place_other")
                    for dcid in ("geoId/39", "geoId/1755379")
                ]
            ),
            None,
        ),
    ],
    ids=["a-donor", "a-donor-and-a-town", "a-sector", "a-sector-and-a-town", "several-places"],
)
async def test_a_filter_keeps_a_name_only_where_it_is_a_body_on_its_side(
    name: str,
    found: resolution.ResolutionOutcome,
    node: str | None,
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    """The name lookup settles it before approval: a filter that matched no row would run and
    answer with none."""

    async def resolve(scope: Any) -> Any:
        return {"names": {name: found}}

    plan = draft()
    read, total = plan.evidence_requirements
    keep = ({"kind": "member_in", "members": [{"name": name, "role": "donor"}]},)
    steps = (
        read.model_copy(update={"across": ("donor",)}),
        FilterRequirement.model_validate(
            {"id": "kept", "input_id": read.id, "predicates": keep, "decision_ids": ["measure"]}
        ),
        total.model_copy(update={"input_id": "kept"}),
    )
    context = context_holding(plan.model_copy(update={"evidence_requirements": steps}))
    _discovered(
        context,
        source(open_entity_axes=(OpenEntityAxis(column="origin", member_count=30),)),
        status=DiscoveryStatus.DEFINITE,
    )
    core = build_translator_core(
        surface=FixtureSurface(schemas=real_schemas), resolve_entities=resolve
    )
    retrieve, aggregate = GOOD_TRANSLATION["operations"]
    kept = {
        "kind": "filter",
        "id": "kept",
        "requirement_id": "kept",
        "input": retrieve["id"],
        "predicates": keep,
    }
    translation = GOOD_TRANSLATION | {"operations": [retrieve, kept, aggregate | {"input": "kept"}]}

    result = await core.propose_operations(
        translation=Translation.model_validate(translation), state=context.state
    )

    if node is not None:
        assert result["outcome"] == "ok", result
        workflow = _stored(context).workflow
        assert workflow is not None
        (ran,) = [step for step in workflow.steps if step.id == "kept"]
        assert ran.args["predicates"] == [
            {"kind": "category_match", "column": "origin", "values": [node]}
        ]
        return
    action = cast("dict[str, Any]", result["action"])
    answer = core.return_to_planner(state=context.state, **action["arguments"])
    referral = cast("dict[str, Any]", answer["referral"])
    [said] = translation_problems(referral, ("kept",))
    assert (said["step"], referral["constraint"]) == ("kept", "member_unknown")
    assert f"{name!r}: it names no one donor" in said["say"]
    assert "name a member of that side" in said["say"]
    assert "total by sector" in said["say"]


async def test_propose_operations_refuses_while_a_referral_is_pending(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    # No translator tool settles a referral, so no action is offered.
    context = context_holding(draft())
    _discovered(context, source(), status=DiscoveryStatus.DEFINITE)
    save_referral(
        context.state,
        Referral(kind=ReferralKind.NO_DATA, reason="r", requirement_id="annual_debt_service"),
    )

    result = await _core(real_schemas).propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    assert result["outcome"] == "refused"
    assert result["code"] == "referral_pending"
    assert "action" not in result
    assert _stored(context).status == PlanStatus.DRAFT


async def test_propose_operations_notes_a_source_found_under_other_words(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(draft())
    _discovered(
        context, source(), status=DiscoveryStatus.DEFINITE, variable_sent="debt paid abroad"
    )

    result = await _core(real_schemas).propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    (only_source,) = result["sources"]
    assert only_source["searched_as"] == "debt paid abroad"


async def test_a_source_discovery_never_confirmed_does_not_compile(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    # Candidates were recorded, so the source is known to the log; it is still
    # not selectable, because no definite answer named it.
    context = context_holding(draft())
    _discovered(context, source(), source(spec_id=SPEC_OTHER), status=DiscoveryStatus.CANDIDATES)

    result = await _core(real_schemas).propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    assert result["outcome"] == "invalid_input"
    assert result["code"] == "compile_failed"
    assert [issue["code"] for issue in result["detail"]["issues"]] == [
        "source_not_discovered_for_requirement"
    ]
    assert result["action"] == {
        "call": "discover_source",
        "arguments": {"requirement_id": "annual_debt_service"},
    }
    assert _stored(context).status == PlanStatus.DRAFT


async def test_a_mismatched_operation_comes_back_as_operation_mismatch(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(draft())
    _discovered(context, source(), status=DiscoveryStatus.DEFINITE)
    translation = {
        **GOOD_TRANSLATION,
        "operations": [
            GOOD_TRANSLATION["operations"][0],
            {**GOOD_TRANSLATION["operations"][1], "reduction": "mean"},
        ],
    }

    result = await _core(real_schemas).propose_operations(
        translation=Translation.model_validate(translation), state=context.state
    )

    assert result["code"] == "compile_failed"
    assert "operation_mismatch" in {issue["code"] for issue in result["detail"]["issues"]}


async def test_a_failed_proposal_reports_every_issue_at_once(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(draft())
    _discovered(context, source(), status=DiscoveryStatus.DEFINITE)
    translation = {
        "operations": [
            {
                "kind": "retrieve",
                "id": "debt",
                "requirement_id": "annual_debt_service",
                "spec_id": SPEC_KENYA,
            },
            {
                "kind": "aggregate",
                "id": "totals",
                "requirement_id": "annual_totals",
                "input": "ghost",
                "reduction": "sum",
                "group_by": ["period"],
            },
        ],
        "terminal": ["answer"],
    }

    result = await _core(real_schemas).propose_operations(
        translation=Translation.model_validate(translation), state=context.state
    )

    assert result["code"] == "compile_failed"
    assert {issue["code"] for issue in result["detail"]["issues"]} >= {
        "dangling_input",
        "unknown_terminal",
    }


@pytest.mark.parametrize(
    ("requirement_overrides", "source_overrides", "code", "offered"),
    [
        (
            {"period": Period(start=2000, end=2024), "coverage": Coverage(on_missing="fail")},
            {},
            "source_unusable",
            [],
        ),
        (
            {"source": "World Development Indicators"},
            {"provenance_ref": "worldbank/ids", "provenance_label": "World Bank IDS"},
            "source_unusable",
            [SPEC_KENYA],
        ),
    ],
    ids=["period-outside-coverage", "stated-source-not-found"],
)
async def test_an_unmeetable_requirement_comes_back_pointing_at_the_referral(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
    requirement_overrides: dict[str, Any],
    source_overrides: dict[str, Any],
    code: str,
    offered: list[str],
) -> None:
    # Only a stated source that the source found does not name offers the
    # sources discovery found, for the user to take one in its place; a
    # source found for the same search misses a period or a price basis
    # just the same, so those offer nothing.
    unmeetable = requirement(**requirement_overrides)
    context = context_holding(draft(evidence_requirements=[unmeetable, derived_requirement()]))
    _discovered(context, source(**source_overrides), status=DiscoveryStatus.DEFINITE)
    core = _core(real_schemas)

    result = await core.propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    assert [issue["code"] for issue in result["detail"]["issues"]] == [code]
    assert result["action"] == {
        "call": "return_to_planner",
        "arguments": {
            "kind": "requirement_unmeetable",
            "requirement_id": "annual_debt_service",
            "reason": result["detail"]["issues"][0]["reason"],
            **({"source_mismatch": True} if offered else {}),
        },
    }
    handed_back = core.return_to_planner(state=context.state, **result["action"]["arguments"])
    referral = handed_back["referral"]
    assert referral["kind"] == "requirement_unmeetable"
    assert [candidate["spec_id"] for candidate in referral["candidates"]] == offered
    assert referral.get("source_mismatch", False) is bool(offered)


async def test_a_stated_unit_its_source_is_known_not_to_serve_is_priced_before_the_compile(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    # The requirement states constant 2015 US dollars and discovery found a
    # source in current US dollars. Pricing moves the read to the series
    # requesting the stated unit, as it moves any read whose source is known
    # to be in another unit, and no series serves it here; the referral
    # names the requirement and offers nothing.
    unmeetable = requirement(unit=Unit(currency="USD", prices="constant", base_year=2015))
    context = context_holding(draft(evidence_requirements=[unmeetable, derived_requirement()]))
    _discovered(context, source(unit_ref="SDG_CU_USD"), status=DiscoveryStatus.DEFINITE)
    core = _core(real_schemas)

    result = await core.propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    assert result["code"] == "compile_failed"
    refusal = result["detail"]["refusal"]
    assert refusal["requirement_id"] == "annual_debt_service"
    told = result["action"]["arguments"]["unit_refused"]
    assert told["cause"] and told["way_on"]
    assert result["action"] == {
        "call": "return_to_planner",
        "arguments": {
            "kind": "requirement_unmeetable",
            "requirement_id": "annual_debt_service",
            "reason": refusal["reason"],
            "stop_code": "unit_not_served",
            "unit_refused": told,
        },
    }
    handed_back = core.return_to_planner(state=context.state, **result["action"]["arguments"])
    referral = handed_back["referral"]
    assert referral["kind"] == "requirement_unmeetable"
    assert referral["candidates"] == []
    assert referral["unit_refused"] == told


async def test_a_proposal_failing_only_on_structure_closes_as_an_internal_failure(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(draft())
    _discovered(context, source(), status=DiscoveryStatus.DEFINITE)
    translation = {**GOOD_TRANSLATION, "terminal": ["answer"]}

    result = await _core(real_schemas).propose_operations(
        translation=Translation.model_validate(translation), state=context.state
    )

    assert result["code"] == "compile_failed"
    assert result["action"]["arguments"]["kind"] == "internal_failure"


@pytest.mark.parametrize(
    ("plan_overrides", "expected_code"),
    [
        ({"status": PlanStatus.PENDING_APPROVAL}, "plan_not_draft"),
        ({"evidence_requirements": []}, "invalid_plan"),
    ],
    ids=["not-a-draft", "no-requirements"],
)
async def test_propose_operations_refuses_a_plan_it_cannot_translate(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    plan_overrides: dict[str, Any],
    expected_code: str,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(draft(**plan_overrides))

    result = await _core(real_schemas).propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    assert result["code"] == expected_code


async def test_propose_operations_without_a_plan_returns_an_error(
    real_schemas: list[ToolSchema],
    empty_context: Any,
) -> None:
    result = await _core(real_schemas).propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=empty_context.state
    )

    assert result["code"] == "plan_missing"


@pytest.mark.parametrize(
    ("retryable", "code"), [(True, "surface_unavailable"), (False, "operation_unsupported")]
)
async def test_an_unreadable_surface_is_an_error_and_keeps_the_draft(
    retryable: bool,
    code: str,
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(draft())
    _discovered(context, source(), status=DiscoveryStatus.DEFINITE)
    core = build_translator_core(
        surface=_UnreadableSurface(retryable=retryable, schemas=real_schemas)
    )

    result = await core.propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    assert result["code"] == code
    assert _stored(context).status == PlanStatus.DRAFT


async def test_a_surface_that_is_down_is_an_error_the_planner_can_retry(
    draft: DraftFactory, source: SourceFactory, context_holding: ContextHolding
) -> None:
    context = context_holding(draft())
    _discovered(context, source(), status=DiscoveryStatus.DEFINITE)
    core = build_translator_core(surface=unreachable_surface())

    result = await core.propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    assert result["code"] == "surface_unavailable"
    assert _stored(context).status == PlanStatus.DRAFT


def test_return_to_planner_attaches_the_candidates_discovery_recorded(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(draft())
    _discovered(
        context,
        source(spec_id=SPEC_OTHER),
        source(spec_id=SPEC_THIRD),
        status=DiscoveryStatus.CANDIDATES,
    )

    result = _core(real_schemas).return_to_planner(
        kind=ReferralKind.SOURCE_AMBIGUOUS,
        reason="two series report debt service for Kenya",
        requirement_id="annual_debt_service",
        state=context.state,
    )

    assert result["outcome"] == "referred"
    referral = result["referral"]
    assert referral["kind"] == "source_ambiguous"
    assert [c["spec_id"] for c in referral["candidates"]] == [SPEC_OTHER, SPEC_THIRD]
    assert _stored(context).status == PlanStatus.DRAFT
    assert load_referral(context.state).kind is ReferralKind.SOURCE_AMBIGUOUS


def test_return_to_planner_attaches_the_candidates_for_a_kind_sent_as_a_string(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    # A tool receives the raw JSON value, so a model naming this kind sends
    # the string, not the member. The sibling test above passes the member and
    # so never exercised the path a real call takes: the candidates were left
    # off and `Referral` then refused the referral for carrying none, which no
    # amount of retrying by the model could fix.
    context = context_holding(draft())
    _discovered(
        context,
        source(spec_id=SPEC_OTHER),
        source(spec_id=SPEC_THIRD),
        status=DiscoveryStatus.CANDIDATES,
    )

    result = _core(real_schemas).return_to_planner(
        kind="source_ambiguous",
        reason="two series report debt service for Kenya",
        requirement_id="annual_debt_service",
        state=context.state,
    )

    assert result["outcome"] == "referred", result
    assert [c["spec_id"] for c in result["referral"]["candidates"]] == [SPEC_OTHER, SPEC_THIRD]
    assert load_referral(context.state).kind is ReferralKind.SOURCE_AMBIGUOUS


def test_return_to_planner_attaches_no_datas_nearest_sources_and_reason(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(draft())
    _discovered(
        context,
        source(spec_id=SPEC_OTHER),
        status=DiscoveryStatus.NO_DATA,
        reason="no_observations",
    )

    result = _core(real_schemas).return_to_planner(
        kind=ReferralKind.NO_DATA,
        reason="no series matches the ask as stated",
        requirement_id="annual_debt_service",
        state=context.state,
    )

    assert result["outcome"] == "referred"
    referral = result["referral"]
    assert referral["kind"] == "no_data"
    assert referral["no_data_reason"] == "no_observations"
    # Described, so the planner can read it for context; not named, so it
    # cannot be pinned without a fresh search of its own.
    (candidate,) = referral["candidates"]
    assert "spec_id" not in candidate
    assert load_referral(context.state).no_data_reason == "no_observations"


def test_return_to_planner_carries_no_candidates_when_no_data_found_no_nearest_series(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    context_holding: ContextHolding,
) -> None:
    # The nearest-series relaxation can come back empty: a `no_data` referral
    # is telling the truth then, not failing to look.
    context = context_holding(draft())
    _discovered(context, status=DiscoveryStatus.NO_DATA, reason="entity_not_resolved")

    result = _core(real_schemas).return_to_planner(
        kind=ReferralKind.NO_DATA,
        reason="the entity itself never resolved",
        requirement_id="annual_debt_service",
        state=context.state,
    )

    assert result["outcome"] == "referred"
    assert result["referral"]["candidates"] == []
    assert result["referral"]["no_data_reason"] == "entity_not_resolved"


def test_a_kind_the_vocabulary_does_not_hold_is_refused(
    real_schemas: list[ToolSchema], draft: DraftFactory, context_holding: ContextHolding
) -> None:
    context = context_holding(draft())

    result = _core(real_schemas).return_to_planner(
        kind="source_is_a_bit_odd",
        reason="something the vocabulary has no word for",
        requirement_id="annual_debt_service",
        state=context.state,
    )

    assert result["outcome"] == "invalid_input"
    assert result["code"] == "invalid_referral"
    assert load_referral(context.state) is None


def test_a_source_is_ambiguous_only_when_discovery_said_so(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    source: SourceFactory,
    context_holding: ContextHolding,
) -> None:
    context = context_holding(draft())
    _discovered(context, source(), status=DiscoveryStatus.DEFINITE)

    result = _core(real_schemas).return_to_planner(
        kind=ReferralKind.SOURCE_AMBIGUOUS,
        reason="r",
        requirement_id="annual_debt_service",
        state=context.state,
    )

    assert result["code"] == "no_candidates_recorded"


def test_return_to_planner_logs_an_internal_failure_under_the_reference_it_carries(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    context_holding: ContextHolding,
    caplog: pytest.LogCaptureFixture,
) -> None:
    context = context_holding(draft())

    with caplog.at_level("ERROR", logger="harness.agents.planner.translate.core"):
        result = _core(real_schemas).return_to_planner(
            kind=ReferralKind.INTERNAL_FAILURE, reason="cycle: r", state=context.state
        )

    referral = result["referral"]
    assert referral["outcome"] == "internal"
    assert referral["reference"] in caplog.text
    assert "cycle: r" in caplog.text
    assert load_referral(context.state).reference == referral["reference"]


def test_return_to_planner_refuses_a_requirement_the_plan_lacks(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    context_holding: ContextHolding,
) -> None:
    result = _core(real_schemas).return_to_planner(
        kind=ReferralKind.NO_DATA,
        reason="r",
        requirement_id="population",
        state=context_holding(draft()).state,
    )

    assert result["code"] == "requirement_unknown"


def test_return_to_planner_refuses_a_referral_that_names_the_wrong_thing(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    context_holding: ContextHolding,
) -> None:
    result = _core(real_schemas).return_to_planner(
        kind=ReferralKind.NO_DATA, reason="r", state=context_holding(draft()).state
    )

    assert result["code"] == "invalid_referral"


def test_return_to_planner_without_a_plan_returns_an_error(
    real_schemas: list[ToolSchema], empty_context: Any
) -> None:
    result = _core(real_schemas).return_to_planner(
        kind=ReferralKind.DISCOVERY_BUDGET_EXHAUSTED, reason="r", state=empty_context.state
    )

    assert result["code"] == "plan_missing"


def test_return_to_planner_refuses_a_plan_that_is_no_longer_a_draft(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    context_holding: ContextHolding,
) -> None:
    # A plan a successful compile moved on cannot have a referral written over it.
    context = context_holding(draft(status=PlanStatus.PENDING_APPROVAL))

    result = _core(real_schemas).return_to_planner(
        kind=ReferralKind.DISCOVERY_BUDGET_EXHAUSTED, reason="r", state=context.state
    )

    assert result["outcome"] == "refused"
    assert result["code"] == "plan_not_draft"
    assert load_referral(context.state) is None


def test_a_source_issue_points_at_discovery() -> None:
    issues = [
        CompileIssue(
            code=CompileIssueCode.SOURCE_UNSELECTED,
            reason="r",
            requirement_id="annual_debt_service",
        )
    ]

    action = _compile_failure_action(issues, requirement_of={})

    assert action is not None
    assert action.call == "discover_source"
    assert action.arguments == {"requirement_id": "annual_debt_service"}


@pytest.mark.parametrize(
    "code", [CompileIssueCode.NO_CAPABILITY, CompileIssueCode.FRAME_UNIT_UNBOUND]
)
def test_an_uncovered_operation_refers_its_requirement_as_unsupported_before_a_repair(
    code: CompileIssueCode,
) -> None:
    issues = [
        CompileIssue(code=CompileIssueCode.FRAME_UNITS_DIFFER, reason="repair", operation_id="op"),
        CompileIssue(code=code, reason="r", operation_id="op", requirement_id="side"),
    ]

    action = _compile_failure_action(issues, requirement_of={"op": "req"})

    assert action.call == "return_to_planner"
    assert action.arguments == {
        "kind": "no_operation_covers",
        "requirement_id": "req",
        "reason": "r",
    }
    assert action.needs == ()


@pytest.mark.parametrize(
    ("code", "resolution"),
    [
        (CompileIssueCode.COUNTRY_NOT_LISTED, IssueResolution.REPAIR),
        (CompileIssueCode.SECTOR_UNDIVIDED, IssueResolution.REPAIR),
        (CompileIssueCode.SECTOR_UNSPLIT, IssueResolution.REPAIR),
        (CompileIssueCode.SHARE_UNITS_DIFFER, IssueResolution.REPAIR),
        (CompileIssueCode.QUOTIENT_AXIS_REQUIRED, IssueResolution.REPAIR),
        (CompileIssueCode.QUOTIENT_KEY_UNKNOWN, IssueResolution.REPAIR),
        (CompileIssueCode.FRAME_UNIT_UNBOUND, IssueResolution.UNSUPPORTED),
        (CompileIssueCode.FRAME_PRICE_BASES_DIFFER, IssueResolution.REPAIR),
        (CompileIssueCode.FRAME_UNITS_IRRECONCILABLE, IssueResolution.UNMEETABLE),
    ],
)
def test_a_compile_code_resolves_one_way(
    code: CompileIssueCode, resolution: IssueResolution
) -> None:
    """An answer listing no countries, a share's unit pair, a quotient's key and a
    pair of price bases are repaired; a unit-less side no operation pairs stays unsupported; a pinned
    side that no unit pairs with the other goes to the user."""
    assert issue_resolution(code) is resolution


def test_a_share_refused_on_its_units_refers_a_repair_naming_quotient_of() -> None:
    issue = CompileIssue(code=CompileIssueCode.SHARE_UNITS_DIFFER, reason="r", operation_id="op")

    action = _compile_failure_action([issue], requirement_of={"op": "per_head"})

    assert action.arguments["kind"] == "requirement_needs_repair"
    assert action.arguments["requirement_id"] == "per_head"
    assert action.arguments["constraint"] == "share_units_differ"
    assert "`quotient_of`" in str(action.arguments["repair"])


@pytest.mark.parametrize(
    "code", [CompileIssueCode.QUOTIENT_AXIS_REQUIRED, CompileIssueCode.QUOTIENT_KEY_UNKNOWN]
)
def test_a_quotients_key_repair_names_both_of_its_axes(code: CompileIssueCode) -> None:
    repair = permitted_repair(code)

    assert "`axis`" in repair
    assert "`denominator_axis`" in repair


@pytest.mark.parametrize(
    ("code", "one_figure"),
    [(CompileIssueCode.SHARE_AXIS_REQUIRED, True), (CompileIssueCode.ENTITY_REQUIRED, False)],
)
def test_a_side_pooling_members_is_repaired_as_its_reader_takes_them(
    code: CompileIssueCode, one_figure: bool
) -> None:
    """An un-keyed share pools each side per year or into one figure. A whole
    side of any other calculation pools per year: the repair cannot see the
    calculation, so it leaves one figure to the issue's reason."""
    repair = permitted_repair(code)

    assert repair.endswith(pooling_remedy(one_figure=one_figure, each_side=True))


@pytest.mark.parametrize("code", list(CompileIssueCode))
def test_every_compile_issue_code_closes_on_one_well_formed_outcome(
    code: CompileIssueCode,
) -> None:
    """Each code resolves, alone, to a discovery retry or to a referral that
    validates with one of the closed outcomes; a repair carries its permitted
    change."""
    issue = CompileIssue(code=code, reason="r", operation_id="op", requirement_id="req")

    action = _compile_failure_action([issue], requirement_of={})

    if issue_resolution(code) is IssueResolution.DISCOVER_AGAIN:
        assert action.call == "discover_source"
        return
    arguments = dict(action.arguments or {})
    if arguments["kind"] == ReferralKind.INTERNAL_FAILURE:
        arguments["reference"] = "0123456789ab"
    referral = Referral.model_validate(arguments)
    expected = {
        IssueResolution.INTERNAL: Outcome.INTERNAL,
        IssueResolution.UNSUPPORTED: Outcome.UNSUPPORTED,
        IssueResolution.UNMEETABLE: Outcome.INVALID_INPUT,
        IssueResolution.REPAIR: Outcome.INVALID_INPUT,
    }
    assert referral.outcome is expected[issue_resolution(code)]
    assert (referral.kind is ReferralKind.REQUIREMENT_NEEDS_REPAIR) == (
        issue_resolution(code) is IssueResolution.REPAIR
    )


@pytest.mark.parametrize(
    ("code", "about", "recorded"),
    [
        (
            CompileIssueCode.FRAME_UNITS_IRRECONCILABLE,
            "annual_debt_service",
            {UnsupportedOperation.NO_OPERATION_COVERS},
        ),
        (CompileIssueCode.SOURCE_UNUSABLE, "multilateral", set()),
    ],
)
async def test_a_pair_no_unit_reconciles_refers_its_pinned_side_and_earns_a_decline(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    context_holding: ContextHolding,
    monkeypatch: pytest.MonkeyPatch,
    code: CompileIssueCode,
    about: str,
    recorded: set[UnsupportedOperation],
) -> None:
    """An irreconcilable pair closes before another unmeetable issue listed
    first, asks the user about the pinned side's requirement, and records the
    `no_operation_covers` a later decline of the pair rests on as optional, for
    the rest of the planner entry, which no later plan owes. The referral's
    reason names that decline, which the planner reads to decline the ask."""
    issues = (
        CompileIssue(
            code=CompileIssueCode.SOURCE_UNUSABLE, reason="r", requirement_id="multilateral"
        ),
        CompileIssue(code=code, reason="r", operation_id="totals", requirement_id=about),
    )
    monkeypatch.setattr(
        core_,
        "compile_plan",
        lambda **_: CompileResult(issues=issues),
    )
    context = context_holding(draft())

    result = await _core(real_schemas).propose_operations(
        translation=Translation.model_validate(GOOD_TRANSLATION), state=context.state
    )

    assert result["action"]["call"] == "return_to_planner"
    assert result["action"]["arguments"]["kind"] == "requirement_unmeetable"
    assert result["action"]["arguments"]["requirement_id"] == about
    assert OPTIONAL_DECLINES_SLOT.read(context.state) == recorded
    assert UNSUPPORTED_SLOT.read(context.state) == set()
    reason = result["action"]["arguments"]["reason"]
    assert {
        operation for operation in UnsupportedOperation if operation.value in reason
    } == recorded
    # The pair is named by the requirement its operation carries out.
    assert result["action"]["arguments"].get("unreconciled") == (
        "annual_totals" if recorded else None
    )


def test_a_source_issue_is_tried_before_an_unmeetable_one() -> None:
    issues = [
        CompileIssue(code=CompileIssueCode.SOURCE_UNUSABLE, reason="r", requirement_id="a"),
        CompileIssue(code=CompileIssueCode.SOURCE_UNSELECTED, reason="r", requirement_id="b"),
    ]

    action = _compile_failure_action(issues, requirement_of={})

    assert action is not None
    assert action.call == "discover_source"
    assert action.arguments == {"requirement_id": "b"}


def test_a_structural_issue_closes_as_an_internal_failure_before_a_repair() -> None:
    issues = [
        CompileIssue(code=CompileIssueCode.ENTITY_REQUIRED, reason="r", operation_id="cmp"),
        CompileIssue(code=CompileIssueCode.CYCLE, reason="loop", operation_id="op"),
    ]

    action = _compile_failure_action(issues, requirement_of={})

    assert action.arguments == {"kind": "internal_failure", "reason": "cycle: loop"}


# The France to Africa turn: the pin is France's aid to Africa, its recipients
# closed to the group, and the requirement asks for every recipient.
SPEC_AFRICA = "spec_fb3cc27e" + "0" * 24
_AFRICA_BLOCK = _spec(
    SPEC_AFRICA,
    "France's gross disbursements to the 59 countries and territories in Africa",
    coverage={"kind": "exact", "has_data": True, "window": {"start_year": 2015, "end_year": 2024}},
    entities=[
        {"role": "origin", "label": "France", "ref": "country/FRA"},
        {"role": "destination", "label": "Ghana", "ref": "country/GHA"},
        {"role": "destination", "label": "Kenya", "ref": "country/KEN"},
    ],
    entity_groups={"destination": {"label": "Africa", "ref": "africa"}},
)


_GROUP_CLOSED = {"destination": {"label": "Africa", "ref": "africa"}}


@pytest.mark.parametrize(
    ("entity_groups", "group_by", "named"),
    [
        (_GROUP_CLOSED, (GroupBy.PERIOD,), True),
        ({}, (GroupBy.PERIOD,), False),
        (_GROUP_CLOSED, (GroupBy.ENTITY, GroupBy.PERIOD), False),
        (_GROUP_CLOSED, (), True),
    ],
    ids=["group-closed", "member-closed", "summed-per-entity", "summed-to-one-figure"],
)
async def test_translate_names_the_group_a_pin_holds_across_to_and_keeps_the_pin(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    decision: Callable[..., Any],
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
    caplog: pytest.LogCaptureFixture,
    entity_groups: dict[str, Any],
    group_by: tuple[GroupBy, ...],
    named: bool,
) -> None:
    """A pin closed to Africa under `across: recipient` compiles with Africa named, no search.

    The rest stay a referral, searched for again with every recipient asked
    for. A pin closed to named members alone: widening it to every recipient
    changes the scope, which the planner decides. A total per donor: France
    summed over its open recipients is one series, and Africa named would
    keep one per African recipient.
    """
    france = [Entity(name="France", role="donor")]
    decision_ids = ["measure"]
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_AFRICA)],
            evidence_requirements=[
                requirement(
                    measure="official development assistance",
                    decision_ids=decision_ids,
                    entities=france,
                    across=("recipient",),
                    source_spec_id=SPEC_AFRICA,
                    unit=None,
                ),
                derived_requirement(group_by=group_by),
            ],
        )
    )
    block = _AFRICA_BLOCK | {
        "resolved": _AFRICA_BLOCK["resolved"] | {"entity_groups": entity_groups}
    }
    PIN_SOURCES_SLOT.write(context.state, {SPEC_AFRICA: _held(block)})
    surface = _CountingSurface(schemas=real_schemas)

    with caplog.at_level(logging.INFO, logger="harness.pipeline.translation.discovery.groups"):
        answer = await build_translate(surface=surface)(FakeCall(context.state))

    stored = _stored(context)
    pinned = stored.requirement("annual_debt_service")
    assert isinstance(pinned, DatasetRequirement)
    assert pinned.source_spec_id == SPEC_AFRICA
    left_as_it_was = [
        record.getMessage()
        for record in caplog.records
        if "does not validate" in record.getMessage()
    ]
    assert not left_as_it_was
    if not named:
        assert surface.calls.get("search") == 1
        assert "named_in_place_of_across" not in answer
        assert pinned.across == ("recipient",)
        assert [*pinned.entities] == france
        return
    assert "search" not in surface.calls
    assert answer["outcome"] == Outcome.OK.value, answer
    assert answer["named_in_place_of_across"] == [
        {
            "requirement_id": "annual_debt_service",
            "entity": {"name": "Africa", "role": "recipient", "dcid": "africa"},
            "across": "recipient",
        }
    ]
    assert (stored.version, stored.status) == (1, PlanStatus.PENDING_APPROVAL)
    assert pinned.across == ()
    assert [*pinned.entities] == [*france, Entity(name="Africa", role="recipient", dcid="africa")]
    assert stored.workflow is not None
    assert [source.spec_id for source in stored.workflow.sources] == [SPEC_AFRICA]


# DAC1 grant equivalents over 2015-2024 with all 50 providers left open on `origin`
# and no entity resolved.
SPEC_OPEN_DONORS = "spec_944230c2" + "0" * 24
_OPEN_DONORS_BLOCK = _spec(
    SPEC_OPEN_DONORS,
    "Grant equivalents from 50 providers for official development assistance",
    coverage={"kind": "exact", "has_data": True, "window": {"start_year": 2015, "end_year": 2024}},
    entities=[],
    role_axis_facts=[{"role": "origin", "member_count": 50}],
)


class _SearchRecordingSurface(_CountingSurface):
    """A `_CountingSurface` that keeps the parts of every `search` it was asked to make."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.searched: list[object] = []

    async def call_tool(
        self,
        *,
        op: str,
        arguments: dict[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if op == "search":
            self.searched.append(arguments.get("parts"))
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


@pytest.mark.parametrize(
    ("entities", "across", "searched"),
    [
        ([Entity(name="Japan", role="donor"), Entity(name="Italy", role="donor")], (), True),
        ([], ("donor",), False),
    ],
    ids=["donors-named", "donors-across"],
)
async def test_a_pin_leaving_open_the_side_its_names_sit_on_is_searched_with_them(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
    entities: list[Entity],
    across: tuple[str, ...],
    searched: bool,
) -> None:
    """Ten donors named on a pin holding every donor open would fail at run time, one
    `entity_missing` each. The pin is searched again with the donors as donors, so the
    source approved binds them. A pin read across every donor is honoured as it is."""
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_OPEN_DONORS)],
            evidence_requirements=[
                requirement(
                    measure="official development assistance",
                    entities=entities,
                    across=across,
                    source_spec_id=SPEC_OPEN_DONORS,
                    unit=None,
                ),
                derived_requirement(),
            ],
        )
    )
    PIN_SOURCES_SLOT.write(context.state, {SPEC_OPEN_DONORS: _held(_OPEN_DONORS_BLOCK)})
    surface = _SearchRecordingSurface(schemas=real_schemas)

    await through_route5(
        surface, context.state, build_translate(surface=surface)(FakeCall(context.state))
    )

    if not searched:
        assert surface.searched == []
        return
    ((part,),) = surface.searched
    assert part["entities"] == [{"text": entity.name, "role": "donor"} for entity in entities]


@pytest.mark.parametrize(
    ("entity_groups", "named"), [(_GROUP_CLOSED, True), ({}, False)], ids=["named", "set-aside"]
)
async def test_translate_resolves_a_pinned_identity_on_record_once(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
    entity_groups: dict[str, Any],
    named: bool,
) -> None:
    """The group rewrite and discovery both read the pin's identity on record, off one resolve,
    and so does the next translation of the plan, as a switch or an amendment translates it
    again. Each translation lists the surface once."""
    pinned = requirement(
        measure="official development assistance",
        entities=[Entity(name="France", role="donor")],
        across=("recipient",),
        source_spec_id=SPEC_AFRICA,
        unit=None,
    )
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_AFRICA)],
            evidence_requirements=[pinned, derived_requirement()],
        )
    )
    identity = {"seed": "africa", "requested_window": period_window(pinned.period)}
    WINDOWED_PINS_SLOT.write(
        context.state,
        [WindowedPin(spec_id=SPEC_AFRICA, identity=identity, windowed_from=SPEC_OTHER)],
    )
    block = _AFRICA_BLOCK | {
        "resolved": _AFRICA_BLOCK["resolved"] | {"entity_groups": entity_groups}
    }
    definitions: dict[str, dict[str, Any]] = {}
    surface = _CountingSurface(
        schemas=real_schemas,
        responses={"resolve_definition": _described(block, definitions)},
        definitions=definitions,
    )

    translate = build_translate(surface=surface)
    answer = await through_route5(surface, context.state, translate(FakeCall(context.state)))

    assert surface.calls["resolve_definition"] == 1
    # Only a translation that reaches a compile lists the surface. The set-aside one
    # goes back before it.
    assert surface.listed == int(named), answer
    assert ("named_in_place_of_across" in answer) is named

    translated = context.state[PLAN_STATE_KEY]
    context.state[PLAN_STATE_KEY] = draft(
        decisions=[pinning_decision(SPEC_AFRICA)],
        evidence_requirements=[pinned, derived_requirement()],
    ).model_dump_json()
    again = await through_route5(surface, context.state, translate(FakeCall(context.state)))

    assert surface.calls["resolve_definition"] == 1
    assert surface.listed == 2 * int(named)
    assert again == answer
    assert context.state[PLAN_STATE_KEY] == translated


# Dev Search's parts for named sets: each task's search part (`searches`) and
# its answer to `resolve_definition` for an identity it minted (`replies`).
_NAMED_SETS = json.loads(
    (Path(__file__).parents[3] / "fixtures" / "agents" / "search_named_sets.json").read_text()
)


def _searched(task: str) -> DiscoveryOutcome:
    """What discovery reads of dev Search's answer to `task`'s search: the `/v2` part
    describing the dataset it found (`_described`), read as discovery reads it
    (`outcome_from_answer`) with the part the search sent."""
    answer = _described(_NAMED_SETS["searches"][task]["spec"], {})
    return outcome_from_answer(
        (answer.meta or {})[SEARCH_ANSWER_META_KEY], request=RECORDED_SEARCH_PARTS[task]
    )


def _recorded_task(words: Sequence[str]) -> str | None:
    """The recorded eval task whose search sent the entity `words`, each matched,
    case-folded, to the text or name of one of its entity rows in turn; `None` when no
    recorded search sent them."""
    asked = [word.casefold() for word in words]
    for task, part in RECORDED_SEARCH_PARTS.items():
        rows = part.get("entities", [])
        if task in _NAMED_SETS["searches"] and len(rows) == len(asked):
            said = [
                {str(row[key]).casefold() for key in ("text", "name") if key in row} for row in rows
            ]
            if all(word in one for word, one in zip(asked, said, strict=True)):
                return task
    return None


class _WordsSearchSurface(_SearchRecordingSurface):
    """A `_SearchRecordingSurface` whose `search` answers as dev Search answered the
    words it sends: the `/v2` part recorded for a search that sent the same entity words
    (`_recorded_task`), else a `no_data` part refusing `entity_not_resolved`, Search's
    answer to words it reads as no node."""

    async def call_tool(
        self,
        *,
        op: str,
        arguments: dict[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        if op != "search":
            return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        self.searched.append(arguments.get("parts"))
        self.calls[op] = self.calls.get(op, 0) + 1
        parts = arguments.get("parts")
        (part,) = parts if isinstance(parts, list) else [{}]
        words = [str(row.get("text")) for row in part.get("entities", [])]
        task = _recorded_task(words)
        if task is not None:
            return _described(_NAMED_SETS["searches"][task]["spec"], self.definitions)
        refused = {
            "index": 0,
            "status": "no_data",
            "names": [],
            "alternatives": [],
            "refusal": {"code": "entity_not_resolved"},
        }
        return ToolCallResult(
            is_error=False,
            meta={SEARCH_ANSWER_META_KEY: {"release": "a" * 64, "parts": [refused]}},
        )


@pytest.mark.parametrize(
    ("case", "held", "entities", "period", "named", "searched_again"),
    [
        pytest.param(
            "dac-members",
            "log",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            False,
            id="dac-read-as-members",
        ),
        pytest.param(
            "dac-members",
            "log",
            [Entity(name="DAC countries", role="donor", members=True)],
            Period(start=2019, end=2023),
            None,
            True,
            id="dac-searched-again-by-the-label-of-a-reading-the-row-did-not-bind",
        ),
        pytest.param(
            "dac-members",
            "log",
            [Entity(name="DAC", role="donor", members=True)],
            Period(start=2019, end=2023),
            None,
            True,
            id="dac-searched-again-by-words-search-never-read",
        ),
        pytest.param(
            "dac-members",
            "log-of-this-draft",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            True,
            id="dac-searched-again-past-rows-a-search-for-this-draft-bound",
        ),
        pytest.param(
            "dac-members",
            "log-rebound-by-this-draft",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            False,
            id="dac-by-the-rows-an-earlier-draft-bound-before-this-draft-searched-again",
        ),
        pytest.param(
            "dac-members",
            "log-rowless-then-rebound-by-this-draft",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            True,
            id="dac-searched-again-past-no-rows-an-earlier-draft-bound",
        ),
        pytest.param(
            "dac-members",
            "log-under-a-rowless-pin",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            False,
            id="dac-read-past-a-later-pin-with-no-rows",
        ),
        pytest.param(
            "dac-members",
            "log-under-a-rowless-resolve",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            True,
            id="dac-searched-again-past-a-resolve-with-no-refs-over-rows-this-draft-bound",
        ),
        pytest.param(
            "dac-members",
            "log-of-other-parties",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            True,
            id="dac-searched-again-past-rows-binding-other-parties",
        ),
        pytest.param(
            "dac-members",
            "log-of-the-set-then-other-parties",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            False,
            id="dac-by-the-rows-binding-it-past-later-rows-binding-other-parties",
        ),
        pytest.param(
            "dac-members",
            "found-by-a-wordless-read",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            False,
            id="dac-by-the-block-a-wordless-read-found",
        ),
        pytest.param(
            "dac-members",
            "found-beside-a-search-for-this-draft",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            False,
            id="dac-by-the-block-a-wordless-read-found-beside-a-search-for-this-draft",
        ),
        pytest.param(
            "dac-members",
            "found-then-searched-by-this-draft",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            False,
            id="dac-by-the-block-a-wordless-read-found-kept-past-a-search-for-this-draft",
        ),
        pytest.param(
            "dac-members",
            "found-by-this-draft",
            [Entity(name="Development Assistance Committee", role="donor", members=True)],
            Period(start=2019, end=2023),
            {"Development Assistance Committee": ("groups/OECD.DAC", None, None)},
            True,
            id="dac-searched-again-past-the-block-a-search-for-this-draft-found",
        ),
        pytest.param(
            "africa-node",
            "log",
            [Entity(name="Africa", role="recipient", members=True)],
            Period(start=2021, end=2021),
            {"Africa": ("africa", None, None)},
            False,
            id="africa-at-its-node",
        ),
        pytest.param(
            "africa-node",
            "log",
            [Entity(name="Africa (DAC)", role="recipient", members=True)],
            Period(start=2021, end=2021),
            None,
            True,
            id="africa-node-searched-again-by-the-label-of-its-dac-total",
        ),
        pytest.param(
            "africa-total-windowed",
            "block",
            [Entity(name="France", role="donor"), Entity(name="Africa", role="recipient")],
            Period(start=2015, end=2024),
            {"France": None, "Africa": ("africa", "DACAfrica", None)},
            False,
            id="africa-as-its-total-over-a-windowed-copy",
        ),
        pytest.param(
            "africa-total-windowed",
            "log",
            [Entity(name="France", role="donor"), Entity(name="Africa", role="recipient")],
            Period(start=2015, end=2024),
            {"France": None, "Africa": ("africa", "DACAfrica", None)},
            False,
            id="africa-as-its-total-over-a-windowed-copy-with-no-block",
        ),
    ],
)
async def test_translate_names_a_pinned_set_by_the_rows_its_search_bound(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
    case: str,
    held: str,
    entities: list[Entity],
    period: Period,
    named: dict[str, tuple[str | None, str | None, str | None] | None] | None,
    searched_again: bool,
) -> None:
    """A pin is read from Search's answer for its identity on record, which has no
    words and so binds no rows, and labels each set by Search's one rule ("OECD
    Development Assistance Committee", "Africa (DAC)"). The source keeps the rows
    the search that found the dataset bound, which name the sets the requirement
    asks for. A name that is no row's identity or text names none (`named`
    `None`), even a label Search mapped to a row's words: "DAC countries" and
    "Africa (DAC)" label each set's published total, a reading these rows did not
    bind. A windowed copy takes them from the record of the
    pin it was copied from: its block, else (`held` "log") this session's discovery
    log for an earlier draft, as that draft's search bound them whatever a later
    search for the same requirement bound, and past a later pin whose source holds
    no rows. A search for the draft being translated is passed over, since its
    requirements are discovered concurrently, and so is the block it found: a found
    block is read unless a search for this draft wrote its rows, and rows a scope
    read wrote stand past a later search. Of the records of other drafts, the rows
    binding the requirement's own words are read. A pin whose rows bind no row of
    a set the requirement reads as members is searched again with the
    requirement's own words (`searched_again`); its answer names the set where it
    binds them. Search answers those words as it answered them live
    (`_WordsSearchSurface`): "DAC countries" as the DAC members over another dataset,
    and "DAC" and "Africa (DAC)" as no node, so the pin is not found again and the
    planner is asked to choose (`pinned_source_not_found`, `named` `None`)."""
    recorded = _NAMED_SETS["replies"][case]
    spec_id = recorded["spec_id"]
    pinned = requirement(
        measure="official development assistance",
        entities=entities,
        period=period,
        source_spec_id=spec_id,
        unit=None,
    )
    plan = draft(
        decisions=[pinning_decision(spec_id)],
        evidence_requirements=[pinned, derived_requirement()],
    )
    context = context_holding(plan)
    searched = _searched(recorded["task"])
    found = recorded["windowed_from"] or spec_id
    if recorded["windowed_from"] is not None:
        WINDOWED_PINS_SLOT.write(
            context.state,
            [
                WindowedPin(
                    spec_id=spec_id,
                    identity=recorded["identity"],
                    windowed_from=recorded["windowed_from"],
                )
            ],
        )
    rowless = tuple(one.model_copy(update={"bound_refs": ()}) for one in searched.sources)
    france = BoundEntity(identity="France", text="France", role="from", refs=("country/FRA",))
    of_france = tuple(one.model_copy(update={"bound_refs": (france,)}) for one in searched.sources)
    if held == "block":
        PIN_SOURCES_SLOT.write(
            context.state, {found: PinSource(block=searched.blocks[0], settled=True)}
        )
    elif held.startswith("found"):
        sibling = DiscoveryRecord(
            revision=plan_revision(plan),
            tool="search",
            requirement_id="sibling_search",
            requirement_key="sibling_search",
            status=DiscoveryStatus.DEFINITE,
            spec_ids=(found,),
        )
        if held != "found-by-this-draft":
            # A scope read answers with no words and writes no discovery record;
            # its block carries the rows of the block it read the scope of.
            save_read_sources(context.state, {found: searched.blocks[0]})
        if held != "found-by-a-wordless-read":
            # A sibling requirement's search for this draft finds the dataset.
            save_log(context.state, load_log(context.state).with_record(sibling, searched.sources))
        if held in {"found-then-searched-by-this-draft", "found-by-this-draft"}:
            # Its answer is one a referral offers, so its block is held too.
            save_searched_sources(
                context.state, {found: searched.blocks[0]}, revision=plan_revision(plan)
            )
    else:
        this_draft = held in {"log-of-this-draft", "log-rowless-then-rebound-by-this-draft"}
        earlier = DiscoveryRecord(
            revision=plan_revision(plan) if this_draft else "an-earlier-draft",
            tool="search",
            requirement_id="earlier_search",
            requirement_key="earlier_search",
            status=DiscoveryStatus.DEFINITE,
            spec_ids=(found,),
        )
        log = load_log(context.state)
        if held == "log-rowless-then-rebound-by-this-draft":
            log = log.with_record(
                DiscoveryRecord(
                    **earlier.model_dump(exclude={"id", "revision"}), revision="an-earlier-draft"
                ),
                rowless,
            )
        log = log.with_record(
            earlier,
            of_france
            if held == "log-of-other-parties"
            else rowless
            if held == "log-under-a-rowless-resolve"
            else searched.sources,
        )
        if held == "log-rebound-by-this-draft":
            # The same requirement finds the same dataset again for this draft, in
            # words that bind no rows.
            log = log.with_record(
                DiscoveryRecord(
                    **earlier.model_dump(exclude={"id", "revision"}), revision=plan_revision(plan)
                ),
                rowless,
            )
        if held == "log-under-a-rowless-resolve":
            # The earlier draft's search bound no row and its resolve found no ref.
            # A search for this draft then finds the dataset again for the same
            # requirement, binding the set: the resolve record holds no wording, so
            # that search's rows, which `sources` now holds, are not read through it.
            log = log.with_record(
                DiscoveryRecord(
                    revision="an-earlier-draft",
                    tool="resolve",
                    requirement_id="earlier_search",
                    requirement_key="earlier_search",
                    spec_ids=(found,),
                )
            )
            log = log.with_record(
                DiscoveryRecord(
                    **earlier.model_dump(exclude={"id", "revision"}), revision=plan_revision(plan)
                ),
                searched.sources,
            )
        if held == "log-of-the-set-then-other-parties":
            log = log.with_record(
                DiscoveryRecord(
                    **earlier.model_dump(exclude={"id", "revision"}), revision="a-later-draft"
                ),
                of_france,
            )
        if held == "log-under-a-rowless-pin":
            pin = DiscoveryRecord(
                revision="a-later-draft",
                tool="pin",
                requirement_id="later_pin",
                requirement_key="later_pin",
                status=DiscoveryStatus.DEFINITE,
                spec_ids=(found,),
            )
            log = log.with_record(pin, rowless)
        save_log(context.state, log)
    definitions: dict[str, dict[str, Any]] = {}
    reply = _described(recorded["reply"]["spec"], definitions)
    surface = _WordsSearchSurface(
        schemas=real_schemas, responses={"resolve_definition": reply}, definitions=definitions
    )

    answer = await through_route5(
        surface, context.state, build_translate(surface=surface)(FakeCall(context.state))
    )

    if searched_again:
        assert surface.calls == {"resolve_definition": 1, "search": 1}
        ((part,),) = surface.searched
        assert part["entities"] == [
            {"text": entity.name, "role": entity.role, "members": True} for entity in entities
        ]
    else:
        assert surface.calls == {"resolve_definition": 1}
    if named is None:
        assert answer["outcome"] == Outcome.CHOICE_REQUIRED.value, answer
        assert answer["kind"] == "pinned_source_not_found", answer
        return
    assert answer["outcome"] == Outcome.OK.value, answer
    translated = Plan.model_validate_json(context.state[PLAN_STATE_KEY])
    assert translated.workflow is not None
    (source,) = [one for one in translated.workflow.sources if one.spec_id == spec_id]
    groups = {entity.name: resolve_group(entity, source) for entity in pinned.entities}
    assert {
        name: None if group is None else (group.ref, group.total, group.group_id)
        for name, group in groups.items()
    } == named


async def test_translate_names_a_set_by_a_wordless_found_block_again_for_the_same_draft(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    """A found block a scope read answered with no words carries the rows of the
    search it read. Translating the draft records the pin honoured from it, a `pin`
    record of this draft, and a second translation of the same draft reads the
    block's rows again: the block carries no stamp of a search for this draft
    (`FOUND_BY_BLOCK_KEY`), so it is read."""
    recorded = _NAMED_SETS["replies"]["dac-members"]
    spec_id = recorded["spec_id"]
    pinned = requirement(
        measure="official development assistance",
        entities=[Entity(name="Development Assistance Committee", role="donor", members=True)],
        period=Period(start=2019, end=2023),
        source_spec_id=spec_id,
        unit=None,
    )
    plan = draft(
        decisions=[pinning_decision(spec_id)],
        evidence_requirements=[pinned, derived_requirement()],
    )
    context = context_holding(plan)
    searched = _searched(recorded["task"])
    save_found_sources(context.state, {spec_id: searched.blocks[0]})
    definitions: dict[str, dict[str, Any]] = {}
    reply = _described(recorded["reply"]["spec"], definitions)
    surface = _CountingSurface(
        schemas=real_schemas, responses={"resolve_definition": reply}, definitions=definitions
    )
    translate = build_translate(surface=surface)

    answer = await through_route5(surface, context.state, translate(FakeCall(context.state)))
    assert [record.tool for record in load_log(context.state).records] == ["pin"]
    context.state[PLAN_STATE_KEY] = plan.model_dump_json()
    again = await through_route5(surface, context.state, translate(FakeCall(context.state)))

    assert answer["outcome"] == Outcome.OK.value, answer
    assert again == answer


_CRS = "provenance/OECDCreditorReportingSystem"


def _net_compile(spec: dict[str, Any]) -> dict[str, Any]:
    """`spec`, a searched spec block counting gross flows, as Search answers a resubmit
    of its identity on net flows with no words: its identity netted, under the spec_id
    that identity hashes to, the basis choice on `measure_basis:net`, and the parties
    and named sets as they were."""
    compiled = json.loads(json.dumps(spec))
    identity = compiled["definition"]["identity"]
    for slot in identity["slots"]:
        if slot["property"] == "nettingBasis":
            slot["binding"] = {"ref": "Net", "state": "value"}
    compiled["spec_id"] = compiled["definition"]["spec_id"] = spec_id_for(canonicalize(identity))
    for choice in compiled["resolved"]["scope_choices"]["choices"]:
        if choice["axis"] == "measure_basis":
            choice.update(active="measure_basis:net", provenance="explicit")
    return compiled


@pytest.mark.parametrize(
    "source",
    [None, "the CRS"],
    ids=["no-source", "source-stated"],
)
async def test_translate_names_a_set_on_a_pin_admission_compiled_from_a_searched_origin(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
    source: str | None,
) -> None:
    """ "The DAC countries that gave the most humanitarian aid in 2023", counted on net
    flows. Search bound "DAC countries" to its published total and its members, and
    labels the set "OECD Development Assistance Committee". Admission compiles the pin
    on net flows (`harness.agents.planner.reads.source_reads.compile_on_basis`), which Search
    answers for
    the identity with no words. The compiled block keeps the rows the origin's search
    bound, so the requirement naming "DAC countries" names the set, and a stated source
    the origin's search confirmed stays confirmed: the pin is honoured with no second
    search."""
    searched = _NAMED_SETS["searches"]["rank-dac-humanitarian-2023"]
    origin = _held(searched["spec"]).block
    # The rows the origin's search bound for "DAC countries", as its block holds them.
    origin["_bound_refs"] = _searched("rank-dac-humanitarian-2023").blocks[0]["_bound_refs"]
    net = _net_compile(searched["spec"])
    if source is not None:
        origin["_resolved_sources"] = [{"text": source, "ref": _CRS}]
    definitions: dict[str, dict[str, Any]] = {}
    reply = _described(net, definitions)
    pinned = requirement(
        measure="humanitarian aid",
        entities=[Entity(name="DAC countries", role="donor", members=True)],
        period=Period(start=2023, end=2023),
        source_spec_id=net["spec_id"],
        source=source,
        source_ref=_CRS if source is not None else None,
        unit=None,
    )
    context = context_holding(
        draft(
            decisions=[pinning_decision(net["spec_id"])],
            evidence_requirements=[pinned, derived_requirement()],
        )
    )
    PIN_SOURCES_SLOT.write(
        context.state, {origin["spec_id"]: PinSource(block=origin, settled=True)}
    )
    compile_surface = _CountingSurface(
        schemas=real_schemas, responses={"resolve_definition": reply}, definitions=definitions
    )
    hold = await through_route5(
        compile_surface,
        context.state,
        compile_on_basis(
            compile_surface,
            Realignment(origin["spec_id"], ("measure_basis:net",), pinned.id, "rank"),
            state=context.state,
        ),
    )
    assert hold(context.state) is None
    (compiled,) = aligned_pins(context.state)
    assert compiled.block is not None
    surface = _CountingSurface(
        schemas=real_schemas, responses={"resolve_definition": reply}, definitions=definitions
    )

    answer = await through_route5(
        surface, context.state, build_translate(surface=surface)(FakeCall(context.state))
    )

    assert surface.calls == {"resolve_definition": 1}
    assert answer["outcome"] == Outcome.OK.value, answer
    translated = Plan.model_validate_json(context.state[PLAN_STATE_KEY])
    assert translated.workflow is not None
    (read,) = [one for one in translated.workflow.sources if one.spec_id == net["spec_id"]]
    group = resolve_group(pinned.entities[0], read)
    assert group is not None
    assert (group.ref, group.total, group.group_id) == ("groups/OECD.DAC", None, None)


_DAC_2023 = ("rank-dac-humanitarian-2023", Period(start=2023, end=2023))


@pytest.mark.parametrize(
    ("task", "entity", "searched_again"),
    [
        pytest.param(
            _DAC_2023,
            Entity(name="DAC countries", role="donor", members=True),
            True,
        ),
        (_DAC_2023, Entity(name="US", role="donor"), False),
        (
            _DAC_2023,
            Entity(name="DAC countries", role="donor", members=True, dcid="groups/OECD.DAC"),
            False,
        ),
        (
            ("series-france-oda-africa", Period(start=1960, end=2024)),
            Entity(name="G7 countries", role="donor", members=True),
            False,
        ),
    ],
    ids=["set-read-as-members", "country-alias", "set-with-a-dcid", "no-set-on-its-side"],
)
async def test_translate_searches_again_for_a_set_a_pin_stored_without_rows_cannot_name(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
    monkeypatch: pytest.MonkeyPatch,
    task: tuple[str, Period],
    entity: Entity,
    searched_again: bool,
) -> None:
    """ "The DAC countries that gave the most humanitarian aid in 2023", pinned to a
    block stored before blocks carried the rows Search bound. The block names its set
    by Search's label, "OECD Development Assistance Committee", alone, so "DAC
    countries" names nothing on it, nor on Search's answer for the pin's identity, which
    has no words. The pin is not honoured: discovery searches with the requirement's
    own words, which confirm the pin and bind the set. A donor written "US" may be a
    country the graph resolves, an entity with a `dcid` names its node, and a set
    asked for on a side where the dataset holds no set ("G7 countries" as donors of
    France's aid to Africa) is no set of this one, so none of them spends a search."""
    name, period = task
    searched = _NAMED_SETS["searches"][name]
    stored = {
        key: value
        for key, value in _held(searched["spec"]).block.items()
        if key not in {"_bound_refs", "_resolved_sources"}
    }
    pinned = requirement(
        measure="humanitarian aid",
        entities=[entity],
        period=period,
        source_spec_id=stored["spec_id"],
        unit=None,
    )

    async def resolve(scope: dict[str, list[str]]) -> dict[str, dict[str, object]]:
        return {role: {} for role in scope}

    monkeypatch.setattr(resolution, "resolve_entities", resolve)
    context = context_holding(
        draft(
            decisions=[pinning_decision(stored["spec_id"])],
            evidence_requirements=[pinned, derived_requirement()],
        )
    )
    PIN_SOURCES_SLOT.write(
        context.state, {stored["spec_id"]: PinSource(block=stored, settled=True)}
    )
    definitions: dict[str, dict[str, Any]] = {}
    resolved = _described(searched["spec"], definitions)
    reply = _described(searched["spec"], definitions)
    surface = _SearchRecordingSurface(
        schemas=real_schemas,
        responses={"resolve_definition": resolved, "search": reply},
        definitions=definitions,
    )

    answer = await through_route5(
        surface, context.state, build_translate(surface=surface)(FakeCall(context.state))
    )

    if not searched_again:
        assert "search" not in surface.calls
        return
    assert surface.calls == {"resolve_definition": 1, "search": 1}
    ((part,),) = surface.searched
    assert part["entities"] == [{"text": "DAC countries", "role": "donor", "members": True}]
    assert answer["outcome"] == Outcome.OK.value, answer
    translated = Plan.model_validate_json(context.state[PLAN_STATE_KEY])
    assert translated.workflow is not None
    (read,) = [one for one in translated.workflow.sources if one.spec_id == stored["spec_id"]]
    group = resolve_group(pinned.entities[0], read)
    assert group is not None
    assert group.ref == "groups/OECD.DAC"


async def test_translate_asks_search_once_for_a_pinned_identity_it_cannot_reach(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    """Search cannot be reached for the pin's identity on record. The group rewrite
    and discovery share the one refusal, and the next translation asks again."""
    pinned = requirement(
        measure="official development assistance",
        entities=[Entity(name="France", role="donor")],
        across=("recipient",),
        source_spec_id=SPEC_AFRICA,
        unit=None,
    )
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_AFRICA)],
            evidence_requirements=[pinned, derived_requirement()],
        )
    )
    identity = {"seed": "africa", "requested_window": period_window(pinned.period)}
    WINDOWED_PINS_SLOT.write(
        context.state,
        [WindowedPin(spec_id=SPEC_AFRICA, identity=identity, windowed_from=SPEC_OTHER)],
    )
    unavailable = ToolCallResult(
        is_error=True,
        structured_content={"code": "upstream_unavailable", "retry_mode": "retry_after_delay"},
    )
    surface = _CountingSurface(schemas=real_schemas, responses={"resolve_definition": unavailable})
    translate = build_translate(surface=surface)

    answer = await translate(FakeCall(context.state))

    assert answer["kind"] == ReferralKind.DISCOVERY_UNAVAILABLE.value, answer
    assert surface.calls["resolve_definition"] == 1

    await translate(FakeCall(context.state))

    assert surface.calls["resolve_definition"] == 2


SPEC_G7 = "spec_9c7a11e2" + "0" * 24
_G7_BLOCK = _spec(
    SPEC_G7,
    "G7 countries' gross disbursements to Kenya",
    coverage={"kind": "exact", "has_data": True, "window": {"start_year": 2015, "end_year": 2024}},
    entities=[
        {"role": "origin", "label": "Germany", "ref": "country/DEU"},
        {"role": "origin", "label": "France", "ref": "country/FRA"},
        {"role": "origin", "label": "United States of America", "ref": "country/USA"},
        {"role": "destination", "label": "Kenya", "ref": "country/KEN"},
    ],
    entity_groups={"origin": {"label": "G7", "ref": "GroupOfSeven"}},
)


@pytest.mark.parametrize(
    ("numerator", "named"),
    [("G7", False), ("Germany", True), (None, True)],
    ids=["groups-own-share", "members-share", "total"],
)
async def test_a_group_a_shares_numerator_names_is_not_named_on_its_whole(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
    numerator: str | None,
    named: bool,
) -> None:
    """ODA to Kenya across donors, pinned to G7 and totalled each year.

    Read alone, or as the whole of Germany's share, the total is G7's, so G7
    is named on it. As the whole of G7's own share it would divide G7 by
    itself, so it stays across every donor.
    """
    kenya = Entity(name="Kenya", role="recipient")
    share = (
        []
        if numerator is None
        else [
            requirement(
                id="part",
                measure="official development assistance",
                entities=[kenya, Entity(name=numerator, role="donor")],
                unit=None,
            ),
            ShareOfRequirement(
                id="share",
                decision_ids=["measure"],
                numerator=RequirementSide(input_id="part"),
                denominator=RequirementSide(input_id="total"),
            ),
        ]
    )
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_G7)],
            evidence_requirements=[
                requirement(
                    id="oda",
                    measure="official development assistance",
                    entities=[kenya],
                    across=("donor",),
                    source_spec_id=SPEC_G7,
                    unit=None,
                ),
                derived_requirement(id="total", input_id="oda"),
                *share,
            ],
        )
    )
    PIN_SOURCES_SLOT.write(context.state, {SPEC_G7: _held(_G7_BLOCK)})

    found = await name_pinned_groups(context.state, surface=FixtureSurface(schemas=real_schemas))

    g7 = Entity(name="G7", role="donor", dcid="GroupOfSeven")
    assert found == ((NamedGroup("oda", g7, "donor"),) if named else ())
    total = _stored(context).requirement("oda")
    assert isinstance(total, DatasetRequirement)
    assert (total.entities, total.across) == (
        ((kenya, g7), ()) if named else ((kenya,), ("donor",))
    )


# G7 aid to Africa, and the whole `propose_plan` compiles from it over every
# recipient. That is G7 aid to developing countries, a total Search binds
# `destination` to.
SPEC_G7_AFRICA = "spec_2a634c06" + "0" * 24
SPEC_G7_EVERY_RECIPIENT = "spec_66627f58" + "0" * 24
_G7_COVERAGE = {"kind": "exact", "has_data": True, "window": {"start_year": 1960, "end_year": 2024}}
_G7_DONOR = {"role": "origin", "label": "Group of Seven", "ref": "GroupOfSeven"}
_G7_AFRICA_BLOCK = _spec(
    SPEC_G7_AFRICA,
    "Net ODA from the Group of Seven to Africa",
    coverage=_G7_COVERAGE,
    entities=[_G7_DONOR, {"role": "destination", "label": "Africa", "ref": "africa"}],
)
_DEVELOPING = {"label": "developing countries (DAC)", "ref": "DACDevelopingCountries"}
_G7_EVERY_RECIPIENT_BLOCK = _spec(
    SPEC_G7_EVERY_RECIPIENT,
    "Net ODA from the Group of Seven to developing countries (DAC)",
    coverage=_G7_COVERAGE,
    entities=[_G7_DONOR, {"role": "destination", **_DEVELOPING}],
    entity_groups={"destination": {**_DEVELOPING, "total": "DACDevelopingCountries"}},
)


@pytest.mark.parametrize("stored", [False, True], ids=["states-nothing", "stored-with-across"])
async def test_a_whole_pinned_to_its_compile_is_never_searched(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
    stored: bool,
) -> None:
    """G7 aid to Africa as a share of G7 aid to every recipient, the whole pinned to
    the compile `propose_plan` made of it, which Search binds to the developing
    countries' total. The whole is settled, and translation compiles it from that pin
    with no search and no rewrite. A stored plan may hold a whole stating its part's
    donor and the recipients in `across`, pooled by year, which reads the same way."""
    g7 = Entity(name="Group of Seven", role="donor")
    period = Period(start=1960, end=2024)
    whole = requirement(
        id="g7_total_aid",
        measure="official development assistance",
        entities=[],
        period=period,
        source_spec_id=SPEC_G7_EVERY_RECIPIENT,
        unit=None,
        whole_of=WholeOf(part="g7_africa_aid", axis="recipient"),
    )
    if stored:
        whole = whole.model_copy(update={"entities": (g7,), "across": ("recipient",)})
    pooled = [derived_requirement(id="g7_total_pooled", input_id=whole.id)] if stored else []
    context = context_holding(
        draft(
            evidence_requirements=[
                requirement(
                    id="g7_africa_aid",
                    measure="official development assistance",
                    entities=[g7, Entity(name="Africa", role="recipient")],
                    period=period,
                    source_spec_id=SPEC_G7_AFRICA,
                    unit=None,
                ),
                whole,
                *pooled,
                ShareOfRequirement(
                    id="g7_africa_share",
                    decision_ids=["measure"],
                    numerator=RequirementSide(input_id="g7_africa_aid"),
                    denominator=RequirementSide(input_id="g7_total_pooled" if stored else whole.id),
                ),
            ],
        )
    )
    PIN_SOURCES_SLOT.write(
        context.state,
        {
            SPEC_G7_AFRICA: _held(_G7_AFRICA_BLOCK),
            SPEC_G7_EVERY_RECIPIENT: _held(_G7_EVERY_RECIPIENT_BLOCK),
        },
    )
    surface = _CountingSurface(schemas=real_schemas)

    answer = await build_translate(surface=surface)(FakeCall(context.state))

    assert answer["outcome"] == Outcome.OK.value, answer
    assert "search" not in surface.calls
    assert "named_in_place_of_across" not in answer
    plan = _stored(context)
    assert plan.requirement(whole.id) == whole
    assert plan.workflow is not None
    assert {source.spec_id for source in plan.workflow.sources} == {
        SPEC_G7_AFRICA,
        SPEC_G7_EVERY_RECIPIENT,
    }


# A dataset the whole's part is not pinned to.
_SPEC_ELSEWHERE = "spec_" + "9" * 32


@pytest.mark.parametrize(
    ("pinned", "answered"),
    [
        ("compiled-from-its-part", "definite"),
        ("compiled-from-another-dataset", "share_whole_underivable"),
        ("no-pin", "share_whole_underivable"),
        ("read-off-the-log", "share_whole_underivable"),
        ("unavailable-from-another-dataset", "share_whole_underivable"),
    ],
)
async def test_a_whole_is_settled_only_on_a_pin_compiled_from_its_parts_dataset(
    draft: DraftFactory,
    requirement: RequirementFactory,
    context_holding: ContextHolding,
    monkeypatch: pytest.MonkeyPatch,
    pinned: str,
    answered: str,
) -> None:
    """G7 aid to Africa's whole over every recipient, pinned to a compile of G7 aid.
    The whole is settled with no search on a compile of the dataset its part is
    pinned to. A compile of another dataset, no pin at all, and a pin known only
    from the discovery log, whose identity carries another search's years, each
    refer the whole back, so the plan is proposed again and the whole compiled
    from its part. A compile of another dataset is referred
    back before any reader of its pin runs, so a reader that cannot reach Search
    has no say."""
    g7 = Entity(name="Group of Seven", role="donor")
    period = Period(start=1960, end=2024)
    whole = requirement(
        id="g7_total_aid",
        measure="official development assistance",
        entities=[],
        period=period,
        source_spec_id=None if pinned == "no-pin" else SPEC_G7_EVERY_RECIPIENT,
        unit=None,
        whole_of=WholeOf(part="g7_africa_aid", axis="recipient"),
    )
    context = context_holding(
        draft(
            evidence_requirements=[
                requirement(
                    id="g7_africa_aid",
                    measure="official development assistance",
                    entities=[g7, Entity(name="Africa", role="recipient")],
                    period=period,
                    source_spec_id=SPEC_G7_AFRICA,
                    unit=None,
                ),
                whole,
                ShareOfRequirement(
                    id="g7_africa_share",
                    decision_ids=["measure"],
                    numerator=RequirementSide(input_id="g7_africa_aid"),
                    denominator=RequirementSide(input_id=whole.id),
                ),
            ],
        )
    )
    PIN_SOURCES_SLOT.write(context.state, {SPEC_G7_AFRICA: _held(_G7_AFRICA_BLOCK)})
    elsewhere = pinned in {"compiled-from-another-dataset", "unavailable-from-another-dataset"}
    read: list[str] = []
    if pinned == "unavailable-from-another-dataset":

        async def unavailable(
            *_: object, requirement: DatasetRequirement, **__: object
        ) -> dict[str, object]:
            read.append(requirement.id)
            return {"outcome": Outcome.TRANSIENT.value, "code": "surface_unavailable"}

        monkeypatch.setattr(
            harness.pipeline.translation.discovery.discover_source, "pin_source", unavailable
        )
        monkeypatch.setattr(
            harness.pipeline.translation.discovery.groups, "pin_source", unavailable
        )
    origin = _SPEC_ELSEWHERE if elsewhere else SPEC_G7_AFRICA
    ALIGNMENTS_SLOT.write(
        context.state,
        [
            AlignedInput(
                requirement_id=whole.id,
                spec_id=SPEC_G7_EVERY_RECIPIENT,
                origin=origin,
                whole_axis="recipient",
                stated_pin=None,
            )
        ],
    )
    if pinned == "read-off-the-log":
        _discovered(
            context,
            source_from_spec_block(_held(_G7_EVERY_RECIPIENT_BLOCK).block),
            status=DiscoveryStatus.DEFINITE,
            requirement_id=whole.id,
        )
    else:
        save_aligned_pin(
            context.state,
            AlignedPin(
                origin=origin,
                option_ids=(),
                spec_id=SPEC_G7_EVERY_RECIPIENT,
                digest={"spec_block": _held(_G7_EVERY_RECIPIENT_BLOCK).block},
                whole_axis="recipient",
                # Route 5's statement of the whole it minted.
                whole=DatasetWhole.of(
                    {
                        "axis": "recipient",
                        "kind": "published_total",
                        "option": {"id": "recipient:every", "label": "every recipient"},
                    }
                ),
            ),
            warnings=(),
        )
    surface = _CountingSurface(schemas=[])

    found = await build_discover_source(surface=surface)(
        requirement_id=whole.id, state=context.state
    )

    assert surface.calls == {}
    assert read == []
    if answered == "definite":
        assert (found["status"], found["sources"][0]["spec_id"]) == (
            "definite",
            SPEC_G7_EVERY_RECIPIENT,
        )
    else:
        assert (found["code"], found["action"]["arguments"]["kind"]) == (
            answered,
            "requirement_unmeetable",
        )


# DAC1 grant equivalents with the donor side bound to the members of "DAC members",
# read as members.
SPEC_DAC_MEMBERS = "spec_2a9984cd" + "0" * 24
_DAC_MEMBERS_BLOCK = _spec(
    SPEC_DAC_MEMBERS,
    "Grant equivalents from 32 DAC members for official development assistance",
    coverage={"kind": "exact", "has_data": True, "window": {"start_year": 2015, "end_year": 2024}},
    entities=[
        {"role": "origin", "label": "United States", "ref": "country/USA"},
        {"role": "origin", "label": "Germany", "ref": "country/DEU"},
        {"role": "origin", "label": "Japan", "ref": "country/JPN"},
    ],
    entity_groups={"origin": {"label": "DAC members", "ref": "DACMembers"}},
)


@pytest.mark.parametrize(
    ("entity_groups", "named"),
    [
        ({"origin": {"label": "DAC members", "ref": "DACMembers"}}, True),
        ({"origin": {"label": "DAC members", "total": "DACCountriesTotal"}}, False),
        ({}, False),
    ],
    ids=["group-of-members", "group-total", "members-alone"],
)
@pytest.mark.parametrize("axis", ["donor", None], ids=["axis-stated", "axis-the-sole-role"])
async def test_a_rank_over_a_side_a_pin_holds_to_a_group_ranks_its_members(
    real_schemas: list[ToolSchema],
    decision: Callable[..., Any],
    draft: DraftFactory,
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    context_holding: ContextHolding,
    entity_groups: dict[str, Any],
    named: bool,
    axis: str | None,
) -> None:
    """For "largest DAC donors", a rank over every donor pinned to the DAC members, the
    pin giving way would rank 50 providers, Turkey among the top ten. The group is named
    for its members in place of `across`, so the rank keeps to them, whether it states
    its axis or ranks over its input's one role. A group the pin binds as its published
    total, or a side held to named members alone, is left as it is."""
    context = context_holding(
        draft(
            decisions=[
                pinning_decision(SPEC_DAC_MEMBERS),
                decision(
                    slot="donor_population_scope",
                    options=["all reporting DAC members", "only DAC countries"],
                    chosen="all reporting DAC members",
                    fixes=DecisionFixes(among=RankAmong.POPULATION),
                ),
            ],
            evidence_requirements=[
                requirement(
                    id="req_oda",
                    measure="official development assistance",
                    entities=[],
                    across=("donor",),
                    source_spec_id=SPEC_DAC_MEMBERS,
                    unit=None,
                ),
                RankRequirement(
                    id="req_rank",
                    decision_ids=["donor_population_scope"],
                    input_id="req_oda",
                    direction=RankDirection.HIGHEST_FIRST,
                    among=RankAmong.POPULATION,
                    axis=axis,
                    limit=10,
                    window_start=2024,
                    window_end=2024,
                ),
            ],
        )
    )
    block = _DAC_MEMBERS_BLOCK | {
        "resolved": _DAC_MEMBERS_BLOCK["resolved"] | {"entity_groups": entity_groups}
    }
    PIN_SOURCES_SLOT.write(context.state, {SPEC_DAC_MEMBERS: _held(block)})

    found = await name_pinned_groups(context.state, surface=FixtureSurface(schemas=real_schemas))

    members = Entity(name="DAC members", role="donor", members=True, dcid="DACMembers")
    assert found == ((NamedGroup("req_oda", members, "donor"),) if named else ())
    ranked = _stored(context).requirement("req_oda")
    assert isinstance(ranked, DatasetRequirement)
    assert (ranked.entities, ranked.across, ranked.source_spec_id) == (
        ((members,), (), SPEC_DAC_MEMBERS) if named else ((), ("donor",), SPEC_DAC_MEMBERS)
    )


# ODA to Kenya: the `/v2` definition binds the recipient and names no provider role, so
# it reads the total over every provider.
SPEC_KENYA_ALL_PROVIDERS = "spec_3cc20820" + "0" * 24
_KENYA_ALL_PROVIDERS_BLOCK = _spec(
    SPEC_KENYA_ALL_PROVIDERS,
    "Gross ODA disbursements to Kenya from 53 providers",
    coverage={"kind": "exact", "has_data": True, "window": {"start_year": 2020, "end_year": 2024}},
)


@pytest.mark.parametrize(
    ("reader", "dropped"),
    [
        (
            AggregateRequirement(
                id="table",
                input_id="oda",
                reduction=Reduction.SUM,
                group_by=(GroupBy.ENTITY, GroupBy.PERIOD),
            ),
            True,
        ),
        (
            AggregateRequirement(
                id="table", input_id="oda", reduction=Reduction.MEAN, group_by=(GroupBy.PERIOD,)
            ),
            False,
        ),
        (
            RankRequirement(
                id="top_donors",
                input_id="oda",
                direction=RankDirection.HIGHEST_FIRST,
                among=RankAmong.POPULATION,
                axis="donor",
                reduction=Reduction.SUM,
                limit=3,
            ),
            False,
        ),
    ],
    ids=["summed-per-recipient-and-year", "averaged", "ranked-over-the-side"],
)
async def test_a_pin_holding_the_side_across_asks_for_at_its_total_drops_the_word_where_it_is_summed(
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    context_holding: ContextHolding,
    reader: AggregateRequirement | RankRequirement,
    dropped: bool,
) -> None:
    """ODA to Kenya read across every donor and summed per recipient and year is the
    pin's total over the providers, so `across` drops "donor", the pin stays and is
    honoured with no search. An average over the donors, or a rank of them, needs each
    donor's figure, which the total does not hold: the pin is left to be set aside."""
    context = context_holding(
        draft(
            decisions=[pinning_decision(SPEC_KENYA_ALL_PROVIDERS)],
            evidence_requirements=[
                requirement(
                    id="oda",
                    measure="gross ODA disbursements",
                    entities=[Entity(name="Kenya", role="recipient")],
                    period=Period(start=2020, end=2024),
                    across=("donor",),
                    source_spec_id=SPEC_KENYA_ALL_PROVIDERS,
                    unit=None,
                ),
                reader.model_copy(update={"decision_ids": ("measure",)}),
            ],
        )
    )
    held = _held(_KENYA_ALL_PROVIDERS_BLOCK)
    assert held.definition is not None
    assert held.definition["identity_version"] == 2
    assert "provider" not in {
        *(held.definition.get("roles") or {}),
        *(held.definition.get("open_roles") or ()),
    }
    PIN_SOURCES_SLOT.write(context.state, {SPEC_KENYA_ALL_PROVIDERS: held})
    surface = _CountingSurface(schemas=real_schemas)

    found = await name_pinned_groups(context.state, surface=surface)

    assert found == ((NamedGroup("oda", None, "donor"),) if dropped else ())
    read = _stored(context).requirement("oda")
    assert isinstance(read, DatasetRequirement)
    assert (read.entities, read.across, read.source_spec_id) == (
        (Entity(name="Kenya", role="recipient"),),
        () if dropped else ("donor",),
        SPEC_KENYA_ALL_PROVIDERS,
    )
    assert "search" not in surface.calls
    if dropped:
        assert load_log(context.state).recorded_source(SPEC_KENYA_ALL_PROVIDERS) is not None


SPEC_AFRICA_HISTORY = "spec_fb3cc27e" + "1" * 24


async def test_a_group_a_pin_holds_is_named_on_a_dataset_and_its_whole_history_copy(
    monkeypatch: pytest.MonkeyPatch,
    real_schemas: list[ToolSchema],
    draft: DraftFactory,
    pinning_decision: Callable[..., Any],
    requirement: RequirementFactory,
    derived_requirement: DerivedRequirementFactory,
    context_holding: ContextHolding,
) -> None:
    """France's aid to every recipient, pinned to Africa, totalled each year beside a growth of the totals over the last five years.

    The growth reads the dataset from its first year (2000) through copies
    of the dataset and the totals. Africa is named on the dataset and on its
    copy, and the copy keeps its own pin, the dataset over its whole history.
    The pin is read for the revision of the draft as stored, which discovery's
    records carry, not that of the plan as the model wrote it.
    """
    france = Entity(name="France", role="donor")
    africa = Entity(name="Africa", role="recipient", dcid="africa")
    written = draft(
        decisions=[pinning_decision(SPEC_AFRICA)],
        evidence_requirements=[
            requirement(
                id="oda",
                measure="official development assistance",
                entities=[france],
                across=("recipient",),
                source_spec_id=SPEC_AFRICA,
                unit=None,
                period_end_open=True,
            ),
            derived_requirement(id="totals", input_id="oda"),
            GrowthRequirement(
                id="change",
                input_id="totals",
                window_start=2019,
                window_end=2024,
                rolling=RollingWindow(
                    window_start=RelativePeriod(offset=-5), window_end=RelativePeriod(offset=0)
                ),
            ),
        ],
        asks=["France's aid to Africa each year", "its growth over the last five years"],
        answered=[AskAnswer(ask=0, outputs=("totals",)), AskAnswer(ask=1, outputs=("change",))],
        first_years=[FirstYear(requirement_id="oda", year=2000)],
    )
    split = split_of(written)
    assert [copy.copy_id for copy in split.copies] == ["oda_history", "totals_history"]
    recorded = Plan.model_validate(
        {
            **written.model_dump(),
            "evidence_requirements": [
                item.model_copy(update={"source_spec_id": SPEC_AFRICA_HISTORY})
                if item.id == "oda_history"
                else item
                for item in split.requirements
            ],
            "rolling_copies": split.copies,
        }
    )
    context = context_holding(recorded)
    PIN_SOURCES_SLOT.write(context.state, {SPEC_AFRICA: _held(_AFRICA_BLOCK)})
    pin_source = harness.pipeline.translation.discovery.discover_source.pin_source
    revisions: list[str] = []

    async def reading(*args: Any, revision: str, **kwargs: Any) -> Any:
        revisions.append(revision)
        return await pin_source(*args, revision=revision, **kwargs)

    monkeypatch.setattr(
        harness.pipeline.translation.discovery.discover_source, "pin_source", reading
    )
    monkeypatch.setattr(harness.pipeline.translation.discovery.groups, "pin_source", reading)

    named = await name_pinned_groups(context.state, surface=FixtureSurface(schemas=real_schemas))

    assert plan_revision(recorded) != plan_revision(authored(recorded))
    assert revisions == [plan_revision(recorded)]
    assert named == (NamedGroup("oda", africa, "recipient"),)
    stored = _stored(context)
    assert stored.rolling_copies == recorded.rolling_copies
    for requirement_id, pin in (("oda", SPEC_AFRICA), ("oda_history", SPEC_AFRICA_HISTORY)):
        rewritten = stored.requirement(requirement_id)
        assert isinstance(rewritten, DatasetRequirement)
        assert (rewritten.entities, rewritten.across, rewritten.source_spec_id) == (
            (france, africa),
            (),
            pin,
        )
    keys = {"oda": requirement_revision(stored.requirement("oda"))}
    assert list(
        load_log(context.state).selectable(requirement_keys=keys, pinned={"oda": SPEC_AFRICA})
    ) == ["oda"]


async def test_translate_refers_a_search_never_issued_back_marked_not_issued(
    real_schemas: list[ToolSchema], draft: DraftFactory, context_holding: ContextHolding
) -> None:
    """A search the planner entry had no time left to make is a referral marked `not_issued`."""
    context = context_holding(draft())
    surface = _CountingSurface(schemas=real_schemas)
    token = current_discovery_time_left.set(lambda: 0.0)
    try:
        answer = await build_translate(surface=surface)(FakeCall(context.state))
    finally:
        current_discovery_time_left.reset(token)

    assert "search" not in surface.calls
    assert answer["kind"] == ReferralKind.DISCOVERY_UNAVAILABLE.value
    assert answer["not_issued"] is True
    assert "was not called" in answer["reason"]


_SOURCE_GROUP = AmbiguousSourceReading(
    text="shared",
    candidates=(
        SourceNameCandidate(ref="provenance/a", label="A", kind="provenance"),
        SourceNameCandidate(ref="provenance/b", label="B", kind="provenance"),
    ),
)
_ENTITY_GROUP = AmbiguousEntityReading(
    text="Congo",
    candidates=(
        EntityCandidate(ref="country/COD", label="Democratic Republic of the Congo"),
        EntityCandidate(ref="country/COG", label="Republic of the Congo"),
    ),
    entity=EntityKey(name="Congo", role="donor"),
)


@pytest.mark.parametrize(
    ("kind", "reason", "field", "group"),
    [
        (
            ReferralKind.SOURCE_NAME_AMBIGUOUS,
            "source_ambiguous",
            "ambiguous_sources",
            _SOURCE_GROUP,
        ),
        (
            ReferralKind.ENTITY_NAME_AMBIGUOUS,
            "entity_ambiguous",
            "ambiguous_entities",
            _ENTITY_GROUP,
        ),
    ],
    ids=["source", "entity"],
)
def test_return_to_planner_carries_the_choices_search_offered(
    real_schemas, draft, context_holding, kind, reason, field, group
):
    context = context_holding(draft())
    ask = draft().requirement("annual_debt_service")
    record = DiscoveryRecord(
        revision=plan_revision(draft()),
        tool="search",
        requirement_id=ask.id,
        requirement_key=requirement_revision(ask),
        status=DiscoveryStatus.NO_DATA,
        reason=reason,
        **{field: (group,)},
    )
    save_log(context.state, load_log(context.state).with_record(record, ()))
    result = _core(real_schemas).return_to_planner(
        kind=kind,
        reason="Choose one",
        requirement_id=ask.id,
        state=context.state,
    )
    assert result["outcome"] == "referred"
    # An entity reading reaches the planner with its picks naming the requirement.
    offered = group.picked_under(ask.id) if isinstance(group, AmbiguousEntityReading) else group
    assert result["referral"][field] == [offered.model_dump(mode="json")]
    assert result["referral"]["candidates"] == []
    # Only the entity referral carries how to settle its choice.
    assert result["referral"].get("repair") == (
        ENTITY_CHOICE_REPAIR if kind is ReferralKind.ENTITY_NAME_AMBIGUOUS else None
    )


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(
            {
                "kind": ReferralKind.PINNED_SOURCE_NOT_FOUND.value,
                "requirement_id": "debt_history",
                "reason": f"'debt_history' pins {SPEC_DEBT_HISTORY!r}, which this revision's "
                "discovery did not find.",
            },
            id="discovery-stop",
        ),
        pytest.param(
            _compile_failure_action(
                [
                    CompileIssue(
                        code=CompileIssueCode.SOURCE_UNUSABLE,
                        reason=f"source {SPEC_DEBT_HISTORY} cannot serve requirement "
                        "'debt_history': the source starts after the years asked",
                        operation_id="debt_history",
                        requirement_id="debt_history",
                    )
                ],
                requirement_of={"debt_history": "debt_history"},
            ).arguments,
            id="compile-issue",
        ),
    ],
)
async def test_a_referral_on_a_copy_names_its_origin_to_the_model(
    real_schemas: list[ToolSchema],
    decision: Callable[..., Any],
    context_holding: ContextHolding,
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, Any],
) -> None:
    """The model wrote `debt` and the split added the copy `debt_history`, so the referral names `debt` to the model.

    The referral in session state keeps the copy's id, which the discovery
    log's records key on.
    """

    async def run_translate(state: Any, *, core: TranslatorCore) -> dict[str, object]:
        return core.return_to_planner(state=state, **arguments)

    monkeypatch.setattr(harness.agents.planner.translate.tool, "run_translate", run_translate)
    context = context_holding(split_draft(decision))

    answer = await build_translate(surface=FixtureSurface(schemas=real_schemas))(
        FakeCall(context.state)
    )

    assert answer["kind"] == arguments["kind"]
    assert answer["requirement_id"] == "debt"
    assert "'debt'" in str(answer["reason"])
    assert "debt_history" not in json.dumps(answer)
    sentence = refusal_sentence(not_ready(answer))
    assert "'debt'" in sentence
    assert "debt_history" not in sentence
    stored = load_referral(context.state)
    assert stored is not None
    assert stored.requirement_id == "debt_history"


@pytest.mark.parametrize("requirement_id", ["debt", "debt_history"])
def test_an_entity_referral_offers_its_authored_requirement_picks(decision, requirement_id):
    reading = AmbiguousEntityReading(
        text="Central Africa",
        entity=EntityKey(name="Central Africa", role="recipient"),
        candidates=(
            EntityCandidate(
                ref="region/UN_CentralAfrica", label="UN", restate_as="Central Africa (UN)"
            ),
            EntityCandidate(ref="region/AU_CentralAfrica", label="AU"),
        ),
    )
    referral = Referral(
        kind=ReferralKind.ENTITY_NAME_AMBIGUOUS,
        reason="r",
        requirement_id=requirement_id,
        ambiguous_entities=(reading,),
        repair=ENTITY_CHOICE_REPAIR,
    )
    payload = referral_payload(referral)

    answer = authored_answer(payload, split_of(split_draft(decision)))
    readings = cast("list[dict[str, Any]]", answer["ambiguous_entities"])

    assert answer["requirement_id"] == "debt"
    assert [candidate["pick"] for candidate in readings[0]["candidates"]] == [
        "debt|recipient|Central Africa|Central Africa (UN)",
        "debt|recipient|Central Africa|region/AU_CentralAfrica",
    ]
    assert payload == referral_payload(referral)


def _offer(spec_id: str) -> dict[str, object]:
    return {"spec_id": spec_id, "sentence": "external debt service paid"}


def _withheld(spec_id: str) -> dict[str, object]:
    return {"sentence": "external debt service paid", "dropped": [spec_id]}


@pytest.mark.parametrize(
    ("about", "stale_ids"),
    [
        ("debt_history", ["debt"]),
        ("debt", ["debt_history"]),
        ("other", ["debt_history", "debt"]),
    ],
    ids=["about-the-copy", "about-the-origin", "both-stale"],
)
def test_a_referral_joins_what_it_offers_a_copy_and_its_origin(
    decision: Callable[..., Any], about: str, stale_ids: list[str]
) -> None:
    """Entries for `debt` and its copy `debt_history` become one entry for `debt`, the origin's own first, losing no source or repair."""
    entries: dict[str, dict[str, object]] = {
        "debt": {
            "candidates": [_offer(SPEC_KENYA)],
            "withheld": [_withheld("debt")],
            "repair": "name 'Kenya' as debtor in `entities` and drop 'debtor' from `across`",
        },
        "debt_history": {
            "candidates": [_offer(SPEC_KENYA), _offer(SPEC_OTHER)],
            "withheld": [_withheld("debt_history")],
            "repair": "name 'Kenya' as debtor on 'debt_history' and drop 'debtor' from `across`",
        },
    }
    answer: dict[str, object] = {
        "kind": ReferralKind.PINNED_SOURCE_NOT_FOUND.value,
        "reason": "a pin was not found",
        "requirement_id": about,
        "candidates": [_offer(SPEC_THIRD)] if about == "other" else [],
        **entries.get(about, {}),
        "stale_pins": [{"requirement_id": step_id, **entries[step_id]} for step_id in stale_ids],
    }

    mapped = authored_.authored_answer(answer, split_of(split_draft(decision)))

    joined = {
        "candidates": [_offer(SPEC_KENYA), _offer(SPEC_OTHER)],
        "withheld": [_withheld("debt"), _withheld("debt_history")],
        "repair": entries["debt"]["repair"],
    }
    if about == "other":
        assert mapped["stale_pins"] == [{"requirement_id": "debt", **joined}]
        assert mapped["candidates"] == [_offer(SPEC_THIRD)]
        return
    assert mapped["stale_pins"] == []
    assert mapped["requirement_id"] == "debt"
    assert {field: mapped[field] for field in joined} == joined


def test_an_anchor_reads_value_that_is_no_mapping_holds_no_reads(
    empty_context: Any, caplog: pytest.LogCaptureFixture
) -> None:
    empty_context.state[ANCHOR_READS_STATE_KEY] = ["x"]

    with caplog.at_level("WARNING", logger="harness.agents.planner.translate.core"):
        held = held_anchor_reads(empty_context.state)

    assert held == ()
    assert ANCHOR_READS_STATE_KEY in caplog.text
    assert "list" in caplog.text
