"""The executor against the in-process services: a plan is compiled, approved and run.

The upstream mint is canned and the artifact fetch patched, so no socket opens.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import re
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from analysis_mcp.server import mcp as analysis_mcp
from common.apis.client import LiveApisClient
from common.materialisation.frame_name import KIND_COLUMNS
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from common.materialisation.stores.holder import get_store as get_frame_store
from common.mcp.meta_keys import COMPONENT_REPLY_META_KEY, RESOLVED_PAYLOAD_META_KEY
from data_mcp.definitions.identity import canonicalize, spec_id_for
from data_mcp.server import mcp as data_mcp
from data_mcp.upstream import holder as client_holder
from harness.agents.host.surface import child_executor
from harness.cards.frames.provenance import ProvenanceStore
from harness.cards.rolling.cards import RollingCards
from harness.graph.answer import link_evidence_to_terminal_frames
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.execution.completion import ResultPublisher
from harness.pipeline.execution.entry import execute_approved_plan
from harness.pipeline.execution.outcomes import Accepted, MethodChoiceNeeded
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import (
    ProgressCallback,
    ToolCallResult,
    ToolSchema,
)
from harness.pipeline.translation.mechanical import build_translation
from harness.plan.model.decisions import Decision, DecisionFixes, PlanStatus, ResolvedBy
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import (
    AggregateRequirement,
    DatasetRequirement,
    Entity,
    FilterRequirement,
    FirstYear,
    GrowthRequirement,
    RankRequirement,
    RequirementSide,
    ShareOfRequirement,
    SumOfRequirement,
    Unit,
)
from harness.plan.search.families import member_digest
from harness.plan.terms.operations import (
    AggregateOperation,
    FilterOperation,
    GrowthOperation,
    RankOperation,
    RetrieveOperation,
    ShareOfOperation,
    Side,
    SumOfOperation,
    Translation,
)
from harness.plan.terms.records import (
    DenominatorScope,
    EntityIn,
    GroupBy,
    GrowthChange,
    Period,
    PeriodIn,
    PeriodThreshold,
    PlaceLevel,
    PlaceType,
    RankAmong,
    RankDirection,
    Reduction,
    RelativePeriod,
    RollingWindow,
)
from harness.plan.terms.workflow import OpenEntityAxis, ResolvedEntity, SelectedSource
from harness.server import create_app
from harness.settings import Settings
from harness.studio.clients.executor import McpExecutor
from harness.studio.translate.recording import RecordingSurface
from harness.tools.build import build_orchestrator_tools
from harness.tools.call import OrchestratorCall
from harness.turn.slots.frames import frame_id_for, register_frames
from harness.turn.slots.keys import ORCHESTRATOR_FRAMES_KEY
from testkit import identity_v2
from testkit.env import clean_env

from ...support.replay_support import data_mcp_client
from ...support.resolved_revision import resolved_revision
from ...support.studio.canonical_versions import version_of
from ...support.studio.computed_derives import APIS, ComputedDerives, computed_derives
from ...support.studio.stand_in_child import serve_children
from ...support.studio.stored_versions import StoredVersions

SPEC_ID = "spec_" + "5" * 32
YEARS = [str(year) for year in range(2015, 2025)]

IDENTITY: dict[str, Any] = {
    "identity_version": "spec1",
    "shape": {"id": "DebtServicePaid", "kind": "stat_var"},
    "entities": {"recipient": ["country/KEN"]},
    "facets": {"unit": {"ref": "USD", "state": "value"}},
    "requested_window": {"kind": "all"},
    "slots": [],
}


_clean_env = clean_env(("DATABASE_URL", "PORT"))


@pytest.fixture
def derives(monkeypatch: pytest.MonkeyPatch) -> Iterator[ComputedDerives]:
    with computed_derives(monkeypatch) as served:
        yield served


@pytest.fixture
def publisher() -> ResultPublisher:
    """`McpExecutor.publish_result`, as the deployed app has it. It publishes nothing."""
    return McpExecutor(settings=Settings()).publish_result


@pytest.fixture(autouse=True)
async def _reset_data_mcp_client() -> AsyncIterator[None]:
    """The lifespan leaves `upstream.holder` alone, so a client set here would leak."""
    yield
    client_holder.set_client(None)


def _with_statistics_artifact(response: dict[str, Any]) -> dict[str, Any]:
    """As a mint states them. Mutates `response`."""
    statistics = response["statistics"]
    response["series_count"] = len(statistics)
    response["artifacts"] = [
        *response["artifacts"],
        {
            "artifact_digest": "sha256:" + "8" * 64,
            "rendering": {"statistics": "series"},
            "bytes": 512,
            "media_type": "application/vnd.apache.parquet",
            "created_at": "2026-08-11T00:00:00+00:00",
            "tier": "working",
            "url": "/links/should-not-be-fetched",
        },
    ]
    return response


def _parquet_bytes() -> bytes:
    table = pa.table(
        {
            "stat_var": pa.array(["dcid:DebtServicePaid"] * len(YEARS), type=pa.string()),
            "recipient": pa.array(["country/KEN"] * len(YEARS), type=pa.string()),
            "time_period": pa.array(YEARS, type=pa.string()),
            "value": pa.array([float(100 + i) for i in range(len(YEARS))], type=pa.float64()),
            "unit": pa.array(["USD"] * len(YEARS), type=pa.string()),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


CONTENT_VERSION = version_of(_parquet_bytes())


def _mint_response() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "definition": {"schema_version": 1, "spec_id": SPEC_ID, "identity": IDENTITY},
        "content_version": CONTENT_VERSION,
        "coverage": {"rows": len(YEARS), "dimensions": [{"label": "years", "count": len(YEARS)}]},
        "citation": {"text": "World Bank, International Debt Statistics", "sources": []},
        "trace": {
            "graph_revision": "g1",
            "facets": [],
            "resolved_stat_vars": [{"ref": "dcid:DebtServicePaid", "roles": ["recipient"]}],
        },
        "warnings": [],
        "artifacts": [
            {
                "artifact_digest": f"sha256:{hashlib.sha256(_parquet_bytes()).hexdigest()}",
                "rendering": {"bundle": False, "format": "parquet", "layout": "frame"},
                "bytes": len(_parquet_bytes()),
                "media_type": "application/vnd.apache.parquet",
                "created_at": "2026-08-11T00:00:00+00:00",
                "tier": "working",
                "url": "/links/should-not-be-fetched",
            }
        ],
        "statistics": [
            {
                "stat_var": "dcid:DebtServicePaid",
                "entities": [{"role": "recipient", "ref": "country/KEN"}],
                "facet": {"unit": "USD"},
                "observations": len(YEARS),
                "first": {"value": 100.0, "period": YEARS[0]},
                "latest": {"value": 109.0, "period": YEARS[-1]},
                "minimum": {"value": 100.0, "period": YEARS[0]},
                "maximum": {"value": 109.0, "period": YEARS[-1]},
            }
        ],
    }


def _approved_plan(
    decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    derived_requirement: Callable[..., AggregateRequirement],
    schemas: dict[str, Any],
) -> Plan:
    source = SelectedSource(
        spec_id=SPEC_ID,
        sentence="external debt service paid by Kenya, 2015 to 2024",
        has_data=True,
        served_count=1,
        shape_member_digest=member_digest(["DebtServicePaid"]),
        entities=(ResolvedEntity(role="recipient", ref="country/KEN", label="Kenya"),),
        unit_ref="USD",
        unit_label="US dollars",
        coverage_window=Period(start=2015, end=2024),
        identity=IDENTITY,
    )
    draft = Plan(
        question="How much has Kenya paid to service its debt each year since 2015?",
        decisions=[decision()],
        evidence_requirements=[requirement(), derived_requirement()],
        status=PlanStatus.DRAFT,
    )
    translation = Translation(
        operations=[
            RetrieveOperation(id="debt", requirement_id="annual_debt_service", spec_id=SPEC_ID),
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
        schemas=schemas,
        discovered={"annual_debt_service": source},
    )
    assert compiled.workflow is not None, compiled.issues
    return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
        at=datetime.now(UTC)
    )


async def test_an_approved_plan_runs_end_to_end_through_the_in_process_services(
    derives: ComputedDerives,
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    derived_requirement: Callable[..., AggregateRequirement],
    publisher: ResultPublisher,
    pg_database_url: str,
) -> None:
    versions = derives.stored
    versions.add(spec_id=SPEC_ID, frame_file=_parquet_bytes(), citation=("World Bank",))

    client_holder.set_client(data_mcp_client(versions.around(_unexpected)))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with running_lifespan(app):
        surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
        schemas = {schema.name: schema for schema in await surface.list_tools()}
        approved = _approved_plan(decision, requirement, derived_requirement, schemas)

        finished, outcome = await execute_approved_plan(
            approved, surface=surface, publisher=publisher
        )

    assert isinstance(outcome, Accepted), outcome
    assert finished.status is PlanStatus.COMPLETED
    assert [step.step_id for step in outcome.steps] == ["debt", "totals"]
    assert outcome.steps[0].frame_ref.spec_id == SPEC_ID
    assert outcome.steps[0].frame_ref.content_version == CONTENT_VERSION
    assert outcome.results["totals"].spec_id not in ("", SPEC_ID)
    assert [row["value"] for row in derives.rows(outcome.results["totals"])] == [
        float(100 + i) for i in range(len(YEARS))
    ]
    (evidence,) = outcome.evidence
    assert evidence.requirement_id == "annual_debt_service"
    assert evidence.stat_vars == ("DebtServicePaid",)
    assert evidence.window == Period(start=2015, end=2024)
    # The source's unit states a currency and no price basis.
    assert [gap.code.value for gap in evidence.gaps] == ["unit_price_basis_unverified"]
    assert evidence.citation.startswith("World Bank")


async def test_an_approved_retrieval_reads_its_stored_version_through_the_in_process_services(
    derives: ComputedDerives,
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    requirement: Callable[..., DatasetRequirement],
    publisher: ResultPublisher,
    pg_database_url: str,
) -> None:
    """The version result is the step's frame, its evidence and its citation."""
    _with_statistics_artifact(_mint_response())
    versions = derives.stored
    versions.add(spec_id=SPEC_ID, frame_file=_parquet_bytes(), citation=("World Bank",))

    def unexpected(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError(f"unexpected call to {request.url.path}")

    client_holder.set_client(data_mcp_client(versions.around(unexpected)))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with running_lifespan(app):
        surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
        schemas = {schema.name: schema for schema in await surface.list_tools()}
        source = SelectedSource(
            spec_id=SPEC_ID,
            sentence="external debt service paid by Kenya, 2015 to 2024",
            has_data=True,
            served_count=1,
            shape_member_digest=member_digest(["DebtServicePaid"]),
            entities=(ResolvedEntity(role="recipient", ref="country/KEN", label="Kenya"),),
            unit_ref="USD",
            unit_label="US dollars",
            coverage_window=Period(start=2015, end=2024),
            identity=IDENTITY,
        )
        draft = Plan(
            question="How much has Kenya paid to service its debt each year since 2015?",
            decisions=[decision()],
            evidence_requirements=[requirement()],
            status=PlanStatus.DRAFT,
        )
        translation = Translation(
            operations=[
                RetrieveOperation(id="debt", requirement_id="annual_debt_service", spec_id=SPEC_ID)
            ],
            terminal=["debt"],
        )
        compiled = compile_plan(
            plan=draft,
            translation=translation,
            schemas=schemas,
            discovered={"annual_debt_service": source},
        )
        assert compiled.workflow is not None, compiled.issues
        approved = draft.with_translation(
            translation=translation, workflow=compiled.workflow
        ).approve(at=datetime.now(UTC))

        finished, outcome = await execute_approved_plan(
            approved, surface=surface, publisher=publisher
        )

    assert isinstance(outcome, Accepted), outcome
    assert finished.status is PlanStatus.COMPLETED
    (step,) = outcome.steps
    assert (step.frame_ref.spec_id, step.frame_ref.content_version) == (SPEC_ID, CONTENT_VERSION)
    (evidence,) = outcome.evidence
    assert evidence.spec_id == SPEC_ID
    assert evidence.stat_vars == ("DebtServicePaid",)
    assert evidence.window == Period(start=2015, end=2024)
    assert evidence.citation == "World Bank"
    assert versions.read == ["parquet"]


HEALTH_SPEC = "spec_" + "7" * 32
TOTAL_SPEC = "spec_" + "8" * 32

RANK_SPEC = "spec_" + "e" * 32

KENYA_RECIPIENT = ResolvedEntity(role="recipient", ref="country/KEN", label="Kenya")
UGANDA_RECIPIENT = ResolvedEntity(role="recipient", ref="country/UGA", label="Uganda")
TANZANIA_RECIPIENT = ResolvedEntity(role="recipient", ref="country/TZA", label="Tanzania")


def _donor_parquet_bytes(*, spec_id: str, values: dict[str, float]) -> bytes:
    stat_var = (
        "dcid:OfficialDevelopmentAssistanceToHealth"
        if spec_id == HEALTH_SPEC
        else "dcid:TotalOfficialDevelopmentAssistance"
    )
    donors = sorted(values)
    table = pa.table(
        {
            "stat_var": pa.array([stat_var] * len(donors), type=pa.string()),
            "donor": pa.array(donors, type=pa.string()),
            "time_period": pa.array(["2023"] * len(donors), type=pa.string()),
            "value": pa.array([values[donor] for donor in donors], type=pa.float64()),
            "unit": pa.array(["USD"] * len(donors), type=pa.string()),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _donor_mint_response(*, spec_id: str, values: dict[str, float]) -> dict[str, Any]:
    parquet = _donor_parquet_bytes(spec_id=spec_id, values=values)
    content_version = version_of(parquet)
    stat_var = (
        "OfficialDevelopmentAssistanceToHealth"
        if spec_id == HEALTH_SPEC
        else "TotalOfficialDevelopmentAssistance"
    )
    donors = sorted(values)
    return {
        "schema_version": 1,
        "definition": {
            "schema_version": 1,
            "spec_id": spec_id,
            "identity": {
                "identity_version": "spec1",
                "shape": {"id": stat_var, "kind": "stat_var"},
                "entities": {"origin": [f"country/{code}" for code in ("USA", "GBR", "FRA")]},
                "facets": {"unit": {"ref": "USD", "state": "value"}},
                "requested_window": {"kind": "all"},
                "slots": [],
            },
        },
        "content_version": content_version,
        "coverage": {"rows": len(donors), "dimensions": [{"label": "years", "count": 1}]},
        "citation": {"text": "OECD DAC", "sources": []},
        "trace": {"graph_revision": "g1", "facets": []},
        "warnings": [],
        "artifacts": [
            {
                "artifact_digest": f"sha256:{hashlib.sha256(parquet).hexdigest()}",
                "rendering": {"bundle": False, "format": "parquet", "layout": "frame"},
                "bytes": len(parquet),
                "media_type": "application/vnd.apache.parquet",
                "created_at": "2026-08-11T00:00:00+00:00",
                "tier": "working",
                "url": "/links/should-not-be-fetched",
            }
        ],
        # One combined entry naming all three donors would read as one series with more observations
        # than its one-year span (`grain_ambiguous`).
        "statistics": [
            {
                "stat_var": f"dcid:{stat_var}",
                "entities": [{"role": "donor", "ref": f"country/{code}"}],
                "facet": {"unit": "USD"},
                "observations": 1,
                "first": {"value": values[f"country/{code}"], "period": "2023"},
                "latest": {"value": values[f"country/{code}"], "period": "2023"},
                "minimum": {"value": values[f"country/{code}"], "period": "2023"},
                "maximum": {"value": values[f"country/{code}"], "period": "2023"},
            }
            for code in ("USA", "GBR", "FRA")
        ],
    }


HEALTH_VALUES = {
    "country/USA": 6_000_000_000.0,
    "country/GBR": 3_000_000_000.0,
    "country/FRA": 9_000_000_000.0,
}
TOTAL_VALUES = {
    "country/USA": 20_000_000_000.0,
    "country/GBR": 15_000_000_000.0,
    "country/FRA": 12_000_000_000.0,
}


def _share_approved_plan(decision: Callable[..., Decision], schemas: dict[str, Any]) -> Plan:
    """`retrieve(health) + retrieve(total) -> share_of(axis=donor, per_axis) -> rank`."""
    # `SelectedSource.entities` is what discovery resolved for the requirement's one named donor.
    # Naming all three the frame has would trip `ENTITY_REQUIRED`.
    focus = (ResolvedEntity(role="donor", ref="country/USA", label="United States"),)
    health_source = SelectedSource(
        spec_id=HEALTH_SPEC,
        sentence="ODA to health from the United States, the United Kingdom and France, 2023",
        has_data=True,
        served_count=1,
        shape_member_digest=member_digest(["OfficialDevelopmentAssistanceToHealth"]),
        entities=focus,
        unit_ref="USD",
        unit_label="US dollars",
        coverage_window=Period(start=2023, end=2023),
        identity=_donor_mint_response(spec_id=HEALTH_SPEC, values=HEALTH_VALUES)["definition"][
            "identity"
        ],
    )
    total_source = SelectedSource(
        spec_id=TOTAL_SPEC,
        sentence="total ODA from the United States, the United Kingdom and France, 2023",
        has_data=True,
        served_count=1,
        shape_member_digest=member_digest(["TotalOfficialDevelopmentAssistance"]),
        entities=focus,
        unit_ref="USD",
        unit_label="US dollars",
        coverage_window=Period(start=2023, end=2023),
        identity=_donor_mint_response(spec_id=TOTAL_SPEC, values=TOTAL_VALUES)["definition"][
            "identity"
        ],
    )
    # `among='population'` means the source has every donor, while the requirement names one. Naming
    # all three would trip `ENTITY_REQUIRED`.
    health_req = DatasetRequirement(
        id="health_oda",
        decision_ids=["measure"],
        measure="ODA to health",
        entities=[Entity(name="United States", role="donor")],
        period=Period(start=2023, end=2023),
    )
    total_req = DatasetRequirement(
        id="total_oda",
        decision_ids=["measure"],
        measure="total ODA",
        entities=[Entity(name="United States", role="donor")],
        period=Period(start=2023, end=2023),
    )
    share_req = ShareOfRequirement(
        id="health_share",
        decision_ids=["measure"],
        numerator=RequirementSide(input_id="health_oda"),
        denominator=RequirementSide(input_id="total_oda"),
        axis="donor",
        denominator_scope=DenominatorScope.PER_AXIS,
    )
    rank_req = RankRequirement(
        id="ranked",
        decision_ids=["measure", "population_scope"],
        input_id="health_share",
        direction=RankDirection.HIGHEST_FIRST,
        among=RankAmong.POPULATION,
        axis="donor",
    )
    population_decision = decision(
        slot="population_scope",
        description="Whether the rank compares only the three named donors or every donor the source holds.",
        options=["the three named donors only", "every donor the source holds"],
        chosen="every donor the source holds",
        resolved_by=ResolvedBy.USER,
        rationale="The question asks how each donor's own share ranks, over the whole population.",
        fixes=DecisionFixes(among=RankAmong.POPULATION),
    )
    draft = Plan(
        question="Rank donors by their share of official development assistance to health.",
        decisions=[decision(), population_decision],
        evidence_requirements=[health_req, total_req, share_req, rank_req],
        status=PlanStatus.DRAFT,
    )
    translation = Translation(
        operations=[
            RetrieveOperation(id="health", requirement_id="health_oda", spec_id=HEALTH_SPEC),
            RetrieveOperation(id="total", requirement_id="total_oda", spec_id=TOTAL_SPEC),
            ShareOfOperation(
                id="health_share",
                requirement_id="health_share",
                numerator=Side(input="health"),
                denominator=Side(input="total"),
                axis="donor",
                denominator_scope=DenominatorScope.PER_AXIS,
            ),
            RankOperation(
                id="ranked",
                requirement_id="ranked",
                input="health_share",
                direction=RankDirection.HIGHEST_FIRST,
                among=RankAmong.POPULATION,
                axis="donor",
            ),
        ],
        terminal=["ranked"],
    )
    compiled = compile_plan(
        plan=draft,
        translation=translation,
        schemas=schemas,
        discovered={"health_oda": health_source, "total_oda": total_source},
    )
    assert compiled.workflow is not None, compiled.issues
    return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
        at=datetime.now(UTC)
    )


async def test_the_keyed_share_chain_runs_end_to_end_through_the_in_process_services(
    derives: ComputedDerives,
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    publisher: ResultPublisher,
    pg_database_url: str,
) -> None:
    """France has the largest share of its total but not the largest health figure."""

    versions = derives.stored
    for spec_id, values in ((HEALTH_SPEC, HEALTH_VALUES), (TOTAL_SPEC, TOTAL_VALUES)):
        versions.add(
            spec_id=spec_id, frame_file=_donor_parquet_bytes(spec_id=spec_id, values=values)
        )

    client_holder.set_client(data_mcp_client(versions.around(_unexpected)))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with running_lifespan(app):
        surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
        schemas = {schema.name: schema for schema in await surface.list_tools()}
        approved = _share_approved_plan(decision, schemas)

        finished, outcome = await execute_approved_plan(
            approved, surface=surface, publisher=publisher
        )

    assert isinstance(outcome, Accepted), outcome
    assert finished.status is PlanStatus.COMPLETED
    assert [step.step_id for step in outcome.steps] == ["health", "total", "health_share", "ranked"]
    rank_digest = outcome.steps[-1].digest
    # France's share of its total is 0.75.
    assert "\n  - country/FRA: 75.0%\n" in rank_digest


RANK_IDENTITY: dict[str, Any] = {
    "identity_version": "spec1",
    "shape": {"id": "AidReceived", "kind": "stat_var"},
    "entities": {"recipient": ["country/KEN", "country/UGA", "country/TZA"]},
    "facets": {"unit": {"ref": "USD", "state": "value"}},
    "requested_window": {"kind": "all"},
    "slots": [],
}


def _rank_parquet_bytes() -> bytes:
    """Uganda has no row in 2011, the hole the filter before the growth exists for."""
    rows = [
        ("country/KEN", "2010", 50.0),
        ("country/UGA", "2010", 30.0),
        ("country/TZA", "2010", 70.0),
        ("country/KEN", "2011", 60.0),
        ("country/TZA", "2011", 40.0),
        ("country/KEN", "2012", 90.0),
        ("country/UGA", "2012", 80.0),
        ("country/TZA", "2012", 20.0),
    ]
    table = pa.table(
        {
            "stat_var": pa.array(["dcid:AidReceived"] * len(rows), type=pa.string()),
            "recipient": pa.array([row[0] for row in rows], type=pa.string()),
            "time_period": pa.array([row[1] for row in rows], type=pa.string()),
            "value": pa.array([row[2] for row in rows], type=pa.float64()),
            "unit": pa.array(["USD"] * len(rows), type=pa.string()),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _rank_approved_plan(decision: Callable[..., Decision], schemas: dict[str, Any]) -> Plan:
    """`retrieve -> rank(per_period=True) -> filter(EntityIn=[Kenya]) -> growth(absolute)`."""
    source = SelectedSource(
        spec_id=RANK_SPEC,
        sentence="aid received by Kenya, Uganda and Tanzania, 2010 to 2012",
        has_data=True,
        served_count=1,
        shape_member_digest=member_digest(["AidReceived"]),
        entities=(KENYA_RECIPIENT, UGANDA_RECIPIENT, TANZANIA_RECIPIENT),
        unit_ref="USD",
        unit_label="US dollars",
        coverage_window=Period(start=2010, end=2012),
        identity=RANK_IDENTITY,
    )
    population_decision = decision(
        slot="population_scope",
        description="Whether the rank compares Kenya alone or every recipient the source holds.",
        options=["Kenya alone", "every recipient the source holds"],
        chosen="every recipient the source holds",
        resolved_by=ResolvedBy.USER,
        rationale="The question asks how Kenya's own position has moved among every recipient.",
        fixes=DecisionFixes(among=RankAmong.POPULATION),
    )
    aid_req = DatasetRequirement(
        id="aid_received",
        decision_ids=["measure", "population_scope"],
        measure="aid received",
        entities=[Entity(name="Kenya", role="recipient")],
        period=Period(start=2010, end=2012),
    )
    rank_req = RankRequirement(
        id="ranked",
        decision_ids=["measure", "population_scope"],
        input_id="aid_received",
        direction=RankDirection.HIGHEST_FIRST,
        among=RankAmong.POPULATION,
        axis="recipient",
        per_period=True,
        window_start=2010,
        window_end=2012,
    )
    filter_req = FilterRequirement(
        id="kenya_only",
        decision_ids=["population_scope"],
        input_id="ranked",
        predicates=(EntityIn(names=("Kenya",), role="recipient"),),
    )
    growth_req = GrowthRequirement(
        id="growth_of_rank",
        decision_ids=["measure"],
        input_id="kenya_only",
        window_start=2010,
        window_end=2012,
        change=GrowthChange.ABSOLUTE,
    )
    draft = Plan(
        question="How has Kenya's rank among aid recipients changed since 2010?",
        decisions=[decision(), population_decision],
        evidence_requirements=[aid_req, rank_req, filter_req, growth_req],
        status=PlanStatus.DRAFT,
    )
    translation = Translation(
        operations=[
            RetrieveOperation(id="aid", requirement_id="aid_received", spec_id=RANK_SPEC),
            RankOperation(
                id="ranked",
                requirement_id="ranked",
                input="aid",
                direction=RankDirection.HIGHEST_FIRST,
                among=RankAmong.POPULATION,
                axis="recipient",
                per_period=True,
                window_start=2010,
                window_end=2012,
            ),
            FilterOperation(
                id="kenya_only",
                requirement_id="kenya_only",
                input="ranked",
                predicates=(EntityIn(names=("Kenya",), role="recipient"),),
            ),
            GrowthOperation(
                id="growth_of_rank",
                requirement_id="growth_of_rank",
                input="kenya_only",
                window_start=2010,
                window_end=2012,
                change=GrowthChange.ABSOLUTE,
            ),
        ],
        terminal=["growth_of_rank"],
    )
    compiled = compile_plan(
        plan=draft,
        translation=translation,
        schemas=schemas,
        discovered={"aid_received": source},
    )
    assert compiled.workflow is not None, compiled.issues
    return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
        at=datetime.now(UTC)
    )


async def test_kenyas_rank_series_runs_end_to_end_through_the_in_process_services(
    derives: ComputedDerives,
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    publisher: ResultPublisher,
    pg_database_url: str,
) -> None:
    """Uganda has no row in 2011, so rank positions depend on who reported that year."""

    versions = derives.stored
    versions.add(spec_id=RANK_SPEC, frame_file=_rank_parquet_bytes())

    client_holder.set_client(data_mcp_client(versions.around(_unexpected)))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with running_lifespan(app):
        surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
        schemas = {schema.name: schema for schema in await surface.list_tools()}
        approved = _rank_approved_plan(decision, schemas)

        finished, outcome = await execute_approved_plan(
            approved, surface=surface, publisher=publisher
        )

    assert isinstance(outcome, Accepted), outcome
    assert finished.status is PlanStatus.COMPLETED
    assert [step.step_id for step in outcome.steps] == [
        "aid",
        "ranked",
        "kenya_only",
        "growth_of_rank",
    ]
    growth_digest = outcome.steps[-1].digest
    assert "country/KEN: 1 place better, from 2nd to 1st" in growth_digest


TOP_DONOR_SPEC = "spec_" + "c" * 32

# In billions of US dollars, by donor ref.
TOP_DONOR_VALUES = {
    "country/USA": 64.7,
    "country/DEU": 37.9,
    "country/JPN": 19.6,
    "country/GBR": 15.4,
    "country/FRA": 15.1,
    "country/CAN": 6.9,
}
TOP_DONORS = (
    ResolvedEntity(role="donor", ref="country/USA", label="United States"),
    ResolvedEntity(role="donor", ref="country/DEU", label="Germany"),
    ResolvedEntity(role="donor", ref="country/JPN", label="Japan"),
    ResolvedEntity(role="donor", ref="country/GBR", label="United Kingdom"),
    ResolvedEntity(role="donor", ref="country/FRA", label="France"),
    ResolvedEntity(role="donor", ref="country/CAN", label="Canada"),
)
TOP_DONOR_IDENTITY: dict[str, Any] = {
    "identity_version": "spec1",
    "shape": {"id": "OdaDisbursed", "kind": "stat_var"},
    "entities": {"origin": [donor.ref for donor in TOP_DONORS]},
    "facets": {"unit": {"ref": "USD", "state": "value"}},
    "requested_window": {"kind": "all"},
    "slots": [],
}


def _top_donor_parquet_bytes() -> bytes:
    donors = sorted(TOP_DONOR_VALUES)
    table = pa.table(
        {
            "stat_var": pa.array(["dcid:OdaDisbursed"] * len(donors), type=pa.string()),
            "donor": pa.array(donors, type=pa.string()),
            "time_period": pa.array(["2023"] * len(donors), type=pa.string()),
            "value": pa.array([TOP_DONOR_VALUES[d] for d in donors], type=pa.float64()),
            "unit": pa.array(["USD"] * len(donors), type=pa.string()),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _top_donors_approved_plan(decision: Callable[..., Decision], schemas: dict[str, Any]) -> Plan:
    """`retrieve -> rank(limit=3)` over every donor the source has."""
    source = SelectedSource(
        spec_id=TOP_DONOR_SPEC,
        sentence="ODA disbursed by six DAC donors, 2023",
        has_data=True,
        served_count=1,
        shape_member_digest=member_digest(["OdaDisbursed"]),
        entities=TOP_DONORS,
        unit_ref="USD",
        unit_label="US dollars",
        coverage_window=Period(start=2023, end=2023),
        identity=TOP_DONOR_IDENTITY,
    )
    oda_req = DatasetRequirement(
        id="oda_disbursed",
        decision_ids=["measure"],
        measure="ODA disbursed",
        entities=[Entity(name=donor.label, role="donor") for donor in TOP_DONORS],
        period=Period(start=2023, end=2023),
    )
    rank_req = RankRequirement(
        id="top_three",
        decision_ids=["measure", "population_scope"],
        input_id="oda_disbursed",
        direction=RankDirection.HIGHEST_FIRST,
        among=RankAmong.POPULATION,
        axis="donor",
        limit=3,
    )
    population_decision = decision(
        slot="population_scope",
        description="Whether the rank compares the named donors or every donor the source holds.",
        options=["the named donors only", "every donor the source holds"],
        chosen="every donor the source holds",
        resolved_by=ResolvedBy.USER,
        rationale="The question asks for the top three donors overall.",
        fixes=DecisionFixes(among=RankAmong.POPULATION),
    )
    draft = Plan(
        question="Which three donors disbursed the most ODA in 2023?",
        decisions=[decision(), population_decision],
        evidence_requirements=[oda_req, rank_req],
        status=PlanStatus.DRAFT,
    )
    translation = build_translation(draft, {"oda_disbursed": TOP_DONOR_SPEC})
    compiled = compile_plan(
        plan=draft,
        translation=translation,
        schemas=schemas,
        discovered={"oda_disbursed": source},
    )
    assert compiled.workflow is not None, compiled.issues
    return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
        at=datetime.now(UTC)
    )


async def test_a_top_three_rank_keeps_three_donors_and_reports_the_rest(
    derives: ComputedDerives,
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    publisher: ResultPublisher,
    pg_database_url: str,
) -> None:
    """The three cut donors reach the digest and the trace as a `beyond_limit` exclusion."""

    derives.sentence = "Ranked donors by ODA, keeping the top 3."
    versions = derives.stored
    versions.add(spec_id=TOP_DONOR_SPEC, frame_file=_top_donor_parquet_bytes())

    client_holder.set_client(data_mcp_client(versions.around(_unexpected)))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with running_lifespan(app):
        surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
        schemas = {schema.name: schema for schema in await surface.list_tools()}
        approved = _top_donors_approved_plan(decision, schemas)
        assert approved.workflow is not None
        assert approved.workflow.steps[-1].args["limit"] == 3

        finished, outcome = await execute_approved_plan(
            approved, surface=surface, publisher=publisher
        )
        assert isinstance(outcome, Accepted), outcome
        stored = derives.rows(outcome.results["top_three"])

    assert finished.status is PlanStatus.COMPLETED
    assert [step.step_id for step in outcome.steps] == ["oda_disbursed", "top_three"]
    assert {row["donor"]: row["value"] for row in stored} == {
        "country/USA": 64.7,
        "country/DEU": 37.9,
        "country/JPN": 19.6,
    }
    rank_step = outcome.steps[-1]
    assert rank_step.row_count == 3
    assert {row["time_period"] for row in stored} == {"2023"}
    # Under the sentence the version states.
    assert rank_step.digest.startswith(derives.sentence)
    listed = re.findall(r"country/[A-Z]{3}", rank_step.digest)
    assert listed == ["country/USA", "country/DEU", "country/JPN"]


APART_SPEC = "spec_" + "8" * 32
APART_YEARS = range(2019, 2024)


def _apart_parquet_bytes() -> bytes:
    """From 2019 to 2023, the first donor's the largest and each year one higher than the last."""
    rows = [
        (donor.ref, str(year), 10.0 * (len(TOP_DONORS) - position) + (year - 2019))
        for position, donor in enumerate(TOP_DONORS)
        for year in APART_YEARS
    ]
    table = pa.table(
        {
            "stat_var": pa.array(["dcid:OdaDisbursed"] * len(rows), type=pa.string()),
            "donor": pa.array([row[0] for row in rows], type=pa.string()),
            "time_period": pa.array([row[1] for row in rows], type=pa.string()),
            "value": pa.array([row[2] for row in rows], type=pa.float64()),
            "unit": pa.array(["USD"] * len(rows), type=pa.string()),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _years_apart_approved_plan(decision: Callable[..., Decision], schemas: dict[str, Any]) -> Plan:
    """The dataset reads 2019 to 2023 and a `period_in` filter keeps the two years."""
    source = SelectedSource(
        spec_id=APART_SPEC,
        sentence="ODA disbursed by six DAC donors, 2019 to 2023",
        has_data=True,
        served_count=1,
        shape_member_digest=member_digest(["OdaDisbursed"]),
        entities=TOP_DONORS,
        unit_ref="USD",
        unit_label="US dollars",
        coverage_window=Period(start=2019, end=2023),
        identity=TOP_DONOR_IDENTITY,
    )
    population = decision(
        slot="population_scope",
        description="Whether the rank compares the named donors or every donor the source holds.",
        options=["the named donors only", "every donor the source holds"],
        chosen="every donor the source holds",
        rationale="The question asks for the top three donors overall.",
        fixes=DecisionFixes(among=RankAmong.POPULATION),
    )
    draft = Plan(
        question="Which three donors disbursed the most ODA in 2019 and in 2023, in one chart?",
        decisions=[decision(), population],
        evidence_requirements=[
            DatasetRequirement(
                id="oda_disbursed",
                decision_ids=["measure"],
                measure="ODA disbursed",
                entities=[Entity(name=donor.label, role="donor") for donor in TOP_DONORS],
                period=Period(start=2019, end=2023),
            ),
            FilterRequirement(
                id="two_years",
                decision_ids=["measure"],
                input_id="oda_disbursed",
                predicates=(PeriodIn(years=(2019, 2023)),),
            ),
            RankRequirement(
                id="top_three",
                decision_ids=["measure", "population_scope"],
                input_id="two_years",
                direction=RankDirection.HIGHEST_FIRST,
                among=RankAmong.POPULATION,
                axis="donor",
                per_period=True,
                limit=3,
            ),
        ],
        status=PlanStatus.DRAFT,
    )
    translation = build_translation(draft, {"oda_disbursed": APART_SPEC})
    compiled = compile_plan(
        plan=draft,
        translation=translation,
        schemas=schemas,
        discovered={"oda_disbursed": source},
    )
    assert compiled.workflow is not None, compiled.issues
    return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
        at=datetime.now(UTC)
    )


async def test_years_asked_for_apart_run_and_chart_as_the_listed_years_of_a_range(
    monkeypatch: pytest.MonkeyPatch,
    derives: ComputedDerives,
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    runner: Any,
    pg_database_url: str,
) -> None:
    """The filter compiles to the runner's `category_match` on `time_period`."""

    versions = derives.stored
    versions.add(spec_id=APART_SPEC, frame_file=_apart_parquet_bytes())
    planned: list[Plan] = []

    def plan_of(schemas: dict[str, ToolSchema]) -> Plan:
        planned.append(_years_apart_approved_plan(decision, schemas))
        return planned[-1]

    top_three = [donor.ref for donor in TOP_DONORS[:3]]
    async with _studio_session(
        monkeypatch,
        running_lifespan,
        derives,
        pg_database_url,
        plan_of=plan_of,
        result_id="top_three",
    ) as studio:
        stored = derives.rows(FrameRef.model_validate(studio.run_frame))
        (drawn,) = await studio.charts(
            studio.chart(top_three, title="The top three donors in 2019 and in 2023")
        )

    (approved,) = planned
    assert approved.workflow is not None
    retrieve, kept, ranked = approved.workflow.steps
    assert (retrieve.tool.name, kept.tool.name, ranked.tool.name) == ("get_data", "filter", "rank")
    assert kept.args["predicates"] == [
        {"kind": "category_match", "column": "time_period", "values": ["2019", "2023"]}
    ]
    assert sorted((row["time_period"], row["donor"]) for row in stored) == sorted(
        (year, donor) for year in ("2019", "2023") for donor in top_three
    )
    assert "reply_figures" in drawn, drawn
    assert [intent["frame_ref"] for intent in studio.platform.created()] == [studio.run_frame]


ROLLING_SPEC = "spec_" + "9" * 32
ROLLING_YEARS = range(2015, 2025)


def _rolling_last_years(*, reporting_2024: int) -> dict[str, int]:
    return {
        donor.ref: 2024 if position < reporting_2024 else 2023
        for position, donor in enumerate(TOP_DONORS)
    }


def _rolling_parquet_bytes(last_years: Mapping[str, int]) -> bytes:
    rows = [
        (ref, str(year), 10.0 * (position + 1) + (year - 2015))
        for position, (ref, last) in enumerate(last_years.items())
        for year in ROLLING_YEARS
        if year <= last
    ]
    table = pa.table(
        {
            "stat_var": pa.array(["dcid:OdaDisbursed"] * len(rows), type=pa.string()),
            "donor": pa.array([row[0] for row in rows], type=pa.string()),
            "time_period": pa.array([row[1] for row in rows], type=pa.string()),
            "value": pa.array([row[2] for row in rows], type=pa.float64()),
            "unit": pa.array(["USD"] * len(rows), type=pa.string()),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _rolling_approved_plan(decision: Callable[..., Decision], schemas: dict[str, Any]) -> Plan:
    """Two of six donors report 2024, so the newest year at least half have is 2023."""
    source = SelectedSource(
        spec_id=ROLLING_SPEC,
        sentence="ODA disbursed by six DAC donors, 2015 to 2024",
        has_data=True,
        served_count=1,
        shape_member_digest=member_digest(["OdaDisbursed"]),
        entities=TOP_DONORS,
        unit_ref="USD",
        unit_label="US dollars",
        coverage_window=Period(start=2015, end=2024),
        identity=TOP_DONOR_IDENTITY,
    )
    since = (PeriodThreshold(op="gte", year=2018, rolling=RelativePeriod(offset=-5)),)
    window: dict[str, Any] = {
        "window_start": 2018,
        "window_end": 2023,
        "rolling": RollingWindow(
            window_start=RelativePeriod(offset=-5), window_end=RelativePeriod(offset=0)
        ),
    }
    draft = Plan(
        question="How has each donor's ODA changed over the last five years?",
        decisions=[decision()],
        evidence_requirements=[
            DatasetRequirement(
                id="oda_disbursed",
                decision_ids=["measure"],
                measure="ODA disbursed",
                entities=[Entity(name=donor.label, role="donor") for donor in TOP_DONORS],
                period=Period(start=2015, end=2024),
                period_end_open=True,
            ),
            FilterRequirement(
                id="recent_years",
                decision_ids=["measure"],
                input_id="oda_disbursed",
                predicates=since,
            ),
            GrowthRequirement(
                id="recent_growth", decision_ids=["measure"], input_id="recent_years", **window
            ),
        ],
        first_years=[FirstYear(requirement_id="oda_disbursed", year=2015)],
        status=PlanStatus.DRAFT,
    )
    translation = Translation(
        operations=[
            RetrieveOperation(id="oda", requirement_id="oda_disbursed", spec_id=ROLLING_SPEC),
            FilterOperation(
                id="recent", requirement_id="recent_years", input="oda", predicates=since
            ),
            GrowthOperation(id="change", requirement_id="recent_growth", input="recent", **window),
        ],
        terminal=["change"],
    )
    compiled = compile_plan(
        plan=draft,
        translation=translation,
        schemas=schemas,
        discovered={"oda_disbursed": source},
    )
    assert compiled.workflow is not None, compiled.issues
    return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
        at=datetime.now(UTC)
    )


class _CountingSurface:
    def __init__(self, surface: ParentSurface) -> None:
        self._surface = surface
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[ToolSchema]:
        return await self._surface.list_tools()

    async def call_tool(
        self,
        *,
        op: str,
        arguments: Mapping[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        self.calls.append((op, dict(arguments)))
        return await self._surface.call_tool(op=op, arguments=arguments, on_progress=on_progress)


@pytest.fixture
def run_rolling_plan(
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    derives: ComputedDerives,
    pg_database_url: str,
) -> Callable[..., Any]:
    """Runs it twice over one version. Returns both outcomes and every call made."""

    async def _run(
        *, reporting_2024: int
    ) -> tuple[Accepted, Accepted, list[tuple[str, dict[str, Any]]]]:
        last_years = _rolling_last_years(reporting_2024=reporting_2024)
        derives.stored.add(spec_id=ROLLING_SPEC, frame_file=_rolling_parquet_bytes(last_years))

        client_holder.set_client(data_mcp_client(derives.stored.around(_unexpected)))
        app = create_app(
            settings=Settings(database_url=pg_database_url, mcp_api_token="test-token")
        )
        async with running_lifespan(app):
            surface = _CountingSurface(
                ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
            )
            schemas = {schema.name: schema for schema in await surface.list_tools()}
            _, outcome = await execute_approved_plan(
                _rolling_approved_plan(decision, schemas), surface=surface
            )
            assert isinstance(outcome, Accepted), outcome
            _, again = await execute_approved_plan(
                _rolling_approved_plan(decision, schemas), surface=surface
            )
            assert isinstance(again, Accepted), again
        return outcome, again, surface.calls

    return _run


def _unexpected(request: httpx2.Request) -> httpx2.Response:
    raise AssertionError(f"unexpected call to {request.url.path}")


@pytest.mark.parametrize(
    ("reporting_2024", "period", "first"), [(2, "2023", "2018"), (3, "2024", "2019")]
)
async def test_a_rolling_plan_runs_from_the_newest_year_half_of_the_series_hold(
    run_rolling_plan: Callable[..., Any],
    derives: ComputedDerives,
    reporting_2024: int,
    period: str,
    first: str,
) -> None:
    outcome, again, calls = await run_rolling_plan(reporting_2024=reporting_2024)

    assert [name for name, _ in calls] == ["get_data", "calculate"] * 2
    kept, growth = (call["arguments"] for call in calls[1][1]["calls"])
    assert [predicate["value"] for predicate in kept["predicates"]] == [
        {"anchor": "latest", "offset": -5}
    ]
    assert growth["window_end"] == {"anchor": "latest", "offset": 0}
    (anchor,) = outcome.anchors
    assert (anchor.period, anchor.steps) == (period, ("change",))
    kept_years = {row["time_period"] for row in derives.rows(outcome.results["change"])}
    assert kept_years == {f"{first}/{period}"}
    assert again.anchors == outcome.anchors
    assert again.results == outcome.results
    assert derives.builds == ["calculate"]


async def test_a_run_stopped_in_a_build_and_started_again_ends_on_the_same_figures(
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    derives: ComputedDerives,
    pg_database_url: str,
) -> None:
    """As when a worker goes away. The calculation is sent again and takes the build's result."""
    last_years = _rolling_last_years(reporting_2024=2)
    derives.stored.add(spec_id=ROLLING_SPEC, frame_file=_rolling_parquet_bytes(last_years))
    client_holder.set_client(data_mcp_client(derives.stored.around(_unexpected)))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))
    async with running_lifespan(app):
        surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
        schemas = {schema.name: schema for schema in await surface.list_tools()}
        plan = _rolling_approved_plan(decision, schemas)
        derives.held.clear()
        stopped = asyncio.create_task(execute_approved_plan(plan, surface=surface))
        await derives.building.wait()
        stopped.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopped
        derives.held.set()

        _, outcome = await execute_approved_plan(plan, surface=surface)

    assert isinstance(outcome, Accepted), outcome
    assert [anchor.period for anchor in outcome.anchors] == ["2023"]
    stopped_in, again = derives.requested
    assert stopped_in == again
    assert derives.builds == ["calculate"]


_GROWTH_TITLE = "ODA growth over the last five years"
_RUN_YEARS_TITLE = "ODA growth, 2018-2023"


class _Platform:
    """Every MCP client `McpExecutor` has, as one stand-in.

    `get_data` goes to data-mcp in process, and the presentation tools keep what was written.
    """

    def __init__(self, surface: ParentSurface, *, states_coverage: bool = False) -> None:
        self._surface = surface
        self.writes: list[dict[str, Any]] = []
        self.stored: dict[str, dict[str, Any]] = {}
        # Whether a described frame states its periods, as presentation-mcp does.
        self.states_coverage = states_coverage

    async def __aenter__(self) -> _Platform:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    async def call_tool(self, tool: str, arguments: dict[str, Any], **_: Any) -> SimpleNamespace:
        if tool == "get_data":
            result = await self._surface.call_tool(op="get_data", arguments=arguments)
            return self._result(result.structured_content or {}, is_error=result.is_error)
        if tool == "describe_frame":
            return self._result(await self._view(arguments["frame_ref"]))
        if tool == "describe_component":
            component_id = arguments["component_id"]
            return self._component(
                {
                    "component_id": component_id,
                    "revision": 1,
                    "stored_intent": self.stored[component_id],
                }
            )
        assert tool == "write_component", tool
        self.writes.append(arguments)
        intent = arguments["intent"]
        component_id = arguments.get("component_id") or f"cmp_{len(self.stored) + 1}"
        self.stored[component_id] = {**self.stored.get(component_id, {}), **intent}
        stored = self.stored[component_id]
        envelope = resolved_revision(
            stored["type"], component_id=component_id, frame_ref=stored["frame_ref"]
        )
        return self._component(
            {"component_id": component_id, "revision": 1, "fact_summary": {}},
            meta={RESOLVED_PAYLOAD_META_KEY: envelope},
        )

    @staticmethod
    def _component(
        body: Mapping[str, Any], *, meta: dict[str, Any] | None = None
    ) -> SimpleNamespace:
        return SimpleNamespace(
            is_error=False,
            structured_content=None,
            content=[],
            meta={**(meta or {}), COMPONENT_REPLY_META_KEY: dict(body)},
        )

    @staticmethod
    def _result(
        body: Mapping[str, Any], *, is_error: bool = False, meta: dict[str, Any] | None = None
    ) -> SimpleNamespace:
        return SimpleNamespace(
            is_error=is_error, structured_content=dict(body), content=[], meta=meta
        )

    async def _view(self, frame_ref: Mapping[str, Any]) -> dict[str, Any]:
        ref = FrameRef.model_validate(frame_ref)
        held = await get_frame_store().get(ref)
        assert held is not None
        table = held[0].table
        donors = sorted(set(table.column("donor").to_pylist()))
        return {
            **(
                {"coverage": sorted(set(table.column("time_period").to_pylist()))}
                if self.states_coverage
                else {}
            ),
            "dimensions": [
                {"name": "stat_var", "plural": False, "values": ["dcid:OdaDisbursed"]},
                {"name": "donor", "plural": True, "values": donors, "total_count": len(donors)},
            ],
        }

    def created(self) -> list[dict[str, Any]]:
        return [write["intent"] for write in self.writes if "component_id" not in write]


@dataclass
class _Studio:
    """After one run of the rolling plan, with the run's final frame under its chart id."""

    tools: dict[str, Any]
    context: OrchestratorCall
    executor: McpExecutor
    platform: _Platform
    run_frame: dict[str, Any]
    outcome: Accepted

    async def charts(self, *charts: dict[str, Any]) -> list[dict[str, Any]]:
        drawn = await self.tools["make_charts"](list(charts), self.context)
        return drawn["charts"]

    def chart(self, donors: Sequence[str], *, title: str = _GROWTH_TITLE, **members: Any) -> Any:
        return {
            "frame": frame_id_for(self.run_frame),
            "type": "bar_chart",
            "title": title,
            "select_json": json.dumps({"donor": list(donors)}),
            **members,
        }


@pytest.fixture
async def studio(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    derives: ComputedDerives,
    pg_database_url: str,
) -> AsyncIterator[_Studio]:
    """Two of six donors report 2024, so the run's newest year is 2023."""
    last_years = _rolling_last_years(reporting_2024=2)
    derives.stored.add(spec_id=ROLLING_SPEC, frame_file=_rolling_parquet_bytes(last_years))
    async with _studio_session(
        monkeypatch,
        running_lifespan,
        derives,
        pg_database_url,
        plan_of=lambda schemas: _rolling_approved_plan(decision, schemas),
        result_id="change",
    ) as studio:
        yield studio


@asynccontextmanager
async def _studio_session(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    derives: ComputedDerives,
    pg_database_url: str,
    *,
    plan_of: Callable[[dict[str, ToolSchema]], Plan],
    result_id: str,
    states_coverage: bool = False,
) -> AsyncIterator[_Studio]:
    certified: dict[tuple[str, str], list[str]] = {}

    def timing(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "GET"
        assert dict(request.url.params) == {"expand": "timing"}
        assert request.headers["x-dfo-principal"] == "studio-test-refresh"
        directory, dataset, versions, version, resource = request.url.path.rsplit("/", 4)
        assert (directory, versions, resource) == (
            "/internal/presentation/datasets",
            "versions",
            "reference",
        )
        key = (dataset, version)
        if key not in certified:
            assert derives.stored.facts.get(dataset, {}).get("id") == version
        return httpx2.Response(
            200,
            json={
                "dataset": dataset,
                "version": version,
                "timing": {
                    "periods": certified.get(key, []),
                    "window": derives.windows.get(dataset),
                },
            },
        )

    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "studio-test-refresh")
    client_holder.set_client(data_mcp_client(derives.stored.around(timing)))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))
    async with running_lifespan(app):
        set_record_lookup(LiveApisClient(base_url=APIS, transport=derives.transport))
        surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
        platform = _Platform(surface, states_coverage=states_coverage)
        serve_children(monkeypatch, lambda: platform)
        provenance = ProvenanceStore()
        executor = McpExecutor(
            settings=Settings(), provenance=provenance, rolling_cards=RollingCards()
        )
        # Run as the Studio runs them, so the final frame has the provenance a card must cite.
        recording = RecordingSurface(surface, provenance=provenance)
        schemas = {schema.name: schema for schema in await surface.list_tools()}
        plan = plan_of(schemas)
        _, outcome = await execute_approved_plan(plan, surface=recording)
        assert isinstance(outcome, Accepted), outcome
        assert plan.workflow is not None
        link_evidence_to_terminal_frames(recording, outcome, workflow=plan.workflow)
        ref = FrameRef.model_validate(outcome.results[result_id].model_dump())
        run_frame = ref.model_dump()
        certified[(ref.spec_id, ref.content_version)] = (
            sorted(
                {period for row in derives.rows(ref) for period in row["time_period"].split("/")}
                | {anchor.period for anchor in outcome.anchors}
            )
            if outcome.anchors
            else []
        )

        # `plan_done` lists a plan's final frames to the agent this way.
        described = await executor(tool="describe_frame", args={"frame_ref": run_frame})
        state: dict[str, Any] = {"surface": "studio"}
        register_frames(state, [(run_frame, described["view"], run_frame)])
        tools = build_orchestrator_tools(resolver=_no_search, executor=executor)
        yield _Studio(
            tools={tool.__name__: tool for tool in tools},
            context=OrchestratorCall(state=state, turn_id="turn-1"),
            executor=executor,
            platform=platform,
            run_frame=run_frame,
            outcome=outcome,
        )
        await reset_record_lookup()


async def _no_search(**_kwargs: Any) -> dict[str, Any]:
    raise AssertionError("these tests search for nothing")


async def test_charts_of_a_rolling_plan_stand_on_the_runs_frame_and_name_no_year_of_it(
    studio: _Studio,
) -> None:
    """The two charted donors report a later year than the one counted over every series."""
    usa, germany = (donor.ref for donor in TOP_DONORS[:2])
    frame_view = studio.context.state[ORCHESTRATOR_FRAMES_KEY][frame_id_for(studio.run_frame)]

    whole, chart, table, titled = await studio.charts(
        studio.chart([donor.ref for donor in TOP_DONORS]),
        studio.chart([usa, germany]),
        studio.chart([usa, germany], type="table", title="ODA growth by donor"),
        studio.chart([usa, germany], title=_RUN_YEARS_TITLE),
    )

    # The agent reads that the frame rolls in the view it charts from.
    assert frame_view["view"]["rolling"] is True
    for drawn in (whole, chart, table):
        assert "reply_figures" in drawn, drawn
    assert "reply_figures" not in titled
    assert titled["code"] == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
    assert str(titled["fix"]["period"]) in ("2018", "2023")
    created = studio.platform.created()
    assert [intent["frame_ref"] for intent in created] == [studio.run_frame] * 3
    # No chart states a period, so each shows whatever its frame has.
    assert {tuple(sorted(intent)) for intent in created} == {
        ("frame_ref", "select", "title", "type")
    }


async def test_a_card_finished_after_its_data_moved_on_states_the_new_year_everywhere(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    derives: ComputedDerives,
    pg_database_url: str,
) -> None:
    """A third donor reports 2024 after approval. The title may name neither run's years."""

    def reported(reporting_2024: int) -> None:
        derives.stored.add(
            spec_id=ROLLING_SPEC,
            frame_file=_rolling_parquet_bytes(_rolling_last_years(reporting_2024=reporting_2024)),
        )

    def approved(schemas: dict[str, ToolSchema]) -> Plan:
        plan = _rolling_approved_plan(decision, schemas)
        reported(3)
        return plan

    reported(2)
    async with _studio_session(
        monkeypatch,
        running_lifespan,
        derives,
        pg_database_url,
        plan_of=approved,
        result_id="change",
        states_coverage=True,
    ) as studio:
        reporting = [donor.ref for donor in TOP_DONORS[:3]]
        drawn, *titled = await studio.charts(
            studio.chart(reporting),
            studio.chart(reporting, title="ODA growth to 2024"),
            studio.chart(reporting, title="ODA growth since 2018"),
        )

    (created,) = studio.platform.created()
    assert created["title"] == drawn["title"] == _GROWTH_TITLE
    assert created["frame_ref"] == studio.run_frame
    rows = derives.rows(FrameRef(**studio.run_frame))
    assert {row["time_period"] for row in rows} == {"2019/2024"}
    (anchor,) = studio.outcome.anchors
    assert anchor.period == "2024"
    calculation = studio.outcome.steps[-1].digest
    assert calculation is not None
    assert "The latest year is 2024" in calculation
    assert "2023" not in calculation
    assert "2018" not in calculation
    assert [(chart["code"], chart["fix"]["period"]) for chart in titled] == [
        (HarnessCode.TITLE_NAMES_PERIOD, "2024"),
        (HarnessCode.TITLE_NAMES_PERIOD, "2018"),
    ]


async def test_a_revise_of_a_rolling_card_names_no_year_and_may_draw_other_donors(
    studio: _Studio,
) -> None:
    usa, germany = (donor.ref for donor in TOP_DONORS[:2])
    await studio.charts(studio.chart([donor.ref for donor in TOP_DONORS]))

    async def revise(patch: dict[str, Any]) -> dict[str, Any]:
        return await studio.executor(
            tool="write_component", args={"component_id": "cmp_1", "intent": patch}
        )

    retitled = await revise({"title": "How each donor's ODA changed"})
    year = await revise({"title": _RUN_YEARS_TITLE})
    narrowed = await revise({"select": {"donor": [usa, germany]}})

    assert retitled["outcome"] == narrowed["outcome"] == "ok"
    assert year["refusal"]["code"] == "title_quotes_rolling_period"
    assert [write.get("component_id") for write in studio.platform.writes] == [
        None,
        "cmp_1",
        "cmp_1",
    ]
    assert studio.platform.stored["cmp_1"]["frame_ref"] == studio.run_frame


async def test_a_chart_of_fetched_data_counts_its_period_back_from_the_latest_data(
    studio: _Studio,
) -> None:
    """A card with a relative window may name no year."""
    fetched = await studio.tools["fetch"](ROLLING_SPEC, studio.context)
    (frame,) = fetched["frames"]
    usa = TOP_DONORS[0].ref

    def chart(title: str, **members: Any) -> dict[str, Any]:
        return {
            "frame": frame["frame"],
            "type": "line_chart",
            "title": title,
            "select_json": json.dumps({"donor": usa}),
            **members,
        }

    moving, titled, fixed = await studio.charts(
        chart("US ODA over the last five years", latest_periods=5),
        chart("US ODA, 2020-2024", latest_periods=5),
        chart("US ODA, 2015-2024"),
    )

    assert "rolling" not in frame["view"]
    assert "reply_figures" in moving
    assert "reply_figures" in fixed
    assert "reply_figures" not in titled
    assert "names 2024" in titled["error"]
    assert titled["code"] == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
    assert str(titled["fix"]["period"]) == "2024"
    # The platform resolves a relative window as it stores the card, so the titled chart was stored
    # before its title could be judged.
    relative, _, whole = studio.platform.created()
    assert relative["window"] == {
        "start": {"anchor": "latest", "offset": -4},
        "end": {"anchor": "latest", "offset": 0},
    }
    assert relative["frame_ref"]["spec_id"] == ROLLING_SPEC
    assert "window" not in whole


async def test_a_chart_counting_back_on_data_fetched_to_a_stated_end_year_is_refused(
    studio: _Studio, derives: ComputedDerives
) -> None:
    """A definition that ends at 2024 is rebuilt over the same years, so it could never move."""
    derives.windows[ROLLING_SPEC] = {"kind": "range", "from": 2015, "to": 2024}
    fetched = await studio.tools["fetch"](ROLLING_SPEC, studio.context)
    (frame,) = fetched["frames"]
    chart = {
        "frame": frame["frame"],
        "type": "line_chart",
        "title": "US ODA",
        "select_json": json.dumps({"donor": TOP_DONORS[0].ref}),
    }

    moving, whole = await studio.charts({**chart, "latest_periods": 5}, chart)

    assert "reply_figures" not in moving
    assert moving["code"] == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW
    assert '{"kind": "range", "start_year": Y}' in moving["error"]
    assert "reply_figures" in whole
    assert [("window" in intent) for intent in studio.platform.created()] == [False]


# "Top 2 by GDP" with no place named: the mint covers every place at every level.
GDP_IDENTITY: dict[str, Any] = {
    "identity_version": "spec1",
    "shape": {"id": "Amount_EconomicActivity_GrossDomesticProduction_Nominal", "kind": "stat_var"},
    "entities": {},
    "requested_window": {"kind": "all"},
    "slots": [],
}
GDP_SPEC = spec_id_for(canonicalize(GDP_IDENTITY))
GDP_BY_PLACE: dict[str, tuple[str, float]] = {
    "Earth": ("Place", 105.0),
    "country/HIC": ("ProvisionalNode", 64.0),
    "country/USA": ("Country", 27.0),
    "country/CHN": ("Country", 18.0),
    "country/FIN": ("Country", 0.3),
    "nuts/FI2": ("AdministrativeArea1,Country,EurostatNUTS1,Region", 0.002),
    "geoId/06": ("AdministrativeArea1,State", 3.9),
    "undata-geo/G00158000": ("", 2.0),
}


def _gdp_parquet_bytes(*, place_types: bool = True) -> bytes:
    """In the column order apis renders, with each place's types when `place_types`."""
    places = list(GDP_BY_PLACE)
    table = pa.table(
        {
            "stat_var": pa.array(
                ["dcid:Amount_EconomicActivity_GrossDomesticProduction_Nominal"] * len(places)
            ),
            "observationAbout": pa.array(places),
            "time_period": pa.array(["2023"] * len(places)),
            "value": pa.array([GDP_BY_PLACE[place][1] for place in places]),
            "unit": pa.array(["USDollar"] * len(places)),
            "measurementMethod": pa.array([None] * len(places), type=pa.string()),
            "provenance": pa.array(["dc/base/WorldDevelopmentIndicators"] * len(places)),
            "observationAbout_type": pa.array([GDP_BY_PLACE[place][0] for place in places]),
        }
    )
    if not place_types:
        table = table.drop_columns("observationAbout_type")
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


_GDP_CREATED_AT = {False: "2026-10-01T00:00:00+00:00", True: "2026-10-02T00:00:00+00:00"}


# Both GDP renderings come back under the version whose canonical frame is the plain one.
GDP_CONTENT_VERSION = version_of(_gdp_parquet_bytes(place_types=False))


def _top_countries_by_gdp_plan(decision: Callable[..., Decision], schemas: dict[str, Any]) -> Plan:
    source = SelectedSource(
        spec_id=GDP_SPEC,
        sentence="Nominal GDP",
        has_data=True,
        served_count=1,
        shape_member_digest=member_digest(
            ["Amount_EconomicActivity_GrossDomesticProduction_Nominal"]
        ),
        open_entity_axes=(OpenEntityAxis(column="observationAbout", member_count=1996),),
        unit_ref="USDollar",
        unit_label="US dollars",
        coverage_window=Period(start=2023, end=2023),
        identity=GDP_IDENTITY,
    )
    countries = (PlaceLevel(level=PlaceType.COUNTRY),)
    level = decision(
        slot="level",
        description="Which level of place to rank.",
        options=["countries", "continents"],
        chosen="countries",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="Top GDP reads as a comparison of countries.",
        fixes=DecisionFixes(predicates=countries, among=RankAmong.POPULATION),
    )
    draft = Plan(
        question="Which economies have the highest GDP?",
        decisions=[level],
        evidence_requirements=[
            DatasetRequirement(
                id="gdp",
                decision_ids=["level"],
                measure="GDP",
                across=("country",),
                period=Period(start=2023, end=2023),
            ),
            FilterRequirement(
                id="countries", decision_ids=["level"], input_id="gdp", predicates=countries
            ),
            RankRequirement(
                id="top_two",
                decision_ids=["level"],
                input_id="countries",
                direction=RankDirection.HIGHEST_FIRST,
                among=RankAmong.POPULATION,
                limit=2,
            ),
        ],
        status=PlanStatus.DRAFT,
    )
    translation = build_translation(draft, {"gdp": GDP_SPEC})
    compiled = compile_plan(
        plan=draft, translation=translation, schemas=schemas, discovered={"gdp": source}
    )
    assert compiled.workflow is not None, compiled.issues
    return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
        at=datetime.now(UTC)
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="/v2 has no step that keeps the places of one level, so the filter is refused",
)
async def test_a_place_less_rank_keeps_the_countries_before_ranking_them(
    derives: ComputedDerives,
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    publisher: ResultPublisher,
    pg_database_url: str,
) -> None:
    """Earth and the World Bank's high-income group, both larger, are left out."""

    versions = _stored_gdp(derives)

    client_holder.set_client(data_mcp_client(versions.around(_unexpected)))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with running_lifespan(app):
        surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
        schemas = {schema.name: schema for schema in await surface.list_tools()}
        approved = _top_countries_by_gdp_plan(decision, schemas)

        finished, outcome = await execute_approved_plan(
            approved, surface=surface, publisher=publisher
        )
        assert isinstance(outcome, Accepted), outcome
        stored = derives.rows(outcome.results["top_two"])

    assert finished.status is PlanStatus.COMPLETED
    assert [step.step_id for step in outcome.steps] == ["gdp", "countries", "top_two"]
    assert versions.read == ["parquet", "csv"]
    assert {row["observationAbout"]: row["value"] for row in stored} == {
        "country/USA": 27.0,
        "country/CHN": 18.0,
    }


def _stored_gdp(derives: ComputedDerives) -> StoredVersions:
    versions = derives.stored
    versions.add(
        spec_id=GDP_SPEC,
        frame_file=_gdp_parquet_bytes(place_types=False),
        enrichment={"type": {place: types for place, (types, _) in GDP_BY_PLACE.items()}},
    )
    return versions


def _serve_gdp(derives: ComputedDerives) -> StoredVersions:
    """Every other dfo-apis call fails the test."""
    versions = _stored_gdp(derives)

    def unexpected(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError(f"unexpected call to {request.url.path}")

    client_holder.set_client(data_mcp_client(versions.around(unexpected)))
    return versions


_GET_DATA = "get_data"
_TYPE_COLUMN = "observationAbout_type"


async def test_a_typed_read_after_a_plain_read_of_the_same_version_holds_its_type_column(
    derives: ComputedDerives, running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    """The typed frame is a separate frame, which a level filter needs."""
    versions = _serve_gdp(derives)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with running_lifespan(app):
        surface = _gdp_surface()
        plain = await surface.call_tool(op=_GET_DATA, arguments={"spec_id": GDP_SPEC})
        assert not plain.is_error, plain.text
        typed = await surface.call_tool(
            op=_GET_DATA, arguments={"spec_id": GDP_SPEC, "place_types": True}
        )
        assert not typed.is_error, typed.text
        typed_ref = (typed.structured_content or {})["frame_ref"]
        held = await get_frame_store().get(FrameRef.model_validate(typed_ref))

    # The typed read takes the stored canonical frame and fetches only the CSV file.
    assert versions.read == ["parquet", "csv"]
    assert typed_ref != (plain.structured_content or {})["frame_ref"]
    assert held is not None
    types = dict(
        zip(
            held[0].table.column("observationAbout").to_pylist(),
            held[0].table.column(_TYPE_COLUMN).to_pylist(),
            strict=True,
        )
    )
    assert types["country/USA"] == GDP_BY_PLACE["country/USA"][0]
    assert types["Earth"] == GDP_BY_PLACE["Earth"][0]


async def test_a_plain_total_after_a_typed_read_of_the_same_version_reads_no_type_column(
    derives: ComputedDerives, running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    """Over the typed frame the total would refuse `place_levels_mixed`."""
    _serve_gdp(derives)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async def total(surface: ParentSurface, frame_ref: object) -> ToolCallResult:
        return await surface.call_tool(
            op="aggregate",
            arguments={"frame_ref": frame_ref, "aggregation": "sum", "group_by": ["time_period"]},
        )

    async with running_lifespan(app):
        surface = _gdp_surface()
        typed = await surface.call_tool(
            op=_GET_DATA, arguments={"spec_id": GDP_SPEC, "place_types": True}
        )
        assert not typed.is_error, typed.text
        plain = await surface.call_tool(op=_GET_DATA, arguments={"spec_id": GDP_SPEC})
        assert not plain.is_error, plain.text
        plain_content: dict[str, Any] = plain.structured_content or {}
        plain_total = await total(surface, plain_content["frame_ref"])

    assert not plain_total.is_error, plain_total.text
    assert plain_content["role_keys"] == ["observationAbout"]


def _gdp_surface() -> ParentSurface:
    return ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)


# "DACOfficialDonors" and "DACPrivateDonors" are DAC2a rows that each total a whole population of
# donors: Ethiopia, 2021.
OFFICIAL_DONORS_2021 = 4_267_588_068.0
PRIVATE_DONORS_2021 = 310_811_932.0
WHOLE_TOTALS: dict[str, float] = {
    "DACOfficialDonors": OFFICIAL_DONORS_2021,
    "DACPrivateDonors": PRIVATE_DONORS_2021,
}
OFFICIAL_ONLY_IDENTITY: dict[str, Any] = {
    "identity_version": "spec1",
    "shape": {"id": "Oda", "kind": "stat_var"},
    "entities": {"origin": ["DACOfficialDonors"], "destination": ["country/ETH"]},
    "facets": {"unit": {"ref": "USD", "state": "value"}},
    "requested_window": {"kind": "all"},
    "slots": [],
}
BOTH_TOTALS_IDENTITY: dict[str, Any] = {
    **OFFICIAL_ONLY_IDENTITY,
    "entities": {
        "origin": ["DACOfficialDonors", "DACPrivateDonors"],
        "destination": ["country/ETH"],
    },
}
OFFICIAL_ONLY_SPEC = spec_id_for(canonicalize(OFFICIAL_ONLY_IDENTITY))
BOTH_TOTALS_SPEC = spec_id_for(canonicalize(BOTH_TOTALS_IDENTITY))
_WHOLE_TOTAL_CLASSES = {"DACOfficialDonors": "official", "DACPrivateDonors": "private"}
_WHOLE_TOTAL_IDENTITIES = {
    OFFICIAL_ONLY_SPEC: (OFFICIAL_ONLY_IDENTITY, ["DACOfficialDonors"]),
    BOTH_TOTALS_SPEC: (BOTH_TOTALS_IDENTITY, ["DACOfficialDonors", "DACPrivateDonors"]),
}


def _whole_totals_parquet_bytes(donors: Sequence[str]) -> bytes:
    count = len(donors)
    columns: dict[str, Any] = {
        "stat_var": pa.array(["dcid:Oda"] * count, type=pa.string()),
        "financingProvider": pa.array(list(donors), type=pa.string()),
        "financingRecipient": pa.array(["country/ETH"] * count, type=pa.string()),
        "time_period": pa.array(["2021"] * count, type=pa.string()),
        "value": pa.array([WHOLE_TOTALS[donor] for donor in donors], type=pa.float64()),
        "unit": pa.array(["USD"] * count, type=pa.string()),
    }
    buf = io.BytesIO()
    pq.write_table(pa.table(columns), buf)
    return buf.getvalue()


# As apis writes them in the CSV: each donor a total marked whole, and Ethiopia a country and an
# official party.
_WHOLE_TOTALS_ENRICHMENT: dict[str, dict[str, str]] = {
    "type": {"country/ETH": "Country"},
    "party_kind": {"country/ETH": "party"} | dict.fromkeys(WHOLE_TOTALS, "total"),
    "party_class": {"country/ETH": "official"} | _WHOLE_TOTAL_CLASSES,
    "party_whole": {"country/ETH": "false"} | dict.fromkeys(WHOLE_TOTALS, "true"),
}


def _serve_whole_totals(derives: ComputedDerives) -> None:
    """Every other dfo-apis call fails the test."""
    versions = derives.stored
    for spec_id, (_identity, donors) in _WHOLE_TOTAL_IDENTITIES.items():
        versions.add(
            spec_id=spec_id,
            frame_file=_whole_totals_parquet_bytes(donors),
            enrichment=_WHOLE_TOTALS_ENRICHMENT,
        )

    def unexpected(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError(f"unexpected call to {request.url.path}")

    client_holder.set_client(data_mcp_client(versions.around(unexpected)))


def _pair(result: ToolCallResult) -> dict[str, object]:
    held = result.structured_content or {}
    return {key: held[key] for key in ("spec_id", "content_version")}


def _flow_surface() -> ParentSurface:
    return _gdp_surface()


async def test_get_data_with_default_flags_on_a_spec_binding_the_official_total_returns_one_row(
    derives: ComputedDerives, running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    """An outside model sets no flag."""
    _serve_whole_totals(derives)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with running_lifespan(app):
        surface = _flow_surface()
        read = await surface.call_tool(op=_GET_DATA, arguments={"spec_id": OFFICIAL_ONLY_SPEC})
        assert not read.is_error, read.text
        held = await get_frame_store().get(
            FrameRef.model_validate((read.structured_content or {})["frame_ref"])
        )

    assert held is not None
    table = held[0].table
    assert not any(column.endswith(KIND_COLUMNS) for column in table.column_names)
    assert table.column("financingProvider").to_pylist() == ["DACOfficialDonors"]
    assert table.column("value").to_pylist() == [OFFICIAL_DONORS_2021]


async def test_an_outside_client_sums_a_pair_of_whole_totals_whatever_its_read_asked_for(
    derives: ComputedDerives, running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    """No kind column says the two rows are whole totals. dfo-apis reads the dataset's kinds."""
    _serve_whole_totals(derives)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async def total(surface: ParentSurface, frame_ref: dict[str, Any]) -> Any:
        return await surface.call_tool(
            op="aggregate",
            arguments={
                "frame_ref": frame_ref,
                "aggregation": "sum",
                "group_by": ["time_period"],
            },
        )

    async with running_lifespan(app):
        surface = _flow_surface()
        plain = await surface.call_tool(op=_GET_DATA, arguments={"spec_id": BOTH_TOTALS_SPEC})
        assert not plain.is_error, plain.text
        plain_content: dict[str, Any] = plain.structured_content or {}
        plain_held = await get_frame_store().get(
            FrameRef.model_validate(plain_content["frame_ref"])
        )
        plain_sum = await total(surface, plain_content["frame_ref"])
        assert not plain_sum.is_error, plain_sum.text
        typed = await surface.call_tool(
            op=_GET_DATA, arguments={"spec_id": BOTH_TOTALS_SPEC, "place_types": True}
        )
        assert not typed.is_error, typed.text
        typed_content: dict[str, Any] = typed.structured_content or {}
        summed = await total(surface, typed_content["frame_ref"])
        assert not summed.is_error, summed.text
        sum_pair = FrameRef.model_validate(_pair(summed))

    assert plain_held is not None
    assert plain_held[0].table.column("value").to_pylist() == list(WHOLE_TOTALS.values())
    assert sum(plain_held[0].table.column("value").to_pylist()) == pytest.approx(4_578_400_000.0)
    assert typed_content["frame_ref"] != plain_content["frame_ref"]
    assert _pair(plain_sum) == _pair(summed)
    assert [row["value"] for row in derives.rows(sum_pair)] == pytest.approx([4_578_400_000.0])


# Each spec is bound by request to constant 2024 US dollars. The unit cells are as dfo-apis writes
# them: the DAC2a and CRS recipes deflate by donor prices and the IDS recipe by recipient prices.
DAC2A_SPEC = "spec_" + "d" * 32
CRS_SPEC = "spec_" + "c" * 32
IDS_SPEC = "spec_" + "1" * 32
USD_CONSTANT_2024 = {"currency": "USD", "prices": "constant", "base_year": 2024}
_DONOR_TEXT = '{"base_year":2024,"currency":"USD","deflation_basis":"donor","prices":"constant"}'
_RECIPIENT_TEXT = (
    '{"base_year":2024,"currency":"USD","deflation_basis":"recipient","prices":"constant"}'
)
_CONVERTED: dict[str, tuple[str, dict[str, Any], str]] = {
    DAC2A_SPEC: ("AidReceived", USD_CONSTANT_2024 | {"deflation_basis": "donor"}, _DONOR_TEXT),
    CRS_SPEC: ("AidDisbursed", USD_CONSTANT_2024 | {"deflation_basis": "donor"}, _DONOR_TEXT),
    IDS_SPEC: (
        "DebtServicePaid",
        USD_CONSTANT_2024 | {"deflation_basis": "recipient"},
        _RECIPIENT_TEXT,
    ),
}


def _converted_definition(spec_id: str) -> dict[str, Any]:
    """No deflation basis is stated."""
    return identity_v2.made(
        shape={"measure": f"dcid:{_CONVERTED[spec_id][0]}"},
        roles={"recipient": ["country/KEN"]},
        window={"kind": "all"},
        unit=USD_CONSTANT_2024,
    )


def _converted_parquet_bytes(spec_id: str) -> bytes:
    stat_var, _, unit_text = _CONVERTED[spec_id]
    table = pa.table(
        {
            "stat_var": pa.array([f"dcid:{stat_var}"] * len(YEARS), type=pa.string()),
            "recipient": pa.array(["country/KEN"] * len(YEARS), type=pa.string()),
            "time_period": pa.array(YEARS, type=pa.string()),
            "value": pa.array([float(100 + i) for i in range(len(YEARS))], type=pa.float64()),
            "unit": pa.array([unit_text] * len(YEARS), type=pa.string()),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _converted_sum_plan(
    decision: Callable[..., Decision], schemas: dict[str, Any], *, right_spec: str
) -> Plan:
    unit = Unit(currency="USD", prices="constant", base_year=2024)
    sources = {
        requirement_id: SelectedSource(
            spec_id=spec_id,
            sentence=f"{_CONVERTED[spec_id][0]} for Kenya, 2015 to 2024",
            has_data=True,
            served_count=1,
            shape_member_digest=member_digest([_CONVERTED[spec_id][0]]),
            entities=(KENYA_RECIPIENT,),
            unit_ref="CurrencyUSD",
            unit_label="US dollars",
            coverage_window=Period(start=2015, end=2024),
            identity=_converted_definition(spec_id),
        )
        for requirement_id, spec_id in (("aid", DAC2A_SPEC), ("other", right_spec))
    }
    requirements = [
        DatasetRequirement(
            id=requirement_id,
            decision_ids=["measure"],
            measure=measure,
            entities=[Entity(name="Kenya", role="recipient")],
            period=Period(start=2015, end=2024),
            unit=unit,
        )
        for requirement_id, measure in (("aid", "aid received"), ("other", "the other series"))
    ]
    draft = Plan(
        question="What did Kenya receive in aid and pay in debt service together each year?",
        decisions=[decision()],
        evidence_requirements=[
            *requirements,
            SumOfRequirement(
                id="total",
                decision_ids=["measure"],
                left=RequirementSide(input_id="aid"),
                right=RequirementSide(input_id="other"),
            ),
        ],
        status=PlanStatus.DRAFT,
    )
    translation = Translation(
        operations=[
            RetrieveOperation(id="aid_frame", requirement_id="aid", spec_id=DAC2A_SPEC),
            RetrieveOperation(id="other_frame", requirement_id="other", spec_id=right_spec),
            SumOfOperation(
                id="total",
                requirement_id="total",
                left=Side(input="aid_frame"),
                right=Side(input="other_frame"),
            ),
        ],
        terminal=["total"],
    )
    compiled = compile_plan(
        plan=draft, translation=translation, schemas=schemas, discovered=sources
    )
    assert compiled.workflow is not None, compiled.issues
    return draft.with_translation(translation=translation, workflow=compiled.workflow).approve(
        at=datetime.now(UTC)
    )


@pytest.mark.parametrize("right_spec", [CRS_SPEC, IDS_SPEC], ids=["donor-donor", "donor-recipient"])
async def test_a_sum_of_converted_frames_pairs_one_deflation_basis_and_refuses_two(
    derives: ComputedDerives,
    running_lifespan: Callable[..., Any],
    decision: Callable[..., Decision],
    publisher: ResultPublisher,
    right_spec: str,
    pg_database_url: str,
) -> None:
    """DAC2a and CRS are deflated by donor prices and IDS by recipient prices.

    The requests are equal, so both pairs compile as one unit. The runner's replies are recorded.
    """

    versions = derives.stored
    for spec_id in (DAC2A_SPEC, right_spec):
        versions.add(spec_id=spec_id, frame_file=_converted_parquet_bytes(spec_id))

    client_holder.set_client(data_mcp_client(versions.around(_unexpected)))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))

    async with running_lifespan(app):
        surface = _flow_surface()
        schemas = {schema.name: schema for schema in await surface.list_tools()}
        approved = _converted_sum_plan(decision, schemas, right_spec=right_spec)
        assert approved.workflow is not None
        (total,) = [step for step in approved.workflow.steps if step.id == "total"]
        _, outcome = await execute_approved_plan(approved, surface=surface, publisher=publisher)

    assert "left_unit" not in total.args
    assert "right_unit" not in total.args
    if right_spec == CRS_SPEC:
        assert isinstance(outcome, Accepted), outcome
        assert [step.step_id for step in outcome.steps] == ["aid_frame", "other_frame", "total"]
        return
    # The refusal names the units to choose between, so it goes back to the planner.
    assert isinstance(outcome, MethodChoiceNeeded), outcome
    assert outcome.step_id == "total"
    assert [step.step_id for step in outcome.completed] == ["aid_frame", "other_frame"]
    assert outcome.refusal.code == "cross_frame_unit_mismatch"
    assert outcome.refusal.fix is not None
    assert outcome.refusal.fix["cause"] == "cross_frame_unit_mismatch"
    assert "donor prices" in outcome.refusal.message
    assert "recipient prices" in outcome.refusal.message
