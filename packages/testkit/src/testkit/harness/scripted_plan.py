"""The canned plan `ScriptedPlannerModel` drafts, and the schemas it is compiled against.

`scripted_plan` builds a real `harness.plan.model.plan.Plan`: one `Decision`, the
`DatasetRequirement` and `AggregateRequirement` behind it, a `Translation`,
and the `Workflow` `harness.pipeline.compilation.compile.compile_plan` builds from it against
`SCRIPTED_TOOL_SCHEMAS`. Compiling is what pins the workflow's
`input_schema_hash`, `output_schema_hash` and `implementation_version`: they
come out of the same `ToolSchema` objects `testkit.harness.scripted.ScriptedSurface`
declares through `list_tools()`, so `Run._surface_as_compiled` (`harness.pipeline.execution.run`)
reads the plan's pins against the surface's own schemas and finds them
already equal, by construction rather than by a hash copied in by hand.

Retrieval and the one analysis step it feeds mirror `ScriptedExecutor`'s own
two-tool vocabulary: `get_data`, then `aggregate`. `_SCRIPTED_CAPABILITIES`
re-pins the production capability table's `get_data`/`aggregate` rows to
`SCRIPTED_TOOL_SCHEMAS`, the same technique `services/harness/tests/pipeline/conftest.py` uses
to compile against a fixture surface without tripping the drift gate the
table exists to hold against the real servers.
"""

from __future__ import annotations

import copy
from typing import Any, Final

import pyarrow as pa
from data_mcp.frames.series_statistics import series_statistics_table
from data_mcp.get_data.manifest import SeriesStatisticsModel
from harness.pipeline.compilation.compile import compile_plan
from harness.pipeline.surface.capabilities import CAPABILITIES, ToolCapability
from harness.pipeline.surface.retrieved import Retrieved
from harness.pipeline.surface.tool_surface import ToolSchema
from harness.plan.model.decisions import Decision, ResolvedBy
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import AggregateRequirement, DatasetRequirement, Entity
from harness.plan.model.text import MAX_QUESTION_CHARS, cut_user_text
from harness.plan.terms.operations import AggregateOperation, RetrieveOperation, Translation
from harness.plan.terms.records import GroupBy, Period, Reduction
from harness.plan.terms.workflow import ResolvedEntity, SelectedSource

# The requirement, the retrieval operation and the aggregate operation the
# canned plan always states, under these fixed ids.
_REQUIREMENT_ID = "life_expectancy"
_DERIVED_ID = "life_expectancy_by_period"
_RETRIEVE_STEP_ID = "retrieve"
_AGGREGATE_STEP_ID = "totals"

# What `get_data` mints for a retrieval: `ops_`/`ocv_` ids distinct from the
# `spec_`/`cv_` ids `testkit.harness.scripted`'s own frames use, so a scripted-plan
# frame is never mistaken for one `ScriptedExecutor` answers directly.
_RESULT_SPEC_ID = "ops_" + "9" * 32
_RESULT_CONTENT_VERSION = "ocv_" + "9" * 32
_MANIFEST_CONTENT_VERSION = "cv_" + "9" * 32

_GET_DATA_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "spec_id": {"type": "string"},
        "scope": {"type": "object"},
    },
    "required": ["spec_id"],
    "additionalProperties": False,
}

_FRAME_REF_PARAMETER: dict[str, Any] = {
    "type": "object",
    "additionalProperties": {"type": "string"},
}

_AGGREGATE_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "frame_ref": _FRAME_REF_PARAMETER,
        "aggregation": {"type": "string", "minLength": 1, "maxLength": 64},
        "group_by": {"type": "array", "items": {"type": "string"}, "default": []},
        "unit": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
    },
    "required": ["frame_ref", "aggregation"],
    "additionalProperties": False,
}

# The scripted surface's own declared tools: `get_data` and the one analysis
# verb the canned plan's workflow calls. `ScriptedSurface.list_tools()`
# returns exactly these, so a plan compiled against them passes
# `_surface_as_compiled` by construction.
SCRIPTED_TOOL_SCHEMAS: list[ToolSchema] = [
    ToolSchema(
        server="data-mcp",
        name="get_data",
        description="Retrieve the data behind a spec_id.",
        parameters=_GET_DATA_PARAMETERS,
    ),
    ToolSchema(
        server="analysis-mcp",
        name="aggregate",
        description="Group a stored frame and reduce each group.",
        parameters=_AGGREGATE_PARAMETERS,
    ),
]

_SCHEMAS_BY_NAME = {schema.name: schema for schema in SCRIPTED_TOOL_SCHEMAS}

# The production table's `get_data`/`aggregate` rows, re-pinned to
# `SCRIPTED_TOOL_SCHEMAS`. `implements`/`inputs`/`outputs` are structural,
# which tool implements which operation kind, and carry over unchanged; only
# the schema-hash and version pins, which the production rows read off the
# real servers, would otherwise read as drift against a surface that declares
# neither.
_SCRIPTED_CAPABILITIES: tuple[ToolCapability, ...] = tuple(
    capability.model_copy(
        update={
            "input_schema_hash": schema.input_schema_hash,
            "output_schema_hash": schema.output_schema_hash,
            "implementation_version": schema.version,
        }
    )
    for capability in CAPABILITIES
    if (schema := _SCHEMAS_BY_NAME.get(capability.tool.name)) is not None
)


# The identity version 2 definition the scripted dataset is: dfo-apis' recorded import
# of WDI life expectancy at birth (`spec_061d2667f65bcde9c4d7aabd9b8475f7` in
# `services/data-mcp/tests/fixtures-v2/imports.json`), stated for Kenya over the years
# the scripted series covers. The approved source and the manifest a retrieval of it
# answers both state it, so a scripted run finds no drift between them.
SCRIPTED_DEFINITION: Final[dict[str, Any]] = {
    "family": "@Person|lifeExpectancy|measuredValue||",
    "identity_version": 2,
    "roles": {"place": ["country/KEN"]},
    "shape": {
        "measure": "lifeExpectancy",
        "population_type": "Person",
        "slots": {
            "age": {"absent": True},
            "gender": {"absent": True},
            "residentStatus": {"absent": True},
        },
        "stat_type": "measuredValue",
    },
    "window": {"from": 1960, "kind": "range", "to": 2023},
}


def _scripted_source(spec_id: str) -> SelectedSource:
    """The discovered source `scripted_plan` compiles its retrieval against."""
    return SelectedSource(
        spec_id=spec_id,
        sentence="life expectancy at birth in Kenya, 1960 to 2023",
        confidence="high",
        has_data=True,
        served_count=1,
        entities=(ResolvedEntity(role="country", ref="country/KEN", label="Kenya"),),
        coverage_window=Period(start=1960, end=2023),
        identity=copy.deepcopy(SCRIPTED_DEFINITION),
    )


_SCRIPTED_SERIES: list[dict[str, Any]] = [
    {
        "stat_var": "dcid:LifeExpectancy_Person",
        "entities": [{"role": "country", "ref": "country/KEN"}],
        "facet": {},
        "observations": 64,
        "first": {"value": 48.5, "period": "1960"},
        "latest": {"value": 63.6, "period": "2023"},
        "minimum": {"value": 45.0, "period": "1960"},
        "maximum": {"value": 63.6, "period": "2023"},
    }
]


def scripted_version_result(spec_id: str) -> dict[str, Any]:
    """The `get_data` result `ScriptedSurface` answers a retrieval of `spec_id` with.

    Sixty-four annual observations, 1960 to 2023, read from a version of `spec_id`, so
    `Run._check_evidence` (`harness.pipeline.execution.run`) finds no drift between the
    approved dataset and the one read. A version names its series by label alone, so
    `scripted_fetch_series_stats` (this module's own `FetchSeriesStats`, wired in
    wherever a scripted workflow is built) answers `_SCRIPTED_SERIES` for it directly,
    since a scripted run makes no upstream call.
    """
    pair = {"spec_id": spec_id, "content_version": _MANIFEST_CONTENT_VERSION}
    return {
        "version": {
            "id": _MANIFEST_CONTENT_VERSION,
            "dataset": spec_id,
            "built_at": "2026-12-14T10:00:00Z",
            "sentence": "Life expectancy at birth in Kenya, 1960 to 2023.",
            "coverage": {"rows": 64, "from": 1960, "to": 2023, "series": 1},
            "series": [],
            "series_total": len(_SCRIPTED_SERIES),
            "citation": [{"source": "World Development Indicators"}],
            "dimensions": [],
            "trace": {"sources": [{"source": "dc/base/WorldDevelopmentIndicators"}]},
            "warnings": [],
            "files": {},
        },
        "frame_ref": pair,
        "role_keys": ["country"],
        "stat_var_count": 1,
        "entity_labels": {},
    }


async def scripted_fetch_series_stats(retrieved: Retrieved) -> pa.Table | None:
    """`harness.pipeline.execution.records.FetchSeriesStats` for a scripted run:
    `_SCRIPTED_SERIES`, always, never a read. `scripted_version_result` is the only
    result a scripted run reads, so there is nothing to key this on; a caller passing
    this in for any other retrieval is a wiring bug, not a case this function needs to
    detect.
    """
    del retrieved
    return series_statistics_table(
        [SeriesStatisticsModel.model_validate(row) for row in _SCRIPTED_SERIES]
    )


def scripted_aggregate_result() -> dict[str, Any]:
    """The `aggregate` result `ScriptedSurface` answers the canned plan's terminal step with."""
    return {
        "spec_id": _RESULT_SPEC_ID,
        "content_version": _RESULT_CONTENT_VERSION,
        "rows": 64,
        "role_keys": [],
        "stat_var_count": 1,
    }


def scripted_plan(question: str, *, spec_id: str | None) -> Plan:
    """Build the canned plan `ScriptedPlannerModel` proposes.

    One `Decision`, the `DatasetRequirement` and `AggregateRequirement` it
    fixes, a `Translation` retrieving that requirement and reducing it to one
    figure per period, and the `Workflow` the compiler builds from them
    against `SCRIPTED_TOOL_SCHEMAS`. Walks `DRAFT` to `PENDING_APPROVAL`
    through `with_translation()`, the same transition a model-drafted plan
    goes through.

    Args:
        question: The plan's stated question, cut to `MAX_QUESTION_CHARS` by
            `cut_user_text` when it is longer.
        spec_id: The source to retrieve. Falls back to
            `testkit.harness.scripted.SCRIPTED_SPEC` when `None`.

    Returns:
        A `Plan` in `PENDING_APPROVAL`, its workflow's pins equal to what
        `testkit.harness.scripted.ScriptedSurface.list_tools()` declares.
    """
    resolved_spec_id = spec_id if spec_id is not None else "spec_" + "f" * 32

    decision = Decision(
        slot="measure",
        description="Which measure answers the scripted question.",
        options=["life expectancy at birth", "healthy life expectancy"],
        chosen="life expectancy at birth",
        resolved_by=ResolvedBy.PLANNER_DEFAULT,
        rationale="Life expectancy at birth is the measure scripted mode always answers with.",
    )
    requirement = DatasetRequirement(
        id=_REQUIREMENT_ID,
        decision_ids=[decision.slot],
        measure="life expectancy at birth",
        entities=[Entity(name="Kenya")],
        period=Period(start=1960, end=2023),
    )
    derived = AggregateRequirement(
        id=_DERIVED_ID,
        decision_ids=[decision.slot],
        input_id=_REQUIREMENT_ID,
        reduction=Reduction.MEAN,
        group_by=(GroupBy.PERIOD,),
    )
    draft = Plan(
        question=cut_user_text(question, MAX_QUESTION_CHARS),
        decisions=[decision],
        evidence_requirements=[requirement, derived],
    )
    translation = Translation(
        operations=[
            RetrieveOperation(
                id=_RETRIEVE_STEP_ID, requirement_id=_REQUIREMENT_ID, spec_id=resolved_spec_id
            ),
            AggregateOperation(
                id=_AGGREGATE_STEP_ID,
                requirement_id=_DERIVED_ID,
                input=_RETRIEVE_STEP_ID,
                reduction=Reduction.MEAN,
                group_by=(GroupBy.PERIOD,),
            ),
        ],
        terminal=[_AGGREGATE_STEP_ID],
    )
    compiled = compile_plan(
        plan=draft,
        translation=translation,
        schemas=_SCHEMAS_BY_NAME,
        discovered={_REQUIREMENT_ID: _scripted_source(resolved_spec_id)},
        capabilities=_SCRIPTED_CAPABILITIES,
    )
    if compiled.workflow is None:
        raise RuntimeError(
            f"the canned scripted plan did not compile against its own fixed schemas: "
            f"{compiled.issues!r}"
        )
    return draft.with_translation(translation=translation, workflow=compiled.workflow)
