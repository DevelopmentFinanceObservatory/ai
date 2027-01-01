"""The capability table, including its pin against the real servers."""

from __future__ import annotations

import math

import pytest
from analysis_mcp.opspec.types import AGGREGATIONS
from analysis_mcp.server import mcp as analysis_mcp
from analysis_mcp.settings import Settings as AnalysisMcpSettings
from data_mcp.definitions.resolve_tool import RESOLVE_CALL_BUDGET_S, RESOLVE_READ_TIMEOUT_S
from data_mcp.search.tool import SEARCH_CALL_BUDGET_S
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import Settings as DataMcpSettings
from harness.agents.host.surface import child_executor
from harness.pipeline.surface.capabilities import (
    _VERB_CALL_TIMEOUT_S,
    CAPABILITIES,
    EXCLUDED_TOOLS,
    Phase,
    SchemaDrift,
    ToolCapability,
    call_timeouts,
    capabilities_for,
    schema_drift,
)
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolSchema, schema_hash
from harness.plan.terms.operations import OperationKind
from harness.plan.terms.records import Reduction
from harness.plan.terms.workflow import ToolId
from harness.public_mcp.catalogue import VERBS
from pydantic import ValidationError


async def _live_schemas() -> dict[str, ToolSchema]:
    surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
    return {schema.name: schema for schema in await surface.list_tools()}


async def test_every_pinned_hash_matches_the_live_schema() -> None:
    # A failure means a server changed the structure of a tool's arguments or output: re-pin the
    # row.
    live = await _live_schemas()

    stale = [
        (c.tool.name, field, pinned, served)
        for c in CAPABILITIES
        for field, pinned, served in (
            ("input", c.input_schema_hash, live[c.tool.name].input_schema_hash),
            ("output", c.output_schema_hash, live[c.tool.name].output_schema_hash),
        )
        if pinned is not None and pinned != served
    ]

    assert stale == [], (
        "Re-read each tool's schema, check its row's inputs still name the right "
        "arguments, and paste the served hash into `compiler/capabilities.py` (the "
        "nine verbs share `_VERB_RESULT_HASH`). Then re-record the stored planner "
        "runs that pin it: `PLANNER_EXPECTATIONS=write` on the failing "
        "`tests/fixtures/planner_runs/` test files only."
    )


async def test_the_vouched_surface_lists_the_schemas_the_rows_pin() -> None:
    # Studio's in-process surface lists each child's schema unchanged, so the pinned hashes apply to
    # it.
    vouched = await ParentSurface(
        servers=(data_mcp, analysis_mcp), executor=child_executor
    ).list_tools()
    by_name = {schema.name: schema for schema in vouched}
    rows = {c.tool.name: c for c in CAPABILITIES}

    assert by_name == await _live_schemas()
    for name in (*VERBS, "get_data", "calculate", "resolve_definition"):
        assert by_name[name].server == rows[name].tool.server, name
        assert schema_hash(by_name[name].parameters) == rows[name].input_schema_hash, name


async def test_every_capability_names_a_tool_its_server_serves() -> None:
    live = await _live_schemas()

    assert all(live[c.tool.name].server == c.tool.server for c in CAPABILITIES)


async def test_declared_inputs_name_real_parameters() -> None:
    live = await _live_schemas()

    for capability in CAPABILITIES:
        declared = set(live[capability.tool.name].parameters["properties"])
        assert {i.parameter for i in capability.inputs} <= declared, capability.tool.name


async def test_every_served_tool_is_either_a_capability_or_excluded() -> None:
    # A tool the harness has not classified: give it a capability row, or a reason in
    # EXCLUDED_TOOLS.
    live = await _live_schemas()
    served = {ToolId(server=schema.server, name=schema.name) for schema in live.values()}
    rows = {capability.tool for capability in CAPABILITIES}
    excluded = {entry.tool for entry in EXCLUDED_TOOLS}

    assert rows.isdisjoint(excluded)
    assert served == rows | excluded


def test_the_skill_tool_is_excluded_from_the_translator() -> None:
    skill_tool = ToolId(server="data-mcp", name="get_skill")
    excluded = [entry for entry in EXCLUDED_TOOLS if entry.tool == skill_tool]

    assert [entry.reason for entry in excluded] == [
        "the planner reads skills through its own tools, and no workflow step takes a skill"
    ]
    assert all(capability.tool != skill_tool for capability in CAPABILITIES)


def test_every_operation_kind_has_exactly_one_implementing_tool() -> None:
    for kind in OperationKind:
        assert len(capabilities_for(kind)) == 1, kind


def test_discovery_tools_implement_no_operation() -> None:
    discovery = [c for c in CAPABILITIES if c.phase is Phase.DISCOVERY]

    assert {c.tool.name for c in discovery} == {
        "search",
        "describe",
        "resolve_definition",
        "read_version_types",
    }
    assert all(c.implements == () for c in discovery)


def test_the_reduction_vocabulary_is_the_engines() -> None:
    # `Reduction` restates analysis-mcp's closed set.
    assert {reduction.value for reduction in Reduction} == set(AGGREGATIONS)


def test_drift_names_a_tool_whose_live_hash_differs() -> None:
    row = next(c for c in CAPABILITIES if c.tool.name == "aggregate")
    changed = ToolSchema(server="analysis-mcp", name="aggregate", parameters={"type": "object"})
    # A row pinning only the input hash, so nothing else is compared.
    isolated = ToolCapability(
        tool=row.tool,
        phase=Phase.WORKFLOW,
        implements=(OperationKind.AGGREGATE,),
        input_schema_hash=row.input_schema_hash,
    )

    drift = schema_drift([isolated], {"aggregate": changed})

    assert drift == [
        SchemaDrift(
            tool=row.tool,
            field="input_schema",
            pinned=row.input_schema_hash,
            live=changed.input_schema_hash,
        )
    ]


def test_a_tool_missing_from_the_surface_is_not_drift() -> None:
    assert schema_drift(CAPABILITIES, {}) == []


def test_a_declared_version_is_compared_when_the_row_pins_one() -> None:
    schema = ToolSchema(server="analysis-mcp", name="aggregate", parameters={}, version="0.3.0")
    schema_tool = next(c.tool for c in CAPABILITIES if c.tool.name == "aggregate")
    pinned = ToolCapability(
        tool=schema_tool,
        phase=Phase.WORKFLOW,
        implements=(OperationKind.AGGREGATE,),
        implementation_version="0.2.0",
        input_schema_hash=schema.input_schema_hash,
    )

    assert schema_drift([pinned], {"aggregate": schema}) == [
        SchemaDrift(tool=schema_tool, field="version", pinned="0.2.0", live="0.3.0")
    ]


def test_a_declared_output_schema_the_row_does_not_pin_is_unpinned_not_drifted() -> None:
    # `compile` reports this case as `capability_unpinned`, not `capability_schema_drift`.
    row = next(c for c in CAPABILITIES if c.tool.name == "aggregate")
    declaring = ToolSchema(
        server="analysis-mcp",
        name="aggregate",
        parameters={},
        output_schema={"type": "object"},
    )
    # A row pinning only the input hash, so its output schema stays unpinned.
    row = ToolCapability(
        tool=row.tool,
        phase=Phase.WORKFLOW,
        implements=(OperationKind.AGGREGATE,),
        input_schema_hash=declaring.input_schema_hash,
    )

    drift = schema_drift([row], {"aggregate": declaring})

    assert drift == [
        SchemaDrift(
            tool=row.tool, field="output_schema", pinned=None, live=declaring.output_schema_hash
        )
    ]


def test_output_schema_drift_is_reported_only_when_the_pinned_and_live_hashes_differ() -> None:
    # No real server declares an output schema yet, so a fixture schema stands in.
    tool = next(c.tool for c in CAPABILITIES if c.tool.name == "aggregate")
    silent = ToolSchema(server="analysis-mcp", name="aggregate", parameters={})
    declaring = silent.model_copy(
        update={"output_schema": {"type": "object", "properties": {"frame_ref": {}}}}
    )
    redeclared = silent.model_copy(
        update={"output_schema": {"type": "object", "properties": {"rows": {}}}}
    )

    def row(output_schema_hash: str | None) -> ToolCapability:
        return ToolCapability(
            tool=tool,
            phase=Phase.WORKFLOW,
            implements=(OperationKind.AGGREGATE,),
            input_schema_hash=silent.input_schema_hash,
            output_schema_hash=output_schema_hash,
        )

    assert schema_drift([row(None)], {"aggregate": silent}) == []
    assert schema_drift([row(declaring.output_schema_hash)], {"aggregate": declaring}) == []
    assert schema_drift([row(declaring.output_schema_hash)], {"aggregate": redeclared}) == [
        SchemaDrift(
            tool=tool,
            field="output_schema",
            pinned=declaring.output_schema_hash,
            live=redeclared.output_schema_hash,
        )
    ]


async def test_every_pinned_version_matches_the_live_surface() -> None:
    # A failure means a server's declared output schema or version differs from what a row pins.
    # Re-read both and re-pin the row.
    live = await _live_schemas()

    assert schema_drift(CAPABILITIES, live) == []


def test_an_unhashable_live_schema_is_skipped_not_raised() -> None:
    row = next(c for c in CAPABILITIES if c.tool.name == "aggregate")
    unhashable = ToolSchema(server="analysis-mcp", name="aggregate", parameters={"maximum": 2**53})
    other = next(c for c in CAPABILITIES if c.tool.name == "growth")
    changed = ToolSchema(server="analysis-mcp", name="growth", parameters={"type": "object"})
    # A row pinning only the input hash, so nothing else is compared.
    isolated_row = ToolCapability(
        tool=row.tool,
        phase=Phase.WORKFLOW,
        implements=(OperationKind.AGGREGATE,),
        input_schema_hash=row.input_schema_hash,
    )
    isolated_other = ToolCapability(
        tool=other.tool,
        phase=Phase.WORKFLOW,
        implements=(OperationKind.GROWTH,),
        input_schema_hash=other.input_schema_hash,
    )

    drift = schema_drift(
        [isolated_row, isolated_other], {"aggregate": unhashable, "growth": changed}
    )

    # `compile.py` reports the unhashable tool as `BAD_TOOL_SCHEMA`.
    assert drift == [
        SchemaDrift(
            tool=other.tool,
            field="input_schema",
            pinned=other.input_schema_hash,
            live=changed.input_schema_hash,
        )
    ]


def test_get_data_is_the_only_row_that_is_not_safely_retried() -> None:
    non_retryable = [c.tool.name for c in CAPABILITIES if not c.retry_on_transport_failure]

    assert non_retryable == ["get_data"]


def test_call_timeouts_returns_exactly_the_rows_that_state_one() -> None:
    timeouts = call_timeouts()

    assert timeouts == {
        ToolId(server="data-mcp", name="search"): 60.0,
        ToolId(server="data-mcp", name="describe"): 30.0,
        ToolId(server="data-mcp", name="resolve_definition"): 110.0,
        ToolId(server="data-mcp", name="read_version_types"): 180.0,
        ToolId(server="data-mcp", name="get_data"): 180.0,
        **{
            ToolId(server="analysis-mcp", name=verb): _VERB_CALL_TIMEOUT_S
            for verb in (
                "aggregate",
                "compare",
                "filter",
                "growth",
                "join",
                "quotient_of",
                "rank",
                "share_of",
                "sum_of",
                "calculate",
            )
        },
    }


def test_a_verb_answers_in_words_before_its_call_is_cut() -> None:
    """The executor waits on this refusal and repeats, which a timeout would lose."""
    budget = AnalysisMcpSettings.model_fields["analysis_runner_timeout_s"].default

    assert budget < _VERB_CALL_TIMEOUT_S


# `request_timeout_s` in apis `src/search/engine/config.py`.
DFO_APIS_SEARCH_DEADLINE_S = 45.0

# For a describe whose member walk enters the full subject read.
DFO_APIS_DESCRIBE_DEADLINE_S = 90.0


def test_search_timeouts_are_ordered_dfo_apis_then_data_mcp_then_harness() -> None:
    """A slow search must surface apis' typed 503 or 504.

    Read from the shipped defaults, so an environment override cannot mask a bad one.
    """
    data_mcp_read_s = DataMcpSettings.model_fields["upstream_read_timeout_s"].default
    harness_call_s = call_timeouts()[ToolId(server="data-mcp", name="search")]

    assert DFO_APIS_SEARCH_DEADLINE_S < data_mcp_read_s < SEARCH_CALL_BUDGET_S < harness_call_s


def test_resolve_timeouts_are_ordered_dfo_apis_then_data_mcp_then_harness() -> None:
    harness_call_s = call_timeouts()[ToolId(server="data-mcp", name="resolve_definition")]

    assert (
        DFO_APIS_DESCRIBE_DEADLINE_S
        < RESOLVE_READ_TIMEOUT_S
        < RESOLVE_CALL_BUDGET_S
        < harness_call_s
    )


def test_get_data_call_timeout_outlasts_data_mcps_call_deadline() -> None:
    """Read from the shipped default, so an environment override cannot mask a bad one."""
    call_timeout_s = call_timeouts()[ToolId(server="data-mcp", name="get_data")]
    deadline_s = DataMcpSettings.model_fields["get_data_deadline_s"].default

    assert call_timeout_s - deadline_s >= 10.0


@pytest.mark.parametrize("value", [0.0, -1.0, -0.001, math.nan, math.inf, -math.inf])
def test_a_zero_negative_or_non_finite_call_timeout_override_is_refused(value) -> None:
    """Such an override would silently degrade to no deadline."""
    tool = next(c.tool for c in CAPABILITIES if c.tool.name == "aggregate")

    with pytest.raises(ValidationError, match="call_timeout_s"):
        ToolCapability(
            tool=tool,
            phase=Phase.WORKFLOW,
            implements=(OperationKind.AGGREGATE,),
            input_schema_hash="0" * 32,
            call_timeout_s=value,
        )


def test_a_positive_finite_call_timeout_override_is_accepted() -> None:
    tool = next(c.tool for c in CAPABILITIES if c.tool.name == "aggregate")

    row = ToolCapability(
        tool=tool,
        phase=Phase.WORKFLOW,
        implements=(OperationKind.AGGREGATE,),
        input_schema_hash="0" * 32,
        call_timeout_s=5.0,
    )

    assert row.call_timeout_s == 5.0
