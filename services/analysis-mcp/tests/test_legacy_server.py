"""Rollback coverage for the analysis runner."""

from __future__ import annotations

import jsonschema
import pytest
from analysis_mcp import server
from analysis_mcp.frames.seed import SeededFixtures
from analysis_mcp.runner.legacy.resolve_anchor import (
    RESOLVE_ANCHOR_OUTPUT_SCHEMA,
    RESOLVE_ANCHOR_VERSION,
)
from analysis_mcp.summary.result import VERB_OUTPUT_SCHEMA
from fastmcp import Client

from .test_server import (
    _join_args,
)
from .test_server import (
    handles as handles,  # noqa: PLC0414 -- register the shared pytest fixture
)


async def test_a_real_successful_calls_structured_content_validates_against_its_schema(
    handles: SeededFixtures,
) -> None:
    """The check the MCP client runs on every successful call
    (`mcp.client.session`'s own `structuredContent`/`outputSchema`
    validation), reproduced directly against a real call's payload.
    """
    async with Client(server.mcp) as client:
        result = await client.call_tool(
            "aggregate", {"frame_ref": handles.plain_single_unit, "aggregation": "sum"}
        )

    assert result.is_error is False
    jsonschema.validate(result.structured_content, VERB_OUTPUT_SCHEMA)
    assert result.structured_content["role_keys"] == []


@pytest.mark.parametrize(
    ("tool_name", "args", "field", "expected"),
    [
        (
            "aggregate",
            {"aggregation": "sum", "group_by": ["reporter"]},
            "role_keys",
            ["reporter"],
        ),
        ("rank", {"rank_by": ["reporter"], "aggregation": "sum"}, "role_keys", ["reporter"]),
        ("join", None, "stat_var_count", 2),
    ],
    ids=["aggregate-by-entity", "rank-axis", "join-stat-var-count"],
)
async def test_a_verb_result_states_its_role_keys_and_stat_var_count(
    handles: SeededFixtures,
    tool_name: str,
    args: dict[str, object] | None,
    field: str,
    expected: object,
) -> None:
    call_args = (
        _join_args(handles) if args is None else {"frame_ref": handles.plain_single_unit, **args}
    )
    async with Client(server.mcp) as client:
        result = await client.call_tool(tool_name, call_args)

    assert result.structured_content[field] == expected


async def test_a_refusal_still_returns_its_own_payload(handles: SeededFixtures) -> None:
    """A refusal never goes through `VerbResult`/`VERB_OUTPUT_SCHEMA` --
    the MCP client validates `structuredContent` against `outputSchema` on
    success only, so a refusal's own payload shape is unconstrained by it.
    """
    async with Client(server.mcp) as client:
        result = await client.call_tool(
            "rank",
            {"frame_ref": handles.plain_single_unit, "rank_by": ["reporter"]},
            raise_on_error=False,
        )

    assert result.is_error is True
    assert result.structured_content["code"] == "role_ambiguous"


async def test_resolve_anchor_declares_its_implementation_version_and_output_schema() -> None:
    tools = {tool.name: tool for tool in await server.mcp.list_tools(run_middleware=False)}
    anchor_tool = tools["resolve_anchor"]
    assert anchor_tool.version == RESOLVE_ANCHOR_VERSION
    assert anchor_tool.output_schema == RESOLVE_ANCHOR_OUTPUT_SCHEMA
