"""Behaviour of the rollback readers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from analysis_mcp.frames.seed import seed_fixture_store
from common.materialisation.stores.holder import get_store as get_frame_store
from common.mcp.meta_keys import STEPS_META_KEY
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from harness.server import create_app
from harness.settings import Settings

from ...support.public_mcp.public_mcp_server import (  # noqa: F401  # the autouse fixture
    COMBINED,
    serve_recorded_release,
)
from .test_steps import TOKEN


async def test_a_plan_runs_through_mcp_on_the_recorded_runner(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """Two `aggregate` steps, the second over the first's output, run in process on
    analysis-mcp against the recorded runner replies, and `run_steps` is listed with
    the catalogue's description and schema."""
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        handles = await seed_fixture_store(get_frame_store())
        plan = {
            "steps": [
                {
                    "id": "by_reporter",
                    "op": "aggregate",
                    "args": {
                        "frame_ref": handles.plain_single_unit,
                        "aggregation": "sum",
                        "group_by": ["reporter"],
                    },
                },
                {
                    "id": "total",
                    "op": "aggregate",
                    "frame_ref": "by_reporter",
                    "args": {"aggregation": "sum"},
                },
            ]
        }
        async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client:
            listed = {tool.name: tool for tool in await client.list_tools()}
            result = await client.call_tool("run_steps", plan, raise_on_error=False)

    run_steps_tool = listed["run_steps"]
    assert run_steps_tool.description is not None
    assert run_steps_tool.description.startswith("Run a short plan of operations")
    assert run_steps_tool.input_schema["required"] == ["steps"]
    assert result.is_error is False
    assert result.structured_content is None
    steps = (result.meta or {})[STEPS_META_KEY]
    assert [{k: v for k, v in step.items() if k != "handle"} for step in steps] == [
        {
            "id": "by_reporter",
            "op": "aggregate",
            "state": "ok",
            "code": None,
            "expansion": ["aggregate"],
        },
        {"id": "total", "op": "aggregate", "state": "ok", "code": None, "expansion": ["aggregate"]},
    ]
    # Each step names the frame it made, which the next step read.
    assert [sorted(step["handle"]) for step in steps] == [["content_version", "spec_id"]] * 2
    text = result.content[0].text
    assert text.startswith("- by_reporter (aggregate): Sum by reporter value, 2021 to 2023: ")
    assert "\n\n[total]\n" in text
    # The returned frame's block ends with its frame line; a one-row total admits no
    # move, so no `Next:` line follows it.
    assert text.splitlines()[-1].startswith("Frame: spec_id=ops_")
