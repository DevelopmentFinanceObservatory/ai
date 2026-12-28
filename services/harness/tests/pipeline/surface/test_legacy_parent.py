"""Behaviour of the rollback readers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import pytest
from analysis_mcp import server as analysis_server
from analysis_mcp.frames.seed import seed_fixture_store
from common.materialisation.stores.holder import get_store as get_frame_store
from common.mcp.meta_keys import DIGEST_LISTS_META_KEY, REFUSAL_META_KEY
from common.service.caller import (
    conversation_caller,
)
from common.service.supplied_call import HARNESS_MCP_CLIENT
from data_mcp import server as data_server
from harness.agents.host.surface import build_studio_surface, digest_lists_meta
from harness.pipeline.surface.context import (
    current_conversation_id,
    current_turn_id,
)
from harness.pipeline.surface.tool_surface import (
    ToolSurfaceUnavailableError,
)
from harness.server import create_app
from harness.settings import Settings

from .test_parent import _CONVERSATION, _ROLLING_ANCHOR, _TOKEN, _TURN, _Sent


def _script(frames: Any) -> list[tuple[str, dict[str, Any]]]:
    """One turn's calls: two verbs a plan runs, a rolling verb with the vouched
    arguments `/mcp` refuses, and arguments a schema refuses."""
    growth = {
        "frame_ref": frames.time_series_with_gap,
        "window_start": "2015",
        "window_end": "2020",
    }
    return [
        (
            "aggregate",
            {"frame_ref": frames.plain_single_unit, "aggregation": "sum", "group_by": ["reporter"]},
        ),
        ("growth", growth),
        (
            "growth",
            {
                **growth,
                "rolling": {
                    "window_end": {"anchor": "latest", "offset": 0, "rule": "half1"},
                    "population": [{"spec_id": frames.time_series_with_gap["spec_id"]}],
                },
                "anchor_key": _ROLLING_ANCHOR,
            },
        ),
        ("rank", {"frame_ref": frames.plain_single_unit}),
        ("get_data", {}),
    ]


async def test_one_turn_sends_each_child_its_call_for_its_caller_and_turn(
    running_lifespan: Callable[..., Any], pg_database_url: str
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=_TOKEN))
    sent = _Sent()

    async with running_lifespan(app):
        frames = await seed_fixture_store(get_frame_store())
        current_conversation_id.set(_CONVERSATION)
        current_turn_id.set(_TURN)
        surface = build_studio_surface(settings=Settings(mcp_api_token=_TOKEN))
        servers = (data_server.mcp, analysis_server.mcp)
        for server in servers:
            server.middleware.insert(0, sent)
        try:
            answered = [
                await surface.call_tool(op=op, arguments=arguments)
                for op, arguments in _script(frames)
            ]
            with pytest.raises(ToolSurfaceUnavailableError) as unknown:
                await surface.call_tool(op="forecast", arguments={})
        finally:
            for server in servers:
                server.middleware.remove(sent)

    caller = conversation_caller(_CONVERSATION)
    assert [call[0] for call in sent.calls] == ["aggregate", "growth", "growth", "rank", "get_data"]
    assert {call[2:] for call in sent.calls} == {(caller, _TURN, HARNESS_MCP_CLIENT)}
    # Each call asks for its digest's lists as counts, so the sum prints no group lines.
    assert sent.lists == [digest_lists_meta()[DIGEST_LISTS_META_KEY]] * len(sent.calls)
    # The script reaches a computed frame; the rolling call passes the child's schema
    # and refuses on its anchor, which no record holds; and the schema's own refusal
    # is fastmcp's error result, which carries no envelope. A verb no child lists is
    # refused for good before any child is called.
    aggregated, _, rolling, _, unsent = answered
    assert not aggregated.is_error
    assert not any(line.startswith("  ") for line in aggregated.text.splitlines())
    assert rolling.is_error
    assert (rolling.meta or {})[REFUSAL_META_KEY] == {
        **cast("dict[str, object]", (rolling.meta or {})[REFUSAL_META_KEY]),
        "code": "rolling_anchor_unresolved",
    }
    assert unsent.is_error and unsent.structured_content is not None
    assert unsent.structured_content["code"] == "request_invalid"
    assert not unknown.value.retryable
