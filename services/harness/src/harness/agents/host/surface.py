"""The tool surface the planner's translation runs on."""

from __future__ import annotations

from typing import Any

from analysis_mcp.server import mcp as analysis_mcp
from common.mcp.meta_keys import DIGEST_LISTS_META_KEY
from data_mcp.server import mcp as data_mcp

from harness.pipeline.surface.context import current_caller_turn
from harness.pipeline.surface.parent import CallDeadlines, ParentSurface
from harness.pipeline.surface.vouched import vouched_executor
from harness.settings import Settings

# With this executor data-mcp's `search` reads the `/v2` answer route, as an outside client's call
# does.
child_executor = vouched_executor


def studio_deadlines(*, settings: Settings) -> CallDeadlines:
    """The deadlines of the harness's child calls, the same on the surface and the served path."""
    return CallDeadlines(
        default_call_timeout_s=settings.mcp_call_timeout_s,
        list_timeout_s=settings.mcp_list_timeout_s,
    )


def digest_lists_meta() -> dict[str, Any]:
    """The `_meta` a Studio verb call sends so its digest states lists as counts."""
    return {DIGEST_LISTS_META_KEY: {"lines": "counts"}}


def build_studio_surface(*, settings: Settings) -> ParentSurface:
    """Build the surface that discovery, the compiler, skill reads and the `execute` node share.

    It calls data-mcp and analysis-mcp in process for the current conversation's caller and turn.
    Constructing it opens no connection.
    """
    deadlines = studio_deadlines(settings=settings)
    return ParentSurface(
        servers=(data_mcp, analysis_mcp),
        executor=child_executor,
        call_timeouts=deadlines.call_timeouts,
        default_call_timeout_s=deadlines.default_call_timeout_s,
        list_timeout_s=deadlines.list_timeout_s,
        caller=current_caller_turn,
        request_meta=digest_lists_meta,
    )
