"""The tool surface the planner's translation discovers on and compiles
against, and the planner reads skills through (`build_studio_surface`).

`harness.agents.host.adapter.PlannerAdapter` runs the planner and its
translation on it, so the two meet there. The planner reads skills through it
(`harness.pipeline.surface.skills.read_skill_page`), and
`harness.agents.planner.translate.tool` takes the same surface to discover on
and compile against.
"""

from __future__ import annotations

from analysis_mcp.server import mcp as analysis_mcp
from data_mcp.server import mcp as data_mcp

from harness.pipeline.surface.context import current_caller_turn
from harness.pipeline.surface.parent import CallDeadlines, ParentSurface
from harness.pipeline.surface.vouched import vouched_executor
from harness.settings import Settings


def studio_deadlines(*, settings: Settings) -> CallDeadlines:
    """The deadlines of the harness's child calls: the pinned per-tool rows, else
    `settings.mcp_call_timeout_s`, and `settings.mcp_list_timeout_s` for a tool
    listing. `build_studio_surface` and `harness.studio.clients`' `McpResolver`
    and `McpExecutor` all read them, so the surface and the served
    request path carry the same deadline for the same tool."""
    return CallDeadlines(
        default_call_timeout_s=settings.mcp_call_timeout_s,
        list_timeout_s=settings.mcp_list_timeout_s,
    )


def build_studio_surface(*, settings: Settings) -> ParentSurface:
    """Build the surface translation discovers on, the compiler checks against,
    the planner reads skills through and the `execute` node runs plans on.

    It calls data-mcp and analysis-mcp in process, under the vouched argument
    profile (`ParentSurface`), with the deadlines of `studio_deadlines` and the
    current conversation's caller and turn. Constructing it opens no connection.
    """
    deadlines = studio_deadlines(settings=settings)
    return ParentSurface(
        servers=(data_mcp, analysis_mcp),
        executor=vouched_executor,
        call_timeouts=deadlines.call_timeouts,
        default_call_timeout_s=deadlines.default_call_timeout_s,
        list_timeout_s=deadlines.list_timeout_s,
        caller=current_caller_turn,
    )
