"""The tool surface the planner's translation discovers on and compiles
against, and the planner reads skills through (`build_studio_surface`).

`harness.agents.host.adapter.PlannerAdapter` runs the planner and its
translation on it, so the two meet there. The planner reads skills through it
(`harness.pipeline.surface.skills.read_skill_page`), and
`harness.agents.planner.translate.tool` takes the same surface to discover on
and compile against.
"""

from __future__ import annotations

from typing import Any

from analysis_mcp.server import mcp as analysis_mcp
from common.mcp.meta_keys import DIGEST_LISTS_META_KEY
from data_mcp.server import harness_search
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import settings as data_mcp_settings
from fastmcp import FastMCP

from harness.cards.charts.limits import held_limits
from harness.pipeline.surface.context import current_caller_turn
from harness.pipeline.surface.parent import CallDeadlines, ParentSurface
from harness.pipeline.surface.vouched import VouchedExecutor, vouched_executor
from harness.settings import Settings


def child_executor(server: FastMCP) -> VouchedExecutor:
    """The harness's in-process executor over `server`. Over data-mcp with data-mcp's
    `search_reads_v2_answer` off, `search` runs `data_mcp.server.harness_search`, the
    resolve route, whose envelope the harness's readers read. With it on, `search` is
    data-mcp's own, which answers with the `/v2` answer under `SEARCH_ANSWER_META_KEY`
    (`harness.pipeline.answer_digest`)."""
    pinned = server is data_mcp and not data_mcp_settings().search_reads_v2_answer
    return vouched_executor(server, entries={"search": harness_search} if pinned else None)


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


# The most characters the rank lines of a limited ranking take for Studio's hand-back to
# keep them (`digest_lists_meta`), within the hand-back's own bound for a ranking
# (`harness.graph.nodes.plan_done._WHOLE_RANKING_CHARS`, 3,000), which leaves room for
# the heading, the totals and what the ranking leaves out.
WHOLE_RANKING_LINE_CHARS = 2_400


def digest_lists_meta() -> dict[str, Any]:
    """The `_meta` a Studio verb call sends so its digest prints each list's heading and
    totals without its lines, except a limited ranking a card can draw whole: at most
    the admitted release's `series_per_component` rows, in `WHOLE_RANKING_LINE_CHARS`.
    With no release admitted no card can be drawn, so no ranking keeps its lines."""
    limits = held_limits()
    return {
        DIGEST_LISTS_META_KEY: {
            "lines": "counts",
            "whole_ranking_rows": 0 if limits is None else limits.series_per_component,
            "whole_ranking_chars": WHOLE_RANKING_LINE_CHARS,
        }
    }


def build_studio_surface(*, settings: Settings) -> ParentSurface:
    """Build the surface translation discovers on, the compiler checks against,
    the planner reads skills through and the `execute` node runs plans on.

    It calls data-mcp and analysis-mcp in process, under the vouched argument
    profile (`ParentSurface`), with the deadlines of `studio_deadlines` and the
    current conversation's caller and turn, each call asking for its digest's lists as
    counts (`digest_lists_meta`). Constructing it opens no connection.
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
