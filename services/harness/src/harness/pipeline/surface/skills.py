"""The planner's skill tool, `get_skill`, over no agent framework.

It is data-mcp's `get_skill`, called through the harness's
`harness.pipeline.surface.tool_surface.ToolSurface` (`read_skill_page`) in the shape the public MCP
surface offers. A call reads the skill's first page, or one file of it when
`path` is given, with `offset` and `digest` to read on.
A call answers with data-mcp's text as it came back, a refusal's included. An
unknown id refuses `skill_not_found`, and a deployment with no Skills API
refuses `capability_unavailable`, which the planner reads and drafts on without
the skill. A call that does not complete answers with one sentence saying so.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError

# data-mcp's op that serves a skill's pages.
GET_SKILL = "get_skill"
# The skill a question about DFO itself is answered from. The planner's
# instruction names it, and the orchestrator's `explain_dfo` loads it
# (`harness.tools.reference`).
DFO_FAQ_SKILL_ID = "dfo-faq"

logger = logging.getLogger(__name__)


async def read_skill_page(
    surface: ToolSurface,
    arguments: Mapping[str, object],
) -> str:
    """data-mcp's text for one `get_skill` call, or a sentence saying it did not complete."""
    try:
        result = await surface.call_tool(op=GET_SKILL, arguments=arguments)
    except ToolSurfaceUnavailableError as exc:
        logger.warning(
            "planner get_skill(%s) did not complete; drafting without it: %s", dict(arguments), exc
        )
        return "get_skill could not reach data-mcp just now. Draft the plan without this skill."
    return result.text
