"""The planner's skill tool, data-mcp's `get_skill`. A call answers with data-mcp's text as it came
back, a refusal's included, so the planner can draft on without the skill.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError

GET_SKILL = "get_skill"
# The planner's instruction names it.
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
