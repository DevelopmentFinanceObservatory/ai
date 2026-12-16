"""A successful `search` result's parts, as data-mcp returns them.

`data_mcp.search.result` describes the three parts: the digest in `content`,
the small answer in `structuredContent`, and dfo-apis' route 4 answer in
`_meta`. `search_result_parts` builds the last two from an answer, as
keyword arguments for `fastmcp.tools.ToolResult` and
`harness.pipeline.surface.tool_surface.ToolCallResult` alike.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.search.answer_route import structured_answer


def search_result_parts(answer: Mapping[str, Any]) -> dict[str, Any]:
    """`structured_content` and `meta` for a success `search` result carrying `answer`,
    a route 4 answer (`data_mcp.search.answer_route.answer_result`)."""
    return {
        "structured_content": structured_answer(answer),
        "meta": {SEARCH_ANSWER_META_KEY: dict(answer)},
    }
