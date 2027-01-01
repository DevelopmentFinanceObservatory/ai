from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.search.answer_route import structured_answer


def search_result_parts(answer: Mapping[str, Any]) -> dict[str, Any]:
    """`structured_content` and `meta` of a successful `search` result for `answer`, a route 4
    answer, as keyword arguments for both `ToolResult` and `ToolCallResult`.
    """
    return {
        "structured_content": structured_answer(answer),
        "meta": {SEARCH_ANSWER_META_KEY: dict(answer)},
    }
