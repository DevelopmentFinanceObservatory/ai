"""The dataset a `get_data` call asks for in words.

The data is read only where every part of the answer is definite on one dataset, so `get_data` never
picks between readings for the user. The facts of a dataset do not state how the question was read,
so the result ends with the reading.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.service.call_limit import CallDeadline
from fastmcp.tools import ToolResult
from mcp.types import TextContent

from data_mcp.search import answer_route
from data_mcp.search.digest import SOURCES_POINTER, render
from data_mcp.search.digest_v2 import collect_v2

_TOOL = "get_data"

# The answer route's limit.
MAX_QUESTION_CHARS = 2000

# Left of a call's deadline to read the dataset the answer names. With less, the call returns the
# answer, and another call reads the dataset.
MIN_READ_S = 5.0

_CHOOSE = "No data was read. Choose or confirm a reading, then call get_data with its spec_id."
_NAME_A_MEASURE = (
    "Send a question naming one measure, its places and its years, or call search with them."
)
_READING = "How DFO read the question:"


async def ask(question: str, *, deadline: CallDeadline) -> dict[str, Any] | ToolResult:
    """Or the refusal `get_data` returns in its place. The wait ends `MIN_READ_S` before `deadline`."""
    return await answer_route.ask_answer(
        {"question": question},
        budget_s=max(deadline.remaining() - MIN_READ_S, 0.0),
        tool=_TOOL,
    )


def one_dataset(answer: Mapping[str, Any]) -> str | None:
    """Two places asked for at once can come back as two parts of one dataset."""
    parts = answer.get("parts") or []
    if any(part.get("status") != "definite" for part in parts):
        return None
    ids = {(part.get("dataset") or {}).get("id") for part in parts}
    dataset_id = ids.pop() if len(ids) == 1 else None
    return dataset_id if isinstance(dataset_id, str) else None


def unread_answer_text(answer: Mapping[str, Any], *, sources_pointer: str = SOURCES_POINTER) -> str:
    """A parent that serves the text again from the answer in `_meta` passes its `sources_pointer`."""
    if not answer.get("parts"):
        code = (answer.get("refusal") or {}).get("code", "no_parts")
        return f"DFO read no dataset from that question ({code}). {_NAME_A_MEASURE}"
    dataset_id = one_dataset(answer)
    follows = (
        _CHOOSE
        if dataset_id is None
        else f"No data was read yet. Call get_data with spec_id {dataset_id} to read it."
    )
    return f"{render(collect_v2(answer), sources_pointer=sources_pointer)}\n\n{follows}"


def unread_answer(answer: Mapping[str, Any]) -> ToolResult:
    result = answer_route.answer_result(answer, descriptions={})
    result.content = [TextContent(type="text", text=unread_answer_text(answer))]
    return result


def with_reading(result: ToolResult, answer: Mapping[str, Any]) -> ToolResult:
    """The reading goes where it moves none of the lines the result's `_meta` counts. A refusal
    comes back as it is.
    """
    first = result.content[0] if result.content else None
    if result.is_error or not isinstance(first, TextContent):
        return result
    text = f"{first.text}\n\n{_READING}\n{render(collect_v2(answer))}"
    result.content = [first.model_copy(update={"text": text}), *result.content[1:]]
    return result
