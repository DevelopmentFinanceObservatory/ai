"""The dataset a `get_data` call asks for in words.

A call with a `question` sends it to the answer route `search` uses
(`data_mcp.search.answer_route`), which reads the words itself. `get_data` then reads the
data only where every part is definite on one dataset (`one_dataset`), so it never picks
between readings for the user. Any other answer comes back as `search` would give it, with a line
naming the call that follows (`unread_answer`), and so does a definite one when the answer
left too little of the call's time to read a dataset (`MIN_READ_S`).

The facts of a dataset state what it holds and not how the question was read, so the result
of a question ends with the reading (`with_reading`): what DFO assumed, what it could not
apply, and the other measures and sources it holds.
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

# The most characters the answer route takes of a question.
MAX_QUESTION_CHARS = 2000

# What a call keeps of its deadline to read the dataset the answer names. With less left it
# returns the answer, whose dataset another call reads.
MIN_READ_S = 5.0

_CHOOSE = "No data was read. Choose or confirm a reading, then call get_data with its spec_id."
_NAME_A_MEASURE = (
    "Send a question naming one measure, its places and its years, or call search with them."
)
_READING = "How DFO read the question:"


async def ask(question: str, *, deadline: CallDeadline) -> dict[str, Any] | ToolResult:
    """The answer to `question`, or the refusal `get_data` returns in its place. The wait
    ends `MIN_READ_S` before `deadline`."""
    return await answer_route.ask_answer(
        {"question": question},
        budget_s=max(deadline.remaining() - MIN_READ_S, 0.0),
        tool=_TOOL,
    )


def one_dataset(answer: Mapping[str, Any]) -> str | None:
    """The id of the dataset `answer` settles on, when every part is definite and names it.
    Two places asked for at once can come back as two parts of one dataset."""
    parts = answer.get("parts") or []
    if any(part.get("status") != "definite" for part in parts):
        return None
    ids = {(part.get("dataset") or {}).get("id") for part in parts}
    dataset_id = ids.pop() if len(ids) == 1 else None
    return dataset_id if isinstance(dataset_id, str) else None


def unread_answer_text(answer: Mapping[str, Any], *, sources_pointer: str = SOURCES_POINTER) -> str:
    """The text of an answer no data was read for: `search`'s digest, then the call that
    follows. A parent that serves the text again from the answer in `_meta` passes its own
    `sources_pointer`. An answer with no part, as for a question naming a topic and no
    measure, says what to send."""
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
    """`get_data`'s result for an answer it read no data for: `search`'s own result, whose
    `_meta` holds the answer, with `unread_answer_text` as its text."""
    result = answer_route.answer_result(answer, descriptions={})
    result.content = [TextContent(type="text", text=unread_answer_text(answer))]
    return result


def with_reading(result: ToolResult, answer: Mapping[str, Any]) -> ToolResult:
    """`result`, the facts of the dataset `answer` settled on, with the reading after them,
    where it moves none of the lines the result's `_meta` counts. A refusal comes back as
    it is."""
    first = result.content[0] if result.content else None
    if result.is_error or not isinstance(first, TextContent):
        return result
    text = f"{first.text}\n\n{_READING}\n{render(collect_v2(answer))}"
    result.content = [first.model_copy(update={"text": text}), *result.content[1:]]
    return result
