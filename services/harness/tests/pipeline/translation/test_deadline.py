"""A search the planner makes within its entry's time, repeated once where Search runs out
of time (`harness.pipeline.translation.discovery.deadline.search_within_entry`)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import pytest
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from harness.pipeline.surface.tool_surface import ToolCallResult, ToolSurfaceUnavailableError
from harness.pipeline.translation.discovery.deadline import search_within_entry
from harness.plan.state.plan_slots import current_discovery_time_left


def _refused(code: str) -> ToolCallResult:
    answer = {"parts": [{"index": 0, "status": "no_data", "refusal": {"code": code}}]}
    return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: answer})


_LATE = _refused("timed_out")
_EMPTY = _refused("no_observations")
_FAILED = ToolCallResult(is_error=True, text="refused")


class _Surface:
    """Answers each search with the next of `answers`: it raises an exception, and leaves
    a search with none hanging."""

    def __init__(self, *answers: ToolCallResult | Exception | None) -> None:
        self.answers = list(answers)
        self.searches = 0

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: str, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        self.searches += 1
        answer = self.answers.pop(0)
        if answer is None:
            await asyncio.Event().wait()
        if isinstance(answer, Exception):
            raise answer
        assert answer is not None
        return answer


@contextmanager
def _time_left(*seconds: float) -> Iterator[None]:
    """An entry that has each of `seconds` left when asked in turn."""
    left = list(seconds)
    token = current_discovery_time_left.set(lambda: left.pop(0))
    try:
        yield
    finally:
        current_discovery_time_left.reset(token)


@pytest.mark.parametrize(
    ("answers", "given", "searches"),
    [
        ((_LATE, _EMPTY), _EMPTY, 2),
        ((_LATE, _LATE), _LATE, 2),
        ((_EMPTY,), _EMPTY, 1),
        ((_FAILED,), _FAILED, 1),
        ((_LATE, _FAILED), _LATE, 2),
        ((_LATE, ToolSurfaceUnavailableError("down", retryable=True)), _LATE, 2),
    ],
    ids=["served-then", "late-twice", "no-data", "refused", "refused-then", "down-then"],
)
async def test_a_search_that_runs_out_of_time_is_made_once_more(
    answers: tuple[ToolCallResult | Exception, ...], given: ToolCallResult, searches: int
) -> None:
    surface = _Surface(*answers)

    assert await search_within_entry(surface, {"parts": []}) is given
    assert surface.searches == searches


@pytest.mark.parametrize(
    ("left", "searches"), [(0.0, 1), (0.01, 2)], ids=["none-left", "cut-at-the-deadline"]
)
async def test_a_repeated_search_takes_only_the_time_the_entry_has_left(
    left: float, searches: int
) -> None:
    surface = _Surface(_LATE, None)

    with _time_left(5.0, left):
        async with asyncio.timeout(5):
            assert await search_within_entry(surface, {"parts": []}) is _LATE

    assert surface.searches == searches
