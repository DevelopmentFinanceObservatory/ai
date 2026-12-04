"""Tests for `planner.skills`: the planner's one skill tool, `get_skill`.

It calls data-mcp's `get_skill` through the surface it was built over, and answers
with data-mcp's text, a refusal's included. It records each page or file read
without an error in session state.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, cast

import pytest
from compiler.surface import (
    ProgressCallback,
    ToolCallResult,
    ToolSurface,
    ToolSurfaceUnavailableError,
)
from planner.workflow import ToolId

from ..planner_tools import call_planner_tool, planner_tools


class _RecordingSurface:
    """A `ToolSurface` that records each call and answers with one fixed result."""

    def __init__(self, answer: ToolCallResult | Exception) -> None:
        self.answer = answer
        self.calls: list[tuple[ToolId, dict[str, object]]] = []

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self,
        *,
        tool: ToolId,
        arguments: Mapping[str, object],
        on_progress: ProgressCallback | None = None,
    ) -> ToolCallResult:
        del on_progress
        self.calls.append((tool, dict(arguments)))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _tools(surface: _RecordingSurface) -> dict[str, Any]:
    """Each tool's function, called with a tool context over an empty state."""
    tool_context = SimpleNamespace(
        state={},
        records=[],
        function_call_id=None,
    )
    return {
        name: functools.partial(call_planner_tool, tool, tool_context=tool_context)
        for name, tool in planner_tools(surface=cast(ToolSurface, surface)).items()
    }


_SKILL_TEXT = "---\nname: oda-concepts\n---\n\n# ODA concepts\n"


async def test_get_skill_calls_data_mcps_get_skill_and_returns_its_text() -> None:
    surface = _RecordingSurface(
        ToolCallResult(is_error=False, text=_SKILL_TEXT, structured_content={"uri": "x"})
    )

    answer = await _tools(surface)["get_skill"](skill_id="oda-concepts")

    assert surface.calls == [
        (
            ToolId(server="data-mcp", name="get_skill"),
            {"skill_id": "oda-concepts"},
        )
    ]
    assert answer == _SKILL_TEXT


async def test_get_skill_with_a_path_reads_that_file_and_leaves_unset_paging_out() -> None:
    surface = _RecordingSurface(ToolCallResult(is_error=False, text="# Core ODA\n"))

    answer = await _tools(surface)["get_skill"](
        skill_id="oda-concepts", path="references/core-oda.md"
    )

    assert surface.calls == [
        (
            ToolId(server="data-mcp", name="get_skill"),
            {"skill_id": "oda-concepts", "path": "references/core-oda.md"},
        )
    ]
    assert answer == "# Core ODA\n"


async def test_get_skill_passes_a_continuations_offset_and_digest() -> None:
    surface = _RecordingSurface(ToolCallResult(is_error=False, text="page two"))

    await _tools(surface)["get_skill"](
        skill_id="oda-concepts", path="SKILL.md", offset=31844, digest="sha256:" + "a" * 64
    )

    assert surface.calls[0][1] == {
        "skill_id": "oda-concepts",
        "path": "SKILL.md",
        "offset": 31844,
        "digest": "sha256:" + "a" * 64,
    }


@pytest.mark.parametrize("path", [None, "SKILL.md"], ids=["page", "file"])
async def test_a_refusal_reaches_the_model_as_data_mcps_text(path: str | None) -> None:
    refusal = (
        "capability_unavailable: this deployment serves no skills. Carry on without the skill."
    )
    surface = _RecordingSurface(
        ToolCallResult(
            is_error=True, text=refusal, structured_content={"code": "capability_unavailable"}
        )
    )

    answer = await _tools(surface)["get_skill"](skill_id="dfo-faq", path=path)

    assert answer == refusal


async def test_a_call_that_does_not_complete_answers_with_one_sentence(
    caplog: pytest.LogCaptureFixture,
) -> None:
    surface = _RecordingSurface(
        ToolSurfaceUnavailableError("could not call 'get_skill'", retryable=True)
    )

    with caplog.at_level(logging.WARNING, logger="planner.skills"):
        answer = await _tools(surface)["get_skill"](skill_id="dfo-faq")

    assert answer == (
        "get_skill could not reach data-mcp just now. Draft the plan without this skill."
    )
    [record] = caplog.records
    assert record.getMessage() == (
        "planner get_skill({'skill_id': 'dfo-faq'}) did not complete; drafting without it: "
        "could not call 'get_skill'"
    )
