"""How the harness reads a search made in the planner's words: the axes it settled,
shared by the planner's own search and discovery's
(`harness.plan.search.alternatives.mark_searched_axes`)."""

from __future__ import annotations

from typing import Any, cast

import pytest
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from harness.agents.planner.reads import source_reads as planner_source_reads
from harness.agents.planner.submit.alignment.pins import Unpinned
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.pipeline.translation.discovery.discover_source import found_blocks
from harness.plan.search.answer import outcome_from_answer
from harness.plan.search.scope_choices import PLANNER_AXES_BLOCK_KEY
from harness.plan.state.plan_slots import PIN_SOURCES_SLOT


def _answer(*, settled_by: str) -> dict[str, Any]:
    """A route 4 answer for UK ODA whose part's scope choices, a measure basis and a
    provider, are each settled `settled_by`."""
    spec_id = "spec_" + "a" * 32
    alternatives = [
        {
            "relation": "scope",
            "axis": axis,
            "id": option,
            "label": label,
            "active": True,
            "available": True,
            "settled_by": settled_by,
        }
        for axis, option, label in (
            ("measure_basis", "measure_basis:net", "net disbursements"),
            ("flow_scope", "flow_scope:bilateral", "bilateral flows only"),
        )
    ]
    part = {
        "index": 0,
        "status": "definite",
        "dataset": {"id": spec_id, "href": f"/v2/datasets/{spec_id}"},
        "sentence": "Net ODA from the United Kingdom, 2015 to 2024.",
        "coverage": {"kind": "exact", "from": 2015, "to": 2024, "rows": 10},
        "names": [],
        "alternatives": alternatives,
    }
    return {"release": "a" * 64, "parts": [part]}


@pytest.mark.parametrize(
    ("settled_by", "marked"),
    [
        pytest.param("assumed", None, id="settled-by-default"),
        pytest.param("asked", ["flow_scope", "measure_basis"], id="settled-by-the-words"),
    ],
)
async def test_both_searches_mark_the_same_axes_for_the_same_part(
    settled_by: str, marked: list[str] | None
) -> None:
    """Discovery's answer (`found_blocks`) and the planner's own search
    (`pin_by_search`) mark the same axes on the same part."""
    answer = _answer(settled_by=settled_by)
    spec_id = answer["parts"][0]["dataset"]["id"]

    class _Searches:
        async def call_tool(self, **_: Any) -> ToolCallResult:
            return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: answer})

    read = await planner_source_reads.pin_by_search(
        cast(Any, _Searches()),
        Unpinned(
            requirement_id="r",
            step_id="s",
            requirement_key="k",
            part={},
            asked_roles=(),
            open_roles=(),
        ),
    )
    state: dict[str, Any] = {}
    assert read is not None
    assert read(state) is None
    searched = PIN_SOURCES_SLOT.read(state)[spec_id].block
    found = found_blocks(outcome_from_answer(answer))[spec_id]

    assert searched.get(PLANNER_AXES_BLOCK_KEY) == found.get(PLANNER_AXES_BLOCK_KEY) == marked
