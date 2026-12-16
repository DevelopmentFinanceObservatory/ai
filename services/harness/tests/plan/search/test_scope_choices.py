"""How the harness reads a search made in the planner's words: the axes it settled,
shared by the planner's own search and discovery's
(`harness.plan.search.alternatives.mark_searched_axes`), and the stated choices it dropped that
change what the part counts (`harness.plan.search.scope_choices.measure_changing_drops`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, cast

import pytest
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from harness.agents.planner.reads import source_reads as planner_source_reads
from harness.agents.planner.submit.alignment.pins import Unpinned
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.pipeline.translation.discovery.discover_source import found_blocks
from harness.plan.search.answer import outcome_from_answer
from harness.plan.search.scope_choices import (
    PLANNER_AXES_BLOCK_KEY,
    PartScope,
    StatedDrop,
    measure_changing_drops,
)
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
            ("provider", "provider:bilateral", "bilateral flows only"),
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
        pytest.param("asked", ["measure_basis", "provider"], id="settled-by-the-words"),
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


# dev Search's answer to "net ODA including imputed multilateral aid", G7 to Africa, in
# constant 2024 USD: provider:bilateral active, provider:inclusive unavailable
# (`constant_prices`), measure_basis:net stated and applied.
_CONSTANT_SCOPE = json.loads(
    (
        Path(__file__).parent.parent.parent
        / "fixtures"
        / "agents"
        / "g7_africa_constant_stated_drop.json"
    ).read_text()
)["envelope"]["parts"][0]["spec"]["resolved"]["scope_choices"]


def _stated(option_id: str) -> dict[str, Any]:
    return {
        "axis": option_id.partition(":")[0],
        "option_id": option_id,
        "provenance": "explicit",
        "origin": {"kind": "text", "text": "words", "start": 0, "end": 5},
    }


_CARRIED = {
    "axis": "provider",
    "option_id": "provider:inclusive",
    "provenance": "carried",
    "origin": {"kind": "choice", "choice_id": "spec_x:provider"},
}


@pytest.mark.parametrize(
    ("entry", "code", "cause", "drop"),
    [
        # The part has no choice on the axis: nothing to choose.
        pytest.param(
            _stated("sector:110"),
            "stated_choice_not_applied",
            "axis_absent",
            None,
            id="axis-absent",
        ),
        # The axis already holds the stated option.
        pytest.param(
            _stated("provider:bilateral"),
            "stated_choice_not_applied",
            "entry_on_axis",
            None,
            id="active-is-stated",
        ),
        pytest.param(
            _stated("provider:inclusive"),
            "stated_choice_not_applied",
            "provider_not_offered",
            StatedDrop(
                "provider",
                "provider:inclusive",
                "provider:bilateral",
                "provider_not_offered",
                "constant_prices",
                False,
            ),
            id="provider-not-offered",
        ),
        pytest.param(
            _stated("provider:contributions"),
            "stated_choice_not_applied",
            "contributions_counted",
            StatedDrop(
                "provider",
                "provider:contributions",
                "provider:bilateral",
                "contributions_counted",
                "destination_bilateral",
                False,
            ),
            id="contributions-counted",
        ),
        pytest.param(
            _stated("measure_basis:gross"),
            "stated_choice_not_applied",
            "not_served",
            StatedDrop(
                "measure_basis",
                "measure_basis:gross",
                "measure_basis:net",
                "not_served",
                None,
                True,
            ),
            id="not-served",
        ),
        pytest.param(
            _stated("measure_basis:grant_equivalent"),
            "stated_choice_not_applied",
            "entry_on_axis",
            StatedDrop(
                "measure_basis",
                "measure_basis:grant_equivalent",
                "measure_basis:net",
                "entry_on_axis",
                None,
                False,
            ),
            id="entry-on-axis",
        ),
        # The conversation's context, not the words searched.
        pytest.param(_CARRIED, "carried_choice_not_applied", "option_unknown", None, id="carried"),
    ],
)
def test_a_stated_drop_changes_the_measure_unless_it_changed_nothing(
    entry: dict[str, Any], code: str, cause: str, drop: StatedDrop | None
) -> None:
    raw = copy.deepcopy(_CONSTANT_SCOPE)
    raw["dropped_entries"] = [{"entry": entry, "code": code, "cause": cause}]

    assert measure_changing_drops(PartScope.from_search(raw)) == ((drop,) if drop else ())


@pytest.mark.parametrize(
    "derived",
    [
        None,
        {
            "axis": "provider",
            "kind": "option",
            "part": {"spec_id": "spec_part", "option_id": "provider:bilateral", "populations": {}},
            "whole": {
                "spec_id": "spec_whole",
                "option_id": "provider:inclusive",
                "populations": {},
            },
        },
    ],
    ids=["none", "a-whole"],
)
def test_a_stored_scope_record_holding_a_derived_whole_still_loads(
    derived: dict[str, Any] | None,
) -> None:
    """A stored reading's scope record keeps the `derived` key a resolve-route answer
    wrote, `null` or a whole; it loads, the key dropped, and dumps as the record does."""
    stored = {**PartScope.from_search(_CONSTANT_SCOPE).model_dump(mode="json"), "derived": derived}

    scope = PartScope.model_validate(stored)

    assert scope.model_dump(mode="json") == {k: v for k, v in stored.items() if k != "derived"}
