"""Tests for `harness.cards.units.switch` and `harness.cards.units.series`: a part read in
another unit, and over other places, through a route 5 edit Search describes."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from harness.cards.units.series import Refused, Served, resolve_series, unit_edit
from harness.cards.units.switch import UnitRefused, UnitResubmitted, resubmit_unit, scope_years
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult
from harness.plan.search.answer import spec_block_view
from harness.wire.units import UnitChoice

# A recorded route 4 answer (`answer-definite-fetch`): one definite CRS part.
_ANSWER = json.loads(
    (
        Path(__file__).parents[2]
        / "fixtures"
        / "answers_v2"
        / "answer-definite-fetch.exchanges_0_response_json.json"
    ).read_text()
)
_PART: dict[str, Any] = _ANSWER["parts"][0]
_DATASET = _PART["dataset"]["id"]
_STORED = "spec_" + "a" * 32
_CONSTANT = {"currency": "USD", "prices": "constant", "base_year": 2023}
_EUROS = {"currency": "EUR", "prices": "current"}
# The unit alternative dfo-apis lists for a constant reading beside the part
# (`dfo_apis.v2.answer.projection._alternatives`): its label and the ready edit
# between the two definitions.
_CONSTANT_EDIT = {
    "base": _DATASET,
    "set": {"unit": _CONSTANT},
    "clear": ["facets.measurement_method"],
}
_UNIT_ALTERNATIVES = [
    {"relation": "scope", "axis": "unit", "label": "Current US dollars", "active": True},
    {
        "relation": "scope",
        "axis": "unit",
        "label": "Constant 2023 US dollars",
        "active": False,
        "available": True,
        "edit": _CONSTANT_EDIT,
    },
]


def _offering(*alternatives: Mapping[str, Any]) -> dict[str, Any]:
    """The recorded part, listing `alternatives` beside its own."""
    part = copy.deepcopy(_PART)
    part["alternatives"] = [*part["alternatives"], *alternatives]
    return part


def _block(part: Mapping[str, Any]) -> dict[str, Any]:
    return spec_block_view(part, part=part)


def _route_5_body(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """The route 5 body data-mcp posts for `resolve_definition` `arguments`."""
    members = {"spec_id": "base", "scope_options": "options"}
    return {members.get(key, key): value for key, value in arguments.items()}


class _Search:
    """data-mcp's `resolve_definition`: each call is recorded, and it answers the
    recorded part describing `_STORED`, or refuses."""

    def __init__(self, *, refusal: dict[str, object] | None = None) -> None:
        self.refusal = refusal
        self.posted: list[dict[str, Any]] = []

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        del on_progress
        assert op == "resolve_definition"
        self.posted.append(dict(arguments))
        if self.refusal is not None:
            return ToolCallResult(is_error=True, structured_content=self.refusal, text="refused")
        part = copy.deepcopy(_PART)
        part["dataset"] = {"id": _STORED, "href": f"/v2/datasets/{_STORED}"}
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: {"parts": [part]}})


async def test_a_unit_the_part_offers_posts_its_ready_edit_as_it_is() -> None:
    search = _Search()

    result = await resubmit_unit(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        reading=None,
        block=_block(_offering(*_UNIT_ALTERNATIVES)),
        unit=_CONSTANT,
        label="aid",
    )

    assert search.posted == [
        {
            "spec_id": _DATASET,
            "set": {"unit": _CONSTANT},
            "clear": ["facets.measurement_method"],
        }
    ]
    assert isinstance(result, UnitResubmitted)
    assert result.spec_id == _STORED
    assert result.spec["spec_id"] == _STORED


async def test_a_unit_no_alternative_offers_sets_the_unit_and_the_cards_facets() -> None:
    search = _Search()

    result = await resubmit_unit(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        reading=None,
        block=_block(_offering(*_UNIT_ALTERNATIVES)),
        unit=_EUROS,
        label="aid",
        facets={"provenance": "provenance/OECDCreditorReportingSystem", "unit": "USDollar"},
    )

    assert search.posted == [
        {
            "spec_id": _DATASET,
            "set": {
                "unit": _EUROS,
                "facets": {"provenance": "provenance/OECDCreditorReportingSystem"},
            },
        }
    ]
    assert isinstance(result, UnitResubmitted)


@pytest.mark.parametrize(
    ("refusal", "retryable"),
    [
        ({"code": "upstream_error", "upstream_code": "edit_changes_shape"}, False),
        ({"code": "upstream_error", "retry_mode": "retry_after_delay"}, True),
    ],
)
async def test_a_search_refusal_is_a_value_not_a_raise(
    refusal: dict[str, object], retryable: bool
) -> None:
    result = await resubmit_unit(
        _Search(refusal=refusal),  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        reading=None,
        block=_block(_PART),
        unit=_EUROS,
        label="aid",
    )

    assert isinstance(result, UnitRefused)
    assert result.retryable is retryable


@pytest.mark.parametrize(
    "unit",
    [
        {"currency": "EUR", "prices": "constant"},
        {"currency": "eur", "prices": "current"},
    ],
)
async def test_a_unit_outside_the_definition_form_is_refused_before_search_is_asked(
    unit: dict[str, Any],
) -> None:
    search = _Search()

    result = await resubmit_unit(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        reading=None,
        block=_block(_PART),
        unit=unit,
        label="aid",
    )

    assert isinstance(result, UnitRefused)
    assert search.posted == []


async def test_a_series_is_the_dataset_its_unit_edit_stores() -> None:
    search = _Search()

    result = await resolve_series(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        part=_DATASET,
        part_block=_block(_offering(*_UNIT_ALTERNATIVES)),
        unit=UnitChoice.model_validate(_CONSTANT),
        scope={"window": {"start": "2020", "end": "2022"}, "facets": {"provenance": {"ref": "p"}}},
    )

    assert search.posted == [
        {
            "spec_id": _DATASET,
            "set": {"unit": _CONSTANT, "facets": {"provenance": "p"}},
            "clear": ["facets.measurement_method"],
        }
    ]
    assert isinstance(result, Served)
    assert result.spec_id == _STORED
    assert result.edit == _route_5_body(search.posted[0])
    assert result.scope == {"window": {"start": "2020", "end": "2022"}}
    assert result.link["facets"] == {"provenance": {"ref": "p"}}


async def test_a_sibling_series_is_that_reading_with_the_scopes_facets_set() -> None:
    search = _Search()
    sibling = "spec_" + "b" * 32

    result = await resolve_series(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        part=_DATASET,
        part_block=_block(_PART),
        unit=UnitChoice.model_validate(_CONSTANT),
        scope={"facets": {"provenance": "p"}},
        sibling=sibling,
    )

    assert search.posted == [{"spec_id": sibling, "set": {"facets": {"provenance": "p"}}}]
    assert isinstance(result, Served)
    assert result.edit == _route_5_body(search.posted[0])
    assert result.link["sibling"] == sibling


async def test_a_series_search_does_not_reach_is_refused_to_be_asked_again() -> None:
    result = await resolve_series(
        _Search(refusal={"code": "upstream_error", "retry_mode": "retry_after_delay"}),  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        part=_DATASET,
        part_block=_block(_PART),
        unit=UnitChoice.model_validate(_EUROS),
        scope=None,
    )

    assert isinstance(result, Refused)
    assert result.retryable is True


def test_a_unit_alternative_naming_its_unit_by_ref_is_the_offered_edit() -> None:
    edit = {"base": _DATASET, "set": {"facets": {"unit": "USDollar"}}}
    current = _block(
        _offering({"relation": "scope", "axis": "unit", "label": "US dollars", "edit": edit})
    )

    assert unit_edit(current, {"currency": "USD", "prices": "current"}) == edit


async def test_the_years_over_other_places_are_read_from_the_edit_setting_them() -> None:
    search = _Search()

    years = await scope_years(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        base=_DATASET,
        roles={"recipient": ["country/KEN"]},
    )

    assert search.posted == [
        {"spec_id": _DATASET, "set": {"roles": {"recipient": ["country/KEN"]}}}
    ]
    coverage = _PART["coverage"]
    assert years == (coverage["from"], coverage["to"], ())


async def test_the_years_search_refuses_are_none() -> None:
    years = await scope_years(
        _Search(refusal={"code": "upstream_error"}),  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        base=_DATASET,
        roles={"recipient": ["country/KEN"]},
    )

    assert years is None
