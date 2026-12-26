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
from harness.plan.search.dataset_definition import (
    ENGINE_SENTENCES,
    held_currency_map,
    read_currency_offer,
)
from harness.wire.units import UnitChoice
from testkit.harness.data_mcp_definitions import (
    SearchStub,
    StubDataset,
    described_part,
    price_edit,
    problem,
    serving_apis,
)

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
    return spec_block_view(part)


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
        currencies={},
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
        currencies={},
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
        (
            {
                "code": "upstream_error",
                "retry_mode": "retry_after_delay",
                "upstream_code": "rate_limited",
                "retry_after_s": 7.0,
            },
            True,
        ),
    ],
    ids=["refused", "retry-after-delay", "rate-limited"],
)
async def test_a_search_refusal_is_a_value_not_a_raise(
    refusal: dict[str, object], retryable: bool
) -> None:
    result = await resubmit_unit(
        _Search(refusal=refusal),  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        currencies={},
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
        currencies={},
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
        currencies={},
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


_NO_RATE = (
    "There is no exchange rate for Saudi riyals in 2024. "
    "Constant prices in this currency work with base year 2023."
)


class _NoRateAnswer(_Search):
    """`_Search` answering the edit with a part dfo-apis refuses for a missing rate."""

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        refusal = {"code": "rate_coverage_gap", "action": "stop", "detail": _NO_RATE}
        part = {"index": 0, "status": "no_data", "refusal": refusal}
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: {"parts": [part]}})


def _refusing(code: str) -> _Search:
    """`_Search` refusing the edit under dfo-apis' `code`, its reason fenced as data-mcp
    relays one."""
    return _Search(
        refusal={
            "code": "upstream_error",
            "upstream_code": code,
            "fix": {"detail": f"«{_NO_RATE}»"},
        }
    )


@pytest.mark.parametrize(
    "code", ["recipe_not_declared", "facet_not_available", "facet_binding_unsupported"]
)
async def test_a_unit_refused_for_another_engine_reason_names_no_id_or_code(code: str) -> None:
    """dfo-apis' own words for these codes name provenances and facets by id. The reader is
    told the harness's sentence for the code, on a card and in a fetch."""
    detail = "no conversionRecipe declared on provenance 'dc/base/OECD' or its dataset"
    search = _Search(
        refusal={"code": "upstream_error", "upstream_code": code, "fix": {"detail": detail}}
    )

    card = await resubmit_unit(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        currencies={},
        reading=None,
        block=_block(_PART),
        unit=_CONSTANT,
        label="aid",
    )
    fetched = await resolve_series(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        currencies={},
        part=_DATASET,
        part_block=_block(_PART),
        unit=UnitChoice.model_validate(_CONSTANT),
        scope=None,
    )

    assert isinstance(card, UnitRefused)
    assert isinstance(fetched, Refused)
    assert fetched.reason == ENGINE_SENTENCES[code]
    assert card.reason.endswith(fetched.reason)


@pytest.mark.parametrize(
    ("search", "told"),
    [
        (_refusing("rate_coverage_gap"), True),
        (_NoRateAnswer(), True),
        (_refusing("requested_option_unavailable"), False),
        (_refusing("edit_changes_shape"), False),
    ],
    ids=["edit-refused", "part-refused", "option-refused", "another-refusal"],
)
async def test_a_unit_the_engine_refuses_is_refused_in_its_words(
    search: _Search, told: bool
) -> None:
    """The reader who asked for a unit without a rate is told what is missing and the base
    year that works, on a card and in a fetch. Any other refusal keeps the harness's words."""
    unit = UnitChoice.model_validate(_CONSTANT)

    card = await resubmit_unit(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        currencies={},
        reading=None,
        block=_block(_PART),
        unit=_CONSTANT,
        label="aid",
    )
    fetched = await resolve_series(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        currencies={},
        part=_DATASET,
        part_block=_block(_PART),
        unit=unit,
        scope=None,
    )

    assert isinstance(card, UnitRefused)
    assert isinstance(fetched, Refused)
    assert (card.retryable, fetched.retryable) == (False, False)
    assert [_NO_RATE in reason for reason in (card.reason, fetched.reason)] == [told, told]
    assert "_" not in card.reason
    assert ("_" in fetched.reason) is not told
    assert "«" not in card.reason


async def test_a_dataset_route_7_refuses_still_moves_to_another_unit() -> None:
    """Route 7 answers 422 for a dataset whose own unit has no rate. Its currencies are left
    out, and a base year asked for is posted as an edit, which can serve where the dataset
    itself cannot."""
    search = _Search()
    unit = {"currency": "EUR", "prices": "constant", "base_year": 2016}
    apis = SearchStub(
        refuse={_DATASET: problem(422, "rate_coverage_gap", "stop", _NO_RATE)},
        malformed={_DATASET: "the copied contract lists no 422 on route 7"},
    )

    async with serving_apis(apis):
        offered = await read_currency_offer(_DATASET)
        result = await resubmit_unit(
            search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
            currencies=held_currency_map({_DATASET: [_HELD_EUROS]}),
            reading=None,
            block=_block(_PART),
            unit=unit,
            label="aid",
        )

    assert offered is None
    assert apis.options == [(_DATASET, "currency"), (_DATASET, "base_year")]
    assert search.posted == [{"spec_id": _DATASET, "set": {"unit": unit}}]
    assert isinstance(result, UnitResubmitted)


async def test_a_series_search_does_not_reach_is_refused_to_be_asked_again() -> None:
    result = await resolve_series(
        _Search(refusal={"code": "upstream_error", "retry_mode": "retry_after_delay"}),  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        currencies={},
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

    assert unit_edit(current, {"currency": "USD", "prices": "current"}, currencies={}) == edit


# Route 7's `axis=currency` item for euros of `_DATASET`, as the conversation holds it: each
# price basis with the ready edit stating it, constant prices completing an unnamed base
# year to 2021 and an edit route 5 builds, clearing a facet the unit set leaves stale.
_HELD_EUROS_CONSTANT = {
    "base": _DATASET,
    "set": {"unit": {"currency": "EUR", "prices": "constant", "base_year": 2021}},
    "clear": ["facets.measurement_method"],
}
_HELD_EUROS_CURRENT = {"base": _DATASET, "set": {"unit": _EUROS}, "clear": ["facets.unit"]}
_HELD_EUROS = {
    "id": "EUR",
    "label": "euros",
    "current": {"coverage": {"from": 2010, "to": 2022}},
    "constant": {
        "coverage": {"from": 2010, "to": 2022},
        "base_years": [{"from": 2015, "to": 2023}],
        "base_year": 2021,
    },
    "edits": [
        price_edit("current", _HELD_EUROS_CURRENT),
        price_edit("constant", _HELD_EUROS_CONSTANT),
    ],
}


@pytest.mark.parametrize(
    ("unit", "posted", "listed"),
    [
        (_EUROS, _HELD_EUROS_CURRENT, []),
        ({"currency": "EUR", "prices": "constant", "base_year": 2021}, _HELD_EUROS_CONSTANT, []),
        (
            {"currency": "EUR", "prices": "constant", "base_year": 2016},
            {
                "base": _DATASET,
                "set": {"unit": {"currency": "EUR", "prices": "constant", "base_year": 2016}},
            },
            [(_DATASET, "base_year")],
        ),
    ],
    ids=["current", "default-base-year", "other-base-year"],
)
async def test_a_held_currency_posts_the_edit_route_7_states_for_the_unit(
    unit: dict[str, Any], posted: dict[str, Any], listed: list[tuple[str, str]]
) -> None:
    """A pick in a currency the conversation holds for the part's dataset posts route 7's
    ready edit verbatim:
    the held one at current prices and at the base year an unnamed one completes to, and
    at any other base year the one route 7 lists among that currency's base years, read
    then, with the card's facets set beside it."""
    search = _Search()
    apis = SearchStub(
        (
            StubDataset(
                part=described_part(_DATASET, "aid"), definition={}, currencies=(_HELD_EUROS,)
            ),
        )
    )
    block = _block(_offering(*_UNIT_ALTERNATIVES))
    held = held_currency_map({_DATASET: [_HELD_EUROS]})

    async with serving_apis(apis):
        result = await resubmit_unit(
            search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
            currencies=held,
            reading=None,
            block=block,
            unit=unit,
            label="aid",
            facets={"provenance": "p"},
        )

    assert isinstance(result, UnitResubmitted)
    expected = {**posted, "set": {**posted["set"], "facets": {"provenance": "p"}}}
    assert [_route_5_body(body) for body in search.posted] == [expected]
    assert apis.options == listed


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


async def test_a_base_year_in_a_gap_of_the_held_currency_posts_no_edit() -> None:
    """Euros convert at 2015 to 2019 and at 2021, so 2020 is refused with both neighbours,
    and neither route 5 nor route 7 is asked."""
    search = _Search()
    constant = {
        **_HELD_EUROS["constant"],
        "base_years": [{"from": 2015, "to": 2019}, {"from": 2021, "to": 2021}],
    }
    apis = SearchStub()

    async with serving_apis(apis):
        result = await resubmit_unit(
            search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
            currencies=held_currency_map({_DATASET: [{**_HELD_EUROS, "constant": constant}]}),
            reading=None,
            block=_block(_offering(*_UNIT_ALTERNATIVES)),
            unit={"currency": "EUR", "prices": "constant", "base_year": 2020},
            label="aid",
        )

    assert isinstance(result, UnitRefused)
    assert "2019 and 2021" in result.reason
    assert (search.posted, apis.options) == ([], [])
