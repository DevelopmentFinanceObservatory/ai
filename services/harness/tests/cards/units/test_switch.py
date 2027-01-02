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
from harness.plan.search.answer import entry_block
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
    part = copy.deepcopy(_PART)
    part["alternatives"] = [*part["alternatives"], *alternatives]
    return part


def _block(part: Mapping[str, Any]) -> dict[str, Any]:
    return entry_block(part)


def _route_5_body(arguments: Mapping[str, Any]) -> dict[str, Any]:
    members = {"spec_id": "base", "scope_options": "options"}
    return {members.get(key, key): value for key, value in arguments.items()}


class _Search:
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
    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        refusal = {"code": "rate_coverage_gap", "action": "stop", "detail": _NO_RATE}
        part = {"index": 0, "status": "no_data", "refusal": refusal}
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: {"parts": [part]}})


def _refusing(code: str) -> _Search:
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
    """Route 7 answers 422 for a dataset whose unit has no rate, but an edit for a base year can
    still serve.
    """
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


# Route 7's item for euros: constant prices complete an unnamed base year to 2021, and the edit
# clears a facet the unit set leaves stale.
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
    """For a base year other than the one an unnamed one completes to, the edit is read from route 7
    then.
    """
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
    """Euros convert at 2015 to 2019 and at 2021, so 2020 is refused with both neighbours."""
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
