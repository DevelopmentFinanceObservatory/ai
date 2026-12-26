"""The ranking that cuts a select over the series cap
(`harness.cards.charts.binding.top_members`) and the members it compares
(`comparable_members`)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from dfo_frame_grammar.grammar import UnitRequest
from dfo_frame_grammar.rolling import RollingError
from harness.cards.charts.binding import (
    TopMembers,
    chart_draws,
    comparable_members,
    top_members,
    window_periods,
)
from harness.cards.charts.cuts import CardRecord, CutTitle, RankedMembers, Ranking, cut_title
from testkit.harness.chart_limits import LIMITS

from ...support.cards.chart_binding import (
    COVERAGES,
)

KENYA = {"financingRecipient": "country/KEN"}


def _provider_rows(
    values: dict[str, dict[str, float | None]], **extra: Any
) -> list[dict[str, Any]]:
    """Frame rows of aid to Kenya, one per provider and period."""
    return [
        {
            "stat_var": "dcid:aid",
            "financingProvider": provider,
            "financingRecipient": "country/KEN",
            "time_period": period,
            "value": value,
            "unit": "USDollar",
            "provenance": "crs",
            **extra,
        }
        for provider, by_period in values.items()
        for period, value in by_period.items()
    ]


# Ten providers. A and B are the largest in 2023, the one year at least half
# of them hold. C and D are the largest in 2024, and E is above D in 2025.
TEN_PROVIDERS: dict[str, dict[str, float | None]] = {
    "A": {"2023": 100.0, "2024": 1.0},
    "B": {"2023": 90.0, "2024": 2.0},
    "C": {"2023": 30.0, "2024": 80.0},
    "D": {"2023": 20.0, "2024": 70.0, "2025": 50.0},
    "E": {"2023": 10.0, "2025": 60.0},
    **{member: {"2023": float(value)} for value, member in enumerate("FGHIJ", start=1)},
}


def test_top_members_ranks_at_the_period_half_the_members_hold() -> None:
    """The members are ranked at the anchor of the ten, 2023, where the
    newest period any holds (2025) and the newest the two largest share
    (2024) each name other members."""
    top = top_members(
        rows=_provider_rows(TEN_PROVIDERS), select=KENYA, dimension="financingProvider", limit=2
    )

    assert top == TopMembers(
        members=["A", "B"],
        period="2023",
        holding=10,
        unvalued=[],
        other_kinds=0,
    )


@pytest.mark.parametrize(
    ("select", "cells"),
    [
        ({"financingProvider": ["A", "B", "C", "D"]}, None),
        (
            {},
            {
                **dict.fromkeys("ABCD", "party"),
                **dict.fromkeys(("T1", "T2", "T3", "T4", "T5", "T6"), "total"),
            },
        ),
    ],
    ids=["outside_the_select", "group_totals"],
)
def test_top_members_anchors_on_the_compared_members_alone(
    select: dict[str, Any], cells: dict[str, str] | None
) -> None:
    """One of the four compared members reports 2025, so they are ranked at
    2024. The frame's six other members all hold 2025: counted, seven of ten
    would hold it and the anchor would move there."""
    rows = _provider_rows(
        {
            "A": {"2024": 4.0, "2025": 9.0},
            "B": {"2024": 3.0},
            "C": {"2024": 2.0},
            "D": {"2023": 8.0},
            **{f"T{number}": {"2024": 50.0, "2025": 60.0} for number in range(1, 7)},
        }
    )

    top = top_members(rows=rows, select=select, dimension="financingProvider", limit=2, cells=cells)

    assert top is not None
    assert (top.members, top.period) == (["A", "B"], "2024")
    # D holds no 2024 value, so it is left out of the ranking and of the count of three.
    assert (top.holding, top.unvalued) == (3, ["D"])
    assert top.other_kinds == (0 if cells is None else 6)


_AMOUNTS = {"A": 0.0, "B": 9.0, "C": 4.0, "D": 6.0}
_CHANGES = {"A": 4.5, "B": -9.0, "C": 5.0, "D": -4.0}


@pytest.mark.parametrize(
    ("values", "asked", "members", "drawn", "words"),
    [
        pytest.param(_AMOUNTS, None, ["B", "D"], "descending", "2 largest of 4", id="amounts"),
        pytest.param(
            _AMOUNTS, "descending", ["B", "D"], "descending", "2 largest of 4", id="amounts-down"
        ),
        pytest.param(
            _AMOUNTS, "ascending", ["A", "C"], "ascending", "2 smallest of 4", id="amounts-up"
        ),
        pytest.param(
            _CHANGES,
            None,
            ["B", "C"],
            "descending",
            "2 largest, positive or negative, of 4",
            id="changes",
        ),
        pytest.param(
            {**_CHANGES, "B": -1.0},
            None,
            ["C", "A"],
            "descending",
            "2 largest of 4",
            id="small-falls-left-out",
        ),
        pytest.param(
            _CHANGES, "descending", ["C", "A"], "descending", "2 highest of 4", id="changes-down"
        ),
        pytest.param(
            _CHANGES, "ascending", ["B", "D"], "ascending", "2 lowest of 4", id="changes-up"
        ),
    ],
)
def test_a_cut_lists_draws_and_words_its_members_by_one_ranking(
    values: dict[str, float],
    asked: Any,
    members: list[str],
    drawn: str,
    words: str,
) -> None:
    """Changes of either sign rank by size unless the request names an order, and a
    title already stating this cut, or the one its card keeps, states this one in its
    place."""
    rows = _provider_rows({member: {"2025": value} for member, value in values.items()})

    top = top_members(
        rows=rows, select=KENYA, dimension="financingProvider", limit=2, direction=asked
    )

    assert top is not None
    assert (top.members, top.ranking.direction) == (members, drawn)
    stated = f"Aid ({words} in 2025)"
    assert cut_title("Aid", top.cut).text == cut_title(stated, top.cut).text == stated
    for ranking in (Ranking.LARGEST, Ranking.LARGEST_OF_EITHER_SIGN):
        held = CutTitle(subject="Aid", cut=replace(top.cut, ranking=ranking, period="2024"))
        assert cut_title(held.text, top.cut, held=held).text == stated


@pytest.mark.parametrize(
    ("asked", "ranked", "members", "words"),
    [
        pytest.param(None, None, ["B", "D"], "2 lowest of 4", id="by-the-values-drawn"),
        pytest.param(
            None, ("A", "D", "Z"), ["A", "D"], "2 of 4", id="by-the-values-another-version-holds"
        ),
        pytest.param("descending", ("Z",), ["C", "A"], "2 highest of 4", id="of-other-members"),
    ],
)
def test_a_cut_follows_a_plans_ranking(
    asked: Any, ranked: tuple[str, ...] | None, members: list[str], words: str
) -> None:
    """A member the ranking places comes before one it does not. A cut whose members are
    out of the order of the values drawn says another measure ranked them."""
    rows = _provider_rows({member: {"2025": value} for member, value in _CHANGES.items()})

    top = top_members(
        rows=rows,
        select=KENYA,
        dimension="financingProvider",
        limit=2,
        direction=asked,
        ranked=RankedMembers(column="provider", direction="ascending", members=ranked),
    )

    assert top is not None
    assert top.members == members
    other = "" if top.by_own_value else ", ranked by another measure"
    assert top.cut.words == f" ({words} in 2025{other})"
    assert top.by_own_value is (words != "2 of 4")


@pytest.mark.parametrize(
    ("title", "chosen", "by_own_value"),
    [
        pytest.param({"ranking": "largest"}, "descending", True, id="before-plans-ranked"),
        pytest.param({"ranking": "lowest", "by_own_value": False}, "unordered", False, id="ranked"),
        pytest.param({"ranking": "largest_of_either_sign"}, None, True, id="either-sign"),
    ],
)
def test_a_stored_card_record_loads_and_is_kept_as_stored(
    title: dict[str, Any], chosen: str | None, by_own_value: bool
) -> None:
    stored: dict[str, Any] = {
        "title": {
            "subject": "Aid",
            "clause": ", 2020 to 2024",
            "drawn": 24,
            "holding": 53,
            "period": "2024",
            **title,
        }
    }
    if chosen is not None:
        stored["chosen_order"] = chosen

    record = CardRecord.from_json(stored)

    assert record.title is not None
    assert record.title.cut.by_own_value is by_own_value
    assert record.chosen_order == chosen
    assert record.as_json() == stored


def test_top_members_counts_a_row_with_no_value_as_not_held() -> None:
    rows = _provider_rows({"A": {"2024": 1.0}, "B": {"2024": 2.0}, "C": {"2024": None}})

    top = top_members(rows=rows, select=KENYA, dimension="financingProvider", limit=5)

    assert top == TopMembers(
        members=["B", "A"],
        period="2024",
        holding=2,
        unvalued=["C"],
        other_kinds=0,
    )


@pytest.mark.parametrize(
    "values",
    [
        {"A": {"2022": 1.0}, "B": {"2023": 2.0}, "C": {"2024": 3.0}},
        {"A": {"2024": 1.0}, "B": {"2024-06": 2.0}},
        {"A": {"2015/2019": 1.0}, "B": {"2020/2024": 2.0}},
    ],
    ids=["no_period_half_hold", "mixed_grains", "two_spans"],
)
def test_top_members_raises_when_the_members_have_no_anchor(
    values: dict[str, dict[str, float | None]],
) -> None:
    with pytest.raises(RollingError):
        top_members(
            rows=_provider_rows(values), select=KENYA, dimension="financingProvider", limit=2
        )


@pytest.mark.parametrize("period", ["2020/2024", "2024", "2024-06"])
def test_top_members_ranks_at_the_one_period_the_members_hold(period: str) -> None:
    """Members holding one period between them, a span included, are ranked
    at it, the only period they hold."""
    rows = _provider_rows({"A": {period: 1.0}, "B": {period: 2.0}, "C": {period: 3.0}})

    top = top_members(rows=rows, select=KENYA, dimension="financingProvider", limit=2)

    assert top is not None
    assert (top.members, top.period, top.holding) == (["C", "B"], period, 3)


def test_top_members_ranks_no_row_without_a_member() -> None:
    """A row with no member names nothing a select could list."""
    rows = _provider_rows({"A": {"2024": 1.0}, "B": {"2024": 2.0}})
    rows[1]["financingProvider"] = None

    top = top_members(rows=rows, select=KENYA, dimension="financingProvider", limit=5)

    assert top is not None
    assert (top.members, top.holding) == (["A"], 1)


def test_top_members_matches_a_converted_unit_as_the_select_names_it() -> None:
    """A stored frame holds a converted unit as a `UnitRequest`. A select
    names it as the apis service's view does, `currency/prices/base_year`."""
    unit = UnitRequest(currency="USD", prices="constant", base_year=2023)
    rows = _provider_rows({"A": {"2024": 1.0}, "B": {"2024": 2.0}}, unit=unit)

    top = top_members(
        rows=rows, select={"unit": "USD/constant/2023"}, dimension="financingProvider", limit=1
    )

    assert top is not None
    assert (top.members, top.holding) == (["B"], 2)


@pytest.mark.parametrize(
    "other",
    [
        {"unit": "EUR"},
        {"unit": UnitRequest(currency="USD", prices="current")},
        {"provenance": "other"},
        {"measurementMethod": "imputed"},
        {"stat_var": "dcid:other"},
    ],
)
def test_top_members_ranks_nothing_across_unlike_values(other: dict[str, Any]) -> None:
    """Rows that differ on any other coordinate, a unit, a source, a method
    or a measure, are not one ranking, so nothing is picked, even when each
    provider appears under one of them only."""
    rows = _provider_rows({"A": {"2024": 1.0}, "B": {"2024": 2.0}})
    rows += _provider_rows({"C": {"2024": 3.0}}, **other)

    assert top_members(rows=rows, select=KENYA, dimension="financingProvider", limit=2) is None


def test_comparable_members_keeps_the_parties_of_a_flow_role() -> None:
    """A group total such as the G7, a residual and a party with no kind are
    left out of a ranking of donors. A private donor, of kind `party` with
    its class in a column of its own, ranks beside the others."""
    cells = {
        "DACOfficialDonors": "total",
        "GroupOfSeven": "total",
        "AfricaRegional": "residual",
        "Unknown": "untyped",
        "Germany": "party",
        "Japan": "party",
        "GatesFoundation": "party",
    }

    assert comparable_members(cells, dimension="financingProvider") == {
        "Germany",
        "Japan",
        "GatesFoundation",
    }


def test_comparable_members_keeps_the_places_at_the_level_most_share() -> None:
    """Among countries, a World Bank aggregate, a UN region, a continent and
    an untyped place are left out. Hong Kong, typed Country among others,
    stays."""
    cells = {
        "country/KEN": "Country",
        "country/NGA": "Country",
        "country/HKG": "AdministrativeArea1,Country",
        "wb/LMY": "ProvisionalNode",
        "undata-geo/G00201000": "UNGeoRegion",
        "africa": "Continent",
        "ida/total": "untyped",
    }

    assert comparable_members(cells, dimension="observationAbout") == {
        "country/KEN",
        "country/NGA",
        "country/HKG",
    }
    assert comparable_members({"wb/LMY": "ProvisionalNode"}, dimension="observationAbout") == set()


@pytest.mark.parametrize(("coverage", "periods"), COVERAGES)
def test_window_periods_counts_what_it_can_read_and_states_none_for_the_rest(
    coverage: list[str] | None, periods: int | None
) -> None:
    """A table's limit is an integer over any coverage, the platform judging the rows
    of one whose periods cannot be counted."""
    view = {"coverage": coverage}

    assert window_periods(None, view) == periods
    draws = chart_draws(type_="table", periods=window_periods(None, view), limits=LIMITS)
    most = LIMITS.series_per_component
    assert draws == (most if periods is None else min(most, LIMITS.table_rows // periods))


@pytest.mark.parametrize(
    ("window", "coverage", "periods"),
    [
        pytest.param({"start": "2010", "end": "2024"}, ["2015/2020", "2015/2020"], 1, id="span"),
        pytest.param(
            {"start": "2024-02-01", "end": "2024-02-31"},
            ["2024-01-01", "2024-03-31"],
            29,
            id="end-a-day-its-month-lacks",
        ),
        pytest.param(
            {"start": "2024-02-30", "end": "2024-03-02"},
            ["2024-01-01", "2024-03-31"],
            2,
            id="start-a-day-its-month-lacks",
        ),
    ],
)
def test_a_window_counts_its_periods_as_dfo_apis_counts_them(
    window: dict[str, str], coverage: list[str], periods: int
) -> None:
    """A span frame draws its one span over any window that covers it. A day the
    calendar lacks bounds a window as dfo-apis' `_day_grain_bounds` bounds it: an
    end takes its month's last day, and a start moves past it."""
    assert window_periods(window, {"coverage": coverage}) == periods
