"""`common.reading.figures`: unit readings, and the printing and derivation layers."""

from __future__ import annotations

import logging
import math
import random
import re
from collections.abc import Iterator
from decimal import Context, Decimal

import pytest
from common.reading.figures import (
    MAX_WIDENING,
    NO_VALUE,
    Printed,
    SeriesPoint,
    UnitReading,
    adds_up,
    annual_rate,
    change_operands,
    difference,
    printed,
    printed_operands,
    relative_change,
    series_summary,
    share,
    total,
    unit_reading,
)
from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitRequest

USD = unit_reading("CurrencyUSD")
KES = unit_reading("CurrencyKES")
PERCENT = unit_reading("Percent")
COUNT = unit_reading("Count_Person", label="people")
COUNTED = UnitReading(kind="count", label="people")
RATE = UnitReading(kind="rate", label="")
FRACTION = unit_reading("RelativeChange")


def _figure(value: float, *, unit: UnitReading, signed: bool = False) -> str:
    shown = printed(value, unit=unit)
    return shown.signed if signed else shown.text


def _figures(values: list[float], *, unit: UnitReading) -> tuple[str, ...]:
    return tuple(printed(value, unit=unit).text for value in values)


@pytest.mark.parametrize(
    ("unit", "kind", "label", "symbol", "scale"),
    [
        ("CurrencyUSD", "money", "US dollars", "US$", 1.0),
        ("USDollar", "money", "US dollars", "US$", 1.0),
        ("dcid:CurrencyEUR", "money", "euros", "€", 1.0),
        ("CurrencyKES", "money", "KES", None, 1.0),
        ("ChainedUSDollarBaseYr2017", "money", "constant 2017 prices, US dollars", "US$", 1.0),
        ("SDG_CU_USD_M", "money", "current prices, US dollars", "US$", 1e6),
        ("SDG_CON_1999_EUR_B", "money", "constant 1999 prices, euros", "€", 1e9),
        ("SDG_CON_GBP", "money", "constant prices, pounds sterling", "£", 1.0),
        ("ConstantJPY_2015", "money", "constant 2015 prices, JPY", None, 1.0),
        ("Percent", "percent", "per cent", None, 1.0),
        ("SDG_PERCENT", "percent", "per cent", None, 1.0),
        ("RelativeChange", "relative_change", "relative change", None, 1.0),
        ("Per100000Persons", "rate", "people per 100,000", None, 1.0),
        ("undata/UNIT_MEASURE-COUNT_CASES", "count", "count", None, 1.0),
        ("not/a_known_unit", "other", "not/a_known_unit", None, 1.0),
    ],
)
def test_unit_reading_of_a_ref(
    unit: str, kind: str, label: str, symbol: str | None, scale: float
) -> None:
    reading = unit_reading(unit)

    assert (reading.kind, reading.label, reading.symbol, reading.scale) == (
        kind,
        label,
        symbol,
        scale,
    )


def test_unit_reading_of_other_units() -> None:
    request = UnitRequest(
        currency="EUR", prices="constant", base_year=2020, deflation_basis="donor"
    )
    composed = ComposedUnit(
        numerator=UnitRequest(currency="USD", prices="current"),
        denominator=StatVarPart(stat_var="dcid:Count_Person"),
    )
    structured = {"currency": "USD", "magnitude": "millions", "prices": "current"}

    assert unit_reading(None).kind == "none"
    assert unit_reading(None, label="ratio").label == "ratio"
    assert unit_reading("not/a_known_unit", label="Index").label == "Index"
    assert unit_reading(request).label == "constant 2020 prices, euros, donor prices"
    assert unit_reading(composed).label == "current prices, US dollars per Count_Person"
    assert (unit_reading(structured).symbol, unit_reading(structured).scale) == ("US$", 1e6)


@pytest.mark.parametrize(
    ("magnitude", "stored", "expected"),
    [
        ("units", 2.5, "US$2.50"),
        ("thousands", 2.5, "US$2,500"),
        ("millions", 2.5, "US$2.50 million"),
        ("billions", 2.5, "US$2.50 billion"),
        ("trillions", 2.5, "US$2.50 trillion"),
        ("Millions", 2.5, "US$2.50 million"),
        ("", 2.5, "US$2.50"),
        (None, 2.5, "US$2.50"),
    ],
)
def test_structured_magnitudes_scale_to_base_units(
    magnitude: str, stored: float, expected: str
) -> None:
    unit = unit_reading({"currency": "USD", "magnitude": magnitude, "prices": "current"})

    assert printed(stored, unit=unit).text == expected


@pytest.mark.parametrize("magnitude", [["millions"], {"a": 1}, 7])
def test_a_non_text_magnitude_keeps_the_unit_words_without_raising(magnitude: object) -> None:
    reading = unit_reading({"currency": "USD", "magnitude": magnitude})

    assert reading.kind == "other"
    assert reading.label.startswith("USD ")


def test_unknown_magnitude_keeps_its_words() -> None:
    reading = unit_reading({"currency": "USD", "magnitude": "quadrillions"})

    assert reading.kind == "other"
    assert reading.label == "USD quadrillions"


@pytest.mark.parametrize(
    ("value", "unit", "expected"),
    [
        (845510430, USD, "US$845.5 million"),
        (0, USD, "US$0"),
        (-0.0, USD, "US$0"),
        (7e-15, USD, "US$0"),
        (0.0024, USD, "US$0.00240"),
        (5.714, USD, "US$5.71"),
        (845, USD, "US$845"),
        (84.52, USD, "US$84.5"),
        (12345.6, USD, "US$12,346"),
        (845510430.0, USD, "US$845.5 million"),
        (1.234e9, USD, "US$1.23 billion"),
        (2.5e13, USD, "US$25.0 trillion"),
        (1.5e15, USD, "US$1,500.0 trillion"),
        (-12.3e6, USD, "-US$12.3 million"),
        (999_999.6, USD, "US$1.00 million"),
        (999.96e6, USD, "US$1.00 billion"),
        (1e6, USD, "US$1.00 million"),
        (845510430, KES, "845.5 million KES"),
        (845, KES, "845 KES"),
        (4.97, PERCENT, "4.97%"),
        (1234.5, PERCENT, "1,230%"),
        (99.96, PERCENT, "100%"),
        (0.0412, unit_reading("RelativeChange"), "4.12%"),
        (12.34, unit_reading("Per1000LiveBirths"), "12.3"),
        (845.51, unit_reading("SDG_CU_USD_M"), "US$845.5 million"),
        (2_345, unit_reading("SDG_CU_USD_M"), "US$2.35 billion"),
        (1_234_567, COUNT, "1.23 million"),
    ],
)
def test_figure(value: float, unit: UnitReading, expected: str) -> None:
    assert _figure(value, unit=unit) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(5.714, "+US$5.71"), (-5.714, "-US$5.71"), (0, "US$0"), (4e-12, "US$0")],
)
def test_signed_figure_signs_only_a_non_zero_figure(value: float, expected: str) -> None:
    assert _figure(value, unit=USD, signed=True) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.5, "50.0%"), (0.0412, "4.12%"), (0.00005, "0.00500%"), (2.5, "250%")],
)
def test_a_fraction_prints_as_per_cent(value: float, expected: str) -> None:
    assert _figure(value, unit=FRACTION) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (78_000_000, "US$78.0 million"),
        (78_040_000, "US$78.0 million"),
        (4.1, "US$4.10"),
        (1_200_000_000, "US$1.20 billion"),
        (40, "US$40.0"),
        (50.0, "US$50.0"),
    ],
)
def test_figure_keeps_zeros_inside_three_significant_figures(value: float, expected: str) -> None:
    assert _figure(value, unit=USD) == expected


def test_the_percent_is_computed_from_the_printed_endpoints() -> None:
    """The per cent is the printed change over the printed first, so it may differ
    from the exact change by a unit in its last place: +77.9% where it is 77.97%."""
    start, end = printed_operands(
        [1091.5187310119, 1942.5880275619], unit=USD, toward="difference"
    ).operands
    change = difference(start, end)

    assert (start.text, end.text) == ("US$1,092", "US$1,943")
    assert (change.signed, relative_change(start, end).signed) == ("+US$851", "+77.9%")
    assert _figure(1942.5880275619 / 1091.5187310119 - 1, unit=FRACTION) == "78.0%"
    assert (start.amount, end.amount, change.amount) == (Decimal(1092), Decimal(1943), Decimal(851))


@pytest.mark.parametrize(
    ("values", "years", "rate"),
    [
        # France's biodiversity ODA, 2005 to 2024: 18.017 times over 19 years.
        ((7158839.0, 129001756.0), 19, "+16.4%"),
        ((1092.0, 1943.0), 13, "+4.53%"),
        ((200.0, 100.0), 2, "-29.3%"),
        ((100.0, 131.6), 1, "+31.6%"),
        ((0.0, 5.0), 3, NO_VALUE),
        ((-5.0, -2.0), 3, NO_VALUE),
        ((100.0, 131.6), 0, NO_VALUE),
    ],
)
def test_the_rate_a_year_compounds_the_printed_first_into_the_printed_latest(
    values: tuple[float, float], years: int, rate: str
) -> None:
    start, end = printed_operands(list(values), unit=USD, toward="difference").operands

    assert annual_rate(start, end, years=years).signed == rate


def test_half_rounds_away_from_zero() -> None:
    assert _figure(0.125, unit=PERCENT) == "0.125%"
    assert _figure(2.675, unit=PERCENT) == "2.68%"
    assert _figure(-2.675, unit=PERCENT) == "-2.68%"


def test_near_ties_print_alike_and_a_value_prints_one_way() -> None:
    """A list adds no decimals to tell values apart: a value reads as it does alone."""
    texts = _figures([845_510_430, 845_510_431, 1_000_000], unit=USD)

    assert texts == ("US$845.5 million", "US$845.5 million", "US$1.00 million")
    assert texts[0] == _figure(845_510_430, unit=USD)


def test_a_share_is_computed_from_the_printed_figures() -> None:
    """1.00 of 3.00 is 33.3%, where the exact values give 33.5%."""
    part, whole = printed(1_004_000, unit=USD), printed(3_000_000, unit=USD)

    assert (part.text, whole.text) == ("US$1.00 million", "US$3.00 million")
    assert share(part, whole).text == "33.3%"
    assert _figure(1_004_000 / 3_000_000, unit=FRACTION) == "33.5%"
    assert share(part, printed(0, unit=USD)).text == NO_VALUE


@pytest.mark.parametrize(
    ("part", "whole", "expected"),
    [
        pytest.param(18_007.0, 18_008.0, "99.99%", id="widens-a-digit-below-100"),
        pytest.param(-18_007.0, 18_008.0, "-99.99%", id="either-sign"),
        pytest.param(999_999.0, 1_000_000.0, "99.9999%", id="widens-several-digits"),
        pytest.param(18_008.0, 18_008.0, "100%", id="the-whole-reads-100"),
        pytest.param(18_009.0, 18_008.0, "100%", id="past-the-whole-rounds-as-ever"),
        pytest.param(971_470.113908, 971_470.114282, NO_VALUE, id="no-value-past-the-cap"),
    ],
)
def test_a_share_below_100_never_reads_100(part: float, whole: float, expected: str) -> None:
    """A share of printed figures below 100% that rounds to 100% widens a digit at a
    time until it reads below it, by at most `_MAX_WIDENING` digits, and reads no value
    past them."""
    printed_part, printed_whole = printed_operands(
        [part, whole], unit=COUNTED, toward="difference"
    ).operands
    assert (printed_part.amount, printed_whole.amount) == (
        Decimal(repr(part)),
        Decimal(repr(whole)),
    )

    assert share(printed_part, printed_whole).text == expected


def test_figures_of_different_precision_give_a_figure_rounded_once() -> None:
    """US$3.52 million less US$681,693 is US$2,838,307; the larger figure is good only
    to US$10,000, so the change reads to three figures."""
    change = difference(printed(681_693, unit=USD), printed(3.52e6, unit=USD))

    assert change.signed == "+US$2.84 million"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_a_non_finite_value_prints_as_no_value_beside_the_others(value: float) -> None:
    assert _figures([1.5, value], unit=USD) == ("US$1.50", "no value")


def test_a_series_with_a_non_finite_endpoint_states_no_change() -> None:
    line = series_summary(
        label="Kenya",
        first=SeriesPoint("2015", float("nan")),
        latest=SeriesPoint("2022", 4.86),
        lowest=SeriesPoint("2022", 4.86),
        highest=SeriesPoint("2022", 4.86),
        unit=PERCENT,
    )

    assert line == (
        "Kenya: first no value (2015), latest 4.86% (2022), lowest 4.86% (2022), "
        "highest 4.86% (2022)"
    )


def test_an_int_past_float_range_prints() -> None:
    assert _figure(10**400, unit=unit_reading(None)).endswith("trillion")


@pytest.mark.parametrize(
    ("values", "unit"),
    [
        ([9.996, 10.004], PERCENT),
        ([99.95, 100.04], unit_reading(None)),
        ([0.9996, 1.0004], USD),
    ],
    ids=["per-cent-across-ten", "number-across-a-hundred", "money-across-one"],
)
def test_values_that_round_to_one_number_print_one_spelling(
    values: list[float], unit: UnitReading
) -> None:
    """Two values either side of a power of ten that round to it print alike, not as two
    spellings of one number ("10.00%" and "10.0%")."""
    texts = _figures(values, unit=unit)

    assert len(set(texts)) == 1, texts


def test_a_zero_takes_no_scale_word() -> None:
    assert printed_operands([0, 5e8], unit=USD, toward="difference").operands[0].text == "US$0"


def test_kenya_change_agrees_with_its_endpoints() -> None:
    start, end = printed_operands(
        [845_510_430, 816_432_677], unit=USD, toward="difference"
    ).operands

    assert (start.text, end.text) == ("US$845.5 million", "US$816.4 million")
    assert difference(start, end).signed == "-US$29.1 million"
    assert relative_change(start, end).signed == "-3.44%"
    assert _figure(845_510_430, unit=USD) == "US$845.5 million"


def test_change_widens_when_the_difference_loses_figures() -> None:
    start, end = printed_operands([5.0634, 4.8521], unit=COUNTED, toward="difference").operands

    assert (start.text, end.text, difference(start, end).signed) == ("5.063", "4.852", "-0.211")
    assert relative_change(start, end).signed == "-4.17%"


@pytest.mark.parametrize(
    ("first", "latest", "widening", "expected"),
    [
        pytest.param(
            13_810_980,
            13_697_530,
            0,
            ("US$13.811 million", "US$13.698 million", "-US$113,000"),
            id="three-figure-gap",
        ),
        pytest.param(
            5_003_410,
            5_000_000,
            0,
            ("US$5.00341 million", "US$5.00000 million", "-US$3,410"),
            id="near-equal-sides",
        ),
        pytest.param(
            412_000_000,
            300_000_000,
            0,
            ("US$412.0 million", "US$300.0 million", "-US$112.0 million"),
            id="whole-gap",
        ),
        pytest.param(
            1_000_000_000,
            1_000_000_015,
            0,
            ("US$1.00 billion", "US$1.00 billion", "US$0"),
            id="sides-alike-past-the-widening-cap-differ-by-zero",
        ),
        pytest.param(
            1_000_000_000,
            1_000_000_015,
            6,
            ("US$1.00000000 billion", "US$1.00000002 billion", "+US$20"),
            id="sides-widened-by-the-caller",
        ),
        pytest.param(
            5_000_000_000,
            5_000_000_400,
            6,
            ("US$5.0000000 billion", "US$5.0000004 billion", "+US$400"),
            id="caller-widening-stops-where-the-sides-print-exactly",
        ),
    ],
)
def test_a_change_widens_its_sides_for_its_third_figure(
    first: float, latest: float, widening: int, expected: tuple[str, str, str]
) -> None:
    """The sides widen until the change shows three figures, by at most six digits,
    or by the `widening` the caller asks for, and the change reads at its own scale
    word."""
    start, end = printed_operands(
        [first, latest], unit=USD, toward="difference", widening=widening
    ).operands

    assert (start.text, end.text, difference(start, end).signed) == expected


@pytest.mark.parametrize(
    ("first", "latest", "unit", "expected"),
    [
        pytest.param(10, 15, unit_reading("CurrencyEUR"), ("€10.0", "€15.0", "+€5.0"), id="euros"),
        pytest.param(
            5, 6, PERCENT, ("5.00%", "6.00%", "+1.00 percentage points"), id="per-cent-in-points"
        ),
        pytest.param(
            0.1,
            0.4,
            unit_reading("RelativeChange"),
            ("10.0%", "40.0%", "+30.0 percentage points"),
            id="fraction-in-points",
        ),
    ],
)
def test_change_prints_at_the_decimals_its_endpoints_show(
    first: float, latest: float, unit: UnitReading, expected: tuple[str, str, str]
) -> None:
    """A per cent and a fraction read their change in percentage points."""
    start, end = printed_operands([first, latest], unit=unit, toward="difference").operands

    assert (start.text, end.text, difference(start, end).signed) == expected


def test_change_from_zero_states_no_percent() -> None:
    start, end = printed_operands([0, 125_000], unit=COUNT, toward="difference").operands

    assert (start.text, end.text) == ("0", "125,000")
    assert difference(start, end).signed == "+125,000"
    assert relative_change(start, end).text == NO_VALUE


def test_unchanged_endpoints() -> None:
    start, end = printed_operands([7.5, 7.5], unit=COUNTED, toward="difference").operands

    assert (difference(start, end).signed, relative_change(start, end).signed) == ("0", "0%")


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        pytest.param(
            (1_004_000, 1_004_000),
            (("US$1.00 million", "US$1.00 million"), "US$2.00 million"),
            id="the-total-of-the-printed-parts",
        ),
        pytest.param(
            (5_000_000, 5_000_001),
            (("US$5.00 million", "US$5.00 million"), "US$10.00 million"),
            id="near-equal-parts-stay-short",
        ),
        pytest.param(
            (1_235_000, 2_346_000),
            (("US$1.24 million", "US$2.35 million"), "US$3.59 million"),
            id="three-figures-each",
        ),
        pytest.param(
            (5_000_123, -4_990_000),
            (("US$5.0001 million", "-US$4.9900 million"), "US$10,100"),
            id="nearly-cancelling-parts-widen-for-the-total",
        ),
        pytest.param(
            (5_000_001, -5_000_000),
            (("US$5.000001 million", "-US$5.000000 million"), "US$1"),
            id="a-total-takes-its-own-scale-word",
        ),
        pytest.param(
            (600_000_000, 600_000_000),
            (("US$600.0 million", "US$600.0 million"), "US$1.2000 billion"),
            id="a-total-past-the-parts-scale-word-keeps-their-digits",
        ),
        pytest.param(
            (2_130_000, 1_200_000_000),
            (("US$2.13 million", "US$1.20 billion"), "US$1.20 billion"),
            id="parts-at-their-own-scale-words",
        ),
        pytest.param(
            (0, 3_400_000),
            (("US$0", "US$3.40 million"), "US$3.40 million"),
            id="a-zero-part",
        ),
        pytest.param(
            (float("nan"), 1_000_000),
            (("no value", "US$1.00 million"), "no value"),
            id="a-part-with-no-value",
        ),
    ],
)
def test_total_of_printed_parts(
    parts: tuple[float, ...], expected: tuple[tuple[str, ...], str]
) -> None:
    shown = printed_operands(parts, unit=USD, toward="sum").operands

    assert (tuple(part.text for part in shown), total(shown).text) == expected


@pytest.mark.parametrize("name", ["money", "per-cent"])
def test_a_change_beside_its_endpoints_rounds_to_the_exact_change(name: str) -> None:
    """Over random endpoints a tenth to ten times apart, a change rounds to the text the
    exact change prints as alone, which is what a card shows, and so does its rate; the
    endpoints read at one precision and subtract to it."""
    unit = {"money": USD, "per-cent": PERCENT}[name]
    rng = random.Random(f"change-{name}")
    widened = 0
    for _ in range(500):
        first = 10 ** rng.uniform(0, 11 if unit is USD else 2)
        latest = first * rng.uniform(0.11, 9)
        start, end = change_operands(first, latest, unit=unit, relative=True).operands
        change = difference(start, end)
        assert change.amount is not None and start.amount is not None and end.amount is not None
        assert start.exponent == end.exponent
        assert change.amount == end.amount - start.amount
        shown = printed(latest - first, unit=unit).text.rstrip("%")
        assert printed(float(change.amount), unit=unit).text.rstrip("%") == shown
        rate = printed((latest - first) / first * 100, unit=PERCENT)
        assert relative_change(start, end).text == rate.text
        plain = printed_operands([first, latest], unit=unit, toward="difference").operands
        widened += (start, end) != plain
    assert widened > 50


def test_a_change_no_widening_can_state_prints_unwidened() -> None:
    alike = (1_000_000_000.0, 1_000_000_015.0)

    start, end = change_operands(*alike, unit=USD, relative=True).operands

    assert (start.text, difference(start, end).text) == ("US$1.00 billion", "US$0")
    finest = change_operands(*alike, unit=USD, relative=True, widening=MAX_WIDENING).operands
    assert difference(*finest).signed == "+US$20"


def test_parts_add_up_at_the_last_digit_of_the_whole() -> None:
    parts = printed(16.1e9, unit=USD), printed(-1.53e9, unit=USD)

    assert adds_up(parts, printed(14.6e9, unit=USD)) is True
    assert adds_up(parts, printed(14.7e9, unit=USD)) is False
    assert adds_up((*parts, printed(math.nan, unit=USD)), parts[0]) is False


def test_a_total_needs_a_part() -> None:
    with pytest.raises(ValueError, match="at least one part"):
        total([])


def _line(first: float, latest: float, unit: UnitReading) -> str:
    low, high = sorted((first, latest))
    return series_summary(
        first=SeriesPoint("2000", first),
        latest=SeriesPoint("2001", latest),
        lowest=SeriesPoint("2000", low),
        highest=SeriesPoint("2001", high),
        unit=unit,
    )


@pytest.mark.parametrize(
    "unit",
    [unit_reading(None), unit_reading("NoSuchUnit", label="widgets"), PERCENT],
    ids=["none", "other", "percent"],
)
def test_a_series_states_no_percent_for_these_unit_kinds(unit: UnitReading) -> None:
    assert "(+" not in _line(4, 6, unit).split("change")[1]


@pytest.mark.parametrize("first", [0, -2.5])
def test_a_series_states_no_percent_from_a_non_positive_first(first: float) -> None:
    assert "(+" not in _line(first, 3, USD).split("change")[1]


def test_a_series_of_a_rate_states_a_percent() -> None:
    rate = unit_reading("Per100000Persons")
    assert rate.kind == "rate"
    assert _line(2, 3, rate).endswith("change +1.00 (+50.0%)")


def test_series_summary_of_a_per_cent_series() -> None:
    line = series_summary(
        label="Kenya",
        first=SeriesPoint("2015", 4.9677),
        latest=SeriesPoint("2022", 4.8598),
        lowest=SeriesPoint("2020", -0.2731),
        highest=SeriesPoint("2021", 7.5903),
        unit=PERCENT,
    )

    assert line == (
        "Kenya: first 4.968% (2015), latest 4.860% (2022), lowest -0.273% (2020), "
        "highest 7.590% (2021); change -0.108 percentage points"
    )


def test_series_summary_of_money_with_an_extreme_at_an_endpoint() -> None:
    line = series_summary(
        label="Kenya",
        first=SeriesPoint("2010", 1091.5187310119),
        latest=SeriesPoint("2023", 1942.5880275619),
        lowest=SeriesPoint("2010", 1091.5187310119),
        highest=SeriesPoint("2022", 2109.6),
        unit=USD,
    )

    assert line == (
        "Kenya: first US$1,091.5 (2010), latest US$1,942.6 (2023), lowest US$1,091.5 (2010), "
        "highest US$2,109.6 (2022); change +US$851.1 (+78.0%)"
    )


@pytest.mark.parametrize(
    ("first", "unit", "printed"),
    [
        (0.04, PERCENT, "0.0400%"),
        (-0.04, PERCENT, "-0.0400%"),
        (0.04, unit_reading(None), "0.0400"),
    ],
    ids=["per-cent", "negative-per-cent", "plain"],
)
def test_a_small_first_value_never_prints_as_zero(
    first: float, unit: UnitReading, printed: str
) -> None:
    assert (
        printed_operands([first, 12.5], unit=unit, toward="difference").operands[0].text == printed
    )


@pytest.mark.parametrize(
    ("points", "unit", "expected"),
    [
        (
            [("2010", 1091.5187), ("2023", 1942.36), ("2010", 1091.5187), ("2022", 1942.4)],
            USD,
            "first US$1,091.5 (2010), latest US$1,942.4 (2023), lowest US$1,091.5 (2010), "
            "highest US$1,942.4 (2022); change +US$850.9 (+78.0%)",
        ),
        (
            [("2010", 4.9712), ("2023", 5.2), ("2012", 4.9688), ("2023", 5.2)],
            PERCENT,
            "first 4.971% (2010), latest 5.200% (2023), lowest 4.969% (2012), "
            "highest 5.200% (2023); change +0.229 percentage points",
        ),
        (
            [("2015", 5.7182), ("2023", 5.6135), ("2020", 0.0123), ("2021", 7.5921)],
            PERCENT,
            "first 5.7182% (2015), latest 5.6135% (2023), lowest 0.0123% (2020), "
            "highest 7.5921% (2021); change -0.1047 percentage points",
        ),
        (
            [("2010", 412.346e6), ("2023", 441.912e6), ("2016", -0.123e6), ("2017", 455.1e6)],
            USD,
            "first US$412.35 million (2010), latest US$441.91 million (2023), "
            "lowest -US$123,000 (2016), highest US$455.10 million (2017); "
            "change +US$29.56 million (+7.17%)",
        ),
        (
            [
                ("2000", 2.134568e6),
                ("2023", 1201.345679e6),
                ("2000", 2.134568e6),
                ("2022", 1312.456789e6),
            ],
            USD,
            "first US$2.13 million (2000), latest US$1.20 billion (2023), "
            "lowest US$2.13 million (2000), highest US$1.31 billion (2022); "
            "change +US$1.20 billion (+56,200%)",
        ),
        (
            [("2000", 0.347913e6), ("2023", 152.37e6), ("2001", 0.347913e6), ("2022", 159.9885e6)],
            USD,
            "first US$347,913 (2000), latest US$152.37 million (2023), lowest US$347,913 (2001), "
            "highest US$159.99 million (2022); change +US$152.0 million (+43,700%)",
        ),
        (
            [("2000", 0.023457e9), ("2023", 1.87654e9), ("2000", 0.023457e9), ("2023", 1.87654e9)],
            USD,
            "first US$23.46 million (2000), latest US$1.877 billion (2023), "
            "lowest US$23.46 million (2000), highest US$1.877 billion (2023); "
            "change +US$1.85 billion (+7,900%)",
        ),
        (
            [("2000", 0.123456e6), ("2023", 45.6e6), ("2000", 0.123456e6), ("2023", 45.6e6)],
            USD,
            "first US$123,456 (2000), latest US$45.6 million (2023), lowest US$123,456 (2000), "
            "highest US$45.6 million (2023); change +US$45.5 million (+36,800%)",
        ),
        (
            [("2000", 0.05123e9), ("2023", 1.2e9), ("2000", 0.05123e9), ("2022", 1.25e9)],
            USD,
            "first US$51.2 million (2000), latest US$1.20 billion (2023), "
            "lowest US$51.2 million (2000), highest US$1.25 billion (2022); "
            "change +US$1.15 billion (+2,240%)",
        ),
        (
            [("1995", 0.000735), ("2022", 29.5), ("1995", 0.000735), ("2022", 29.5)],
            PERCENT,
            "first 0.000735% (1995), latest 29.5% (2022), lowest 0.000735% (1995), "
            "highest 29.5% (2022); change +29.5 percentage points",
        ),
        (
            [("2000", 0.0123), ("2023", 45.6), ("2000", 0.0123), ("2021", 47.25)],
            RATE,
            "first 0.0123 (2000), latest 45.6 (2023), lowest 0.0123 (2000), "
            "highest 47.3 (2021); change +45.6 (+371,000%)",
        ),
    ],
    ids=[
        "highest-beside-latest",
        "lowest-beside-first",
        "a-near-zero-low",
        "a-low-under-the-scale-word",
        "endpoints-hundreds-of-times-apart",
        "units-to-millions-400-times",
        "millions-to-billions-80-times",
        "units-to-millions-370-times",
        "millions-to-billions-23-times",
        "per-cent-from-near-zero",
        "rate-from-near-zero",
    ],
)
def test_a_series_extremes_print_at_its_endpoints_precision(
    points: list[tuple[str, float]], unit: UnitReading, expected: str
) -> None:
    """Each figure keeps the precision it needs: an extreme never drags the endpoints
    to its decimals or its scale word, endpoints far apart each read at their own, and
    an extreme near an endpoint prints as it does alone, even where they then read
    alike."""
    first, latest, lowest, highest = (SeriesPoint(*point) for point in points)

    line = series_summary(first=first, latest=latest, lowest=lowest, highest=highest, unit=unit)

    assert line == expected


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ({"magnitude": "millions"}, ("none", 1e6)),
        ({"numerator": {"currency": "USD"}}, ("other", 1.0)),
    ],
    ids=["a-bare-scale", "a-numerator-alone"],
)
def test_a_unit_mapping_with_no_currency_reads_as_no_money(
    unit: dict[str, object], expected: tuple[str, float]
) -> None:
    reading = unit_reading(unit)

    assert (reading.kind, reading.scale) == expected
    assert "current prices" not in _figure(5e6, unit=reading)


def test_a_series_of_one_period_reads_as_its_value() -> None:
    point = SeriesPoint("2015", 412.3e6)

    line = series_summary(
        label="Ethiopia", first=point, latest=point, lowest=point, highest=point, unit=USD
    )

    assert line == "Ethiopia: US$412.3 million (2015)"


def test_series_summary_leaves_out_an_absent_label() -> None:
    line = series_summary(
        first=SeriesPoint("2010", 10),
        latest=SeriesPoint("2011", 12),
        lowest=SeriesPoint("2010", 10),
        highest=SeriesPoint("2011", 12),
        unit=COUNT,
    )

    assert line.startswith("first 10.0 (2010)")


def test_a_spike_beside_the_endpoints_takes_its_own_scale_word() -> None:
    (start, end), beside = printed_operands(
        [3.41e6, 2.43e6], unit=USD, toward="difference", beside=(2.43e6, 2.5e9)
    )

    assert (start.text, end.text, difference(start, end).signed) == (
        "US$3.41 million",
        "US$2.43 million",
        "-US$980,000",
    )
    assert tuple(figure.text for figure in beside) == ("US$2.43 million", "US$2.50 billion")


@pytest.mark.parametrize("extreme", [float("nan"), float("inf")])
def test_a_non_finite_extreme_prints_as_no_value(extreme: float) -> None:
    beside = printed_operands([1.0, 2.0], unit=USD, toward="difference", beside=(extreme,)).beside

    assert tuple(figure.text for figure in beside) == ("no value",)


def test_an_unlabelled_unit_is_noted_at_info_on_every_reading(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A once-per-process warning made what a caller logged depend on test order."""
    with caplog.at_level(logging.INFO, logger="common.reading.figures"):
        unit_reading("NoSuchUnit")
        unit_reading("NoSuchUnit")

    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.INFO, "unit_unlabelled")
    ] * 2


# Seeded sweeps over the printing and derivation layers. `_read` reads a printed shown
# back to a number; it is written here, apart from the module, so the round trip checks
# the text against `Printed.amount` rather than against the module's own renderer.

_FIGURE = re.compile(
    r"^(?P<sign>[+-]?)(?:US\$|€|£)?(?P<number>\d{1,3}(?:,\d{3})*(?:\.\d+)?)"
    r"(?: (?P<word>million|billion|trillion))?"
    r"(?:%| percentage points?| [A-Za-z/_ ]+)?$"
)
_POWERS = {None: 0, "million": 6, "billion": 9, "trillion": 12}
# Wide enough for any amount the sweeps print.
_WIDE = Context(prec=400)

# Each unit with the powers of ten, in the caller's units, its values are drawn from.
_UNITS: dict[str, tuple[UnitReading, tuple[int, int]]] = {
    "usd": (USD, (-4, 13)),
    "usd-below-10000": (USD, (-4, 4)),
    "usd-millions": (unit_reading("SDG_CU_USD_M"), (-8, 7)),
    "no-symbol": (KES, (-4, 13)),
    "per-cent": (PERCENT, (-6, 5)),
    "relative-change": (unit_reading("RelativeChange"), (-8, 3)),
    "rate": (unit_reading("Per100000Persons"), (-4, 7)),
    "count": (COUNT, (-2, 13)),
    "unlabelled-ref": (UnitReading(kind="other", label="NoSuchUnit"), (-4, 13)),
    "no-unit": (unit_reading(None), (-4, 13)),
}
_PER_CENT = ("per-cent", "relative-change")


def _read(text: str) -> Decimal | None:
    """The number a printed shown reads; None for `NO_VALUE`."""
    if text == NO_VALUE:
        return None
    found = _FIGURE.match(text)
    assert found is not None, text
    number = Decimal(found["number"].replace(",", "")).scaleb(_POWERS[found["word"]])
    return -number if found["sign"] == "-" else number


def _base(value: float, unit: UnitReading) -> Decimal:
    """`value` in the unit's base units, as its text reads it."""
    factor = Decimal(repr(unit.scale)) * (100 if unit.kind == "relative_change" else 1)
    return _WIDE.multiply(Decimal(repr(value)), factor)


def _unit_of(shown: Printed) -> Decimal:
    return Decimal(1).scaleb(shown.exponent)


def _value(rng: random.Random, low: int, high: int) -> float:
    """A value from 10**low to 10**high of either sign: one in twenty zero, one in ten a
    float one step either side of a power of ten."""
    sign = rng.choice((-1, 1))
    draw = rng.random()
    if draw < 0.05:
        return 0.0
    if draw < 0.15:
        return sign * math.nextafter(10.0 ** rng.randint(low, high), rng.choice((0, math.inf)))
    return sign * 10 ** rng.uniform(low, high)


def _operand_sets(rng: random.Random, low: int, high: int, count: int) -> Iterator[list[float]]:
    """Pairs that agree to k figures for k from 1 to 12, pairs of any two values, pairs
    10 to 1,000 times apart, and sums of 2 to 12 parts that nearly cancel."""
    for _ in range(count):
        first = _value(rng, low, high) or 1.0
        k = rng.randint(1, 12)
        yield [first, first * (1 + rng.choice((-1, 1)) * 10 ** -(k + rng.random()))]
        yield [_value(rng, low, high), _value(rng, low, high)]
        yield [first, first * 10 ** (rng.choice((-1, 1)) * rng.uniform(1, 3))]
        parts = [first * rng.uniform(0.2, 1) for _ in range(rng.randint(1, 11))]
        cancel = -sum(parts) * (1 + rng.choice((-1, 1)) * 10 ** -rng.uniform(1, 12))
        yield [*parts, cancel]


def _sets(name: str, count: int = 60) -> Iterator[list[float]]:
    _, (low, high) = _UNITS[name]
    return _operand_sets(random.Random(f"figures-{name}"), low, high, count)


def _every_route(values: list[float], unit: UnitReading) -> Iterator[Printed]:
    """Every shown the layers print from `values`: each alone, as operands of a sum
    and of a difference, and every shown derived from those."""
    lone = [printed(value, unit=unit) for value in values]
    yield from lone
    parts = printed_operands(values, unit=unit, toward="sum").operands
    yield from parts
    yield total(parts)
    pair = values[:2]
    sides = printed_operands(pair, unit=unit, toward="difference", beside=values)
    yield from sides.operands
    yield from sides.beside
    for first, latest in (sides.operands, lone[:2]):
        yield difference(first, latest)
        yield relative_change(first, latest)
        yield annual_rate(first, latest, years=3)
        yield share(first, latest)


@pytest.mark.parametrize("name", _UNITS)
def test_every_figure_reads_back_as_its_amount(name: str) -> None:
    """The text of every shown from every route reads as its `amount`, signed or not,
    and the amount is a whole number of units in its last printed digit."""
    unit, _ = _UNITS[name]
    checked = 0
    for values in _sets(name):
        for shown in _every_route(values, unit):
            assert _read(shown.text) == shown.amount, (values, shown)
            assert _read(shown.signed) == shown.amount, (values, shown)
            if shown.amount is not None:
                whole = _WIDE.divide(shown.amount, _unit_of(shown))
                assert whole == whole.to_integral_value(), (values, shown)
            checked += 1

    assert checked > 3_000


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_a_non_finite_value_reads_no_value_and_so_does_what_derives_from_it(
    value: float,
) -> None:
    first, latest = printed_operands([value, 2.0], unit=USD, toward="difference").operands

    assert (first.text, first.sign, latest.text) == (NO_VALUE, None, "US$2.00")
    assert difference(first, latest).text == NO_VALUE
    assert relative_change(latest, first).text == NO_VALUE
    assert total([first, latest]).text == NO_VALUE


@pytest.mark.parametrize("name", _UNITS)
def test_a_figure_alone_shows_three_figures_and_a_group_at_most_six_more(name: str) -> None:
    """A lone shown is within half a unit of its value and shows three significant
    figures, or one decimal before a scale word (`US$845.5 million`), or every integer
    digit of a value with no scale word, and no digit past the ninth decimal. An operand of a group shows at least three, and
    no digit more than six finer than the finest of its operands alone."""
    unit, _ = _UNITS[name]
    for values in _sets(name):
        for value in values:
            alone = printed(value, unit=unit)
            exact = _base(value, unit)
            assert alone.amount is not None
            assert abs(alone.amount - exact) <= _unit_of(alone) / 2, (value, alone)
            if not alone.amount:
                continue
            digits = alone.amount.adjusted() - alone.exponent + 1
            words = [_POWERS[word] for word in _POWERS if word and f" {word}" in alone.text]
            one_decimal = bool(words) and alone.exponent == words[0] - 1
            integral = alone.exponent == 0 and not words and name not in _PER_CENT
            # Nine decimals at most, so float noise such as 7e-15 reads zero.
            floor = alone.exponent == -9 and digits < 3
            assert digits == 3 or one_decimal or integral or floor, (value, alone)
        for toward in ("sum", "difference"):
            operands = values if toward == "sum" else values[:2]
            grouped = printed_operands(operands, unit=unit, toward=toward).operands
            finest_alone = min(printed(value, unit=unit).exponent for value in operands)
            for shown in grouped:
                assert shown.exponent >= finest_alone - 6, (operands, shown)
                if shown.amount and finest_alone > -9:
                    assert shown.amount.adjusted() - shown.exponent >= 2, (operands, shown)


def _from_text(*figures: Printed) -> list[Decimal]:
    read = [_read(shown.text) for shown in figures]
    assert all(value is not None for value in read)
    return [value for value in read if value is not None]


def _shared(*figures: Printed) -> bool:
    """Whether the figures that read other than zero print at one exponent."""
    return len({shown.exponent for shown in figures if shown.amount}) <= 1


def _coarsest(*figures: Printed) -> int | None:
    """The coarsest exponent among the figures that read other than zero."""
    return max((shown.exponent for shown in figures if shown.amount), default=None)


@pytest.mark.parametrize("name", _UNITS)
def test_a_derived_figure_agrees_with_the_printed_ones(name: str) -> None:
    """Operands at one exponent give a difference and a total equal to the difference
    and sum of their text. Operands at different exponents, and every share and
    relative change, give a shown within half a unit, in its last printed digit, of
    the one computed from their text; a difference or total is no finer than its
    coarsest operand. A ratio's operands state no precision for a per cent, so a share
    or relative change keeps its own three figures, except a share below 100% that
    would read 100%, which widens until it reads below it or reads no value."""
    unit, _ = _UNITS[name]
    exact = rounded = 0
    for values in _sets(name):
        parts = printed_operands(values, unit=unit, toward="sum").operands
        summed = _read(total(parts).text)
        from_text = sum(_from_text(*parts), Decimal(0))
        pair = printed_operands(values[:2], unit=unit, toward="difference").operands
        lone = (printed(values[0], unit=unit), printed(values[1], unit=unit))
        checks = [(summed, from_text, total(parts), _shared(*parts), _coarsest(*parts))]
        for first, latest in (pair, lone):
            a, b = _from_text(first, latest)
            change = difference(first, latest)
            checks.append(
                (
                    _read(change.text),
                    b - a,
                    change,
                    _shared(first, latest),
                    _coarsest(first, latest),
                )
            )
            if a:
                moved = relative_change(first, latest)
                checks.append(
                    (_read(moved.text), _WIDE.divide((b - a) * 100, a), moved, False, None)
                )
            if b:
                part = share(first, latest)
                ratio = _WIDE.divide(a * 100, b)
                if part.amount is None:
                    # Below 100 by less than `_MAX_WIDENING` digits can show: no value.
                    assert abs(ratio) < 100 < abs(ratio) + Decimal("1e-6"), (values, part)
                    continue
                checks.append((_read(part.text), ratio, part, False, None))
        for stated, computed, shown, at_one, coarsest in checks:
            assert stated is not None
            if at_one:
                assert stated == computed, (values, shown)
                exact += 1
            else:
                assert abs(stated - computed) <= _unit_of(shown) / 2, (values, shown)
                if coarsest is not None and shown.amount:
                    assert shown.exponent >= coarsest, (values, shown)
                rounded += 1

    assert exact > 100 and rounded > 100


@pytest.mark.parametrize(
    ("first", "latest", "change"),
    [
        # Gaps of US$681,693 (whole dollars) and US$3.52 million (ten thousands).
        pytest.param(
            (154_828.0, 836_521.0),
            (144_099.0, 3_664_000.0),
            "+US$2.84 million",
            id="a-change-across-a-scale-word",
        ),
        # Gaps of US$0.1 (tenths) and US$716 million (millions): the change keeps no
        # digit finer than the millions the larger gap prints.
        pytest.param(
            (5_000_000.0, 5_000_000.1),
            (1e9, 1.716e9),
            "+US$716 million",
            id="a-change-no-finer-than-its-coarsest-gap",
        ),
    ],
)
def test_a_figure_rounded_once_is_no_finer_than_its_coarsest_operand(
    first: tuple[float, float], latest: tuple[float, float], change: str
) -> None:
    """Operands at different exponents give a figure rounded once to its own three
    figures, and no finer than the coarsest operand."""
    gaps = [
        difference(*printed_operands(sides, unit=USD, toward="difference").operands)
        for sides in (first, latest)
    ]

    assert difference(*gaps).signed == change


@pytest.mark.parametrize("name", _UNITS)
def test_operands_within_ten_times_share_an_exponent_and_others_print_alone(
    name: str,
) -> None:
    """Operands within ten times of the largest, other than zero, print at one scale
    word and exponent; an operand ten times or more below it prints as it does
    alone."""
    unit, _ = _UNITS[name]
    for values in _sets(name):
        for toward in (None, "sum"):
            grouped = printed_operands(values, unit=unit, toward=toward).operands
            largest = max(abs(_base(value, unit)) for value in values)
            near = [
                shown
                for value, shown in zip(values, grouped, strict=True)
                if value and abs(_base(value, unit)) * 10 > largest
            ]
            assert len({(shown.word, shown.exponent) for shown in near}) <= 1, values
            for value, shown in zip(values, grouped, strict=True):
                if value and abs(_base(value, unit)) * 10 <= largest:
                    alone = printed(value, unit=unit)
                    assert (shown.text, shown.exponent) == (alone.text, alone.exponent)


@pytest.mark.parametrize("name", _UNITS)
def test_figures_that_print_alike_differ_by_zero(name: str) -> None:
    """Two figures with one text give a difference that reads zero, with no sign, and
    no relative change beyond 0%."""
    unit, _ = _UNITS[name]
    alike = 0
    for values in _sets(name):
        pairs = (
            printed_operands(values[:2], unit=unit, toward="difference").operands,
            (printed(values[0], unit=unit), printed(values[1], unit=unit)),
        )
        for first, latest in pairs:
            if first.text != latest.text:
                continue
            change = difference(first, latest)
            assert (_read(change.text), change.sign) == (0, 0), (values, change)
            if first.amount:
                assert relative_change(first, latest).text == "0%"
            alike += 1

    assert alike > 20


_SERIES_LINE = re.compile(
    r"^first (?P<first>.+) \(1\), latest (?P<latest>.+) \(2\), "
    r"lowest (?P<lowest>.+) \(3\), highest (?P<highest>.+) \(4\)(?:; change .+)?$"
)


@pytest.mark.parametrize("name", _UNITS)
def test_a_series_line_prints_its_four_values_in_order(name: str) -> None:
    """Of a series line's four values, a smaller value never reads larger, and equal
    values read alike."""
    unit, (low, high) = _UNITS[name]
    rng = random.Random(f"series-{name}")
    for _ in range(300):
        base = _value(rng, low, high)
        near = [base * (1 + rng.uniform(-1, 1) * 10 ** -rng.uniform(0, 8)) for _ in "abcd"]
        values = [rng.choice((*near, base, _value(rng, low, high))) for _ in range(4)]
        line = series_summary(
            first=SeriesPoint("1", values[0]),
            latest=SeriesPoint("2", values[1]),
            lowest=SeriesPoint("3", values[2]),
            highest=SeriesPoint("4", values[3]),
            unit=unit,
        )
        found = _SERIES_LINE.match(line)
        assert found is not None, line
        texts = [found[key] for key in ("first", "latest", "lowest", "highest")]
        for x, text_x in zip(values, texts, strict=True):
            for y, text_y in zip(values, texts, strict=True):
                if x == y:
                    assert text_x == text_y, line
                elif x < y:
                    read_x, read_y = _read(text_x), _read(text_y)
                    assert read_x is not None and read_y is not None
                    assert read_x <= read_y, line


@pytest.mark.parametrize("name", _PER_CENT)
def test_a_change_of_per_cents_reads_in_percentage_points(name: str) -> None:
    unit, _ = _UNITS[name]
    for values in _sets(name, count=20):
        for first, latest in (
            printed_operands(values[:2], unit=unit, toward="difference").operands,
            (printed(values[0], unit=unit), printed(values[1], unit=unit)),
        ):
            change = difference(first, latest)
            assert change.text.endswith(("percentage point", "percentage points"))
            assert "%" not in change.signed
            assert total([first, latest]).text.endswith("%")


@pytest.mark.parametrize("derive", [difference, relative_change, share])
@pytest.mark.parametrize("bad", [1.5, Decimal("1.5"), "US$1.50"], ids=["float", "decimal", "str"])
def test_the_derivation_layer_takes_printed_figures_only(derive: object, bad: object) -> None:
    good = printed(1.5, unit=USD)
    assert callable(derive)
    with pytest.raises(TypeError):
        derive(good, bad)
    with pytest.raises(TypeError):
        derive(bad, good)
    with pytest.raises(TypeError):
        total([good, bad])  # ty: ignore[invalid-argument-type]


def test_the_printing_layer_refuses_a_decimal_and_printed_cannot_be_built() -> None:
    with pytest.raises(TypeError):
        printed(Decimal("1.5"), unit=USD)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        printed_operands([1.0, Decimal("1.5")], unit=USD)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        Printed(amount=Decimal(1), unit=USD, exponent=0, word=0)
    with pytest.raises(TypeError):
        Printed(Decimal(1), USD, 0, 0)
    with pytest.raises(TypeError):
        Printed("US$1.50", Decimal("1.5"))


def test_derived_figures_need_one_unit() -> None:
    with pytest.raises(ValueError, match="one unit"):
        difference(printed(1.5, unit=USD), printed(1.5, unit=KES))
