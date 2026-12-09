"""The digest of a `growth` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from common.reading.figures import (
    UnitReading,
    annual_rate,
    difference,
    printed,
    printed_operands,
    relative_change,
    unit_reading,
)
from dfo_analysis_engine.artifact import Exclusion, Time

from analysis_mcp.digest.shared import (
    column_nouns,
    cut_list_sentence,
    finish_sections,
    key_text,
    list_prints,
    result_warnings_block,
    span_text,
    unit_of,
)
from analysis_mcp.summary.models import EntityGrowth, GrowthFacts

_PLAIN = unit_reading(None)


def _ordinal(value: float) -> str:
    """`12th`, `1st`, `22nd`: a rank position as an ordinal."""
    number = int(value)
    suffix = (
        "th"
        if 10 <= number % 100 <= 20
        else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")  # codespell:ignore
    )
    return f"{number}{suffix}"


def _places_text(growth: EntityGrowth) -> str:
    """An ordinal growth in words, since a negative number for an improvement (12th to
    9th is -3) misreads: `3 places better (12th to 9th)`."""
    places = abs(int(growth.growth_rate))
    noun = "place" if places == 1 else "places"
    moved = (
        f"{places} {noun} better"
        if growth.growth_rate < 0
        else f"{places} {noun} worse"
        if growth.growth_rate > 0
        else "no change"
    )
    return f"{moved} ({_ordinal(growth.value_start)} to {_ordinal(growth.value_end)})"


# What a relative growth states in place of a rate when its start prints as zero, as
# float noise does: a rate of a printed zero has no value.
_NO_RATE = "no rate of change from a start that prints as zero"


def _change_text(growth: EntityGrowth, *, change: str, unit: UnitReading) -> tuple[str, str, str]:
    """`growth`'s change and its two endpoints, printed as the operands of their
    difference (`printed_operands`), the change derived from them: `difference`, in
    percentage points for a per-cent unit, or `relative_change` for a relative growth.
    A relative growth whose start prints as zero states `_NO_RATE` instead."""
    first, latest = printed_operands(
        [growth.value_start, growth.value_end], unit=unit, toward="difference"
    ).operands
    if change != "relative":
        return difference(first, latest).signed, first.text, latest.text
    if first.sign == 0:
        return _NO_RATE, first.text, latest.text
    return relative_change(first, latest).signed, first.text, latest.text


def _years_between(window: tuple[str, str]) -> int | None:
    """The whole years from the window's start to its end when both are years, such
    as 19 for 2005 to 2024; `None` for any other period."""
    start, end = window
    if not all(len(period) == 4 and period.isdigit() for period in window):
        return None
    return int(end) - int(start)


# Unit kinds an amount grows in, whose growth compounds a year. A per cent, a relative
# change or a unitless figure is often itself a rate, whose rate a year misreads; a
# unitless figure compounds only when its result says the measure is a count.
_COMPOUNDING_KINDS = frozenset({"money", "count", "rate", "other"})


def _compounds(unit: UnitReading, *, counted: bool) -> bool:
    """Whether a growth in `unit` compounds a year: a unit of `_COMPOUNDING_KINDS`, or a
    unitless one when the measure is a count (`GrowthFacts.measure_is_count`)."""
    return unit.kind in _COMPOUNDING_KINDS or (counted and unit.kind == "none")


def _compounded(
    growth: EntityGrowth, *, unit: UnitReading, counted: bool, years: int | None
) -> str | None:
    """The rate a year compounded over a window of more than one year, from the printed
    endpoints (`annual_rate`): `+16.4% a year compounded`. `None` for a window of a
    year or less, or of periods other than years, a unit that does not compound
    (`_compounds`), an endpoint that prints at zero or below, where a rate a year has
    no value, or a rate that reads zero."""
    if years is None or years < 2 or not _compounds(unit, counted=counted):
        return None
    first, latest = printed_operands(
        [growth.value_start, growth.value_end], unit=unit, toward="difference"
    ).operands
    rate = annual_rate(first, latest, years=years)
    return f"{rate.signed} a year compounded" if rate.amount else None


def _growth_line(
    growth: EntityGrowth,
    *,
    change: str,
    ordinal: bool,
    unit: UnitReading,
    counted: bool,
    years: int | None,
) -> str:
    key_words = key_text(growth.entity_key)
    if ordinal:
        return f"  {key_words}: {_places_text(growth)}"
    moved, first, latest = _change_text(growth, change=change, unit=unit)
    if moved == _NO_RATE:
        return f"  {key_words}: from {first} to {latest}, {moved}"
    if change == "relative" and (
        yearly := _compounded(growth, unit=unit, counted=counted, years=years)
    ):
        moved = f"{moved} ({yearly})"
    return f"  {key_words}: {moved}, from {first} to {latest}"


def _one_sentence(
    growth: EntityGrowth,
    *,
    change: str,
    ordinal: bool,
    unit: UnitReading,
    counted: bool,
    window: tuple[str, str],
) -> str:
    """The single entity's growth as one sentence."""
    start, end = window
    if ordinal:
        return (
            f"The rank went from {_ordinal(growth.value_start)} in {start} to "
            f"{_ordinal(growth.value_end)} in {end}, {_places_text(growth).split(' (')[0]}."
        )
    moved, first, latest = _change_text(growth, change=change, unit=unit)
    went = f"The value went from {first} in {start} to {latest} in {end}"
    if moved == _NO_RATE:
        return f"{went}, with {moved}."
    if change == "relative" and (
        yearly := _compounded(growth, unit=unit, counted=counted, years=_years_between(window))
    ):
        return f"{went}, a change of {moved}, or {yearly}."
    return f"{went}, a change of {moved}."


def _scale_sentence(printed_growths: Sequence[EntityGrowth], *, unit: UnitReading) -> str:
    """How a relative change is held, shown on the first nonzero rate the digest prints:
    `Rates are held as fractions, so +77.9% is 0.779.` With no such rate printed it
    states the scale alone, since an example rate the digest does not print reads as one
    of its figures."""
    for growth in printed_growths:
        first, latest = printed_operands(
            [growth.value_start, growth.value_end], unit=unit, toward="difference"
        ).operands
        if not first.sign:
            continue
        rate = relative_change(first, latest)
        if rate.amount:
            fraction = printed(float(rate.amount) / 100, unit=_PLAIN)
            held = fraction.text if rate.amount > 0 else fraction.signed
            return f"Rates are held as fractions, so {rate.signed} is {held}."
    return "Rates are held as fractions of the start value."


def render_growth_digest(
    *,
    window_start: str,
    window_end: str,
    entity_by: Sequence[str],
    result: GrowthFacts,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `GrowthFacts` the analysis runner's reply states) into the
    digest text a successful `growth` tool call returns.

    A relative change prints as the rate of its printed endpoints, and one sentence
    says the rates are held as fractions, which a filter on the result compares. Over a
    window of more than one year, a relative change of an amount between two endpoints
    above zero also states the rate a year compounded over it (`_compounded`), a
    unitless amount only when `result.measure_is_count` is true. An
    absolute change prints in the input's unit, in percentage points for a per-cent
    kind. An input of rank positions (`DerivedMarker.ordinal`) reads in places. One
    entity with no `entity_by` reads as one sentence; a list reads as a line each when
    `list_prints` says so, and a whole list of one entity also under `lines: "counts"`,
    so Studio keeps that entity's rate; a longer list reads as its count otherwise.
    """
    ordinal = bool(derived and derived.get("ordinal"))
    # A relative growth marks its own result `dimensionless`, so that flag says nothing
    # about the input its endpoints are in: they read in the input's resolved unit alone.
    # An absolute change sets no such flag, so one there came from a dimensionless input.
    unit = unit_of(result.resolved_unit, derived if result.change == "absolute" else None)
    counted = result.measure_is_count is True
    growths = result.entity_growths
    shown = growths.shown
    window = (window_start, window_end)
    span = span_text(window_start, window_end)
    kind = "Relative change" if result.change == "relative" else "Change"
    sections: list[str] = []
    printed_growths: Sequence[EntityGrowth] = ()
    if not entity_by and len(shown) == 1 and growths.count == 1:
        sections.append(
            _one_sentence(
                shown[0],
                change=result.change,
                ordinal=ordinal,
                unit=unit,
                counted=counted,
                window=window,
            )
        )
        printed_growths = shown
    else:
        nouns = column_nouns(entity_by[0]) if len(entity_by) == 1 else ("entity", "entities")
        # One entity's line stays whatever the lines mode: a list of one has no lines to cut.
        if list_prints(growths) or (growths.complete and growths.count == 1):
            by = f", by {nouns[0]}" if entity_by else ""
            sections.append(f"{kind} from {span}{by}:")
            years = _years_between(window)
            sections.extend(
                _growth_line(
                    growth,
                    change=result.change,
                    ordinal=ordinal,
                    unit=unit,
                    counted=counted,
                    years=years,
                )
                for growth in shown
            )
            printed_growths = shown
        else:
            sections.append(f"{kind} from {span}.")
            sections.append(cut_list_sentence(growths.count, nouns, columns=entity_by))
    if result.change == "relative" and shown and not ordinal:
        sections.append(_scale_sentence(printed_growths, unit=unit))
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    return finish_sections(
        sections, exclusions=exclusions, time=time, derived=derived, window=window, units=(unit,)
    )
