"""The digests of `compare` and `sum_of` results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from operator import itemgetter
from typing import Any, Literal

from common.reading.figures import (
    Printed,
    UnitReading,
    difference,
    printed_operands,
    total,
    unit_reading,
)
from common.reading.lists import joined
from dfo_analysis_engine.artifact import Exclusion, Time
from dfo_client_contract.analysis_summary import NAMED_CAP

from analysis_mcp.digest.shared import (
    SideNames,
    counted,
    finish_sections,
    pairing_sentence,
    period_nouns,
    result_warnings_block,
    sentence_case,
    shared_unit,
    short_sides,
    side_names,
    span_text,
)
from analysis_mcp.summary.models import (
    Bounded,
    CompareFacts,
    PairedCell,
    PeriodComparison,
    PeriodSum,
    SeriesPoints,
    SumOfFacts,
    unkeyed_points,
)

_KEYS = (frozenset[str](), frozenset[str]())


@dataclass(frozen=True)
class _Point:
    """One period of a two-sided result: each side's value."""

    period: str
    left: float
    right: float


@dataclass(frozen=True)
class _Period:
    """One period as printed: its figure, the gap or the sum, and its two sides."""

    period: str
    figure: Printed
    left: Printed
    right: Printed


type _Entry = PeriodComparison | PeriodSum | PairedCell


def _points(entries: Sequence[_Entry]) -> list[_Point]:
    return [_Point(entry.time_period, entry.left_value, entry.right_value) for entry in entries]


def _stated_points(points: SeriesPoints[Any] | None) -> list[_Point]:
    """A series' stated first, latest, lowest and highest entries as points, once per
    period and in period order, so the first is the earliest and the latest the last;
    none when the result states no points."""
    if points is None:
        return []
    entries = (points.first, points.lowest, points.highest, points.latest)
    by_period = {entry.time_period: entry for entry in entries}
    return _points([by_period[period] for period in sorted(by_period)])


def _printed_periods(
    points: Sequence[_Point], *, unit: UnitReading, toward: Literal["difference", "sum"]
) -> list[_Period]:
    """Each of `points` printed: its sides as the operands of their gap (right less left)
    or their sum (`printed_operands`), and the figure derived from them (`difference`
    or `total`), so a gap or sum is its printed sides' and a gap of a per-cent unit
    reads in percentage points. Sides that print alike have a gap of zero."""
    periods = []
    for point in points:
        left, right = printed_operands([point.left, point.right], unit=unit, toward=toward).operands
        figure = difference(left, right) if toward == "difference" else total((left, right))
        periods.append(_Period(point.period, figure, left, right))
    return periods


def _extremes(periods: Sequence[_Period]) -> tuple[_Period, _Period]:
    """The lowest and the highest of `periods` by their printed figures, the earliest
    of equal ones; the first period for both when none prints a value."""
    valued = [
        (amount, period) for period in periods if (amount := period.figure.amount) is not None
    ]
    if not valued:
        return periods[0], periods[0]
    return min(valued, key=itemgetter(0))[1], max(valued, key=itemgetter(0))[1]


def _summary_lines(
    periods: Sequence[_Period], *, names: SideNames, toward: Literal["difference", "sum"]
) -> list[str]:
    """The first and latest of `periods`, each with its two sides, then the lowest and
    highest and the change from the first to the latest, with no relative change: a
    change of a difference reads as a rise when both are negative.

    Every figure is one `_printed_periods` printed or one derived from those: the
    lowest and highest are picked on the printed figures, the earliest on a tie, and
    the change is the latest printed figure less the first (`difference`)."""
    first, latest = periods[0], periods[-1]

    def line(period: _Period) -> str:
        """The period's figure and its two sides: right before left for a difference,
        which reads right minus left, and left before right for a sum."""
        if toward == "difference":
            both = f"{names.right} {period.right.text}, {names.left} {period.left.text}"
        else:
            both = f"{names.left} {period.left.text}, {names.right} {period.right.text}"
        return f"{period.figure.text} in {period.period} ({both})"

    if latest.period == first.period:
        return [f"  {line(first)}"]
    lowest, highest = _extremes(periods)
    change = difference(first.figure, latest.figure)
    return [
        f"  first {line(first)}",
        f"  latest {line(latest)}",
        f"  lowest {lowest.figure.text} in {lowest.period}, highest "
        f"{highest.figure.text} in {highest.period}; change {change.signed}",
    ]


def series_point_line(
    points: SeriesPoints[Any],
    *,
    label: str,
    unit: UnitReading,
    toward: Literal["difference", "sum"],
) -> str:
    """One keyed series of gaps (right less left) or sums as a line, from its stated
    points: "Kenya: first -US$58 (1990), latest ..., lowest ..., highest ...; change
    ...". Each figure is its sides' printed gap or sum (`_printed_periods`), the lowest
    and highest picked on the printed figures, the earliest on a tie, and the change is
    the latest printed figure less the first (`difference`)."""
    periods = _printed_periods(_stated_points(points), unit=unit, toward=toward)
    first, latest = periods[0], periods[-1]
    if latest.period == first.period:
        return f"{label}: {first.figure.text} ({first.period})"
    lowest, highest = _extremes(periods)
    change = difference(first.figure, latest.figure)
    return (
        f"{label}: first {first.figure.text} ({first.period}), latest {latest.figure.text} "
        f"({latest.period}), lowest {lowest.figure.text} ({lowest.period}), highest "
        f"{highest.figure.text} ({highest.period}); change {change.signed}"
    )


def _lacks_sentences(
    names: SideNames, left: Bounded[str], right: Bounded[str], both: Bounded[str]
) -> list[str]:
    """`Uganda lacks 2015.`: the periods one side has and the other lacks, named when
    the lists are whole and short, else counted."""
    sentences = []
    for name, own, other in ((names.right, right, left), (names.left, left, right)):
        if not (own.complete and other.complete and both.complete):
            continue
        lacked = [period for period in other.shown if period not in set(own.shown)]
        if not lacked:
            continue
        nouns = period_nouns(lacked)
        text = joined(lacked) if len(lacked) <= NAMED_CAP else counted(len(lacked), nouns)
        sentences.append(f"{sentence_case(name)} lacks {text}.")
    return sentences


def _heading(label: str, both: Bounded[str], *, full: bool) -> str:
    """`Kenya minus Uganda, 2000 to 2013, both reporting all 14 years`, with no closing
    mark: a colon when summary lines follow, else a full stop."""
    nouns = period_nouns(both.shown)
    if not both.shown:
        return f"{label}: no {nouns[0]} has data on both sides"
    span = span_text(both.shown[0], both.shown[-1])
    if both.count == 1:
        return f"{label}, {span}, the one {nouns[0]} both report"
    reported = (
        f"both reporting all {counted(both.count, nouns)}"
        if full
        else f"{counted(both.count, nouns)} both report"
    )
    return f"{label}, {span}, {reported}"


def _closed(heading: str, lines: Sequence[str]) -> list[str]:
    """`heading` closed by a colon before `lines`, else by a full stop."""
    return [f"{heading}:", *lines] if lines else [f"{heading}."]


def _full(result: CompareFacts | SumOfFacts) -> bool:
    """Whether both sides report every period."""
    return result.left_coverage_fraction >= 1 and result.right_coverage_fraction >= 1


def _sign_sentence(periods: Sequence[_Period], names: SideNames) -> str | None:
    """`Uganda is below Kenya in all 14 years.` when every gap `_summary_lines` prints
    has one sign: a gap that prints as zero, or as no value, has none."""
    if not periods:
        return None
    signs = {period.figure.sign for period in periods}
    nouns = period_nouns([period.period for period in periods])
    every = f"all {counted(len(periods), nouns)}" if len(periods) > 1 else periods[0].period
    if signs == {-1}:
        return f"{sentence_case(names.right)} is below {names.left} in {every}."
    if signs == {1}:
        return f"{sentence_case(names.right)} is above {names.left} in {every}."
    return None


def render_compare_digest(
    *,
    result: CompareFacts,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `CompareFacts` the analysis runner's reply states) into the
    digest text a successful `compare` tool call returns: what the difference is (right
    minus left), the periods both sides report, and a summary of the differences, never
    one line per period: read from the list when it is whole, else from its stated
    series points (`series_points`), followed by the count. A list cut with no points
    stated prints its count alone."""
    names = side_names(result, summed=False, keys=_KEYS)
    full = _full(result)
    heading = _heading(names.label, result.intersected_periods, full=full)
    names = short_sides(names)
    both = result.intersected_periods
    unit = shared_unit(result.left_resolved_unit, result.right_resolved_unit)
    comparisons = result.period_comparisons
    whole = comparisons.complete
    points = (
        _points(comparisons.shown)
        if whole
        else _stated_points(unkeyed_points(result.series_points))
    )
    periods = _printed_periods(points, unit=unit, toward="difference")
    lines = _summary_lines(periods, names=names, toward="difference") if periods else []
    sections = _closed(heading, lines)
    if whole and periods:
        if (sign := _sign_sentence(periods, names)) is not None:
            sections.append(sign)
    elif comparisons.count:
        nouns = period_nouns(both.shown)
        sections.append(
            f"{counted(comparisons.count, ('difference', 'differences'))}, one per "
            f"{nouns[0]}. Use chart to draw them."
        )
    if not full:
        sections.extend(_lacks_sentences(names, result.left_periods, result.right_periods, both))
    if (pairing := pairing_sentence(result)) is not None:
        sections.append(pairing)
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    return finish_sections(
        sections,
        exclusions=exclusions,
        time=time,
        derived=derived,
        units=(unit_reading(result.left_resolved_unit), unit_reading(result.right_resolved_unit)),
    )


def render_sum_of_digest(
    *,
    result: SumOfFacts,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `SumOfFacts` the analysis runner's reply states) into the
    digest text a successful `sum_of` tool call returns: what is summed, the periods
    both sides report, a summary of the sums, and the periods one side alone reports,
    which the sum leaves out. The summary reads the list when it is whole, else its
    stated series points (`series_points`), before the count."""
    names = side_names(result, summed=True, keys=_KEYS)
    heading = _heading(names.label, result.intersected_periods, full=_full(result))
    names = short_sides(names)
    both = result.intersected_periods
    unit = unit_reading(result.unit)
    sums = result.period_sums
    points = (
        _points(sums.shown)
        if sums.complete
        else _stated_points(unkeyed_points(result.series_points))
    )
    periods = _printed_periods(points, unit=unit, toward="sum")
    lines = _summary_lines(periods, names=names, toward="sum") if periods else []
    sections = _closed(heading, lines)
    if not sums.complete and sums.count:
        nouns = period_nouns(both.shown)
        sections.append(
            f"{counted(sums.count, ('sum', 'sums'))}, one per {nouns[0]}. Use chart to draw them."
        )
    left_out = result.left_out
    if left_out.count:
        side_name = {"left": names.left, "right": names.right}
        if left_out.complete and left_out.count <= NAMED_CAP:
            sections.extend(
                f"Only {side_name[entry.side]} has data for {entry.time_period}, so the sum "
                "leaves it out."
                for entry in left_out.shown
            )
        else:
            nouns = period_nouns([entry.time_period for entry in left_out.shown])
            sections.append(
                f"{counted(left_out.count, nouns)} with data on one side only are left out of "
                "the sum."
            )
    if (pairing := pairing_sentence(result)) is not None:
        sections.append(pairing)
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    return finish_sections(
        sections, exclusions=exclusions, time=time, derived=derived, units=(unit,)
    )
