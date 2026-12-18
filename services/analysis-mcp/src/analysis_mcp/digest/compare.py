"""The digests of `compare` and `sum_of` results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
from typing import Any, Literal

from common.reading.figures import (
    MAX_WIDENING,
    Printed,
    SeriesPoint,
    UnitReading,
    change_reading,
    difference,
    printed_operands,
    series_summary,
    total,
    unit_reading,
)
from common.reading.lists import joined
from dfo_analysis_engine.run.artifact import Exclusion, Time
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
    stated_series_text,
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
    """One period of a two-sided result: each side's value and the stated gap or sum."""

    period: str
    left: float
    right: float
    stated: float


@dataclass(frozen=True)
class _Period:
    """One period as printed: its figure, the gap or the sum, and its two sides, with
    the stated gap or sum it is picked by."""

    period: str
    figure: Printed
    left: Printed
    right: Printed
    stated: float


type _Entry = PeriodComparison | PeriodSum | PairedCell


def _measure(entry: _Entry) -> float:
    """An entry's stated gap (right less left) or sum."""
    return entry.delta if isinstance(entry, PeriodComparison) else entry.value


def _points(entries: Sequence[_Entry]) -> list[_Point]:
    return [
        _Point(entry.time_period, entry.left_value, entry.right_value, _measure(entry))
        for entry in entries
    ]


def _printed_periods(
    points: Sequence[_Point],
    *,
    unit: UnitReading,
    toward: Literal["difference", "sum"],
    widening: int = 0,
) -> list[_Period]:
    """Each of `points` printed: its sides as the operands of their gap (right less left)
    or their sum (`printed_operands`, widened by `widening` digits), and the figure
    derived from them (`difference` or `total`), so a gap or sum is its printed sides'
    and a gap of a per-cent unit reads in percentage points. Sides that print alike
    have a gap of zero."""
    periods = []
    for point in points:
        left, right = printed_operands(
            [point.left, point.right], unit=unit, toward=toward, widening=widening
        ).operands
        figure = difference(left, right) if toward == "difference" else total((left, right))
        periods.append(_Period(point.period, figure, left, right, point.stated))
    return periods


def _extremes(periods: Sequence[_Period]) -> tuple[_Period, _Period]:
    """The lowest and the highest of `periods` by their stated gap or sum, the earliest
    of equal ones, as the rule picks a cut list's points. Picked on the printed figures,
    gaps of sides that print alike all read zero and name the first period."""
    lowest = min(periods, key=lambda period: (period.stated, period.period))
    highest = min(periods, key=lambda period: (-period.stated, period.period))
    return lowest, highest


def _sign(value: float | Decimal) -> int:
    return (value > 0) - (value < 0)


def _in_order(periods: Sequence[_Period]) -> bool:
    """Whether the printed figures of the first, latest, lowest and highest of
    `periods` keep the order of their stated values, ties only where those tie, every
    other period's lies between the lowest and the highest, and the change from the
    first to the latest reads with the stated change's sign. A figure that reads no
    value states no order."""
    first, latest = periods[0], periods[-1]
    lowest, highest = _extremes(periods)
    named = [(period.figure.amount, period.stated) for period in (first, latest, lowest, highest)]
    pairs = [(amount, stated) for amount, stated in named if amount is not None]
    if len(pairs) < len(named):
        return True
    for (one, one_stated), (other, other_stated) in combinations(pairs, 2):
        if _sign(one - other) != _sign(one_stated - other_stated):
            return False
    low, high = pairs[2][0], pairs[3][0]
    others = (period.figure.amount for period in periods)
    if not all(low <= amount <= high for amount in others if amount is not None):
        return False
    change = difference(first.figure, latest.figure)
    return change.sign == _sign(latest.stated - first.stated)


def _ordered_periods(
    points: Sequence[_Point], *, unit: UnitReading, toward: Literal["difference", "sum"]
) -> list[_Period] | None:
    """`points` printed (`_printed_periods`) at the least widening, up to
    `MAX_WIDENING` digits, whose figures keep the stated order (`_in_order`), or None
    when no widening within the cap does."""
    for widening in range(MAX_WIDENING + 1):
        periods = _printed_periods(points, unit=unit, toward=toward, widening=widening)
        if len(periods) < 2 or _in_order(periods):
            return periods
    return None


def _stated_line(
    periods: Sequence[_Period], *, unit: UnitReading, toward: Literal["difference", "sum"]
) -> str:
    """The first, latest, lowest and highest of `periods` read from their stated gaps
    or sums at one precision, as a cut list's stated points read (`series_point_line`):
    the line a whole list prints when no widening within the cap keeps its printed
    figures in order."""
    reading, factor = _stated_reading(unit, toward)
    lowest, highest = _extremes(periods)

    def point(period: _Period) -> SeriesPoint:
        return SeriesPoint(period.period, period.stated * factor)

    return series_summary(
        first=point(periods[0]),
        latest=point(periods[-1]),
        lowest=point(lowest),
        highest=point(highest),
        unit=reading,
        relative=False,
    )


def _summary_lines(
    periods: Sequence[_Period], *, names: SideNames, toward: Literal["difference", "sum"]
) -> list[str]:
    """The first and latest of `periods`, each with its two sides, then the lowest and
    highest and the change from the first to the latest, with no relative change: a
    change of a difference reads as a rise when both are negative.

    Every figure is one `_printed_periods` printed or one derived from those: the
    lowest and highest are picked on the stated gaps or sums (`_extremes`), and the
    change is the latest printed figure less the first (`difference`)."""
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


def _stated_reading(
    unit: UnitReading, toward: Literal["difference", "sum"]
) -> tuple[UnitReading, float]:
    """The unit a stated gap or sum reads in, with the factor that takes it there: a
    gap of a per-cent unit in percentage points (`change_reading`)."""
    return change_reading(unit) if toward == "difference" else (unit, 1.0)


def series_point_line(
    points: SeriesPoints[Any],
    *,
    unit: UnitReading,
    toward: Literal["difference", "sum"],
    label: str | None = None,
) -> str:
    """A series of gaps (right less left) or sums cut from its list, as its stated
    points read (`stated_series_text`): "Kenya: first -US$58 (1990), latest ...,
    lowest ..., highest ...; change ...". The four periods are the ones the rule picked
    on exact values, and each figure is the stated gap or sum, printed with the others
    as one set, a gap of a per-cent unit in percentage points (`change_reading`). The
    sides are left out: a gap printed from its exact value beside sides that print
    alike would read as wrong arithmetic. The change has no relative change, as
    `_summary_lines` prints it."""
    reading, factor = _stated_reading(unit, toward)
    return stated_series_text(
        points,
        point=lambda entry: SeriesPoint(entry.time_period, _measure(entry) * factor),
        unit=reading,
        label=label,
        relative=False,
    )


def _cut_lines(
    series_points: Sequence[SeriesPoints[Any]],
    *,
    unit: UnitReading,
    toward: Literal["difference", "sum"],
) -> list[str]:
    """A cut list's one series line from its stated points (`series_point_line`), or
    none when the result states none."""
    points = unkeyed_points(series_points)
    if points is None:
        return []
    return [f"  {series_point_line(points, unit=unit, toward=toward)}"]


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


def _whole_lines(
    points: Sequence[_Point],
    *,
    names: SideNames,
    unit: UnitReading,
    toward: Literal["difference", "sum"],
) -> tuple[list[str], list[tuple[str, int | None]]]:
    """A whole list's summary lines, with each period and the sign of its gap or sum as
    the lines read it. The periods print with their sides (`_summary_lines`) at the
    least widening that keeps their figures in order (`_ordered_periods`); past the
    cap the list reads as its stated points (`_stated_line`), each sign the stated
    one's."""
    if not points:
        return [], []
    periods = _ordered_periods(points, unit=unit, toward=toward)
    if periods is not None:
        lines = _summary_lines(periods, names=names, toward=toward)
        return lines, [(period.period, period.figure.sign) for period in periods]
    stated = _printed_periods(points, unit=unit, toward=toward)
    line = _stated_line(stated, unit=unit, toward=toward)
    return [f"  {line}"], [(period.period, _sign(period.stated)) for period in stated]


def _sign_sentence(signed: Sequence[tuple[str, int | None]], names: SideNames) -> str | None:
    """`Uganda is below Kenya in all 14 years.` when every gap the summary reads has
    one sign: a gap that reads as zero, or as no value, has none."""
    if not signed:
        return None
    signs = {sign for _, sign in signed}
    nouns = period_nouns([period for period, _ in signed])
    every = f"all {counted(len(signed), nouns)}" if len(signed) > 1 else signed[0][0]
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
    signed: list[tuple[str, int | None]] = []
    if whole:
        lines, signed = _whole_lines(
            _points(comparisons.shown), names=names, unit=unit, toward="difference"
        )
    else:
        lines = _cut_lines(result.series_points, unit=unit, toward="difference")
    sections = _closed(heading, lines)
    if whole and signed:
        if (sign := _sign_sentence(signed, names)) is not None:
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
    if sums.complete:
        lines, _ = _whole_lines(_points(sums.shown), names=names, unit=unit, toward="sum")
    else:
        lines = _cut_lines(result.series_points, unit=unit, toward="sum")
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
