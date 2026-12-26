"""The digest of an `aggregate` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from common.reading.figures import (
    RELATIVE_KINDS,
    SeriesPoint,
    UnitReading,
    change_operands,
    series_summary,
)
from dfo_analysis_engine.run.artifact import Exclusion, Time
from dfo_analysis_engine.vocabulary.time_grain import span_label

from analysis_mcp.digest.shared import (
    column_nouns,
    counted,
    counts_only,
    cut_list_sentence,
    finish_sections,
    key_text,
    list_prints,
    printed,
    private_lines,
    result_warnings_block,
    span_text,
    stated_series_text,
    unit_of,
    unshown_pools_lines,
)
from analysis_mcp.summary.models import (
    AggregateFacts,
    GroupSummary,
    unkeyed_points,
)

_PERIOD_COLUMN = "time_period"


def _own_window_differs(summary: GroupSummary, period_label: str | None) -> bool:
    """Whether a group's own periods cover less than the call-wide label every row
    carries. Always true when there is no call-wide label."""
    if period_label is None:
        return True
    return span_label((summary.time_period_min, summary.time_period_max)) != period_label


def _label_text(label: str) -> str:
    """A call-wide period label in words: `2018/2022` reads `2018 to 2022`."""
    start, _, end = label.partition("/")
    return span_text(start, end) if end else label


def _group_line(summary: GroupSummary, *, value: str, period_label: str | None) -> str:
    """One group's line: its label and value, the period a latest, max or min value
    falls in, and its own window where it covers less than the call's and its key
    names no period."""
    window = span_text(summary.time_period_min, summary.time_period_max)
    notes = []
    if summary.value_period is not None:
        notes.append(f"in {summary.value_period}")
    elif (
        all(column != _PERIOD_COLUMN for column, _ in summary.group_key)
        and _own_window_differs(summary, period_label)
        and window != period_label
    ):
        notes.append(window)
    note = f" ({', '.join(notes)})" if notes else ""
    return f"  {key_text(summary.group_key)}: {value}{note}"


def _point(summary: GroupSummary) -> SeriesPoint:
    """A period group as a point of its series: its period and its value."""
    period = next(cell for column, cell in summary.group_key if column == _PERIOD_COLUMN)
    return SeriesPoint(period, summary.value)


def _series_text(
    groups: Sequence[GroupSummary], *, unit: UnitReading
) -> tuple[str, dict[float, str]]:
    """Groups keyed by period alone read as one series over time (`series_summary`):
    its first and latest values, its lowest and highest, and the change between the
    endpoints, each with its period. Returned with each group's value as text, printed
    as the series line prints it: beside the endpoints, the operands of their change
    (`change_operands`). A value beside them prints by the endpoints alone, so each
    period's list line reads as the series line does and the change is the difference
    of the endpoints the list prints."""
    points = sorted(map(_point, groups), key=lambda point: point.period)
    first, latest = points[0], points[-1]
    lowest = min(points, key=lambda point: point.value)
    highest = max(points, key=lambda point: point.value)
    line = series_summary(first=first, latest=latest, lowest=lowest, highest=highest, unit=unit)
    values = [point.value for point in points]
    beside = change_operands(
        first.value,
        latest.value,
        unit=unit,
        relative=unit.kind in RELATIVE_KINDS,
        beside=values,
    ).beside
    return line, {value: figure.text for value, figure in zip(values, beside, strict=True)}


def _reduced(aggregation: str) -> tuple[str, tuple[str, str]]:
    """The heading word and the nouns of an aggregation's values."""
    words = {
        "sum": ("Sum", ("sum", "sums")),
        "mean": ("Mean", ("mean", "means")),
        "max": ("Highest value", ("value", "values")),
        "min": ("Lowest value", ("value", "values")),
        "latest": ("Latest value", ("value", "values")),
        "count": ("Count", ("count", "counts")),
    }
    return words.get(aggregation, (aggregation.capitalize(), ("value", "values")))


def render_aggregate_digest(
    *,
    group_by: Sequence[str],
    aggregation: str,
    result: AggregateFacts,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `AggregateFacts` the analysis runner's reply states) into
    the digest text a successful `aggregate` tool call returns: `Sum by provider, 2024:
    29 sums`, then one line per group when the list is whole, or its count and what it
    varies by. Groups keyed by period alone are one series over time, so the first line
    states it as a trend does: from the list when it is whole (`_series_text`), before
    the list of periods, each period printed as the series line prints it, else from
    the stated series points (`series_points`), before the count. Groups keyed by period
    and other columns are a series per key, and a cut list prints each key's line from
    its points. Coverage reads only below full."""
    word, nouns = _reduced(aggregation)
    unit = unit_of(result.resolved_unit, derived)
    groups = result.group_summaries
    shown = groups.shown
    columns = [column for column in group_by if column != _PERIOD_COLUMN]
    by = ""
    if group_by:
        named = [column_nouns(column)[0] for column in columns]
        if _PERIOD_COLUMN in group_by:
            named.append("period")
        by = f" by {' and '.join(named)}"
    period = f", {_label_text(result.period_label)}" if result.period_label else ""
    values = printed([summary.value for summary in shown], unit=unit)
    sections: list[str] = []
    if not group_by and len(shown) == 1:
        summary = shown[0]
        window = (
            _label_text(result.period_label)
            if result.period_label
            else span_text(summary.time_period_min, summary.time_period_max)
        )
        at = f" in {summary.value_period}" if summary.value_period else ""
        sections.append(f"{word}, {window}: {values[summary.value]}{at}.")
    elif tuple(group_by) == (_PERIOD_COLUMN,) and groups.complete and len(shown) > 1:
        periods = sorted(summary.group_key[0][1] for summary in shown)
        window = period or f", {span_text(periods[0], periods[-1])}"
        line, values = _series_text(shown, unit=unit)
        sections.append(f"{word}{by}{window}: {line}.")
        if list_prints(groups):
            sections.append(f"The {counted(groups.count, nouns)}:")
            sections.extend(
                _group_line(summary, value=values[summary.value], period_label=result.period_label)
                for summary in sorted(shown, key=lambda summary: summary.group_key[0][1])
            )
    elif (
        tuple(group_by) == (_PERIOD_COLUMN,)
        and (points := unkeyed_points(result.series_points)) is not None
        and not groups.complete
    ):
        window = (
            period or f", {span_text(_point(points.first).period, _point(points.latest).period)}"
        )
        sections.append(
            f"{word}{by}{window}: {stated_series_text(points, point=_point, unit=unit)}."
        )
        sections.append(cut_list_sentence(groups.count, nouns, columns=columns, by_period=True))
    elif list_prints(groups):
        sections.append(f"{word}{by}{period}: {counted(groups.count, nouns)}")
        sections.extend(
            _group_line(summary, value=values[summary.value], period_label=result.period_label)
            for summary in shown
        )
    elif columns and _PERIOD_COLUMN in group_by and result.series_points and not counts_only():
        sections.append(f"{word}{by}{period}:")
        sections.extend(
            f"  {stated_series_text(points, point=_point, unit=unit, label=key_text(points.key))}"
            for points in result.series_points
        )
        sections.append(cut_list_sentence(groups.count, nouns, columns=columns, by_period=True))
    else:
        sections.append(f"{word}{by}{period}.")
        sections.append(
            cut_list_sentence(
                groups.count, nouns, columns=columns, by_period=_PERIOD_COLUMN in group_by
            )
        )
    if result.skipped_cell_count:
        sections.append(
            f"{result.skipped_cell_count:,} of {result.expected_cell_count:,} combinations "
            "have no data."
        )
    if aggregation == "sum":
        sections.extend(private_lines(result.pooled_parties.shown, subject="This sum", unit=unit))
        sections.extend(unshown_pools_lines(result.pooled_parties, subject="This sum"))
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    return finish_sections(
        sections, exclusions=exclusions, time=time, derived=derived, units=(unit,)
    )
