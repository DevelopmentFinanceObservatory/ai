"""The digest of a `share_of` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from common.mcp.echoed_text import truncate_value
from common.reading.figures import Printed, SeriesPoint, difference, printed_operands, unit_reading
from common.reading.figures import printed as printed_figure
from common.reading.figures import share as share_of_printed
from dfo_analysis_engine.artifact import Exclusion, Time

from analysis_mcp.digest.shared import (
    cell_name,
    column_nouns,
    counted,
    counts_only,
    coverage_line,
    cut_list_sentence,
    dropped_keys_lines,
    dropped_line_covers,
    finish_sections,
    key_text,
    list_prints,
    percent_unit,
    periods_left_out_lines,
    printed,
    result_warnings_block,
    separated,
    shown_warnings,
    sources_clause,
    span_text,
    stated_series_text,
    two_sided_pooled_lines,
)
from analysis_mcp.summary.models import (
    KeyPairs,
    PeriodShare,
    SeriesPoints,
    ShareOfFacts,
    unkeyed_points,
)


def _measure(ref: str) -> str:
    return truncate_value(ref.removeprefix("dcid:"))


def _measures_differ(result: ShareOfFacts) -> bool:
    """Whether the part and the whole are different measures, such as aid and GNI."""
    return result.numerator_stat_var != result.denominator_stat_var


def _part_name(numerator_entity: Mapping[str, str] | None, result: ShareOfFacts) -> str:
    """The part a share is of, by its cells' labels; else by its measure when the whole
    measures something else; else "The part"."""
    if numerator_entity:
        return separated([cell_name(column, value) for column, value in numerator_entity.items()])
    if _measures_differ(result):
        return _measure(result.numerator_stat_var)
    return "The part"


def _whole_words(result: ShareOfFacts) -> str:
    """The whole: its measure when the part measures something else; in role words,
    `the total across all 74 providers`, when it pools one role's members; else `the
    total`."""
    if _measures_differ(result):
        return _measure(result.denominator_stat_var)
    pooled = result.denominator_pooled.shown
    if len(pooled) == 1 and result.denominator_pooled.complete and not pooled[0].total_count:
        entry = pooled[0]
        return f"the total across all {counted(entry.count, column_nouns(entry.role))}"
    return "the total"


def _share_texts(
    shares: Sequence[PeriodShare], result: ShareOfFacts
) -> dict[tuple[float, float], tuple[Printed, str, str]]:
    """Each share's per cent, part and whole, keyed by its part and whole. A part and a
    whole in one unit print as the operands of their difference (`printed_operands`),
    widening until they differ, so a part below its whole prints below it; in two
    units each prints on its own. A per cent is `share` of the printed part over the
    printed whole, so it agrees with the figures beside it, or the stated per cent
    where either prints as no value or the whole as zero."""
    part_unit = unit_reading(result.numerator_resolved_unit)
    whole_unit = unit_reading(result.denominator_resolved_unit)
    texts: dict[tuple[float, float], tuple[Printed, str, str]] = {}
    for stated in shares:
        pair = (stated.numerator_value, stated.denominator_value)
        if part_unit == whole_unit:
            part, whole = printed_operands(list(pair), unit=part_unit, toward="difference").operands
        else:
            part = printed_figure(pair[0], unit=part_unit)
            whole = printed_figure(pair[1], unit=whole_unit)
        derived = share_of_printed(part, whole)
        if derived.amount is None:
            per_cent = printed_figure(stated.percent, unit=percent_unit())
        else:
            per_cent = derived
        texts[pair] = (per_cent, part.text, whole.text)
    return texts


def _series_text(points: SeriesPoints[PeriodShare], *, label: str | None = None) -> str:
    """A series of shares as its stated points read: the first, the latest, the lowest
    and the highest per cent, and the change in percentage points."""
    return stated_series_text(
        points,
        point=lambda share: SeriesPoint(share.time_period, share.percent),
        unit=percent_unit(),
        label=label,
    )


def _extremes_line(
    points: SeriesPoints[PeriodShare], result: ShareOfFacts, *, first: Printed, latest: Printed
) -> str:
    """The lowest and the highest share of a cut list, from its stated points, each
    printed as `_share_texts` prints a share, and the change from the `first` to the
    `latest` printed per cent (`difference`)."""
    extremes = (points.lowest, points.highest)
    texts = _share_texts(extremes, result)
    low, high = (texts[share.numerator_value, share.denominator_value][0] for share in extremes)
    return (
        f"  lowest {low.text} in {points.lowest.time_period}, highest {high.text} in "
        f"{points.highest.time_period}; change {difference(first, latest).signed}"
    )


def _unkeyed(result: ShareOfFacts, *, part: str) -> list[str]:
    """One sentence for a single share; else a heading and one line per period when the
    list is whole; else the first and the latest, the lowest and the highest when the
    result states the series' points (`series_points`), and the count."""
    shares = result.period_shares
    whole = _whole_words(result)
    listed = list(shares.shown)
    if shares.count == 1 and listed:
        share = listed[0]
        per_cent, part_text, whole_text = _share_texts(listed, result)[
            share.numerator_value, share.denominator_value
        ]
        return [
            f"{part}: {per_cent.text} of {whole} in {share.time_period}, {part_text} of "
            f"{whole_text}."
        ]
    if not list_prints(shares):
        ends = [s for s in (result.first_share, result.latest_share) if s is not None]
        listed = list({share.time_period: share for share in ends}.values())
    if not listed:
        return [f"{part}: {counted(shares.count, ('share', 'shares'))} of {whole}."]
    texts = _share_texts(listed, result)
    lines = [f"{part}'s share of {whole}:"]
    for share in listed:
        per_cent, part_text, whole_text = texts[share.numerator_value, share.denominator_value]
        lines.append(f"  {share.time_period}: {per_cent.text}, {part_text} of {whole_text}")
    points = unkeyed_points(result.series_points)
    if not shares.complete and points is not None and len(listed) == 2:
        first, latest = (texts[s.numerator_value, s.denominator_value][0] for s in listed)
        lines.append(_extremes_line(points, result, first=first, latest=latest))
    if not list_prints(shares):
        span = span_text(listed[0].time_period, listed[-1].time_period)
        lines.append(
            f"  {counted(shares.count, ('share', 'shares'))} in all, {span}; these are the first "
            "and the latest. chart draws them."
        )
    return lines


def _key_line(key: KeyPairs, shares: Sequence[PeriodShare], *, count: int) -> str:
    """One key's first, largest and latest share, or its one share. The per cents the
    line prints are read side by side, so they print as one set (`printed`)."""
    if count == 1:
        share = shares[0]
        alone = printed_figure(share.percent, unit=percent_unit()).text
        return f"  {key_text(key)}: {alone} in {share.time_period}"
    # `max` keeps the earliest of equal shares, as the summary's rule picks it.
    largest = max(shares, key=lambda share: abs(share.percent))
    first, latest = shares[0], shares[-1]
    percents = printed([first.percent, largest.percent, latest.percent], unit=percent_unit())
    return (
        f"  {key_text(key)}: first {percents[first.percent]} ({first.time_period}), largest "
        f"{percents[largest.percent]} ({largest.time_period}), latest "
        f"{percents[latest.percent]} ({latest.time_period})"
    )


def _keyed(result: ShareOfFacts, *, numerator_by: Sequence[str]) -> list[str]:
    shares = result.period_shares
    grouped: dict[KeyPairs, list[PeriodShare]] = {}
    for share in shares.shown:
        grouped.setdefault(share.key, []).append(share)
    counts = {entry.key: entry.count for entry in result.key_share_counts}
    columns = list(numerator_by) or [column for column, _ in next(iter(grouped), ())]
    nouns = column_nouns(columns[0]) if len(columns) == 1 else ("part", "parts")
    whole = _whole_words(result)
    if len(grouped) < result.key_count or counts_only():
        return [
            f"Each {nouns[0]}'s share of {whole}.",
            cut_list_sentence(result.key_count, nouns, columns=columns, by_period=True),
        ]
    lines = [f"Each {nouns[0]}'s share of {whole}:"]
    if not list_prints(shares) and result.series_points:
        lines.extend(
            f"  {_series_text(points, label=key_text(points.key))}"
            for points in result.series_points
        )
        return lines
    lines.extend(
        _key_line(key, held, count=counts.get(key, len(held))) for key, held in grouped.items()
    )
    return lines


def render_share_of_digest(
    *,
    result: ShareOfFacts,
    numerator_entity: Mapping[str, str] | None = None,
    numerator_by: Sequence[str] = (),
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `ShareOfFacts` the analysis runner's reply states) into the
    digest text a successful `share_of` tool call returns.

    An un-keyed call names the part by its label (`numerator_entity`) and the whole in
    role words, with the part's and the whole's values beside each share. A keyed call
    prints each key's first, largest and latest share when every key is shown, each
    key's series from its stated points (`series_points`) in place of them when the
    shares are too many to print, and their count otherwise. What the share leaves out follows the shares."""
    keyed = any(share.key for share in result.period_shares.shown) or bool(numerator_by)
    part = _part_name(numerator_entity, result)
    lines = _keyed(result, numerator_by=numerator_by) if keyed else _unkeyed(result, part=part)
    clause = sources_clause(result, head=lines[0])
    if clause:
        lines[0] = f"{lines[0].rstrip(':.')}{clause}{lines[0][-1] if lines[0][-1] in ':.' else ''}"
    sections = [
        *lines,
        *two_sided_pooled_lines(
            result,
            keyed_roles=frozenset(
                role for share in result.period_shares.shown for role, _ in share.key
            ),
        ),
        *periods_left_out_lines(result),
        *dropped_keys_lines(result),
    ]
    if (coverage := coverage_line(result)) is not None:
        sections.append(coverage)
    if warnings := shown_warnings(result, clause=clause):
        sections.append(result_warnings_block(warnings))
    return finish_sections(
        sections,
        exclusions=[
            exclusion
            for exclusion in exclusions
            if not dropped_line_covers(exclusion, zero_counted=False)
        ],
        time=time,
        derived=derived,
        units=(
            unit_reading(result.numerator_resolved_unit),
            unit_reading(result.denominator_resolved_unit),
        ),
    )
