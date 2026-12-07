"""The digest of a `share_of` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from common.mcp.echoed_text import truncate_value
from common.reading.figures import printed as printed_figure
from common.reading.figures import share as share_of_printed
from common.reading.figures import unit_reading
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
    printed_values,
    result_warnings_block,
    separated,
    shown_warnings,
    sources_clause,
    span_text,
    two_sided_pooled_lines,
)
from analysis_mcp.summary.models import KeyPairs, PeriodShare, ShareOfFacts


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
) -> tuple[dict[tuple[float, float], str], dict[float, str], dict[float, str]]:
    """Each share's per cent, part value and whole value, each value printed once. A
    per cent is `share` of the printed part over the printed whole, so it agrees with
    the figures beside it; per cents are keyed by their part and whole."""
    parts = printed_values(
        [share.numerator_value for share in shares],
        unit=unit_reading(result.numerator_resolved_unit),
    )
    wholes = printed_values(
        [share.denominator_value for share in shares],
        unit=unit_reading(result.denominator_resolved_unit),
    )
    stated = {(s.numerator_value, s.denominator_value): s.percent for s in shares}

    def per_cent(pair: tuple[float, float]) -> str:
        """The printed part over the printed whole, or the stated per cent where either
        prints as no value or the whole as zero."""
        derived = share_of_printed(parts[pair[0]], wholes[pair[1]])
        if derived.amount is None:
            return printed_figure(stated[pair], unit=percent_unit()).text
        return derived.text

    return (
        {pair: per_cent(pair) for pair in stated},
        {value: printed.text for value, printed in parts.items()},
        {value: printed.text for value, printed in wholes.items()},
    )


def _unkeyed(result: ShareOfFacts, *, part: str) -> list[str]:
    """One sentence for a single share; else a heading and one line per period when the
    list is whole, or the first and the latest and the count."""
    shares = result.period_shares
    whole = _whole_words(result)
    listed = list(shares.shown)
    if shares.count == 1 and listed:
        share = listed[0]
        percents, parts, wholes = _share_texts(listed, result)
        return [
            f"{part}: {percents[share.numerator_value, share.denominator_value]} of {whole} in "
            f"{share.time_period}, "
            f"{parts[share.numerator_value]} of {wholes[share.denominator_value]}."
        ]
    if not list_prints(shares):
        ends = [s for s in (result.first_share, result.latest_share) if s is not None]
        listed = list({share.time_period: share for share in ends}.values())
    if not listed:
        return [f"{part}: {counted(shares.count, ('share', 'shares'))} of {whole}."]
    percents, parts, wholes = _share_texts(listed, result)
    lines = [f"{part}'s share of {whole}:"]
    lines.extend(
        f"  {share.time_period}: {percents[share.numerator_value, share.denominator_value]}, "
        f"{parts[share.numerator_value]} of {wholes[share.denominator_value]}"
        for share in listed
    )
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
    prints each key's first, largest and latest share when every key is shown, and
    their count otherwise. What the share leaves out follows the shares."""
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
