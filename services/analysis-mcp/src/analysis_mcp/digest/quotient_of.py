"""The digest of a `quotient_of` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from common.mcp.echoed_text import truncate_value
from common.reading.figures import unit_reading
from dfo_analysis_engine.artifact import Exclusion, Time

from analysis_mcp.digest.shared import (
    counted,
    coverage_line,
    cut_list_sentence,
    dropped_keys_lines,
    dropped_line_covers,
    finish_sections,
    key_text,
    list_prints,
    named,
    period_nouns,
    periods_left_out_lines,
    printed,
    result_warnings_block,
    shown_warnings,
    sources_clause,
    two_sided_pooled_lines,
)
from analysis_mcp.summary.models import QuotientOfFacts

_QUOTIENTS = ("quotient", "quotients")


def _left_out_lines(result: QuotientOfFacts) -> list[str]:
    """One sentence for each kind of thing the quotient leaves out, when there is any:
    the periods and pairs one side alone reports, the keys the result holds no row for,
    by why, and cells whose denominator is zero."""
    lines = periods_left_out_lines(result)
    lines += dropped_keys_lines(result, zero_whole=result.keys_with_zero_denominator)
    if result.zero_denominator_cell_count:
        zero = result.zero_denominator_periods
        where = named(zero.shown, total=zero.count) or counted(zero.count, period_nouns(zero.shown))
        lines.append(
            f"{counted(result.zero_denominator_cell_count, ('value', 'values'))} with a "
            f"denominator of zero, in {where}, are left out."
        )
    return lines


def render_quotient_of_digest(
    *,
    result: QuotientOfFacts,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `QuotientOfFacts` the analysis runner's reply states) into
    the digest text a successful `quotient_of` tool call returns: the composed unit the
    quotients are in, then one line per quotient when the list is whole, else their
    count, then what the result leaves out."""
    quotients = result.period_quotients
    unit = unit_reading(result.unit)
    clause = sources_clause(result, head="Quotients")
    # The sources come before the unit, so a unit of any length leaves them in the lead.
    head = f"Quotients{clause}, in {truncate_value(unit.label)}"
    sections: list[str] = []
    if list_prints(quotients):
        sections.append(f"{head}: {counted(quotients.count, _QUOTIENTS)}")
        values = printed([entry.quotient for entry in quotients.shown], unit=unit)
        sections.extend(
            f"  {key_text(entry.key) + ', ' if entry.key else ''}{entry.time_period}: "
            f"{values[entry.quotient]}"
            for entry in quotients.shown
        )
    else:
        sections.append(f"{head}.")
        columns = list(dict.fromkeys(c for entry in quotients.shown for c, _ in entry.key))
        sections.append(
            cut_list_sentence(quotients.count, _QUOTIENTS, columns=columns, by_period=True)
        )
    sections += two_sided_pooled_lines(result)
    sections += _left_out_lines(result)
    if (coverage := coverage_line(result)) is not None:
        sections.append(coverage)
    if warnings := shown_warnings(result, clause=clause):
        sections.append(result_warnings_block(warnings))
    return finish_sections(
        sections,
        exclusions=[
            exclusion
            for exclusion in exclusions
            if not dropped_line_covers(exclusion, zero_counted=True)
        ],
        time=time,
        derived=derived,
    )
