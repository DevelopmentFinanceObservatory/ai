"""The digest of a `quotient_of` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_analysis_engine.artifact import Exclusion, Time
from dfo_analysis_engine.execution_identity import ExecutionIdentity

from analysis_mcp.digest.shared import (
    MAGNITUDE_SELECTION,
    NO_DENOMINATOR_MATCH,
    NO_SHARED_PERIOD,
    coverage_line,
    dropped_keys_lines,
    dropped_line_covers,
    finish_sections,
    format_number,
    key_text,
    named,
    periods_left_out_lines,
    result_warnings_block,
    shown_warnings,
    side_text,
    sources_clause,
    time_line,
    truncation_note,
    two_sided_pooled_lines,
    unit_text,
)
from analysis_mcp.summary.models import PeriodQuotient, QuotientOfFacts


def _quotient_line(entry: PeriodQuotient) -> str:
    label = f"{key_text(entry.key)}, {entry.time_period}" if entry.key else entry.time_period
    return (
        f"  {label}: {format_number(entry.numerator_value)} / "
        f"{format_number(entry.denominator_value)} = {format_number(entry.quotient)}"
    )


def _quotient_left_out_lines(result: QuotientOfFacts) -> list[str]:
    """One line for each kind of thing the quotient leaves out, when there is
    any: the periods and pairs `_periods_left_out_lines` names, the
    numerator keys the result holds no row for, by why, and cells whose
    denominator sums to zero."""
    lines = periods_left_out_lines(result)
    lines += dropped_keys_lines(
        (
            (NO_DENOMINATOR_MATCH, result.unmatched_keys),
            (NO_SHARED_PERIOD, result.keys_without_shared_period),
            (
                "with a zero denominator in every matched period",
                result.keys_with_zero_denominator,
            ),
        )
    )
    if result.zero_denominator_cell_count:
        zero = result.zero_denominator_periods
        periods = named(zero.shown, total=zero.count)
        lines.append(
            f"zero denominators: {result.zero_denominator_cell_count} matched cell(s) left out, "
            f"the denominator summing to zero there, in {periods}"
        )
    return lines


def render_quotient_of_digest(
    *,
    result: QuotientOfFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
    heading: str = "quotient_of",
) -> str:
    """Render `result` (the `QuotientOfFacts` the analysis runner's reply
    states) into the digest text a successful `quotient_of` tool call returns, opening with
    `heading`.

    Every quotient is a plain number in the composed unit, which the header
    and the quotients' heading both name. What the result leaves out comes
    straight after the label (`_quotient_left_out_lines`), so a reader keeping
    only the digest's start still has it. Quotients are one flat list, each
    line led by its key when the call is keyed, capped by magnitude across
    every (key, period), so a keyed call over many keys and periods stays
    within the same bound as an un-keyed one.
    """
    quotients = result.period_quotients.shown
    count = result.period_quotients.count
    unit_words = unit_text(result.unit)
    keyed = any(entry.key for entry in quotients)
    counted = (
        f"{result.key_count} key(s), {count} matched (key, period) pair(s)"
        if keyed
        else f"{count} matched period(s)"
    )
    head = f"{heading}: {counted}"
    clause = sources_clause(result, head=head)
    header = f"{head}{clause}, in {unit_words}"
    label_line = (
        f"stat_var {result.stat_var}: "
        f"{side_text(result.numerator_stat_var, result.numerator_resolved_unit)} divided by "
        f"{side_text(result.denominator_stat_var, result.denominator_resolved_unit)}"
    )

    # The facts hold the largest quotients across every (key, period), as
    # `render_share_of_digest`'s hold its shares.
    quotients_block = "\n".join(
        [
            f"{count} quotient(s), numerator / denominator, in {unit_words}:",
            *(_quotient_line(entry) for entry in quotients),
        ]
    )
    quotients_block += truncation_note(quotients, count, selection=MAGNITUDE_SELECTION)

    coverage = coverage_line(result, keyed=keyed)

    sections = [header, label_line, *two_sided_pooled_lines(result)]
    sections += _quotient_left_out_lines(result)
    sections += [quotients_block, coverage]
    if warnings := shown_warnings(result, clause=clause):
        sections.append(result_warnings_block(warnings))
    return finish_sections(
        sections,
        exclusions=[exclusion for exclusion in exclusions if not dropped_line_covers(exclusion)],
        time_line=time_line(time),
        derived=derived,
        op_spec_hash=op_spec_hash,
        content_version=content_version,
        execution_identity=execution_identity,
    )
