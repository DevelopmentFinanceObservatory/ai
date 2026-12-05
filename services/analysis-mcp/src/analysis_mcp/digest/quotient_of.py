"""The digest of a `quotient_of` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_analysis_engine.artifact import Exclusion, Time
from dfo_analysis_engine.execution_identity import ExecutionIdentity

from analysis_mcp.digest.shared import (
    _MAGNITUDE_SELECTION,
    _NO_DENOMINATOR_MATCH,
    _NO_SHARED_PERIOD,
    _artifact_sections,
    _coverage_line,
    _derived_note,
    _dropped_keys_lines,
    _dropped_line_covers,
    _format_number,
    _identity_block,
    _key_text,
    _named,
    _periods_left_out_lines,
    _shown_warnings,
    _side_text,
    _sources_clause,
    _time_line,
    _truncation_note,
    _two_sided_pooled_lines,
    _unit_text,
    result_warnings_block,
)
from analysis_mcp.summary.models import PeriodQuotient, QuotientOfFacts


def _quotient_line(entry: PeriodQuotient) -> str:
    label = f"{_key_text(entry.key)}, {entry.time_period}" if entry.key else entry.time_period
    return (
        f"  {label}: {_format_number(entry.numerator_value)} / "
        f"{_format_number(entry.denominator_value)} = {_format_number(entry.quotient)}"
    )


def _quotient_left_out_lines(result: QuotientOfFacts) -> list[str]:
    """One line for each kind of thing the quotient leaves out, when there is
    any: the periods and pairs `_periods_left_out_lines` names, the
    numerator keys the result holds no row for, by why, and cells whose
    denominator sums to zero."""
    lines = _periods_left_out_lines(result)
    lines += _dropped_keys_lines(
        (
            (_NO_DENOMINATOR_MATCH, result.unmatched_keys),
            (_NO_SHARED_PERIOD, result.keys_without_shared_period),
            (
                "with a zero denominator in every matched period",
                result.keys_with_zero_denominator,
            ),
        )
    )
    if result.zero_denominator_cell_count:
        zero = result.zero_denominator_periods
        periods = _named(zero.shown, total=zero.count)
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
    unit_text = _unit_text(result.unit)
    keyed = any(entry.key for entry in quotients)
    counted = (
        f"{result.key_count} key(s), {count} matched (key, period) pair(s)"
        if keyed
        else f"{count} matched period(s)"
    )
    head = f"{heading}: {counted}"
    clause = _sources_clause(result, head=head)
    header = f"{head}{clause}, in {unit_text}"
    label_line = (
        f"stat_var {result.stat_var}: "
        f"{_side_text(result.numerator_stat_var, result.numerator_resolved_unit)} divided by "
        f"{_side_text(result.denominator_stat_var, result.denominator_resolved_unit)}"
    )

    # The facts hold the largest quotients across every (key, period), as
    # `render_share_of_digest`'s hold its shares.
    quotients_block = "\n".join(
        [
            f"{count} quotient(s), numerator / denominator, in {unit_text}:",
            *(_quotient_line(entry) for entry in quotients),
        ]
    )
    quotients_block += _truncation_note(quotients, count, selection=_MAGNITUDE_SELECTION)

    coverage_line = _coverage_line(result, keyed=keyed)

    sections = [header, label_line, *_two_sided_pooled_lines(result)]
    sections += _quotient_left_out_lines(result)
    sections += [quotients_block, coverage_line]
    if warnings := _shown_warnings(result, clause=clause):
        sections.append(result_warnings_block(warnings))
    sections.extend(
        _artifact_sections(
            exclusions=[
                exclusion for exclusion in exclusions if not _dropped_line_covers(exclusion)
            ],
            time_line=_time_line(time),
        )
    )
    derived_note = _derived_note(derived)
    if derived_note is not None:
        sections.append(derived_note)
    sections.append(
        _identity_block(
            op_spec_hash=op_spec_hash,
            content_version=content_version,
            execution_identity=execution_identity,
        )
    )
    return "\n\n".join(sections)
