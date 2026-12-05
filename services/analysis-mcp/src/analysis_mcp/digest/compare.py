"""The digests of `compare` and `sum_of` results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from common.mcp.echoed_text import truncate_value
from dfo_analysis_engine.artifact import Exclusion, Time
from dfo_analysis_engine.execution_identity import ExecutionIdentity

from analysis_mcp.digest.shared import (
    _MAGNITUDE_SELECTION,
    _artifact_sections,
    _compared_points_places,
    _derived_note,
    _format_number,
    _identity_block,
    _period_range_text,
    _points_text,
    _sides_label,
    _time_line,
    _truncation_note,
    _unit_text,
    result_warnings_block,
)
from analysis_mcp.summary.models import (
    Bounded,
    CompareFacts,
    PeriodComparison,
    PeriodSum,
    SumOfFacts,
)


def _comparison_line(comparison: PeriodComparison, *, points_places: int | None = None) -> str:
    """A compared period's two values and their delta, in percentage points between
    two values of a per-cent kind (`points_places`, `_points_text`)."""
    delta = (
        _format_number(comparison.delta)
        if points_places is None
        else _points_text(comparison.delta, places=points_places)
    )
    return (
        f"  {comparison.time_period}: {_format_number(comparison.left_value)} -> "
        f"{_format_number(comparison.right_value)} (delta {delta})"
    )


def _difference_label(result: CompareFacts) -> str:
    """What an un-keyed `compare` result's StatVar measures, in the order `delta`
    subtracts: right minus left (`_sides_label`)."""
    return _sides_label(result, summed=False, keys=(frozenset(), frozenset()))


def _sum_label(result: SumOfFacts) -> str:
    """What an un-keyed `sum_of` result's StatVar measures, left plus right
    (`_sides_label`)."""
    return _sides_label(result, summed=True, keys=(frozenset(), frozenset()))


def render_compare_digest(
    *,
    result: CompareFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `CompareFacts` the analysis runner's reply
    states) into the digest text a successful `compare` tool call returns. The label line
    names the result's StatVar by what it subtracts (`_difference_label`)."""
    header = (
        f"compare: {result.intersected_periods.count} intersected period(s) "
        f"(left offered {result.left_periods.count}, right offered {result.right_periods.count})"
    )
    label_line = f"stat_var {result.stat_var}: {_difference_label(result)}"

    # The facts hold the periods of largest delta, in chronological order. The
    # periods of smallest delta are left out, and they are often the direct answer
    # to "in which years did these two match?"
    shown = result.period_comparisons.shown
    count = result.period_comparisons.count
    points_places = _compared_points_places(result.left_resolved_unit, result.right_resolved_unit)
    lines = [_comparison_line(comparison, points_places=points_places) for comparison in shown]
    comparisons_block = "\n".join([f"{count} compared period(s):", *lines])
    comparisons_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    coverage_line = (
        f"period overlap: left {result.left_coverage_fraction:.1%}, "
        f"right {result.right_coverage_fraction:.1%} (share of each side's own offered "
        "periods that the other side also covers)"
    )
    unit_line = (
        f"left unit: {_unit_text(result.left_resolved_unit)}, "
        f"right unit: {_unit_text(result.right_resolved_unit)}"
    )

    sections = [header, label_line, comparisons_block, coverage_line, unit_line]
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    sections.extend(_artifact_sections(exclusions=exclusions, time_line=_time_line(time)))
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


def _sum_line(entry: PeriodSum) -> str:
    return (
        f"  {entry.time_period}: {_format_number(entry.left_value)} + "
        f"{_format_number(entry.right_value)} = {_format_number(entry.value)}"
    )


def _left_out_block(result: SumOfFacts) -> str:
    """Each period the sum leaves out, the one side reporting it, named by its
    StatVar, and that side's value there, capped at `LIST_CAP` in period order."""
    count = result.left_out.count
    if not count:
        return "left out of the sum: none; both sides report every period"
    measured = {"left": result.left_stat_vars, "right": result.right_stat_vars}
    shown = result.left_out.shown
    lines = [
        f"  {entry.time_period}: not in the sum; only the {entry.side} side "
        f"({_side_refs(measured[entry.side])}) reports it: {_format_number(entry.value)}"
        for entry in shown
    ]
    block = "\n".join([f"{count} period(s) left out of the sum:", *lines])
    if count > len(shown):
        block += f"\n  ... {count - len(shown)} more left out, in period order"
    return block


def _side_refs(refs: Bounded[str]) -> str:
    """A side's first StatVar ref, and how many more it measured."""
    if not refs.shown:
        return "no StatVar"
    more = f" and {refs.count - 1} more" if refs.count > 1 else ""
    return f"{truncate_value(refs.shown[0])}{more}"


def render_sum_of_digest(
    *,
    result: SumOfFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
    heading: str = "sum_of",
) -> str:
    """Render `result` (the `SumOfFacts` the analysis runner's reply
    states) into the digest text a successful `sum_of` tool call returns, opening with `heading`.
    Each period one side alone reports, which the sum leaves out, is named with that
    side and its value there, straight after the label, so a reader keeping only
    the digest's start still has it. The coverage line states the summed
    span and each side's offered span and coverage."""
    header = (
        f"{heading}: {result.intersected_periods.count} period(s) both sides report "
        f"(left offered {result.left_periods.count}, right offered {result.right_periods.count})"
    )
    label_line = f"stat_var {result.stat_var}: {_sum_label(result)}"

    # The facts hold the periods of largest sum, in chronological order, as
    # `render_compare_digest`'s do.
    shown = result.period_sums.shown
    count = result.period_sums.count
    sums_block = "\n".join([f"{count} summed period(s):", *(_sum_line(entry) for entry in shown)])
    sums_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    coverage_line = (
        f"sum over {_period_range_text(result.intersected_periods)}, the periods both sides "
        f"report (left offered {_period_range_text(result.left_periods)}, right "
        f"{_period_range_text(result.right_periods)}); coverage left "
        f"{result.left_coverage_fraction:.1%}, right {result.right_coverage_fraction:.1%}"
    )

    sections = [header, label_line, _left_out_block(result)]
    sections += [sums_block, coverage_line, f"unit: {_unit_text(result.unit)}"]
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    sections.extend(_artifact_sections(exclusions=exclusions, time_line=_time_line(time)))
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
