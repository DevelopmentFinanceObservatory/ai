"""The digest of an `aggregate` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_analysis_engine.artifact import Exclusion, Time
from dfo_analysis_engine.execution_identity import ExecutionIdentity
from dfo_analysis_engine.time_grain import span_label

from analysis_mcp.digest.shared import (
    _MAGNITUDE_SELECTION,
    _artifact_sections,
    _derived_note,
    _format_number,
    _identity_block,
    _key_text,
    _private_lines,
    _rows,
    _time_line,
    _truncation_note,
    _unit_text,
    _unshown_pools_lines,
    result_warnings_block,
)
from analysis_mcp.summary.models import AggregateFacts, GroupSummary


def _time_window_text(summary: GroupSummary) -> str:
    if summary.time_period_min == summary.time_period_max:
        return summary.time_period_min
    return f"{summary.time_period_min}..{summary.time_period_max}"


def _own_window_differs(summary: GroupSummary, period_label: str | None) -> bool:
    """Whether a group's own periods cover less than the call-wide label
    every row carries. Always true when there is no call-wide label."""
    if period_label is None:
        return True
    return span_label((summary.time_period_min, summary.time_period_max)) != period_label


def _group_line(summary: GroupSummary, *, period_label: str | None) -> str:
    """One group's line. The group's own window shows unless it equals the
    call-wide `period_label` the header states."""
    key_text = _key_text(summary.group_key)
    window = f"{_time_window_text(summary)}, " if _own_window_differs(summary, period_label) else ""
    value_text = _format_number(summary.value)
    if summary.value_period is not None:
        value_text = f"{value_text} ({summary.value_period})"
    return f"  {key_text} [{window}{_rows(summary.row_count)}]: {value_text}"


def render_aggregate_digest(
    *,
    group_by: Sequence[str],
    aggregation: str,
    result: AggregateFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `AggregateFacts` the analysis runner's reply
    states) into the digest text a successful `aggregate` tool call returns.

    When every row carries one label (`result.period_label`, set under sum or
    mean with `time_period` outside `group_by`), the header states it once, and a
    group's line carries its own earliest and latest period only when they
    cover less than that label. Otherwise every group's line carries them.
    """
    group_by_text = (
        ", ".join(group_by) if group_by else "(none -- whole frame reduced to one group)"
    )
    header = f"aggregate: {aggregation} grouped by {group_by_text}"
    if result.period_label is not None:
        header += f"; every row's time_period is {result.period_label}"

    # The facts hold the groups of largest magnitude, in
    # the group_key's canonical sort, which the caller did not choose (see this
    # module's docstring). When `group_by` names `time_period`, the group key is
    # the time axis, so the shown years can be a scattered subset of a
    # contiguous run, and a model scanning them reads a gapped chronology as
    # contiguous.
    shown = result.group_summaries.shown
    count = result.group_summaries.count
    group_lines = [_group_line(summary, period_label=result.period_label) for summary in shown]
    groups_block = "\n".join([f"{count} group(s):", *group_lines])
    groups_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    unit_line = f"unit: {_unit_text(result.resolved_unit)}"
    coverage_line = (
        f"coverage: {result.realised_coverage_fraction:.1%} "
        f"({result.present_cell_count}/{result.expected_cell_count} expected grid cells present, "
        f"{result.skipped_cell_count} missing)"
    )

    sections = [header, groups_block, unit_line, coverage_line]
    if aggregation == "sum":
        sections.extend(_private_lines(result.pooled_parties.shown, subject="This sum"))
        sections.extend(_unshown_pools_lines(result.pooled_parties, subject="This sum"))

    if result.warnings:
        sections.append(result_warnings_block(result.warnings))

    if result.period_label is None:
        per_item_note = "each group's own window is on its line"
    elif any(_own_window_differs(summary, result.period_label) for summary in shown):
        per_item_note = "a group whose own periods cover less shows its window on its line"
    else:
        per_item_note = ""
    time_line = _time_line(time, per_item_note=per_item_note)
    sections.extend(_artifact_sections(exclusions=exclusions, time_line=time_line))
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
