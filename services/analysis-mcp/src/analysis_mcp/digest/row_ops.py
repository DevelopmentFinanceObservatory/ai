"""The digests of `join` and `filter` results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_analysis_engine.artifact import Exclusion, Time
from dfo_analysis_engine.execution_identity import ExecutionIdentity

from analysis_mcp.digest.shared import (
    _MAGNITUDE_SELECTION,
    _artifact_sections,
    _derived_note,
    _format_number,
    _identity_block,
    _key_text,
    _time_line,
    _truncation_note,
    _unit_text,
    result_warnings_block,
)
from analysis_mcp.summary.models import FilterFacts, FilterRowSummary, JoinFacts, MatchedKey


def _matched_key_line(matched: MatchedKey) -> str:
    key_text = _key_text(matched.key)
    return (
        f"  {key_text} [{matched.time_period}]: left={_format_number(matched.left_value)}, "
        f"right={_format_number(matched.right_value)}"
    )


def render_join_digest(
    *,
    result: JoinFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `JoinFacts` the analysis runner's reply
    states) into the digest text a successful `join` tool call returns."""
    join_keys_text = (
        ", ".join(
            left if left == right else f"{left}={right}"
            for left, right in zip(
                result.join_keys.shown, result.right_key_columns.shown, strict=True
            )
        )
        or "(none -- time_period only)"
    )
    if not result.join_keys.complete:
        join_keys_text += f" and {result.join_keys.count - len(result.join_keys.shown)} more"
    header = (
        f"join: on {join_keys_text} + time_period, {result.matched_keys.count} matched key(s) "
        f"({result.left_dropped_key_count} left-only, {result.right_dropped_key_count} "
        "right-only, dropped)"
    )

    # `JoinFacts` holds the keys the digest shows, ties broken to the earlier key.
    shown = result.matched_keys.shown
    count = result.matched_keys.count
    lines = [_matched_key_line(matched) for matched in shown]
    matches_block = "\n".join([f"{count} matched key(s):", *lines])
    matches_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    left_unit_text = _unit_text(result.left_resolved_unit)
    right_unit_text = _unit_text(result.right_resolved_unit)
    unit_line = f"left unit: {left_unit_text}, right unit: {right_unit_text}"

    sections = [header, matches_block, unit_line]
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


def _filter_row_line(summary: FilterRowSummary) -> str:
    key_text = _key_text(summary.row_key)
    unit_text = _unit_text(summary.unit)
    return f"  {key_text}: {_format_number(summary.value)} [{unit_text}]"


def render_filter_digest(
    *,
    predicate_count: int,
    result: FilterFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `FilterFacts` the analysis runner's reply
    states) into the digest text a successful `filter` tool call returns."""
    header = (
        f"filter: {predicate_count} predicate(s) applied, {result.kept_row_count}/"
        f"{result.total_row_count} row(s) kept ({result.dropped_row_count} dropped)"
    )

    # Magnitude, not positional: `kept_row_summaries` is ordered by the
    # frame grammar's grain order, not a criterion the caller stated. A
    # predicate filters by a threshold, not by magnitude, so there is no
    # caller-stated ordering to preserve here. `FilterFacts` holds the rows the
    # summary shows.
    shown = result.kept_row_summaries.shown
    count = result.kept_row_summaries.count
    lines = [_filter_row_line(summary) for summary in shown]
    rows_block = "\n".join([f"{count} kept row(s):", *lines])
    rows_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    sections = [header, rows_block]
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
