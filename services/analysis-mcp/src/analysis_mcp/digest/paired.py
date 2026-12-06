"""The digest of a paired `compare` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_analysis_engine.artifact import Exclusion, Time
from dfo_analysis_engine.execution_identity import ExecutionIdentity

from analysis_mcp.digest.shared import (
    MAGNITUDE_SELECTION,
    compared_points_places,
    finish_sections,
    format_number,
    key_text,
    named,
    pair_text,
    period_range_text,
    points_text,
    result_warnings_block,
    sides_label,
    time_line,
    unit_text,
)
from analysis_mcp.summary.models import KeyPairs, OneSidedPair, PairedCell, PairedFacts


def _paired_label(result: PairedFacts, *, summed: bool, on: Mapping[str, str]) -> str:
    """What a paired result's StatVar measures (`_sides_label`), each side's own key
    columns left out of its entities. `on` is the call's canonical pairing, each
    `data`-side column to the other side's, so the data side keys on `on`'s columns
    and the other side on its values, as dfo-apis reads each side's members."""
    data, other = frozenset(on), frozenset(on.values())
    keys = (data, other) if result.data_side == "left" else (other, data)
    return sides_label(result, summed=summed, keys=keys)


def _paired_line(cell: PairedCell, *, compare: bool, points_places: int | None = None) -> str:
    """A paired cell's two values and their delta or sum; a delta between two values of
    a per-cent kind in percentage points (`points_places`, `_points_text`)."""
    left, right, value = (
        format_number(number) for number in (cell.left_value, cell.right_value, cell.value)
    )
    if compare:
        delta = value if points_places is None else points_text(cell.value, places=points_places)
        return f"  {cell.time_period}: {left} -> {right} (delta {delta})"
    return f"  {cell.time_period}: {left} + {right} = {value}"


def _paired_left_out_lines(result: PairedFacts, *, on: Mapping[str, str]) -> list[str]:
    """A line for the members the result holds no row for, by why, and one for the
    (member, period) pairs one side alone reports, when there are any.

    dfo-apis names a one-sided pair under the `data` side's columns, so the other
    side's pairs are renamed through `on` to that side's own columns, as its
    members with no partner are named."""

    def own(side: str, pair: OneSidedPair) -> OneSidedPair:
        if side == result.data_side:
            return pair
        key = tuple((on.get(column, column), value) for column, value in pair.key)
        return pair.model_copy(update={"key": key})

    dropped = (
        ("of the left side with no partner", result.left_unmatched_keys),
        ("of the right side with no partner", result.right_unmatched_keys),
        ("paired but sharing no period", result.keys_without_shared_period),
    )
    names = [
        f"{keys.count} {why} ({named(keys.shown, key_text, total=keys.count)})"
        for why, keys in dropped
        if keys.count
    ]
    lines = [f"members left out: {'; '.join(names)}"] if names else []
    one_sided = [
        f"only the {side} reports "
        f"{named([own(side, pair) for pair in by_key.shown], pair_text, total=by_key.count)}"
        for side, by_key in (
            ("left", result.left_only_periods),
            ("right", result.right_only_periods),
        )
        if by_key.count
    ]
    if one_sided:
        lines.append(f"pairs left out: {'; '.join(one_sided)}")
    return lines


# The exclusion reasons whose records `_paired_left_out_lines` states: it names each
# list's first `NAMED_CAP` members and how many there are, and the exclusions
# block would name the same first members (`_EXCLUSION_ENTITY_NAME_CAP`). Every member
# stays in the result's structured `exclusions`.
_PAIRED_LEFT_OUT_REASONS = frozenset({"unmatched_key", "period_unmatched"})


def render_paired_digest(
    *,
    result: PairedFacts,
    verb: str,
    on: Mapping[str, str],
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
    heading: str | None = None,
) -> str:
    """Render `result` (the `PairedFacts` of a `compare` or `sum_of` with `on`) into
    the digest text the call returns, opening with `heading`, else `verb`. `on` is
    the call's canonical pairing, each `data`-side column to the other side's.

    What the result leaves out comes straight after the label
    (`_paired_left_out_lines`), as the keyed `share_of` digest places it. The
    cells follow under their members' keys: the `LIST_CAP` cells of largest
    magnitude across every member, which `PairedFacts.cells` already holds, so
    the shown cells are bounded however many members and periods pair.
    """
    compare = verb == "compare"
    shown = result.cells.shown
    grouped: dict[KeyPairs, list[PairedCell]] = {}
    for cell in shown:
        grouped.setdefault(cell.key, []).append(cell)
    header = (
        f"{heading or verb}: {result.member_count} paired member(s), {result.cells.count} "
        "(member, period) cell(s) both sides report"
    )
    label_line = (
        f"stat_var {result.stat_var}: "
        f"{_paired_label(result, summed=not compare, on=on)}, member by member"
    )
    points_places = (
        compared_points_places(result.left_resolved_unit, result.right_resolved_unit)
        if compare
        else None
    )
    cells_block = "\n\n".join(
        "\n".join(
            [
                f"{key_text(key)}:",
                *(
                    _paired_line(cell, compare=compare, points_places=points_places)
                    for cell in cells
                ),
            ]
        )
        for key, cells in grouped.items()
    )
    if (left_out := result.cells.count - len(shown)) > 0:
        cells_block += f"\n  ... {left_out} more cell(s) not shown ({MAGNITUDE_SELECTION})"
    coverage_line = (
        f"over {period_range_text(result.intersected_periods)}, the periods paired members "
        f"share (left offered {period_range_text(result.left_periods)}, right "
        f"{period_range_text(result.right_periods)}); coverage of (member, period) cells: "
        f"left {result.left_coverage_fraction:.1%}, right {result.right_coverage_fraction:.1%}"
    )
    unit_line = (
        f"left unit: {unit_text(result.left_resolved_unit)}, "
        f"right unit: {unit_text(result.right_resolved_unit)}"
        if compare
        else f"unit: {unit_text(result.unit)}"
    )

    sections = [header, label_line, *_paired_left_out_lines(result, on=on)]
    sections += [cells_block, coverage_line, unit_line]
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    return finish_sections(
        sections,
        exclusions=[
            exclusion
            for exclusion in exclusions
            if exclusion.reason not in _PAIRED_LEFT_OUT_REASONS
        ],
        time_line=time_line(time),
        derived=derived,
        op_spec_hash=op_spec_hash,
        content_version=content_version,
        execution_identity=execution_identity,
    )
