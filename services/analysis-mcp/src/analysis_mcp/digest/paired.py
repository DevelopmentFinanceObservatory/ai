"""The digest of a paired `compare` or `sum_of` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from common.reading.figures import unit_reading
from dfo_analysis_engine.run.artifact import Exclusion, Time

from analysis_mcp.digest.compare import series_point_line
from analysis_mcp.digest.shared import (
    SideNames,
    column_nouns,
    counted,
    counts_only,
    cut_list_sentence,
    finish_sections,
    key_text,
    list_prints,
    named,
    pairing_sentence,
    period_range_text,
    points_unit,
    printed,
    result_warnings_block,
    shared_unit,
    side_names,
)
from analysis_mcp.summary.models import KeyPairs, OneSidedPair, PairedCell, PairedFacts

_PERIODS = ("period", "periods")


def _paired_names(result: PairedFacts, *, summed: bool, on: Mapping[str, str]) -> SideNames:
    """How a paired result's sides are named (`side_names`), each side's own key columns
    left out of its entities. `on` is the call's canonical pairing, each `data`-side
    column to the other side's."""
    data, other = frozenset(on), frozenset(on.values())
    keys = (data, other) if result.data_side == "left" else (other, data)
    return side_names(result, summed=summed, keys=keys)


def _left_out_lines(
    result: PairedFacts, *, on: Mapping[str, str], nouns: tuple[str, str]
) -> list[str]:
    """A sentence for the members the result holds no row for, by why, and one for the
    (member, period) pairs one side alone reports, when there are any. A list too long
    to name reads as a count of `nouns`.

    dfo-apis names a one-sided pair under the `data` side's columns, so the other
    side's pairs are renamed through `on` to that side's own columns."""

    def own(side: str, pair: OneSidedPair) -> OneSidedPair:
        if side == result.data_side:
            return pair
        key = tuple((on.get(column, column), value) for column, value in pair.key)
        return pair.model_copy(update={"key": key})

    dropped = (
        ("on the left with no partner", result.left_unmatched_keys),
        ("on the right with no partner", result.right_unmatched_keys),
        ("paired but sharing no period", result.keys_without_shared_period),
    )
    lines = []
    for why, keys in dropped:
        if not keys.count:
            continue
        text = named(keys.shown, key_text, total=keys.count) or counted(keys.count, nouns)
        lines.append(f"Left out, {why}: {text}.")
    for side, by_key in (("left", result.left_only_periods), ("right", result.right_only_periods)):
        if by_key.count:
            pairs = [own(side, pair) for pair in by_key.shown]
            text = named(
                pairs,
                lambda pair: f"{key_text(pair.key)} ({counted(pair.period_count, _PERIODS)})",
                total=by_key.count,
            ) or counted(by_key.count, nouns)
            lines.append(f"Only the {side} side has data for some periods of {text}.")
    return lines


# The exclusion reasons whose records `_left_out_lines` states.
_PAIRED_LEFT_OUT_REASONS = frozenset({"unmatched_key", "period_unmatched"})


def render_paired_digest(
    *,
    result: PairedFacts,
    verb: str,
    on: Mapping[str, str],
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `PairedFacts` of a `compare` or `sum_of` with `on`) into the
    digest text the call returns: what is compared or summed, member by member, the
    periods the members share, and the cells when the list is whole, else each
    member's series from its stated points (`series_points`) and the count."""
    compare = verb == "compare"
    names = _paired_names(result, summed=not compare, on=on)
    cells = result.cells
    nouns = column_nouns(next(iter(on))) if len(on) == 1 else ("member", "members")
    sections = [
        f"{names.label}, {nouns[0]} by {nouns[0]}, {period_range_text(result.intersected_periods)}: "
        f"{counted(result.member_count, nouns)} paired."
    ]
    unit = (
        shared_unit(result.left_resolved_unit, result.right_resolved_unit)
        if compare
        else unit_reading(result.unit)
    )
    if list_prints(cells):
        grouped: dict[KeyPairs, list[PairedCell]] = {}
        for cell in cells.shown:
            grouped.setdefault(cell.key, []).append(cell)
        value_unit, scale, points_word = points_unit(unit) if compare else (unit, 1.0, "")
        values = printed([cell.value * scale for cell in cells.shown], unit=value_unit)
        for key, held in grouped.items():
            sections.append(f"  {key_text(key)}:")
            sections.extend(
                f"    {cell.time_period}: {values[cell.value * scale]}{points_word}"
                for cell in held
            )
    else:
        if result.series_points and not counts_only():
            toward = "difference" if compare else "sum"
            sections.extend(
                f"  {series_point_line(points, label=key_text(points.key), unit=unit, toward=toward)}"
                for points in result.series_points
            )
        word = ("difference", "differences") if compare else ("sum", "sums")
        sections.append(cut_list_sentence(cells.count, word, columns=list(on), by_period=True))
    sections.extend(_left_out_lines(result, on=on, nouns=nouns))
    if (pairing := pairing_sentence(result)) is not None:
        sections.append(pairing)
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    return finish_sections(
        sections,
        exclusions=[e for e in exclusions if e.reason not in _PAIRED_LEFT_OUT_REASONS],
        time=time,
        derived=derived,
        units=(unit,),
    )
