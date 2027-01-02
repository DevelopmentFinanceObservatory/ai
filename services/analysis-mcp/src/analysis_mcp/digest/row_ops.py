"""The digests of `join` and `filter` results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from common.reading.figures import UnitReading, unit_reading
from common.reading.figures import printed as printed_figure
from common.reading.lists import joined
from dfo_analysis_engine.run.artifact import Exclusion, Time
from dfo_analysis_engine.vocabulary.place_type import TYPED_ROLES, enrichment_role
from dfo_client_contract.analysis_summary import NAMED_CAP
from dfo_frame_grammar.grammar import UnitCell

from analysis_mcp.digest.shared import (
    axes_text,
    cell_name,
    column_nouns,
    counted,
    cut_list_sentence,
    dropped_line_covers,
    finish_sections,
    key_text,
    list_prints,
    listed,
    printed,
    result_warnings_block,
    separated,
)
from analysis_mcp.summary.models import FilterFacts, FilterRowSummary, JoinFacts

_ROWS = ("row", "rows")
_STAT_VAR_COLUMN = "stat_var"
_MATCHES = ("matched member", "matched members")
_THRESHOLD_WORDS = {
    "gt": "above",
    "gte": "at least",
    "lt": "below",
    "lte": "at most",
    "eq": "equal to",
    "ne": "other than",
}


def render_join_digest(
    *,
    result: JoinFacts,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `JoinFacts` the analysis runner's reply states) into the
    digest text a successful `join` tool call returns: what the sides were joined on,
    how many members matched and were dropped, all on the first line ahead of what the
    matches vary by, so a step line that keeps only the start of the first line keeps
    them, then the matches when the list is whole. The engine's own warning of the dropped keys
    (`_dropped_warning`) is left out, since the first line states them."""
    keys = result.join_keys
    columns = list(keys.shown)
    nouns = [column_nouns(column)[0] for column in columns]
    if keys.count > len(columns):
        nouns.append(f"{keys.count - len(columns):,} more")
    on = f"{joined(nouns)} and period" if nouns else "period"
    matched = result.matched_keys
    listed = list_prints(matched)
    axes = "" if listed else axes_text(columns, by_period=True)
    head = f"Joined on {on}: {counted(matched.count, _MATCHES)}"
    left, right = result.left_dropped_key_count, result.right_dropped_key_count
    if left or right:
        head += f"; {left:,} on the left only and {right:,} on the right only are dropped"
    head += "."
    if axes:
        head += f" The matches vary {axes}; top_n ranks them and chart draws them."
    elif not listed:
        head += " top_n ranks the matches and chart draws them."
    sections = [head]
    if listed:
        left_values = printed(
            [entry.left_value for entry in matched.shown],
            unit=unit_reading(result.left_resolved_unit),
        )
        right_values = printed(
            [entry.right_value for entry in matched.shown],
            unit=unit_reading(result.right_resolved_unit),
        )
        sections.extend(
            f"  {key_text(entry.key)}, {entry.time_period}: left "
            f"{left_values[entry.left_value]}, right {right_values[entry.right_value]}"
            for entry in matched.shown
        )
    if warnings := [w for w in result.warnings if w != _dropped_warning(left, right)]:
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
            unit_reading(result.left_resolved_unit),
            unit_reading(result.right_resolved_unit),
        ),
    )


def _dropped_warning(left: int, right: int) -> str:
    """The warning the engine raises for keys one side of an inner join lacks
    (`dfo_analysis_engine.verbs.join`), word for word, which the digest states as its
    dropped sentence."""
    return (
        f"{left} left-side and {right} right-side key(s) "
        "had no match on the other side and were dropped (inner join)."
    )


def _predicate_text(predicate: Mapping[str, Any], *, unit: UnitReading) -> str:
    """One predicate in words: `the value is at least US$100 million`, `the provider is
    Germany or France`, `the place is a Country`."""
    column = str(predicate.get("column", ""))
    noun = "value" if column == "value" else column_nouns(column)[0]
    match predicate.get("kind"):
        case "ordered_threshold":
            value = predicate.get("value")
            shown = (
                printed_figure(float(value), unit=unit).text
                if column == "value" and isinstance(value, int | float)
                else str(value)
            )
            return f"the {noun} is {_THRESHOLD_WORDS.get(str(predicate.get('op')), '')} {shown}"
        case "category_match":
            values = [str(value) for value in predicate.get("values") or ()]
            names = (
                listed([cell_name(column, value) for value in values], conjunction="or")
                if len(values) <= NAMED_CAP
                else f"one of {len(values)} values"
            )
            return f"the {noun} is {names}"
        case "place_level":
            return f"the place is a {predicate.get('level')}"
    return f"the {noun} passes the filter"


def _coordinates(rows: Sequence[FilterRowSummary], *, whole: bool = True) -> list[str]:
    """The key columns a kept row reads by: those whose cell differs between `rows`,
    else, for rows that differ in none, every one but the measure. `rows` that are only
    the head of the kept rows (`whole` false) cannot show which columns stay fixed, so
    every column but a measure they share is kept. A party's kind, class and whole flag
    and a place's types (`enrichment_role`) describe a cell another column names, so no
    row reads by them."""
    columns = [
        column
        for column in dict.fromkeys(column for row in rows for column, _ in row.row_key)
        if enrichment_role(column, roles=TYPED_ROLES) is None
    ]
    cells = [dict(row.row_key) for row in rows]
    varying = [column for column in columns if len({cell.get(column) for cell in cells}) > 1]
    if not whole:
        return [column for column in columns if column != _STAT_VAR_COLUMN or column in varying]
    return varying or [column for column in columns if column != _STAT_VAR_COLUMN] or columns


def _row_text(row: FilterRowSummary, columns: Sequence[str]) -> str:
    """A kept row as the labels of its cells in `columns` (`_coordinates`), `separated`."""
    cells = dict(row.row_key)
    return separated([cell_name(column, cells[column]) for column in columns if column in cells])


def render_filter_digest(
    *,
    predicates: Sequence[Mapping[str, Any]] = (),
    result: FilterFacts,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `FilterFacts` the analysis runner's reply states) into the
    digest text a successful `filter` tool call returns: `Kept 12 of 90 rows where the
    value is at least US$100 million:`, then the rows when the list is whole, else their
    count and what they vary by. A row reads as the labels of the cells it differs from
    the other kept rows by (`_coordinates`), and the values a `category_match` keeps read
    in the order the predicate lists them."""
    rows = result.kept_row_summaries
    by_unit: dict[UnitCell | None, list[float]] = {}
    for row in rows.shown:
        by_unit.setdefault(row.unit, []).append(row.value)
    units = {cell: unit_reading(cell) for cell in by_unit}
    # A threshold reads in the kept rows' unit only when they share one.
    unit = next(iter(units.values())) if len(units) == 1 else unit_reading(None)
    where = joined([_predicate_text(predicate, unit=unit) for predicate in predicates])
    head = f"Kept {result.kept_row_count:,} of {counted(result.total_row_count, _ROWS)}"
    head += f" where {where}" if where else ""
    sections: list[str] = []
    if list_prints(rows) and rows.count:
        sections.append(f"{head}:")
        values = {cell: printed(group, unit=units[cell]) for cell, group in by_unit.items()}
        columns = _coordinates(rows.shown)
        sections.extend(
            f"  {_row_text(row, columns)}: {values[row.unit][row.value]}" for row in rows.shown
        )
    else:
        sections.append(f"{head}.")
        if rows.count:
            columns = _coordinates(rows.shown, whole=rows.complete)
            sections.append(cut_list_sentence(rows.count, _ROWS, columns=columns))
    return finish_sections(
        sections,
        exclusions=[exclusion for exclusion in exclusions if exclusion.reason != "predicate"],
        time=time,
        derived=derived,
        units=tuple(units.values()) or (unit,),
    )
