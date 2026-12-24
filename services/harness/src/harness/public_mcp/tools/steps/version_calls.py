"""The analysis calls `top_n`, `change_over` or `total_by` sends over a frame of a `/v2`
dataset version.

dfo-apis states no move facts over such a frame: it judges a calculation when it is asked
for it, and refuses one whose values do not add up or whose periods hold too little data. So
`version_calls` writes them from the frame's own dimensions (`describe_frame`) and the
model's words, and decides nothing about the values.

- `top_n` ranks one side in the latest year, or over the window named, and sums the other
  sides of the frame away. A window with no end runs to the latest year. One with no start is
  refused, unless it ends in the latest year: version 1 counted the start from there too, and
  a ranking of one year would read as one of a span.
- `change_over` compares the first year held with the latest one, or the two years named,
  for each line of the frame or each member of one side. Several measures are summed per year
  first.
- `total_by` sums per period, by the sides named.

The latest year is stated as such, so the derived dataset follows the data, and dfo-apis
picks it as the last year that half of the series report.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from harness.public_mcp.catalogue import TopN
from harness.public_mcp.ops.stated import (
    MOVE_UNSTATED,
    TIME_PERIOD,
    PickedCall,
    PickRefusal,
    Verb,
    resolve,
)
from harness.public_mcp.tools.chart.words import FrameView

_LATEST = {"anchor": "latest", "offset": 0}
_STAT_VAR = "stat_var"
_MEASURED_BY = "stat_var_"
_YEAR = re.compile(r"[0-9]{4}")


def version_calls(
    op: str, args: Mapping[str, Any], view: FrameView
) -> tuple[PickedCall, ...] | PickRefusal:
    """The calls the macro `op` sends for the model's `args` over the frame `view` describes,
    every argument but the frame, or why it sends none. The first reads the frame, and each
    other the result of the one before it."""
    match op:
        case "top_n":
            return _ranked(args, view)
        case "change_over":
            return _changed(args, view)
        case "total_by":
            return _summed(args, view)
    raise ValueError(f"{op!r} is no macro that expands to calls")


def side_column(word: str, view: FrameView) -> str | PickRefusal:
    """The column of `view` that `word` names, among those that name the frame's series."""
    return resolve(word, _sides(view))


def _sides(view: FrameView) -> list[str]:
    return [name for name in view.series_dims() if name != _STAT_VAR]


def _plural(view: FrameView) -> list[str]:
    return [dim.name for dim in view.plural_dims() if dim.name != _STAT_VAR]


def _ranked(args: Mapping[str, Any], view: FrameView) -> tuple[PickedCall, ...] | PickRefusal:
    column = side_column(args["by"], view)
    if isinstance(column, PickRefusal):
        return column
    start, end = args.get("window_start"), args.get("window_end")
    end = _LATEST if end is None else end
    if start is None and end != _LATEST:
        return PickRefusal(
            code=MOVE_UNSTATED,
            message="window_end alone does not say where the ranking starts. Name window_start "
            "too, the same year for a ranking of that one year.",
            fix={"verb": "rank"},
        )
    start = _LATEST if start is None else start
    arguments = {
        "rank_by": [column],
        "window_start": _bound(start),
        "window_end": _bound(end),
        "limit": int(args.get("n", TopN.model_fields["n"].default)),
    }
    if _bound(start) != _bound(end) or set(_plural(view)) - {column}:
        arguments["aggregation"] = "sum"
    return (_picked("rank", arguments, args),)


def _changed(args: Mapping[str, Any], view: FrameView) -> tuple[PickedCall, ...] | PickRefusal:
    measures = view.dimensions.get(_STAT_VAR)
    several = measures is not None and measures.total_count > 1
    # A `stat_var_` column tells the measures apart, which their sum adds up.
    sides = [name for name in _plural(view) if not (several and name.startswith(_MEASURED_BY))]
    entity_by = sides
    if args.get("by") is not None:
        column = side_column(args["by"], view)
        if isinstance(column, PickRefusal):
            return column
        entity_by = [column]
    start, end = args.get("window_start"), args.get("window_end")
    if start is None:
        if view.coverage is None or not _YEAR.fullmatch(view.coverage[0]):
            return PickRefusal(
                code=MOVE_UNSTATED,
                message="This frame holds no calendar year to start from. Name window_start "
                "and window_end.",
                fix={"verb": "growth"},
            )
        start = view.coverage[0]
    arguments = {
        "entity_by": entity_by,
        "window_start": _bound(start),
        "window_end": _bound(_LATEST if end is None else end),
        "change": args.get("change") or "relative",
    }
    growth = _picked("growth", arguments, args)
    if not several:
        return (growth,)
    grouped = [*dict.fromkeys([*sides, *entity_by]), TIME_PERIOD]
    summed = PickedCall(verb="aggregate", arguments={"group_by": grouped, "aggregation": "sum"})
    return summed, growth


def _summed(args: Mapping[str, Any], view: FrameView) -> tuple[PickedCall, ...] | PickRefusal:
    columns: list[str] = []
    for word in args.get("by") or ():
        column = resolve(word, [*_sides(view), TIME_PERIOD])
        if isinstance(column, PickRefusal):
            return column
        columns.append(column)
    sides = [column for column in dict.fromkeys(columns) if column != TIME_PERIOD]
    arguments = {"group_by": [*sides, TIME_PERIOD], "aggregation": "sum"}
    return (_picked("aggregate", arguments, args),)


def _picked(verb: Verb, arguments: dict[str, Any], args: Mapping[str, Any]) -> PickedCall:
    if args.get("place_level") is not None:
        arguments["place_level"] = args["place_level"]
    return PickedCall(verb=verb, arguments=arguments)


def _bound(year: Any) -> Any:
    """A window bound as a verb takes it: a calendar year as text, a relative one as it is."""
    return str(year) if isinstance(year, int) else year
