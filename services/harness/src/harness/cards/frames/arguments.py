from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.materialisation.frame_name import KIND_COLUMNS, WITHOUT_PARTY_TOTALS
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS
from data_mcp.frames.register import complete_rendering

# The `options.groupby` `get_data` sends for `stat_vars: "sum"`
# (`data_mcp.get_data.mint._SUM_STAT_VARS_GROUPBY`).
_SUM_GROUPBY = {"by": ["time_period"], "op": "sum"}


def frame_arguments(rendering: Mapping[str, Any]) -> dict[str, Any] | None:
    """The `get_data` arguments, `spec_id` and `scope` aside, that mint
    `rendering`, a retrieval's data artifact rendering; `None` for one no call
    of `get_data` sends.

    `get_data` sends the default options (`DEFAULT_MINT_OPTIONS`), a groupby
    for `stat_vars: "sum"` or for a `breakdown`, the kind columns for
    `without_party_totals` and that option itself, and an enrichment for
    `place_types`, which the rendering names by the columns apis resolved it
    to: any column beyond the kind columns. A rendering apis linked after a
    failed metadata read (`metadata: "incomplete"`) maps as its complete one."""
    rest = complete_rendering(rendering)
    for key, value in DEFAULT_MINT_OPTIONS.items():
        if rest.pop(key, None) != value:
            return None
    args: dict[str, Any] = {}
    groupby = rest.pop("groupby", None)
    if groupby == _SUM_GROUPBY:
        args["stat_vars"] = "sum"
    elif groupby is not None:
        breakdown = _breakdown(groupby)
        if breakdown is None:
            return None
        args["breakdown"] = breakdown
    without_totals = rest.pop(WITHOUT_PARTY_TOTALS, False)
    if without_totals not in (True, False):
        return None
    if without_totals:
        args["without_party_totals"] = True
    columns = rest.pop("columns", None)
    if columns is not None:
        if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
            return None
        if not set(columns) <= set(KIND_COLUMNS):
            args["place_types"] = True
        elif not without_totals:
            return None
    return None if rest else args


def _breakdown(groupby: Any) -> dict[str, Any] | None:
    """The `breakdown` argument whose `options.groupby` is `groupby`
    (`data_mcp.get_data.models.Breakdown`), or `None`."""
    if not isinstance(groupby, Mapping) or set(groupby) != {"by", "op", "levels"}:
        return None
    levels = groupby["levels"]
    if groupby["op"] != "sum" or not isinstance(levels, Mapping) or len(levels) != 1:
        return None
    ((code_system, level),) = levels.items()
    if not isinstance(level, int) or groupby["by"] != sorted(["time_period", code_system]):
        return None
    return {"code_system": code_system, "level": level}
