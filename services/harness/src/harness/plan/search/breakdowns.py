"""How a retrieval broken down by a classification reads its source."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from harness.plan.search.families import (
    UnreadSlotBindingError,
    bound_codes,
    is_family,
    varies_along,
)
from harness.plan.terms.records import Breakdown, BreakdownDimension
from harness.plan.terms.workflow import SelectedSource

# Also the axis a source's family varies along, and the suffix of its `stat_var_` frame column.
BREAKDOWN_CODE_SYSTEMS: Mapping[BreakdownDimension, str] = {
    BreakdownDimension.SECTOR: "crsPurpose",
}


def breakdown_column(breakdown: Breakdown) -> str:
    return f"stat_var_{BREAKDOWN_CODE_SYSTEMS[breakdown.dimension]}"


def breakdown_system(column: str) -> str | None:
    return next(
        (system for system in BREAKDOWN_CODE_SYSTEMS.values() if column == f"stat_var_{system}"),
        None,
    )


def leaf_code(dimension: BreakdownDimension, source: SelectedSource) -> str | None:
    """The one code `source`'s definition names, where the graph has no code below it to break down
    by.
    """
    try:
        codes = bound_codes(source, BREAKDOWN_CODE_SYSTEMS[dimension])
    except UnreadSlotBindingError:
        return None
    return codes[0] if len(codes) == 1 and codes[0] in source.leaf_codes else None


def unsplit_code(dimension: BreakdownDimension, source: SelectedSource) -> str | None:
    """The one code `source`'s definition names, where all its amounts are under that code alone.

    The graph has codes below it, but the source's total has no parts. A list of axes without the
    system's shows nothing, since a stored part can predate `OpenAxis.bound`.
    """
    code_system = BREAKDOWN_CODE_SYSTEMS[dimension]
    try:
        codes = bound_codes(source, code_system)
    except UnreadSlotBindingError:
        return None
    if len(codes) != 1 or varies_along(source, code_system):
        return None
    admitted = (source.slot_codes or {}).get(code_system)
    if is_family(source) and (admitted is None or len(admitted) != 1):
        return None
    [code] = codes
    return code if source.code_paths.get(code) and code not in source.leaf_codes else None


def breakdown_level(
    breakdown: Breakdown, source: SelectedSource, *, left_out: Collection[str] = ()
) -> int | None:
    """The level a retrieval of `source` broken down by `breakdown` reads, `None` when none is
    known.

    dfo-apis groups no code above its level unless the source names the whole group, so named codes
    set a floor. Where one code has all the others below it, or is alone, the floor is the level
    below. A code of `left_out` needs rows apart from the rest, so the level is at least its level
    too.
    """
    try:
        codes = bound_codes(source, BREAKDOWN_CODE_SYSTEMS[breakdown.dimension])
    except UnreadSlotBindingError:
        return None
    apart = [source.code_paths.get(code) for code in left_out]
    if not all(apart):
        return None
    stated = max((breakdown.level, *(len(path) - 1 for path in apart if path)))
    if not codes:
        return stated
    if leaf_code(breakdown.dimension, source) is not None:
        return None
    paths = [path for code in codes if (path := source.code_paths.get(code))]
    if len(paths) < len(codes):
        return None
    tops = [path for path in paths if not set(path[:-1]) & set(codes)]
    floor = max(len(path) - 1 for path in tops)
    return max(stated, floor + 1 if len(tops) == 1 else floor)


def breakdown_read(
    breakdown: Breakdown, source: SelectedSource, *, left_out: Collection[str] = ()
) -> tuple[str, int]:
    """The code system and level to ask `get_data` for.

    An unknown level falls back to the plan's, for a source compile refuses.
    """
    level = breakdown_level(breakdown, source, left_out=left_out)
    return (
        BREAKDOWN_CODE_SYSTEMS[breakdown.dimension],
        breakdown.level if level is None else level,
    )
