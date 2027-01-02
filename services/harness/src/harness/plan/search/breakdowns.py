"""How a retrieval broken down by a classification reads its source: the code system it keeps,
the level its codes roll up to, and the column they sit in."""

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

# The code system behind each breakdown dimension: the `get_data` breakdown's
# `code_system`, the axis a source's family varies along for it, and the
# `stat_var_<code system>` column its rolled-up codes sit in.
BREAKDOWN_CODE_SYSTEMS: Mapping[BreakdownDimension, str] = {
    BreakdownDimension.SECTOR: "crsPurpose",
}


def breakdown_column(breakdown: Breakdown) -> str:
    """The frame column a retrieval broken down by `breakdown` names each row's code in."""
    return f"stat_var_{BREAKDOWN_CODE_SYSTEMS[breakdown.dimension]}"


def breakdown_system(column: str) -> str | None:
    """The code system `column` holds codes of (`breakdown_column`), `None` for any other column."""
    return next(
        (system for system in BREAKDOWN_CODE_SYSTEMS.values() if column == f"stat_var_{system}"),
        None,
    )


def leaf_code(dimension: BreakdownDimension, source: SelectedSource) -> str | None:
    """The one code of `dimension`'s code system that `source`'s definition names, where the
    graph holds no code below it (`SelectedSource.leaf_codes`), else `None`. Such a source is
    one group, with nothing to break its total down by. `None` too where the definition binds
    a slot in a form no reader reads."""
    try:
        codes = bound_codes(source, BREAKDOWN_CODE_SYSTEMS[dimension])
    except UnreadSlotBindingError:
        return None
    return codes[0] if len(codes) == 1 and codes[0] in source.leaf_codes else None


def unsplit_code(dimension: BreakdownDimension, source: SelectedSource) -> str | None:
    """The one code of `dimension`'s code system that `source`'s definition names, where the
    graph holds codes below it and `source` shows that all its amounts sit under one code: it
    holds one StatVar (`is_family`), or its slot admits one code (`SelectedSource.slot_codes`).
    Its total then has no parts. `None` for any other source.

    A list of axes without the system's shows nothing. A stored part can predate the listing of
    axes the definition binds (`OpenAxis.bound`), and reads as one whose StatVars share a code.
    `None` too where the hierarchy read recorded no path for the code, and where the definition
    binds a slot in a form no reader reads."""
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
    """The level a retrieval of `source` broken down by `breakdown` reads.

    With no code of the breakdown's code system named in the source's
    identity, the level is the plan's own. Named codes set a floor, read from
    their paths (`SelectedSource.code_paths`). dfo-apis groups no code at a
    level above its own unless the source names the whole group, so the floor
    is the deepest level of the codes under no other named code: health (120)
    and population (130) read level 1, and basic health care (12220) and
    population policy (13010) read level 3, where population policy stands at
    its own level 2. Where one code holds all the others, or is alone, the
    floor is the level below it: health reads level 2, its subsectors. A level
    the plan states deeper than the floor is kept.
    So is the level of the deepest of `left_out`, the codes a sum over the retrieval
    leaves out, which need rows of their own: leaving health (120) out reads level 1,
    where it stands apart from the rest of social infrastructure.
    `None` when the source names one code the graph holds nothing below (`leaf_code`),
    when a named code, or one left out, has no path recorded, or when the source's definition binds a slot
    in a form no reader reads (`UnreadSlotBindingError`): no level is known to break its
    total down.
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
    """The code system and the level a retrieval of `source` asks `get_data` to break its
    total down by for `breakdown` and the codes `left_out`: the level `breakdown_level` sets, or the plan's own where
    that is unknown, a source compile refuses."""
    level = breakdown_level(breakdown, source, left_out=left_out)
    return (
        BREAKDOWN_CODE_SYSTEMS[breakdown.dimension],
        breakdown.level if level is None else level,
    )
