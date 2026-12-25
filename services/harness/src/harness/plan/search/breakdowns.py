"""How a retrieval broken down by a classification reads its source: the code system it keeps,
the level its codes roll up to, and the column they sit in."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from harness.plan.search.families import UnreadSlotBindingError, bound_codes
from harness.plan.terms.records import Breakdown, BreakdownDimension
from harness.plan.terms.workflow import SelectedSource

# The code system behind each breakdown dimension: the `get_data` breakdown's
# `code_system`, the open axis a source's family varies along for it, and the
# `stat_var_<code system>` column its rolled-up codes sit in.
BREAKDOWN_CODE_SYSTEMS: Mapping[BreakdownDimension, str] = {
    BreakdownDimension.SECTOR: "crsPurpose",
}


def breakdown_column(breakdown: Breakdown) -> str:
    """The frame column a retrieval broken down by `breakdown` names each row's code in."""
    return f"stat_var_{BREAKDOWN_CODE_SYSTEMS[breakdown.dimension]}"


def only_code(dimension: BreakdownDimension, source: SelectedSource) -> str | None:
    """The one code of `dimension`'s code system that `source`'s definition names, `None`
    where it names several, none, or binds a slot in a form no reader reads. Such a source
    has no breakdown by `dimension`: `get_data` groups a dataset's codes and cannot split
    one into the codes below it."""
    try:
        codes = bound_codes(source, BREAKDOWN_CODE_SYSTEMS[dimension])
    except UnreadSlotBindingError:
        return None
    return codes[0] if len(codes) == 1 else None


def breakdown_level(breakdown: Breakdown, source: SelectedSource) -> int | None:
    """The level a retrieval of `source` broken down by `breakdown` reads.

    With no code of the breakdown's code system named in the source's
    identity, the level is the plan's own. Several named codes set a floor, the
    shallowest level at which the breakdown holds more than one group, where
    their paths (`SelectedSource.code_paths`) part: health (120) and
    population (130) share the parent social infrastructure (100) at level 0
    and part at level 1, so a breakdown of the two reads level 1. A level the
    plan states deeper than the floor is kept.
    `None` when the source names one code alone (`only_code`), when a named code has no
    path recorded, or when the source's definition binds a slot in a form no reader
    reads (`UnreadSlotBindingError`): no level breaks its total down.
    """
    prop = BREAKDOWN_CODE_SYSTEMS[breakdown.dimension]
    try:
        codes = bound_codes(source, prop)
    except UnreadSlotBindingError:
        return None
    if not codes:
        return breakdown.level
    paths = [path for code in codes if (path := source.code_paths.get(code))]
    if len(codes) == 1 or len(paths) < len(codes):
        return None
    return max(breakdown.level, _split_level(paths))


def breakdown_read(breakdown: Breakdown, source: SelectedSource) -> tuple[str, int]:
    """The code system and the level a retrieval of `source` asks `get_data` to break its
    total down by for `breakdown`: the level `breakdown_level` sets, or the plan's own where
    that is unknown, a source compile refuses."""
    level = breakdown_level(breakdown, source)
    return (
        BREAKDOWN_CODE_SYSTEMS[breakdown.dimension],
        breakdown.level if level is None else level,
    )


def _split_level(paths: Sequence[tuple[str, ...]]) -> int:
    """The shallowest level at which `paths`, each ending at a different code, name more than one.

    A path shorter than the level stands at its own code, as apis keeps a
    code above the level it rolls the others up to. Paths to different codes
    part at the deepest one's level at the latest.
    """
    deepest = max(len(path) for path in paths) - 1
    return next(
        level
        for level in range(deepest + 1)
        if len({path[min(level, len(path) - 1)] for path in paths}) > 1
    )
