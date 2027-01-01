"""Decide which partly reported and projected years the user's words license.

A source holds both kinds of year back, and a read serves them only when its window opts in with
`include`. That may be done only where the words license it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, NamedTuple

from common.apis.held_back import HeldBack

HeldKind = Literal["partial", "projected"]

# In the order a window's `include` lists them.
_KINDS: tuple[HeldKind, ...] = ("partial", "projected")


class Licence(NamedTuple):
    """The years the user's words name, ascending, and whether they ask about the future."""

    named: tuple[int, ...] = ()
    projection: bool = False


def closed_range(window: Mapping[str, Any]) -> tuple[int, int] | None:
    """The first and last year of `window`, `None` unless it has both ends.

    Any other window serves no held-back year, so a projection never reads as the newest figure.
    """
    start, end = window.get("start_year"), window.get("end_year")
    if window.get("kind") != "range" or not isinstance(start, int) or not isinstance(end, int):
        return None
    return start, end


def projected_licensed(licence: Licence, start: int, end: int, *, first: int) -> bool:
    """Whether the words license projected years from `first` on in a read of `start` to `end`.

    They ask about the future, or name a year in the read at or after `first`.
    """
    return licence.projection or any(
        start <= year <= end and year >= first for year in licence.named
    )


def _named_between(year: int, licence: Licence) -> bool:
    return bool(licence.named) and min(licence.named) <= year <= max(licence.named)


def _reaches(run: HeldBack, start: int, end: int) -> bool:
    return run.start_year <= end and start <= run.end_year


def run_licensed(
    run: HeldBack, start: int, end: int, *, licence: Licence, runs: Sequence[HeldBack]
) -> bool:
    """Whether the words license every year of `run` that a read of `start` to `end` reaches.

    A partly reported year is licensed between the first and last named year. So is a whole such run
    directly before a licensed projected run the read reaches, since the read passes through it.
    """
    if run.kind == "projected":
        return projected_licensed(licence, start, end, first=run.start_year)
    years = range(max(start, run.start_year), min(end, run.end_year) + 1)
    if all(_named_between(year, licence) for year in years):
        return True
    return any(
        other.kind == "projected"
        and other.start_year == run.end_year + 1
        and _reaches(other, start, end)
        and projected_licensed(licence, start, end, first=other.start_year)
        for other in runs
    )


def include_for(
    start: int, end: int, *, licence: Licence, runs: Sequence[HeldBack] | None
) -> tuple[HeldKind, ...]:
    """A read of `start` to `end`'s `include`: each class whose every run the read reaches is
    licensed.

    `runs` is `None` where no spec block is on record. Then the last year has to be between the
    named years for `partial`, and the words have to ask about the future for `projected`, since
    nothing says where projections start.
    """
    if runs is None:
        unknown = (("partial", _named_between(end, licence)), ("projected", licence.projection))
        return tuple(kind for kind, licensed in unknown if licensed)
    reached = [run for run in runs if _reaches(run, start, end)]
    return tuple(
        kind
        for kind in _KINDS
        if (of_kind := [run for run in reached if run.kind == kind])
        and all(run_licensed(run, start, end, licence=licence, runs=runs) for run in of_kind)
    )


def unlicensed_year(
    start: int, end: int, *, licence: Licence, runs: Sequence[HeldBack]
) -> tuple[int, HeldBack] | None:
    """The first year of a read the words do not license, with its run, `None` where there is none.

    Of a refused partly reported run, it is the first year not between the named ones.
    """
    reached = sorted(
        (run for run in runs if _reaches(run, start, end)), key=lambda run: run.start_year
    )
    for run in reached:
        if run_licensed(run, start, end, licence=licence, runs=runs):
            continue
        years = range(max(start, run.start_year), min(end, run.end_year) + 1)
        year = next((one for one in years if not _named_between(one, licence)), years[0])
        return year, run
    return None


def endpoint_licensed(
    year: int, run: HeldBack, *, window: tuple[int, int], licence: Licence
) -> bool:
    """Whether the words license a growth over `window` comparing at `year` of `run`.

    A partly reported year has to be one the words name, which is stricter than for a read.
    """
    if run.kind == "projected":
        return projected_licensed(licence, *window, first=run.start_year)
    return year in licence.named
