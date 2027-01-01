from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GetDataDigest:
    """`list_lines` has one run per series, as `[start, end)` pairs of 0-based indices into
    `text.splitlines()`.
    """

    text: str
    list_lines: tuple[tuple[int, int], ...]


SECTION_BREAK = "\n\n"


def series_runs(
    sections: Sequence[str], index: int, series: Sequence[str]
) -> tuple[tuple[int, int], ...]:
    """Counted as `str.splitlines` counts the lines of the joined sections."""
    before = "".join(section + SECTION_BREAK for section in sections[:index])
    start = len(before.splitlines())
    runs = []
    for entry in series:
        end = start + len(entry.splitlines())
        runs.append((start, end))
        start = end
    return tuple(runs)
