"""The years a composite frame's components serve, as sets and as closed spans.

A composite definition (bilateral plus imputed multilateral aid, say) is one frame whose rows each
belong to one component.
"""

from __future__ import annotations

from collections.abc import Iterable


def years_of(periods: Iterable[tuple[int, int]]) -> set[int]:
    return {year for first, last in periods for year in range(first, last + 1)}


def year_spans(years: Iterable[int]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for year in sorted(set(years)):
        if spans and year == spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], year)
        else:
            spans.append((year, year))
    return spans
