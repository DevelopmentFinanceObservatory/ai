"""The shape of a get_data digest: its text and where its series lines sit."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GetDataDigest:
    """A get_data digest and where its list lines sit.

    Attributes:
        text: The digest a model reads.
        list_lines: One run per series, its line and any estimates sentence, as
            `[start, end)` pairs of 0-based indices into `text.splitlines()`
            (`common.mcp.meta_keys.DIGEST_LIST_LINES_META_KEY`). Empty when the digest
            lists no series.
    """

    text: str
    list_lines: tuple[tuple[int, int], ...]


# What separates two sections of the digest.
SECTION_BREAK = "\n\n"


def series_runs(
    sections: Sequence[str], index: int, series: Sequence[str]
) -> tuple[tuple[int, int], ...]:
    """The `[start, end)` lines of each entry of `series`, joined by newlines as
    `sections[index]`, in the sections joined by `SECTION_BREAK`, counted as
    `str.splitlines` counts them."""
    before = "".join(section + SECTION_BREAK for section in sections[:index])
    start = len(before.splitlines())
    runs = []
    for entry in series:
        end = start + len(entry.splitlines())
        runs.append((start, end))
        start = end
    return tuple(runs)
