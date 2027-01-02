"""The warnings, source line and split line of a `get_data` digest.

It shares no renderer with `data_mcp.search.digest`, which reads `kind` and `has_data` of a
coverage. A version's coverage has neither, so every frame would read as no data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from common.mcp.warning_audience import gravity
from common.reading.figures import SERIES_LINE_CAP
from common.reading.lists import joined
from common.reading.role_nouns import role_nouns

from data_mcp.get_data.manifest import (
    CitationModel,
    CoverageDimension,
    CoverageModel,
    WarningModel,
)
from data_mcp.refusals.result_bound import MAX_RESULT_BYTES

# Past it, the lead and the split say what the data covers.
STATISTICS_SERIES_CAP = SERIES_LINE_CAP


# A frame merged across several providers has one source per provider, so the line would grow with
# the frame.
_CITATION_SOURCE_CAP = 5


# The coverage dimension apis counts after every declared role column.
_YEARS_DIMENSION = "years"


def _role_dimensions(coverage: CoverageModel) -> list[CoverageDimension]:
    return [dim for dim in coverage.dimensions if dim.label != _YEARS_DIMENSION]


def _stated_noun(dim: CoverageDimension) -> dict[str, str] | None:
    return None if dim.noun is None else dim.noun.model_dump()


def split_coverage_warnings(
    warnings: Sequence[WarningModel],
) -> tuple[list[WarningModel], list[WarningModel]]:
    """A warning whose code starts with `coverage_` belongs beside the coverage line it qualifies,
    ahead of statistics computed only over the served rows.
    """
    coverage_warnings = [w for w in warnings if w.code.startswith("coverage_")]
    other_warnings = [w for w in warnings if not w.code.startswith("coverage_")]
    return coverage_warnings, other_warnings


def split_line(coverage: CoverageModel, *, series_count: int, measures: int) -> str | None:
    """Largest first, such as "The data is split by 29 providers and 19 sectors, and 161
    combinations have data." A split on one axis that accounts for every series ends there, and
    is `None` when that axis is a role.
    """
    axes = [
        (dim.count, role_nouns(dim.label, _stated_noun(dim))[1], True)
        for dim in _role_dimensions(coverage)
        if dim.count > 1
    ]
    if measures > 1:
        axes.append((measures, "measures", False))
    combinations = f"{series_count} combinations have data"
    if not axes:
        return f"{combinations[:1].upper()}{combinations[1:]}."
    axes.sort(key=lambda axis: -axis[0])
    split = joined([f"{count} {noun}" for count, noun, _ in axes])
    if len(axes) == 1 and axes[0][0] == series_count:
        return None if axes[0][2] else f"The data is split by {split}."
    return f"The data is split by {split}, and {combinations}."


def _named_or_counted(items: Sequence[str], cap: int, plural: str) -> str:
    """Counted past `cap`, so a line never names a sample of a set."""
    if len(items) > cap:
        return f"{len(items)} {plural}"
    return joined(list(items))


def citation_line(citation: CitationModel) -> str:
    labels = _named_or_counted(
        [source.label for source in citation.sources], _CITATION_SOURCE_CAP, "sources"
    )
    if not citation.text:
        return f"Source: {labels}."
    return f"Source: {citation.text} ({labels})." if labels else f"Source: {citation.text}."


# A `get_data` with the same arguments names the same frame_ref and reads the store first, so it
# confirms the columns.
DEGRADED_FRAME_NOTE = (
    "Note: this call could not read the frame's rows, so its columns are unconfirmed. "
    "Call get_data again with the same arguments to confirm them."
)


# Past it, the rest are counted.
NOTE_ITEM_BUDGET = 12

# A 32nd of the bound on one tool result, at the 6 bytes a character takes at most as JSON. So the
# notes cannot push a successful result past that bound, whatever apis sends.
NOTE_CHAR_BUDGET = MAX_RESULT_BYTES // 32 // 6


@dataclass(frozen=True, kw_only=True)
class Notes:
    coverage: list[str]
    caveats: list[str]
    summed: list[str]
    other: list[str]
    rest: str | None


def budgeted_notes(
    *,
    coverage: Sequence[WarningModel],
    caveats: Sequence[str],
    summed: Sequence[WarningModel],
    other: Sequence[WarningModel],
) -> Notes:
    """The digest's warnings and caveats, in the order it prints them, until one would pass either
    budget. The rest are counted, so the digest never shows a sample without saying so.

    A warning apis repeats word for word, once for each member it raised it on, states one fact, so
    it prints once. The gravest notes print, a caveat ranking as a `warn`, and the rest are counted.
    """
    sections = [
        [(warning.code, warning.severity, text) for warning, text in _distinct(coverage)],
        [(None, None, caveat.strip()) for caveat in caveats],
        [(warning.code, warning.severity, text) for warning, text in _distinct(summed)],
        [(warning.code, warning.severity, text) for warning, text in _distinct(other)],
    ]
    notes = [(at, *note) for at, section in enumerate(sections) for note in section]
    shown: set[int] = set()
    past: list[str | None] = []
    chars = 0
    for index in sorted(range(len(notes)), key=lambda index: gravity(notes[index][2])):
        _, code, _, text = notes[index]
        if len(shown) == NOTE_ITEM_BUDGET or chars + len(text) > NOTE_CHAR_BUDGET:
            past.append(code)
            continue
        shown.add(index)
        chars += len(text)
    printed: list[list[str]] = [[] for _ in sections]
    for index in sorted(shown):
        at, _, _, text = notes[index]
        printed[at].append(text)
    return Notes(
        coverage=printed[0],
        caveats=printed[1],
        summed=printed[2],
        other=printed[3],
        rest=_rest_line(past),
    )


def _distinct(warnings: Sequence[WarningModel]) -> list[tuple[WarningModel, str]]:
    first: dict[str, WarningModel] = {}
    for warning in warnings:
        first.setdefault(warning.message, warning)
    return [(warning, message) for message, warning in first.items()]


def _rest_line(codes: Sequence[str | None]) -> str | None:
    """`None` in `codes` is a caveat. No vocabulary words a warning code as a noun, so the line
    counts warnings without naming their kinds.
    """
    caveats = sum(code is None for code in codes)
    counts = [
        f"{count} more {noun if count == 1 else noun + 's'}"
        for count, noun in ((len(codes) - caveats, "warning"), (caveats, "caveat"))
        if count
    ]
    return f"And {' and '.join(counts)}." if counts else None
