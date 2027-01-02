"""The warnings, source line and split line of a `get_data` digest.

`data_mcp.get_data.version_path` composes the digest a model reads from a stored
version's facts, and calls this module for the parts that read the same for any
version: the split of a version too wide to list series by series (`split_line`), the
source line (`citation_line`), the warnings that qualify the coverage
(`split_coverage_warnings`), and the notes kept within a size budget (`budgeted_notes`).

Deliberately independent of `data_mcp.search.digest`: that module parses the Search
API's resolve envelope (`resolved.coverage["kind"]`/`["has_data"]`, `.get()`
on a facet value that is always a mapping there), shapes a version's coverage doesn't
have. `CoverageModel` carries `{rows, dimensions, window}` with neither `kind` nor
`has_data`, so reusing `data_mcp.search.digest`'s renderers here would either silently
misrender ("no data" on every frame) or raise (`AttributeError` on a bare string).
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

# The digest carries statistics for up to this many series
# (`common.reading.figures.SERIES_LINE_CAP`); past it, the lead and the split say what
# the data covers instead (`split_line`).
STATISTICS_SERIES_CAP = SERIES_LINE_CAP


# At most this many source labels are named in the citation line; past it they are
# only counted. A frame merged across several providers carries one source per
# provider, and naming all of them would let the citation line grow with the frame.
_CITATION_SOURCE_CAP = 5


# The coverage dimension apis counts after every declared role column.
_YEARS_DIMENSION = "years"


def _role_dimensions(coverage: CoverageModel) -> list[CoverageDimension]:
    """The coverage dimensions that count a role's members: every one but the years."""
    return [dim for dim in coverage.dimensions if dim.label != _YEARS_DIMENSION]


def _stated_noun(dim: CoverageDimension) -> dict[str, str] | None:
    """The nouns apis states for `dim`'s members, as `role_nouns` reads them."""
    return None if dim.noun is None else dim.noun.model_dump()


def split_coverage_warnings(
    warnings: Sequence[WarningModel],
) -> tuple[list[WarningModel], list[WarningModel]]:
    """`warnings` split into ones that qualify the served coverage and the rest.

    A coverage-scope warning's code starts with `coverage_` (for example
    `coverage_below_scope`, raised when the served window falls short of the
    requested one) and belongs beside the coverage line it qualifies, ahead
    of statistics computed only over the served rows. Every other warning
    keeps its place at the end of the digest.
    """
    coverage_warnings = [w for w in warnings if w.code.startswith("coverage_")]
    other_warnings = [w for w in warnings if not w.code.startswith("coverage_")]
    return coverage_warnings, other_warnings


def split_line(coverage: CoverageModel, *, series_count: int, measures: int) -> str | None:
    """What a frame too wide to list series by series is split by, such as "The data is
    split by 29 providers and 19 sectors, and 161 combinations have data.", largest first.

    The split is every frame role that varies, by `role_nouns`, and the frame's
    `measures` when it holds more than one. A split on one axis that accounts for every
    series ends there, and `None` when that axis is a role. A frame with no split known
    says only how many combinations have data.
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
    """`items` joined in full when there are at most `cap`, else their count and
    `plural` ("54 places"), so a line never names a sample of a set."""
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


# A `get_data` with the same arguments names the same frame_ref and reads the store
# first (`data_mcp.frames.register.register_canonical`), so it confirms the columns.
DEGRADED_FRAME_NOTE = (
    "Note: this call could not read the frame's rows, so its columns are unconfirmed. "
    "Call get_data again with the same arguments to confirm them."
)


# The most warnings and caveats a digest prints in full, together. Past it, the rest are
# counted by kind (`budgeted_notes`).
NOTE_ITEM_BUDGET = 12

# The most characters the warnings and caveats a digest prints in full take, together:
# a 32nd of the bound on one tool result (`MAX_RESULT_BYTES`), at the 6 bytes a
# character takes at most as JSON (a control character escaped as `\u00XX`). So the
# notes cannot carry a successful mint's result past that bound, whatever apis sends.
NOTE_CHAR_BUDGET = MAX_RESULT_BYTES // 32 // 6


@dataclass(frozen=True, kw_only=True)
class Notes:
    """The warnings and caveats a digest prints in full, by the section each belongs to,
    and `rest`, the line counting those past the budget by kind, `None` when all print."""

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
    """The digest's warnings and caveats, printed in full within `NOTE_ITEM_BUDGET` items
    and `NOTE_CHAR_BUDGET` characters together, and the rest counted.

    A warning apis repeats word for word, once for each member or entity it raised it
    on, states one fact, so it prints once. The notes that print are the gravest
    (`common.mcp.warning_audience.gravity`, a caveat ranking as a `warn`), and of one
    severity the first in the order the digest prints them: coverage warnings, caveats,
    the summed warning, then the rest. One that would pass either budget is counted,
    warnings apart from caveats, in the line `rest`: "And 14 more warnings." So the digest
    states each note in full or counts it, and never cuts one.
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
    """Each distinct message of `warnings` with the first warning that carries it."""
    first: dict[str, WarningModel] = {}
    for warning in warnings:
        first.setdefault(warning.message, warning)
    return [(warning, message) for message, warning in first.items()]


def _rest_line(codes: Sequence[str | None]) -> str | None:
    """The line counting the notes past the budget, `codes` holding each one's warning
    code, `None` for a caveat: "And 14 more warnings.", "And 3 more warnings and 2 more
    caveats.". No vocabulary words a warning code as a noun, so the line counts them
    without naming their kinds."""
    caveats = sum(code is None for code in codes)
    counts = [
        f"{count} more {noun if count == 1 else noun + 's'}"
        for count, noun in ((len(codes) - caveats, "warning"), (caveats, "caveat"))
        if count
    ]
    return f"And {' and '.join(counts)}." if counts else None
