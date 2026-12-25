"""The figure that covers both sides of a sum, where one side holds the other.

dfo-apis builds a sum of Asia and India and warns that it counts India twice
(`places_or_donors_overlap`). Asia's own figure is then the amount the two hold together.
`with_covering_figure` reads it from the frames the call read, which the frame store holds,
and says it before the warning. A sum whose sides it cannot match keeps the warning alone.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from common.apis.derive import DerivedRows, DerivedVersion, DerivedWarning
from common.materialisation.frame_ref import FrameRef
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, UNIT_COLUMN, VALUE_COLUMN

from analysis_mcp.derive.positions import stored_rows
from analysis_mcp.derive.refusals import CallWords
from analysis_mcp.digest.shared import printed, unit_of
from analysis_mcp.opspec.types import Verb

PLACES_OR_DONORS_OVERLAP = "places_or_donors_overlap"

type _Row = Mapping[str, Any]
type _Member = Mapping[str, Any]


async def with_covering_figure(
    version: DerivedVersion,
    rows: DerivedRows,
    *,
    words: CallWords,
    max_rows: int,
    timeout_s: float,
) -> DerivedVersion:
    """`version` with the figure of the side that holds the other said first in the warning
    that the two overlap.

    Both sides have to read one series: the row of each has the same variable, unit and other
    members, and the two add up to the sum's one figure for the year the warning names. Grants
    to Africa added to net aid to Kenya are two series, and no one figure covers them.
    """
    if words.op_spec.verb is not Verb.SUM_OF:
        return version
    pairs = [_outer_and_inner(warning) for warning in version.warnings]
    if not any(pairs):
        return version
    refs = {
        (source.frame.dataset_id, source.frame.version_id): FrameRef(
            spec_id=source.frame.dataset_id, content_version=source.frame.version_id
        )
        for source in words.sources.values()
    }
    tables = await asyncio.gather(
        *(stored_rows(ref, max_rows=max_rows, timeout_s=timeout_s) for ref in refs.values())
    )
    held = [row for table in tables if table is not None for row in table.to_pylist()]
    summed = rows.frame.table.to_pylist()
    warnings = tuple(
        warning
        if pair is None or (said := _covering_sentence(*pair, held=held, summed=summed)) is None
        else replace(warning, detail=f"{said} {warning.detail}")
        for warning, pair in zip(version.warnings, pairs, strict=True)
    )
    return replace(version, warnings=warnings)


def _outer_and_inner(warning: DerivedWarning) -> tuple[_Member, _Member, str] | None:
    """The member that holds the other, the one it holds, and the period `warning` names;
    `None` for a warning that names no such pair, that holds in some years alone, or that an
    input of the sum passes on."""
    params = warning.params
    if (
        warning.code != PLACES_OR_DONORS_OVERLAP
        or warning.inputs
        or not warning.detail
        or "in_some_years_of" in params
    ):
        return None
    members, shared, period = params.get("members"), params.get("shared"), params.get("period")
    if not isinstance(members, list) or len(members) != 2 or not period or not shared:
        return None
    outer = [member for member in members if member["id"] != shared["id"]]
    if len(outer) != 1 or not outer[0].get("label"):
        return None
    return outer[0], shared, period


def _covering_sentence(
    outer: _Member,
    inner: _Member,
    period: str,
    *,
    held: Sequence[_Row],
    summed: Sequence[_Row],
) -> str | None:
    in_period = [row for row in held if row[TIME_PERIOD_COLUMN] == period]
    covering, covered = (
        [_series_and_value(row, member["id"]) for row in in_period if member["id"] in row.values()]
        for member in (outer, inner)
    )
    totals = [row[VALUE_COLUMN] for row in summed if row[TIME_PERIOD_COLUMN] == period]
    if not len(covering) == len(covered) == len(totals) == 1:
        return None
    (series, value), (other, part) = covering[0], covered[0]
    if series != other or not math.isclose(value + part, totals[0], rel_tol=1e-9):
        return None
    label = outer["label"]
    owner = f"{label}'" if label.endswith("s") else f"{label}'s"
    figure = printed([value], unit=unit_of(series[UNIT_COLUMN]))[value]
    return f"{owner} own figure for {period}, {figure}, covers both."


def _series_and_value(row: _Row, member: str) -> tuple[dict[str, Any], float]:
    """What `row`, a row of `member`, reads with the member left open, and its value."""
    series = {
        name: None if cell == member else cell for name, cell in row.items() if name != VALUE_COLUMN
    }
    return series, row[VALUE_COLUMN]
