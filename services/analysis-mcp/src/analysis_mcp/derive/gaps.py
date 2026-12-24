"""What a step over `/v2` frames leaves out and its version does not say, found by comparing
the rows of the frames the call reads with those of its result.

A version states the group totals and residuals a step leaves out and the members one side
lacks. It does not state a member with no value in a growth's first or last year or with a
zero base, a year only one side has, a member ranked on fewer years, or a combination with no
data. `gaps_of` states them.

TODO: delete this module, its call in `analysis_mcp.derive.run` and `DerivedAnswer.gaps` when
every version states these in `members_left_out`. A version that does is already read alone
(`states_gaps`).
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc
from common.apis.derive import DerivedVersion
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import get_store
from common.reading.breakdown_labels import Cell
from common.service.row_budget import row_budget
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from analysis_mcp.derive.lines import column_word
from analysis_mcp.digest.shared import counted, key_text, listed
from analysis_mcp.opspec.identity import OpSpecVariant
from analysis_mcp.opspec.models import (
    AggregateOpSpec,
    CompareOpSpec,
    GrowthOpSpec,
    JoinOpSpec,
    QuotientOfOpSpec,
    RankOpSpec,
    ShareOfOpSpec,
    SumOfOpSpec,
)

logger = logging.getLogger(__name__)

UNMATCHED = frozenset({"unmatched", "period_unmatched", "zero_denominator"})
"""The kinds of `members_left_out` that name keys one side has and the other has no value to
pair with."""

_PARTIES = frozenset({"total", "residual"})

# The most members a gap names.
_NAMED = 5

_MEMBERS = ("member", "members")
_ROWS = ("row", "rows")

type _Key = tuple[str | None, ...]


@dataclass(frozen=True, kw_only=True)
class Gap:
    """One caution: `before`, the first of `members` by name, then `after`."""

    before: str
    members: tuple[tuple[Cell, ...], ...] = ()
    after: str = ""

    @property
    def shown(self) -> tuple[tuple[Cell, ...], ...]:
        """The members the text names."""
        return self.members[:_NAMED]

    @property
    def text(self) -> str:
        names = [key_text(member) for member in self.shown]
        if more := len(self.members) - len(names):
            names.append(f"{more:,} more")
        return f"{self.before}{listed(names)}{self.after}."


UNCHECKED = Gap(
    before="This result can leave out members or years its data holds, which were not compared"
)
"""The caution where the data the call reads could not be compared with the result."""


@dataclass(frozen=True, slots=True, kw_only=True)
class _Side:
    """One side of a two-sided verb: its rows, the members it is cut to, and the column each
    key of the result is read from."""

    name: str
    table: pa.Table
    entity: Mapping[str, str]
    columns: Sequence[str]


def states_gaps(version: DerivedVersion) -> bool:
    """Whether `version` states a kind of member left out that this module looks for."""
    return any(out.kind not in UNMATCHED | _PARTIES for out in version.members_left_out)


async def gaps_of(
    op_spec: OpSpecVariant,
    version: DerivedVersion,
    result: pa.Table,
    *,
    read: Mapping[str, FrameRef],
    max_rows: int,
    timeout_s: float,
) -> tuple[Gap, ...]:
    """The gaps of `result`, the rows of the `version` that `op_spec` built. `read` names, by
    the call's frame argument, the version of each input, read from the frame store."""
    if states_gaps(version) or not _can_have_gaps(op_spec, result):
        return ()
    if version.moved:
        return (UNCHECKED,)
    try:
        async with asyncio.timeout(timeout_s):
            inputs = {name: await _stored(ref, max_rows=max_rows) for name, ref in read.items()}
            return await asyncio.to_thread(find_gaps, op_spec, version, result, inputs=inputs)
    except Exception:
        # A caution stands in for the comparison, which the figures do not need.
        logger.warning("the gaps of %s were not read", version.dataset_id, exc_info=True)
        return (UNCHECKED,)


async def _stored(ref: FrameRef, *, max_rows: int) -> pa.Table:
    held = await get_store().open(ref)
    if held is None:
        raise LookupError(f"the store holds no frame of {ref.spec_id}")
    rows = max_rows if held.num_rows is None else held.num_rows
    if rows > max_rows:
        raise LookupError(f"the frame of {ref.spec_id} holds {rows} rows, over {max_rows}")
    with row_budget().claim(rows) as claim:
        frame, _ = await claim.hold_through(held.read(max_rows=rows))
    return frame.table


def _can_have_gaps(op_spec: OpSpecVariant, result: pa.Table) -> bool:
    match op_spec:
        case AggregateOpSpec():
            return len(op_spec.group_by) > 1
        case RankOpSpec():
            years = _years(result)
            return years is not None and years[0] != years[1]
        case GrowthOpSpec() | JoinOpSpec() | CompareOpSpec() | SumOfOpSpec():
            return True
        case ShareOfOpSpec() | QuotientOfOpSpec():
            return True
    return False


def find_gaps(
    op_spec: OpSpecVariant,
    version: DerivedVersion,
    result: pa.Table,
    *,
    inputs: Mapping[str, pa.Table],
) -> tuple[Gap, ...]:
    """The gaps of `result`, given the rows of each frame argument of `op_spec`."""
    data = inputs["frame_ref"]
    match op_spec:
        case AggregateOpSpec():
            return _aggregate_gaps(op_spec, data, result)
        case GrowthOpSpec():
            return _growth_gaps(op_spec, data, result)
        case RankOpSpec():
            return _rank_gaps(op_spec, data, result, version=version)
    stated = any(out.kind in UNMATCHED for out in version.members_left_out)
    sides, keys = _sides(op_spec, inputs, result)
    return tuple(
        gap for side in sides for gap in _side_gaps(side, result, keys=keys, stated=stated)
    )


def _aggregate_gaps(op_spec: AggregateOpSpec, data: pa.Table, result: pa.Table) -> tuple[Gap, ...]:
    """The groups of the call's columns, each value with each other, that no row fills."""
    size = math.prod(len(_distinct(data, [column])) for column in op_spec.group_by)
    empty = size - len(_distinct(result, op_spec.group_by))
    if empty <= 0:
        return ()
    return (Gap(before=f"{empty:,} of {size:,} combinations have no data"),)


def _growth_gaps(op_spec: GrowthOpSpec, data: pa.Table, result: pa.Table) -> tuple[Gap, ...]:
    columns = list(op_spec.entity_by)
    members = _distinct(data, columns)
    missing = members - _distinct(result, columns)
    if not missing:
        return ()
    years = _years(result) or _literal_years(op_spec)
    head = f"of {counted(len(members), _MEMBERS)} no change is given, because"
    if years is None:
        why = f"For {len(missing):,} {head} the first or last year has no value, or the first is zero: "
        return (Gap(before=why, members=_named(data, columns, missing)),)
    valued = _distinct(data, [*columns, TIME_PERIOD_COLUMN])
    # A member with both values has no relative change over a zero or a change of sign.
    based = {key for key in missing if all((*key, year) in valued for year in years)}
    gaps = []
    if absent := missing - based:
        why = f"For {len(absent):,} {head} {years[0]} or {years[1]} has no value: "
        gaps.append(Gap(before=why, members=_named(data, columns, absent)))
    if based:
        why = f"For {len(based):,} {head} the first value is zero or the values change sign: "
        gaps.append(Gap(before=why, members=_named(data, columns, based)))
    return tuple(gaps)


def _rank_gaps(
    op_spec: RankOpSpec, data: pa.Table, result: pa.Table, *, version: DerivedVersion
) -> tuple[Gap, ...]:
    years = _years(result)
    assert years is not None
    columns = list(op_spec.rank_by)
    apart = {member.id for out in version.members_left_out for member in out.members}
    counts: Counter[_Key] = Counter()
    ranked = set()
    for *key, period in _distinct(data, [*columns, TIME_PERIOD_COLUMN]):
        if apart.isdisjoint(key) and years[0] <= str(period) <= years[1]:
            counts[tuple(key)] += 1
            ranked.add(period)
    short = {key for key, count in counts.items() if count < len(ranked)}
    if not short:
        return ()
    before = (
        f"{len(short):,} of {counted(len(counts), _MEMBERS)} have values for fewer than the "
        f"{len(ranked)} years ranked, which can change their rank: "
    )
    return (Gap(before=before, members=_named(data, columns, short)),)


def _sides(
    op_spec: OpSpecVariant, inputs: Mapping[str, pa.Table], result: pa.Table
) -> tuple[list[_Side], list[str]]:
    """The sides whose rows the result can lack, and the result's key columns."""
    data = inputs["frame_ref"]
    match op_spec:
        case CompareOpSpec() | SumOfOpSpec():
            # `on` names the columns of the side the other is added to or taken from first.
            firsts, others = list(op_spec.on), list(op_spec.on.values())
            total = isinstance(op_spec, SumOfOpSpec)
            left, right = (firsts, others) if total else (others, firsts)
            other = inputs.get("right_frame_ref", data)
            return [
                _Side(name="left side", table=data, entity=op_spec.left_entity, columns=left),
                _Side(name="right side", table=other, entity=op_spec.right_entity, columns=right),
            ], firsts
        case ShareOfOpSpec() | QuotientOfOpSpec():
            keys = list(op_spec.numerator_by)
            entity = op_spec.numerator_entity
            return [_Side(name="numerator", table=data, entity=entity, columns=keys)], keys
        case JoinOpSpec():
            other = inputs["right_frame_ref"]
            keys = list(op_spec.join_keys) or _shared(data, other, result)
            pairs = [op_spec.right_keys.get(key, key) for key in keys]
            return [
                _Side(name="left side", table=data, entity={}, columns=keys),
                _Side(name="right side", table=other, entity={}, columns=pairs),
            ], keys
    raise TypeError(f"{op_spec.verb} has no sides")


def _shared(*tables: pa.Table) -> list[str]:
    words = [{column_word(name): name for name in table.column_names} for table in tables]
    grammar = {"stat_var", "period", "value", "unit", "measurementMethod", "provenance", "status"}
    return [
        name
        for word, name in words[0].items()
        if word not in grammar and all(word in other for other in words[1:])
    ]


def _side_gaps(
    side: _Side, result: pa.Table, *, keys: Sequence[str], stated: bool
) -> tuple[Gap, ...]:
    """The members of `side` the result has no row for, unless the version has `stated` them,
    and the years of its other members the result lacks."""
    table = side.table
    for column, member in side.entity.items():
        table = table.filter(pc.field(_column(table, column)) == member)
    kept = _distinct(result, keys)
    members = _distinct(table, side.columns)
    gaps = []
    if (missing := members - kept) and side.columns and not stated:
        before = f"The result leaves out {counted(len(missing), _MEMBERS)} of the {side.name}: "
        gaps.append(Gap(before=before, members=_named(table, side.columns, missing)))
    rows = _distinct(table, [*side.columns, TIME_PERIOD_COLUMN])
    if any("/" in str(row[-1]) for row in rows):
        return tuple(gaps)
    paired = _distinct(result, [*keys, TIME_PERIOD_COLUMN])
    alone = {row for row in rows - paired if row[:-1] in kept}
    if alone:
        short = {row[:-1] for row in alone}
        before = f"The {side.name} alone has data for some years"
        after = f". The result leaves those {counted(len(alone), _ROWS)} out"
        if side.columns:
            gaps.append(
                Gap(
                    before=f"{before} of ",
                    members=_named(table, side.columns, short),
                    after=after,
                )
            )
        else:
            gaps.append(Gap(before=before, after=after))
    return tuple(gaps)


def _column(table: pa.Table, name: str) -> str:
    """The column of `table` the call's `name` stands for, by its own name or its word."""
    word = column_word(name)
    return next(column for column in table.column_names if column_word(column) == word)


def _distinct(table: pa.Table, names: Sequence[str]) -> set[_Key]:
    if not names:
        return {()} if table.num_rows else set()
    columns = [_column(table, name) for name in names]
    unique = table.select(columns).group_by(columns).aggregate([])
    return set(zip(*(unique.column(column).to_pylist() for column in columns), strict=True))


def _named(table: pa.Table, names: Sequence[str], keys: set[_Key]) -> tuple[tuple[Cell, ...], ...]:
    columns = [_column(table, name) for name in names]
    return tuple(
        tuple((column, code) for column, code in zip(columns, key, strict=True) if code is not None)
        for key in sorted(keys, key=lambda key: tuple(map(str, key)))
    )


def _years(result: pa.Table) -> tuple[str, str] | None:
    """The first and last year the labels of `result` name."""
    labels = sorted(result.column(TIME_PERIOD_COLUMN).unique().to_pylist())
    return (labels[0].split("/")[0], labels[-1].split("/")[-1]) if labels else None


def _literal_years(op_spec: GrowthOpSpec) -> tuple[str, str] | None:
    start, end = op_spec.window_start, op_spec.window_end
    return (start, end) if isinstance(start, str) and isinstance(end, str) else None
