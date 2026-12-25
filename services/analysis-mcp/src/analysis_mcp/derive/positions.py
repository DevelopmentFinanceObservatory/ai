"""The rank positions a change of position goes between.

A growth of rank positions states how many places each member moved. The positions
themselves are in the ranking the call read, which the frame store holds. `positions_of`
reads them, so that an answer names both. An answer whose ranking is not in the store
states the number of places alone.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping

import pyarrow as pa
from common.apis.derive import DerivedRows
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import get_store
from common.service.row_budget import row_budget
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, VALUE_COLUMN

logger = logging.getLogger(__name__)

type Member = tuple[str | None, ...]
"""A row of the change by the values of its key columns, then its span of years."""


async def positions_of(
    rows: DerivedRows, *, ranking: FrameRef, max_rows: int, timeout_s: float
) -> dict[Member, tuple[int, int]]:
    """The first and last position of each of `rows`, the changes of position of the frame
    `ranking`, by member. A member whose two positions do not give its change is left out."""
    table = await stored_rows(ranking, max_rows=max_rows, timeout_s=timeout_s)
    return {} if table is None else _positions(rows, table)


async def stored_rows(ref: FrameRef, *, max_rows: int, timeout_s: float) -> pa.Table | None:
    """The rows of the frame `ref` as the frame store holds them, for words an answer can do
    without; `None` for a frame it does not hold or that could not be read in `timeout_s`."""
    try:
        async with asyncio.timeout(timeout_s):
            held = await get_store().open(ref)
            if held is None or held.num_rows is None or held.num_rows > max_rows:
                return None
            with row_budget().claim(held.num_rows) as claim:
                frame, _ = await claim.hold_through(held.read(max_rows=held.num_rows))
    except Exception:
        logger.warning("the stored frame of %s was not read", ref.spec_id, exc_info=True)
        return None
    return frame.table


def _positions(rows: DerivedRows, ranking: pa.Table) -> dict[Member, tuple[int, int]]:
    if not set(rows.keys) <= set(ranking.column_names):
        return {}
    held = _by_member(ranking, rows.keys)
    found: dict[Member, tuple[int, int]] = {}
    for (*key, span), change in _by_member(rows.frame.table, rows.keys).items():
        start, _, end = str(span).partition("/")
        first, last = held.get((*key, start)), held.get((*key, end))
        if first is not None and last is not None and last - first == change:
            found[(*key, span)] = round(first), round(last)
    return found


def _by_member(table: pa.Table, keys: tuple[str, ...]) -> Mapping[Member, float]:
    names = [*keys, TIME_PERIOD_COLUMN, VALUE_COLUMN]
    columns = [table.column(name).to_pylist() for name in names]
    return {tuple(member): value for *member, value in zip(*columns, strict=True)}
