"""What a verb's result frame holds, as `common.moves.rules.FrameFacts`.

`output_shape(summary)` reads a call's `VerbSummary`: the result frame's reference, its
row count and the move facts dfo-apis states over it (`VerbSummary.move_facts`), so
`common.moves.rules.valid_moves` names the moves that frame admits. The engine reads
those facts over the result as the next call reads it, so a summary that states none,
for a result past the engine's facts cap or budget, admits only the moves its rows
allow.

A result that already is a stated ranking keeps no stated `rank`, so the line neither
offers nor names one: a `rank` result keeps none, and a one-period result keeps no
`rank` whose ranking its rows already are (`_in_rank_order`). Ranking either again gives
the same table under a new reference.
"""

from __future__ import annotations

from collections.abc import Sequence

from common.apis.move_facts import MoveFacts, StatedCall
from common.materialisation.frame_ref import FrameRef
from common.moves.rules import FrameFacts

from analysis_mcp.summary.checks import VerbSummary
from analysis_mcp.summary.models import AggregateFacts, FilterFacts, GrowthFacts

# A result row as `_rows` reads it: its key pairs and its value.
type _Row = tuple[tuple[tuple[str, str], ...], float]


def output_shape(summary: VerbSummary) -> FrameFacts:
    """The facts of `summary`'s result frame that `valid_moves` reads."""
    return FrameFacts(
        frame_ref=FrameRef(spec_id=summary.spec_id, content_version=summary.content_version),
        rows=summary.rows,
        move_facts=_without_ranked(summary),
    )


def _without_ranked(summary: VerbSummary) -> MoveFacts | None:
    """`summary`'s move facts without each stated `rank` the result already is."""
    stated = summary.move_facts
    if stated is None:
        return None
    rows = _rows(summary) if stated.periods.count == 1 else None

    def already(call: StatedCall) -> bool:
        if call.verb != "rank":
            return False
        return summary.verb == "rank" or (rows is not None and _in_rank_order(call, rows))

    kept = tuple(call for call in stated.calls if not already(call))
    return stated if len(kept) == len(stated.calls) else stated.model_copy(update={"calls": kept})


def _rows(summary: VerbSummary) -> Sequence[_Row] | None:
    """Every row of `summary`'s result in frame order, or `None` when the summary lists
    only some of them or lists none with its value. `filter` lists its kept rows in
    frame order; `aggregate` and `growth` list their groups and entities in the order
    their frames hold them."""
    result = summary.result
    if isinstance(result, FilterFacts):
        listed = result.kept_row_summaries
        rows = [(row.row_key, row.value) for row in listed.shown]
    elif isinstance(result, AggregateFacts):
        listed = result.group_summaries
        rows = [(group.group_key, group.value) for group in listed.shown]
    elif isinstance(result, GrowthFacts):
        listed = result.entity_growths
        rows = [(entity.entity_key, entity.growth_rate) for entity in listed.shown]
    else:
        return None
    return rows if listed.complete and listed.count == summary.rows else None


def _in_rank_order(call: StatedCall, rows: Sequence[_Row]) -> bool:
    """Whether `rows` already are `call`'s ranking: each row names a distinct entity by
    the `rank_by` columns, and the values run in the rank's order, highest first unless
    the call states `ascending`."""
    rank_by = call.arguments.get("rank_by")
    named = [rank_by] if isinstance(rank_by, str) else rank_by
    if not isinstance(named, list) or not rows:
        return False
    columns = [column for column in named if isinstance(column, str)]
    if len(columns) != len(named):
        return False
    entities: list[tuple[str, ...]] = []
    for key, _ in rows:
        cells = dict(key)
        if any(column not in cells for column in columns):
            return False
        entities.append(tuple(cells[column] for column in columns))
    if len(set(entities)) != len(entities):
        return False
    values = [value for _, value in rows]
    return values == sorted(values, reverse=call.arguments.get("ascending") is not True)
