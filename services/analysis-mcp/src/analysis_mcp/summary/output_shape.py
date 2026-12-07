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
the same table under a new reference. A `compare` difference keeps no stated relative
`growth`: a relative change of a difference reads a widening gap between two negatives
as a rise (`_kept_calls`).

A `rank` result with a limit is marked `kept_by_limit`, so the moves it admits leave
out a sum or a share over its kept rows, which are not the whole.
"""

from __future__ import annotations

from collections.abc import Sequence

from common.apis.move_facts import MoveFacts, StatedCall
from common.materialisation.frame_ref import FrameRef
from common.moves.rules import FrameFacts

from analysis_mcp.summary.checks import VerbSummary
from analysis_mcp.summary.models import AggregateFacts, FilterFacts, GrowthFacts, RankFacts

# A result row as `_rows` reads it: its key pairs and its value.
type _Row = tuple[tuple[tuple[str, str], ...], float]


def output_shape(summary: VerbSummary) -> FrameFacts:
    """The facts of `summary`'s result frame that `valid_moves` reads."""
    return FrameFacts(
        frame_ref=FrameRef(spec_id=summary.spec_id, content_version=summary.content_version),
        rows=summary.rows,
        move_facts=_kept_calls(summary),
        kept_by_limit=_limited_rank(summary),
    )


def _limited_rank(summary: VerbSummary) -> bool:
    """Whether `summary` is a `rank` whose limit left ranks out. A header-only summary
    states no ranks, so a limit there counts as leaving some out."""
    if summary.verb != "rank" or summary.parameters.get("limit") is None:
        return False
    result = summary.result
    if isinstance(result, RankFacts):
        return result.kept_rank_count < result.entity_ranks.count
    return True


def _difference(summary: VerbSummary) -> bool:
    """Whether `summary` is a `compare` whose result is the difference of its sides."""
    return summary.verb == "compare" and summary.parameters.get("operation", "difference") == (
        "difference"
    )


def _kept_calls(summary: VerbSummary) -> MoveFacts | None:
    """`summary`'s move facts without each stated `rank` the result already is, and,
    over a `compare` difference, without each stated relative `growth`."""
    stated = summary.move_facts
    if stated is None:
        return None
    rows = _rows(summary) if stated.periods.count == 1 else None
    difference = _difference(summary)

    def dropped(call: StatedCall) -> bool:
        if call.verb == "growth":
            return difference and call.arguments.get("change", "relative") == "relative"
        if call.verb != "rank":
            return False
        return summary.verb == "rank" or (rows is not None and _in_rank_order(call, rows))

    kept = tuple(call for call in stated.calls if not dropped(call))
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
