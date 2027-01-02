"""How a surface reads a chart's frame for `decide`: `RowReader`, `PLACEMENT_FAULT` and `decide_with_reads`, which runs the reads a decision asks for."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Protocol

from presentation_mcp.assembler.contract import ChartLimits

from harness.cards.charts.cuts import RankedMembers
from harness.cards.charts.facts import (
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    Placement,
    Reads,
    ReadsKinds,
    ReadsRanking,
    ReadsRolls,
)
from harness.cards.charts.intent import decide
from harness.cards.charts.rows import FrameUnread, PlacementFacts, PlacementQuery
from harness.pipeline.contracts import HarnessCode, harness_refusal

logger = logging.getLogger(__name__)

# The most reads one decision asks for: the frame's rows, then the members'
# kinds with the rows once more.
MOST_READS = 2

# The refusal body of a decision that asked for more reads than `MOST_READS`, a
# fault inside DFO. It is written for Studio's model, which tells the user; `/mcp`
# words the refusal in its own sentence.
PLACEMENT_FAULT = (
    "DFO could not place this chart on its frame. This is a fault inside DFO, not "
    "in the call's arguments: drawing this chart again meets the same fault. Do not "
    "replace it with other data; tell the user this chart could not be shown."
)


class RowReader(Protocol):
    """How a surface reads a chart's frame for `decide_with_reads`: its rows under a
    `PlacementQuery` and its members' kind cells, each None when the read fails or
    runs out; whether it rolls, which raises the surface's own refusal when that
    cannot be known; how the plan behind it ranks its members, or why that was not read
    where a later read may pass; and whether its members' kinds can be read
    (`ChartFacts.reads_kinds`), which raises the surface's refusal of a read that
    failed for now."""

    async def rows(self, query: PlacementQuery) -> PlacementFacts | None: ...

    async def kinds(self) -> Mapping[str, Mapping[str, str]] | None: ...

    async def rolls(self) -> bool: ...

    async def ranking(self) -> RankedMembers | FrameUnread | None: ...

    async def reads_kinds(self) -> bool: ...

    @property
    def refusals(self) -> tuple[type[Exception], ...]:
        """The exception types by which `rolls` refuses: a read withheld, or one
        that ran out of time. Any other exception is a fault."""
        ...


async def decide_with_reads(
    request: ChartRequest,
    view: dict[str, Any],
    facts: ChartFacts,
    placement: Placement,
    *,
    reader: RowReader,
    frame_ref: Mapping[str, Any],
    limits: ChartLimits,
) -> tuple[ChartIntent | ChartRefusal | None, Placement]:
    """`decide` of `request` under `limits`, running each read it asks for
    through `reader` (`_placed`), with the reads' `Placement` the decision gave.
    Both Studio's `make_charts` and `/mcp`'s `chart` decide through it.

    Whether the frame rolls is read once (`ReadsRolls`), kept on `placement`, and
    counts against no other bound; so is whether its members' kinds can be read
    (`ReadsKinds`), whose refusal goes up to the caller, and how the plan behind it ranks
    its members (`ReadsRanking`). A rolls read the reader
    refuses (`RowReader.refusals`) gives the ask's fallback when it has one, and
    otherwise its refusal goes up to the caller; any other exception is logged as a
    fault and raised. A decision that asks for more than `MOST_READS` row reads, or for
    the rolls, `ReadsKinds` or `ReadsRanking` read a second time, is a fault in `decide`: it
    is logged at ERROR, naming `frame_ref`, and refused `chart_not_drawn`
    (`reads_exhausted`)."""
    reads = 0
    rolls_read = placement.rolls is not None
    kinds_known = placement.reads_kinds is not None
    while True:
        decided = decide(request, view, facts, placement, limits=limits)
        if isinstance(decided, ReadsKinds):
            if kinds_known:
                logger.error(
                    "decide asked again whether %s reads kinds for a %s", frame_ref, request.type
                )
                return _reads_exhausted(), placement
            kinds_known = True
            placement = replace(placement, reads_kinds=await reader.reads_kinds())
            continue
        if isinstance(decided, ReadsRanking):
            if placement.ranking_read:
                logger.error(
                    "decide asked again for the ranking of %s for a %s", frame_ref, request.type
                )
                return _reads_exhausted(), placement
            placement = replace(placement, ranking=await reader.ranking(), ranking_read=True)
            continue
        if isinstance(decided, ReadsRolls):
            if rolls_read:
                logger.error(
                    "decide asked again whether %s rolls for a %s", frame_ref, request.type
                )
                return _reads_exhausted(), placement
            rolls_read = True
            try:
                answer = await reader.rolls()
            except reader.refusals:
                if decided.fallback is None:
                    raise
                return decided.fallback, placement
            except Exception:
                logger.exception("reading whether %s rolls failed", frame_ref)
                raise
            placement = replace(placement, rolls=answer)
            continue
        if not isinstance(decided, Reads):
            return decided, placement
        if reads == MOST_READS:
            break
        reads += 1
        placement = await _placed(decided, placement, reader)
    logger.error(
        "decide asked for more than %d reads of %s for a %s", MOST_READS, frame_ref, request.type
    )
    return _reads_exhausted(), placement


def _reads_exhausted() -> ChartRefusal:
    """The refusal of a decision that asked for more reads than it is given."""
    refusal = harness_refusal(code=HarnessCode.CHART_NOT_DRAWN, message=PLACEMENT_FAULT)
    return ChartRefusal(refusal=refusal, rule="reads_exhausted")


async def _placed(reads: Reads, prior: Placement, reader: RowReader) -> Placement:
    """What `reads` gives: one read of the frame's rows, or the members' kinds and
    one read with them, kept beside what `prior` already holds, whether the frame
    rolls included. A kind read, or the read after it, that fails leaves `prior`'s
    facts, marked as having asked."""
    if not reads.kinds:
        return replace(prior, facts=await reader.rows(reads.query), read=True)
    tried = replace(prior, kinds_tried=True)
    kinds = await reader.kinds()
    if kinds is None:
        return tried
    facts = await reader.rows(replace(reads.query, kinds=kinds))
    if facts is None:
        return tried
    return replace(prior, facts=facts, read=True, kinds_tried=True)
