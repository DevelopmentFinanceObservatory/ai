"""How a surface reads a chart's frame for `decide`."""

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

# The frame's rows, then the members' kinds with the rows once more.
MOST_READS = 2

# Written for Studio's model, which tells the user. `/mcp` words the refusal differently.
PLACEMENT_FAULT = (
    "DFO could not place this chart on its frame. This is a fault inside DFO, not "
    "in the call's arguments: drawing this chart again meets the same fault. Do not "
    "replace it with other data; tell the user this chart could not be shown."
)


class RowReader(Protocol):
    """How a surface reads a chart's frame. `rows` and `kinds` give None when the read fails or runs
    out. `rolls` and `reads_kinds` raise the surface's refusal when they cannot be answered.
    """

    async def rows(self, query: PlacementQuery) -> PlacementFacts | None: ...

    async def kinds(self) -> Mapping[str, Mapping[str, str]] | None: ...

    async def rolls(self) -> bool: ...

    async def ranking(self) -> RankedMembers | FrameUnread | None: ...

    async def reads_kinds(self) -> bool: ...

    @property
    def refusals(self) -> tuple[type[Exception], ...]:
        """The exception types by which `rolls` refuses. Any other exception is a fault."""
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
    """`decide` of `request`, running each read it asks for through `reader`, with the `Placement`
    they gave.

    A refused rolls read gives the ask's fallback, or else goes up to the caller. Asking for more
    than `MOST_READS` row reads, or for another read a second time, is a fault in `decide`, logged
    at ERROR.
    """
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
    refusal = harness_refusal(code=HarnessCode.CHART_NOT_DRAWN, message=PLACEMENT_FAULT)
    return ChartRefusal(refusal=refusal, rule="reads_exhausted")


async def _placed(reads: Reads, prior: Placement, reader: RowReader) -> Placement:
    """What `reads` gives, beside what `prior` has. A failed kinds read, or the row read after it,
    leaves `prior`'s facts, marked as having asked.
    """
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
