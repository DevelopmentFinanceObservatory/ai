"""The `Next:` line on `/mcp`: a frame's moves offered as `run_steps` operations.

A child keys the moves by analysis verb, and Jev reads each by that verb. The line names the
operation that runs it, so `write_component` shows as `chart`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.moves.rules import FrameMoves, Move

from harness.public_mcp.catalogue import CHART, Catalogue
from harness.public_mcp.server.next_line import Offer, offered_line
from harness.public_mcp.tools.steps.run import CatalogueSource, StepLine
from harness.public_mcp.tools.steps.validate import RUN_STEPS

# In the order the line names them before Jev orders them.
_OFFERED_OP = {
    "filter": "filter",
    "write_component": CHART,
}


def offered_moves(carried: FrameMoves, *, catalogue: Catalogue) -> tuple[Move, ...]:
    """The moves of `carried` under their operation names. A move whose operation `run_steps` does
    not run is left out.
    """
    verbs = {move.verb for move in carried.offered()}
    return tuple(
        Move(verb, name=op)
        for verb, op in _OFFERED_OP.items()
        if verb in verbs and op in catalogue.ops
    )


def catalogue_offer(catalogue: CatalogueSource) -> Offer:
    async def offer(carried: FrameMoves) -> tuple[Move, ...]:
        return offered_moves(carried, catalogue=await catalogue())

    return offer


def step_line(catalogue: CatalogueSource) -> StepLine:
    offer = catalogue_offer(catalogue)

    async def line(meta: Mapping[str, Any] | None, goal: object, body: str) -> str | None:
        return await offered_line(meta, offer=offer, goal=goal, body=body, tool=RUN_STEPS)

    return line
