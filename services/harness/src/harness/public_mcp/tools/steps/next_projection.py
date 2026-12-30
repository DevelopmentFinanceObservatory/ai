"""The `Next:` line on `/mcp`: a frame's moves offered as `run_steps` operations.

A child's result carries the moves its frame admits under `common.mcp.meta_keys.MOVES_META_KEY`,
keyed by analysis verb (`common.moves.rules.valid_moves`). `offered_moves` names the
operation that runs each: `filter` under its own name and `write_component` as `chart`.

`get_data`'s line renders through `harness.public_mcp.server.next_line.NextLine`, with
`catalogue_offer`. `run_steps` renders one line per returned frame through `step_line`,
once the plan has ended. Each line asks Jev once, and Jev reads each move by its analysis
verb.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.moves.rules import FrameMoves, Move

from harness.public_mcp.catalogue import CHART, Catalogue
from harness.public_mcp.server.next_line import Offer, offered_line
from harness.public_mcp.tools.steps.run import CatalogueSource, StepLine
from harness.public_mcp.tools.steps.validate import RUN_STEPS

# The operation each verb is offered as, in the order the line names them before Jev orders
# them.
_OFFERED_OP = {
    "filter": "filter",
    "write_component": CHART,
}


def offered_moves(carried: FrameMoves, *, catalogue: Catalogue) -> tuple[Move, ...]:
    """The moves `carried` holds, offered as `run_steps` operations by name, in the order of
    `_OFFERED_OP`. A move whose operation `run_steps` does not run is left out."""
    verbs = {move.verb for move in carried.offered()}
    return tuple(
        Move(verb, name=op)
        for verb, op in _OFFERED_OP.items()
        if verb in verbs and op in catalogue.ops
    )


def catalogue_offer(catalogue: CatalogueSource) -> Offer:
    """The `Offer` of a frame's moves as operations of `catalogue` (`offered_moves`)."""

    async def offer(carried: FrameMoves) -> tuple[Move, ...]:
        return offered_moves(carried, catalogue=await catalogue())

    return offer


def step_line(catalogue: CatalogueSource) -> StepLine:
    """The `Next:` line `run_steps` ends a returned frame's digest with, its moves offered
    by `catalogue_offer`."""
    offer = catalogue_offer(catalogue)

    async def line(meta: Mapping[str, Any] | None, goal: object, body: str) -> str | None:
        return await offered_line(meta, offer=offer, goal=goal, body=body, tool=RUN_STEPS)

    return line
