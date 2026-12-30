"""The `Next:` line on `/mcp`: a frame's moves offered as `run_steps` operations.

A child's result carries the moves its frame admits under `common.mcp.meta_keys.MOVES_META_KEY`,
keyed by analysis verb (`common.moves.rules.valid_moves`). `offered_moves` offers each as the
operation that runs it: `write_component` as `chart`, and every other verb under its own
name.

Each complete call is checked as a one-step plan (`validate_plan`) before it is offered;
one that fails is dropped with one warning and its operation is named in its place. Named
operations follow the complete calls in a fixed order (`_NAMED_ORDER`).

`get_data`'s line renders through `harness.public_mcp.server.next_line.NextLine`, with
`catalogue_offer`. `run_steps` renders one line per returned frame through `step_line`,
once the plan has ended. Each line asks Jev once, and Jev reads each move by its analysis
verb.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, override

from common.moves.rules import FrameMoves, Move

from harness.public_mcp.catalogue import CHART, Catalogue
from harness.public_mcp.server.next_line import Offer, offered_line
from harness.public_mcp.tools.steps.run import CatalogueSource, StepLine
from harness.public_mcp.tools.steps.validate import RUN_STEPS, validate_plan

logger = logging.getLogger(__name__)

# The id a complete call is checked under as a one-step plan.
_CHECK_ID = "next"
# The operation each verb is offered as.
_OFFERED_OP = {
    "aggregate": "aggregate",
    "compare": "compare",
    "growth": "growth",
    "rank": "rank",
    "share_of": "share_of",
    "filter": "filter",
    "write_component": CHART,
}
# The order named operations follow, by verb.
_NAMED_ORDER = tuple(_OFFERED_OP)


@dataclass(frozen=True)
class ReadyStep(Move):
    """A move offered on `/mcp`: a complete call renders as its operation and arguments,
    `growth(entity_by=["financingProvider"])`, each value compact JSON and the frame left
    out, since the result's frame line names it once; a named move renders as its
    operation's name. The arguments, frame included, are what `_plan_problems` checks."""

    @override
    def render(self) -> str:
        if self.arguments is None:
            return self.label
        shown = {key: value for key, value in self.arguments.items() if key != "frame_ref"}
        return Move(self.verb, shown, name=self.label).render()


def offered_moves(carried: FrameMoves, *, catalogue: Catalogue) -> tuple[Move, ...]:
    """The moves `carried` holds, offered as `run_steps` operations: the complete calls that
    pass as a one-step plan, in the order given, then every other operation by name. A move
    whose operation `run_steps` does not run is left out."""
    complete: list[Move] = []
    named: dict[str, Move] = {}
    for move in carried.offered():
        op = _OFFERED_OP.get(move.verb)
        if op is None or op not in catalogue.ops:
            continue
        if move.arguments is not None:
            problems = _plan_problems(op, move.arguments, catalogue=catalogue)
            if not problems:
                complete.append(ReadyStep(move.verb, move.arguments, name=op))
                continue
            logger.warning(
                "a complete %s call fails as a %s step (%s); named",
                move.verb,
                op,
                problems[0]["field"],
            )
        named.setdefault(move.verb, ReadyStep(move.verb, name=op))
    return (*complete, *(named[verb] for verb in _NAMED_ORDER if verb in named))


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


def _plan_problems(
    op: str, arguments: Mapping[str, Any], *, catalogue: Catalogue
) -> list[dict[str, Any]]:
    """The problems `validate_plan` finds in the one-step plan running `op` with
    `arguments`, read as JSON as a model pastes the step back."""
    step = json.loads(json.dumps({"id": _CHECK_ID, "op": op, "args": dict(arguments)}))
    _, problems = validate_plan({"steps": [step]}, catalogue=catalogue, ops=catalogue.ops)
    return problems
