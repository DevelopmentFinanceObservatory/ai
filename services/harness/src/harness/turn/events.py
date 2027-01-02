"""The events the turn loop itself emits as a turn runs, which the Studio
translator turns into wire frames beside the events of the graph's own
nodes (`harness.turn.node.NodeCtx.emit`).

Each is a frozen dataclass carrying what the translator reads. `TurnEvent`
is their union.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from harness.plan.state.plan_slots import DECLINE_REASONS_STATE_KEY
from harness.plan.state.slot import Slot


@dataclass(frozen=True)
class NodeDone:
    """Node `node` finished on edge `label`, handing `output` to the next
    node. Emitted once the cursor that moved past it committed."""

    node: str
    label: str
    output: Any = None


# The turn-state key holding the units each unit row of the plan card the
# `approve` node paused on offers, which the node records beside its pause
# (`harness.turn.slots.units.save_card_unit_offers`).
APPROVE_UNIT_OFFERS_KEY = "approve:unit_offers"
APPROVE_UNIT_OFFERS_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(APPROVE_UNIT_OFFERS_KEY)
# The parts of the question the plan leaves out
# (`harness.turn.slots.keys.ORCHESTRATOR_LEFT_ASKS_SLOT`).
ORCHESTRATOR_LEFT_ASKS_KEY = "orchestrator:left_asks"
# The turn-state keys a pause's report carries (`Paused.state`).
_REPORTED_KEYS = (
    APPROVE_UNIT_OFFERS_KEY,
    ORCHESTRATOR_LEFT_ASKS_KEY,
    DECLINE_REASONS_STATE_KEY,
)


def pause_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of the entries of `state` a pause's report carries
    (`Paused.state`), as they stand when the pause commits."""
    return {key: copy.deepcopy(state[key]) for key in _REPORTED_KEYS if key in state}


@dataclass(frozen=True)
class Paused:
    """The turn paused on a question of `kind` to the user under the wire id
    `interrupt_id`, as its pause `round`. Emitted once the cursor that holds
    the pause committed. `state` is a copy, held in process only, of the
    entries of the turn's state the pause committed with that the plan card
    shows beside its payload (`pause_state`): its unit offers
    (`harness.turn.slots.units.card_unit_offers`), the parts of the question
    it leaves out (`ORCHESTRATOR_LEFT_ASKS_KEY`) and why it declines each ask
    no code explains (`DECLINE_REASONS_STATE_KEY`). Later writes to the turn's
    state do not reach it."""

    kind: str
    interrupt_id: str
    round: int
    payload: dict[str, Any]
    message: str = ""
    state: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class TurnFailed:
    """The turn ended on `error` at `node`: a node raised (closed `failed`),
    or the cursor named a node the running graph cannot run (closed
    `abandoned`, `error` a `harness.turn.loop.TurnExpired`). The cursor
    records it unless the close could not be written, which leaves the turn
    as last written (`harness.turn.loop.Outcome`).

    `error` is the exception itself, so the Studio error frame reads what it
    states (`harness.studio.translate.fatal.stream_fatal`): its `refusal`, the MCP
    call whose pinned timeout it hit, and its cause chain. The cursor's
    `error` records the same facts for a reader with no exception at hand
    (`harness.turn.loop.failure`)."""

    node: str
    error: Exception


type TurnEvent = NodeDone | Paused | TurnFailed
