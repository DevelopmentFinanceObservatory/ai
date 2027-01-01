"""The events the turn loop emits as a turn runs."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from harness.plan.state.plan_slots import DECLINE_REASONS_STATE_KEY
from harness.plan.state.slot import Slot


@dataclass(frozen=True)
class NodeDone:
    """Node `node` finished on edge `label`. Emitted once the cursor that moved past it committed."""

    node: str
    label: str
    output: Any = None


# The units each unit row of the plan card offers.
APPROVE_UNIT_OFFERS_KEY = "approve:unit_offers"
APPROVE_UNIT_OFFERS_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(APPROVE_UNIT_OFFERS_KEY)
# The parts of the question the plan leaves out.
ORCHESTRATOR_LEFT_ASKS_KEY = "orchestrator:left_asks"
_REPORTED_KEYS = (
    APPROVE_UNIT_OFFERS_KEY,
    ORCHESTRATOR_LEFT_ASKS_KEY,
    DECLINE_REASONS_STATE_KEY,
)


def pause_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """A copy, as the entries stand when the pause commits."""
    return {key: copy.deepcopy(state[key]) for key in _REPORTED_KEYS if key in state}


@dataclass(frozen=True)
class Paused:
    """The turn paused on a question of `kind`. Emitted once the cursor with the pause committed.
    `state` is a copy, so later writes to the turn's state do not reach it.
    """

    kind: str
    interrupt_id: str
    round: int
    payload: dict[str, Any]
    message: str = ""
    state: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class TurnFailed:
    """The turn ended on `error` at `node`. The cursor records it, unless the close could not be
    written, which leaves the turn as last written.

    `error` is the exception itself, because the Studio error frame reads its `refusal`, its
    timed-out call and its cause chain.
    """

    node: str
    error: Exception


type TurnEvent = NodeDone | Paused | TurnFailed
