"""One orchestrator tool call, as the tools read it, and the mark of a hand-off."""

from __future__ import annotations

from dataclasses import dataclass

from harness.plan.state.slot import SessionState

# Marks an `ask_user` or `plan` call that recorded its action. The orchestrator's run ends on it,
# and the user's answer or the planner's result answers it when the run resumes.
HANDED_OFF = "handed_off"


@dataclass(slots=True)
class OrchestratorCall:
    """What an orchestrator tool reads and writes besides its arguments. `turn_id` is the same on
    every run of the turn, so a card drawn before a hand-off counts as drawn this turn. `call_id`
    is `None` outside a model's call.
    """

    state: SessionState
    turn_id: str
    call_id: str | None = None


__all__ = ["HANDED_OFF", "OrchestratorCall"]
