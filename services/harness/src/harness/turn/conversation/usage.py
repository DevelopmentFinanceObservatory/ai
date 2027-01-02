"""Turn usage, the turn log events and the history-arm assignment."""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from harness.settings import StudioHistory

if TYPE_CHECKING:
    from harness.turn.budget import TurnBudget

# The `event` of the log line for each turn close and each pause.
TURN_LOG_EVENT = "studio.turn"
# The `event` of the log line for each model call attempt.
MODEL_CALL_LOG_EVENT = "studio.model_call"

# A turn record's `ended_by` when the user typed a different question on its plan card.
NEW_QUESTION = "new_question"
# A client that does not read `done.new_question` still shows this reply.
SET_ASIDE_REPLY = "The plan was set aside, since your message asks a new question."
# What the conversation digest says of such a turn.
SET_ASIDE = "The user set this plan aside unapproved and asked a new question."

# Another split hashed on the same ids then divides the conversations independently.
_HISTORY_ARM_SALT = "studio_history:"


def history_arm(conversation_id: str, *, full_share: float) -> StudioHistory:
    """The history arm `STUDIO_HISTORY=split` assigns `conversation_id`, by its salted hash."""
    digest = hashlib.sha256(f"{_HISTORY_ARM_SALT}{conversation_id}".encode()).digest()
    return "full" if int.from_bytes(digest[:8], "big") / 2**64 < full_share else "digest"


@dataclass
class TurnUsage:
    """Who asked the current turn and which specs it used, for its log line and its telemetry spans.

    `account` is a digest of a signed-in account and `visitor` the website's `ip:` caller.
    `started_at` is when the turn began, so a turn closed days later counts on the day it ran.
    `history_mode` is `forced` when `STUDIO_HISTORY` named the arm for every turn. `history_chain`
    is how a `full` turn's orchestrator opened: `fresh`, `extended` by `carried_tokens` tokens, or
    `reset:<reason>`. `stop` and `fallback` are the budget bound and the fallback model of the
    request that wrote the line.
    """

    trace_id: str | None = None
    started_at: str | None = None
    caller: str | None = None
    account: str | None = None
    visitor: str | None = None
    surface: str | None = None
    prompt_source: str | None = None
    fetched_specs: list[str] = field(default_factory=list)
    drawn_specs: list[str] = field(default_factory=list)
    turn: int | None = None
    history: StudioHistory | None = None
    history_mode: Literal["split", "forced"] | None = None
    history_arm: StudioHistory | None = None
    history_assigned_turn: int | None = None
    history_chain: str | None = None
    carried_tokens: int | None = None
    stop: str | None = None
    fallback: str | None = None

    @property
    def user_id(self) -> str | None:
        return self.account or self.visitor

    @property
    def tags(self) -> list[str]:
        return [self.surface] if self.surface else []

    @property
    def trace_metadata(self) -> dict[str, str]:
        metadata = {
            "prompt_source": self.prompt_source,
            "history": self.history,
            "history_mode": self.history_mode,
        }
        return {key: value for key, value in metadata.items() if value}

    def note_budget(self, budget: TurnBudget | None) -> None:
        """Set `stop` and `fallback` from the request about to write the turn's line. With no
        budget, a close that ran no model call, they keep their values.
        """
        if budget is None:
            return
        closed = budget.closed
        self.stop = str(closed["code"]) if closed is not None else None
        self.fallback = budget.fallback_model if budget.on_fallback else None

    def copy(self) -> TurnUsage:
        """A copy with separate spec lists."""
        return dataclasses.replace(
            self, fetched_specs=list(self.fetched_specs), drawn_specs=list(self.drawn_specs)
        )
