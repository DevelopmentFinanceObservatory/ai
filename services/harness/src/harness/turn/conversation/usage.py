"""Turn usage: `TurnUsage`, the turn log events and the history-arm assignment."""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from harness.settings import StudioHistory

if TYPE_CHECKING:
    from harness.turn.budget import TurnBudget

# The message, and the `event` field, of the log line `StudioStore` writes
# for each turn close and each pause one of its writes commits.
TURN_LOG_EVENT = "studio.turn"
# The message, and the `event` field, of the log line written for each model
# call attempt of a turn (`harness.turn.conversation.store.turn_lines.write_model_call_line`).
MODEL_CALL_LOG_EVENT = "studio.model_call"

# A turn record's `ended_by` for a turn the user ended by typing a different
# question on its plan card (`ConversationState.close_turn`).
NEW_QUESTION = "new_question"
# The reply such a turn closes on, which a client that does not read
# `done.new_question` still shows.
SET_ASIDE_REPLY = "The plan was set aside, since your message asks a new question."
# What the conversation digest says of such a turn
# (`harness.turn.conversation.digest.history_turn`).
SET_ASIDE = "The user set this plan aside unapproved and asked a new question."

# The salt ahead of the conversation id in the hash that assigns its history
# arm (`history_arm`), so another split hashed on the same ids divides the
# conversations independently of this one.
_HISTORY_ARM_SALT = "studio_history:"


def history_arm(conversation_id: str, *, full_share: float) -> StudioHistory:
    """The history arm `STUDIO_HISTORY=split` assigns `conversation_id`:
    `full` when the first 8 bytes of the sha256 of the salted id, read as an
    unsigned integer over 2**64, fall below `full_share`, else `digest`."""
    digest = hashlib.sha256(f"{_HISTORY_ARM_SALT}{conversation_id}".encode()).digest()
    return "full" if int.from_bytes(digest[:8], "big") / 2**64 < full_share else "digest"


@dataclass
class TurnUsage:
    """Who asked the current turn and which specs it used, for its
    `TURN_LOG_EVENT` line and its telemetry spans.

    `caller` is the `conversation:` caller the harness's MCP clients send for
    the conversation (`harness.pipeline.surface.context.current_conversation_caller`).
    `account` is the website's digest of a signed-in account, `visitor` the
    website's `ip:` caller, and `surface` the turn's `harness.wire.requests.Surface`
    value; each is `None` when the request named none. `prompt_source` is
    the `harness.wire.requests.PromptSource` value of a turn whose question came from
    an example the page offered, and `None` for a typed one or a value outside those three. `fetched_specs` holds
    each spec a foreground `get_data` call retrieved and `drawn_specs` each
    spec a card drawn this turn rests on, once each, in the order first used
    (`harness.pipeline.surface.tool_surface.current_spec_uses`). `trace_id` is the turn's
    `ConversationState.trace_id`, so a stored usage naming another turn's
    reads as unset (`harness.turn.conversation.store.serialize.turn_usage`). `started_at` is when
    `begin_turn` began the turn, as an ISO 8601 UTC timestamp, so a turn
    closed days later still counts on the day it ran.

    `turn` is the turn's number in its conversation, and the history fields
    say how its orchestrator read the earlier turns, fixed by `begin_turn`
    (`ConversationState.fix_history`). `history` is the turn's effective arm,
    `digest` or `full`, which its opening, its carry and its model spans
    follow. `history_mode` is `split` when that arm is the one stored with the
    conversation, or `forced` when `STUDIO_HISTORY` named the arm for every
    turn. `history_arm` and `history_assigned_turn` are the stored arm and the
    turn that assigned it, `None` when none is stored. `history_chain` says how
    a `full` turn's orchestrator opened: `fresh` on a first turn, `extended`
    on the previous turn's conversation, of `carried_tokens` tokens, or
    `reset:<reason>` from the whole digest (`ConversationState.carried_opening`).
    It is `None` on a `digest` turn and on a turn that opened no orchestrator,
    such as an Edit Card or a card change (`apply_change`, `apply_unit`).
    Each is `None` where the turn recorded none.

    `stop` and `fallback` describe the request that wrote the line
    (`note_budget`): the code of the budget bound that closed one of its
    model calls (`harness.cards.plan_card.sentence_tables.StopCode`), and the
    fallback model it switched to after a call missed its first-chunk deadline.
    Each is `None` when that request had none.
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
        """The Langfuse user of the turn: the account, else the visitor."""
        return self.account or self.visitor

    @property
    def tags(self) -> list[str]:
        """The Langfuse tags of the turn: its surface, when it names one."""
        return [self.surface] if self.surface else []

    @property
    def trace_metadata(self) -> dict[str, str]:
        """The Langfuse trace metadata of the turn: its `prompt_source`, and
        its history arm and mode (`history`, `history_mode`), each when it has
        one."""
        metadata = {
            "prompt_source": self.prompt_source,
            "history": self.history,
            "history_mode": self.history_mode,
        }
        return {key: value for key, value in metadata.items() if value}

    def note_budget(self, budget: TurnBudget | None) -> None:
        """Set `stop` and `fallback` from `budget`, the request about to
        write the turn's line, replacing any value an earlier request of the
        turn set. With no budget (a close that ran no model call) they keep
        their values."""
        if budget is None:
            return
        closed = budget.closed
        self.stop = str(closed["code"]) if closed is not None else None
        self.fallback = budget.fallback_model if budget.on_fallback else None

    def copy(self) -> TurnUsage:
        """A copy whose spec lists are lists of their own."""
        return dataclasses.replace(
            self, fetched_specs=list(self.fetched_specs), drawn_specs=list(self.drawn_specs)
        )
