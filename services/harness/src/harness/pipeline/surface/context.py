"""The turn's identity and words, shared by the studio layer and the tools.

They are contextvars because the values have to cross the graph to the executor, and none of those
layers has wire identity: the graph must stay runnable without any studio layer.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextvars import Context, ContextVar
from typing import TYPE_CHECKING, Literal, NamedTuple

from common.service import caller as common_caller
from common.service.caller import conversation_caller
from google.genai import types

from harness.pipeline.surface.parent import CallerTurn

if TYPE_CHECKING:
    from harness.settings import StudioHistory

logger = logging.getLogger(__name__)

NO_CONVERSATION = "no-conversation"


def ledger_conversation_id(principal: str, conversation_id: str) -> str:
    """The id the studio names a conversation by, and its runs are admitted under. Every turn names
    the same one, so a later turn executing the same revision carries the run on.
    """
    return f"{principal}/{conversation_id}"


current_conversation_id: ContextVar[str] = ContextVar(
    "studio_conversation_id", default=NO_CONVERSATION
)

# The same identity as a pair, for lookups that need the store key. Both strings are
# client-influenced, so splitting the joined form would be ambiguous.
current_conversation_key: ContextVar[tuple[str, str] | None] = ContextVar(
    "studio_conversation_key", default=None
)


# The current Studio turn's wire trace id.
current_turn_id: ContextVar[str | None] = ContextVar("studio_turn_id", default=None)


class TurnHistory(NamedTuple):
    """A Studio turn's history arm, and its `mode`: `split` for the arm stored with the
    conversation, `forced` for the one `STUDIO_HISTORY` named, `None` for a turn that began
    before turns kept it.
    """

    arm: StudioHistory
    mode: Literal["split", "forced"] | None


current_history: ContextVar[TurnHistory | None] = ContextVar("studio_history", default=None)


type ModelRole = Literal["orchestrator", "planner", "minimal_planner", "edit", "title"]


class ModelCall(NamedTuple):
    role: ModelRole
    model: str
    usage: types.GenerateContentResponseUsageMetadata


# Takes each model call the current Studio turn makes.
current_model_usage: ContextVar[Callable[[ModelCall], None] | None] = ContextVar(
    "studio_model_usage", default=None
)


def note_model_usage(
    usage: types.GenerateContentResponseUsageMetadata | None, *, model: str, role: ModelRole
) -> None:
    """Tell the current turn what a model call attempt spent. Never raises, so a turn's cost record
    cannot fail the call it records.
    """
    sink = current_model_usage.get()
    if sink is None or usage is None:
        return
    try:
        sink(ModelCall(role=role, model=model, usage=usage))
    except Exception:
        logger.warning("recording a model call's usage failed", exc_info=True)


# The user's words for the current turn, amendments and answers included and plan-card switches left
# out.
current_user_message: ContextVar[str | None] = ContextVar("studio_user_message", default=None)

# What opens each line the user added to a turn's words.
ADDED_LINE = "\n(then: "

# The user's words of the earlier turns, oldest first.
current_earlier_words: ContextVar[tuple[str, ...]] = ContextVar("studio_earlier_words", default=())


def current_conversation_caller() -> str | None:
    """The caller the harness names in its MCP calls. `None` outside any conversation, which sends
    no caller rather than one every such call would share, and inside work several requests join,
    even where that work sets a conversation id.
    """
    conversation = current_conversation_id.get()
    if conversation == NO_CONVERSATION or common_caller.in_shared_work():
        return None
    return conversation_caller(conversation)


def current_caller_turn() -> CallerTurn:
    caller = current_conversation_caller()
    if caller is None:
        return CallerTurn(None, surface=common_caller.current_shared_surface())
    return CallerTurn(caller, current_turn_id.get())


def shared_work_context(*, surface: str = common_caller.STUDIO_SURFACE) -> Context:
    """A fresh context for a task several requests join, such as a card's replay two conversations
    wait on.

    Every ContextVar reads its default there, so no conversation's identity, trace, usage sink,
    deadline or budget is attached to the task. Its MCP calls name only `surface`.
    """
    return common_caller.shared_work_context(surface=surface)


__all__ = [
    "ADDED_LINE",
    "NO_CONVERSATION",
    "ModelCall",
    "ModelRole",
    "TurnHistory",
    "current_caller_turn",
    "current_conversation_caller",
    "current_conversation_id",
    "current_conversation_key",
    "current_earlier_words",
    "current_history",
    "current_model_usage",
    "current_turn_id",
    "current_user_message",
    "note_model_usage",
    "shared_work_context",
]
