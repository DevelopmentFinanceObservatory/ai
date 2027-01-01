from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from harness.cards.charts.cuts import CutTitle
from harness.pipeline.surface.context import current_conversation_key
from harness.turn.conversation.state import (
    CardRemoval,
    ConversationState,
    RecallPart,
    RecallRefusedError,
    remove_cards,
    renew_lease_now,
)
from harness.turn.conversation.store.store import StudioStore
from harness.turn.node import TurnKey
from harness.turn.segment import DatabaseUnavailable, SegmentLost


def make_recall_part(store: StudioStore) -> Any:
    """The orchestrator's `recall` function. It finds the conversation at call time, because the
    workflow is built once and shared by every conversation.
    """

    async def recall_part(
        *, part: RecallPart, turn: int | None, component_id: str | None
    ) -> dict[str, Any]:
        key = current_conversation_key.get()
        conversation = store.current(*key) if key is not None else None
        if key is None or conversation is None:
            raise RecallRefusedError("there is no conversation to recall from", {})
        runs = await store.run_statuses(*key, conversation=conversation) if part == "plan" else {}
        return conversation.recall_part(part=part, turn=turn, component_id=component_id, runs=runs)

    return recall_part


def make_carried_history(store: StudioStore) -> CarriedHistory:
    return CarriedHistory(store)


@dataclass
class CarriedHistory:
    store: StudioStore

    def history(self, key: TurnKey) -> dict[str, Any] | None:
        """The stored carried history, empty when the conversation stores none and `None` when this
        instance has no state for it.
        """
        conversation = self.store.current(key.principal, key.conversation_id)
        if conversation is None:
            return None
        return conversation.carried_history or {}

    def reset(self, key: TurnKey, reason: str) -> None:
        """Record on the turn that its orchestrator opened from the whole digest, where the claim's
        check may have said `extended`. The turn's record then has the opening the request sent
        even when the first model call fails and the node's state is dropped.
        """
        conversation = self.store.current(key.principal, key.conversation_id)
        if (
            conversation is None
            or conversation.turn_index != key.turn_index
            or conversation.turn.recorded
        ):
            return
        conversation.turn.usage.history_chain = f"reset:{reason}"
        conversation.turn.usage.carried_tokens = None


def make_canvas_series(store: StudioStore) -> Any:
    def canvas_series() -> list[str]:
        key = current_conversation_key.get()
        conversation = store.current(*key) if key is not None else None
        return conversation.canvas_series_ids() if conversation is not None else []

    return canvas_series


def make_canvas_cards(store: StudioStore) -> Any:
    def canvas_cards() -> list[dict[str, Any]]:
        key = current_conversation_key.get()
        conversation = store.current(*key) if key is not None else None
        return conversation.canvas_cards() if conversation is not None else []

    return canvas_cards


def make_cut_titles(store: StudioStore) -> Callable[[], list[CutTitle]]:
    def cut_titles() -> list[CutTitle]:
        key = current_conversation_key.get()
        conversation = store.current(*key) if key is not None else None
        return conversation.cut_titles() if conversation is not None else []

    return cut_titles


def make_remove_cards(store: StudioStore) -> Any:
    """The orchestrator's `remove_cards` function, which writes the removal as it happens.

    Raised inside the tool, a `SegmentLost` or `DatabaseUnavailable` reaches the model as a failed
    call, so the stream is told to renew its lease first. That renewal ends the turn's segment as
    lost.
    """

    async def remove(*, component_ids: list[str], all_cards: bool) -> CardRemoval:
        key = current_conversation_key.get()
        conversation = store.current(*key) if key is not None else None
        if key is None or conversation is None:
            return CardRemoval([], list(component_ids), [], {})

        def change(work: ConversationState) -> CardRemoval:
            return remove_cards(work, component_ids, all_cards=all_cards)

        try:
            return await store.change_canvas(*key, change)
        except (SegmentLost, DatabaseUnavailable):
            renew_lease_now(conversation)
            raise

    return remove
