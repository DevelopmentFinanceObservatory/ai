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
    """The orchestrator's `recall` function, bound to a store and resolved to the
    conversation at CALL time through the request-scoped contextvar, because
    the workflow is built once and shared across every conversation."""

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
    """The source the `orchestrate` node reads a `full` turn's carried
    conversation through and records its chain reset on
    (`harness.graph.nodes.orchestrate.CarriedSource`), on the conversations this
    instance holds, with no database access."""
    return CarriedHistory(store)


@dataclass
class CarriedHistory:
    """`make_carried_history`'s source, on `store`'s live conversations."""

    store: StudioStore

    def history(self, key: TurnKey) -> dict[str, Any] | None:
        """The stored `ConversationState.carried_history` of the conversation
        `key` names: an empty mapping when it stores none, and None when this
        instance holds no state for it."""
        conversation = self.store.current(key.principal, key.conversation_id)
        if conversation is None:
            return None
        return conversation.carried_history or {}

    def reset(self, key: TurnKey, reason: str) -> None:
        """Record on the turn `key` names that its orchestrator opened from
        the whole digest for `reason`, as its `history_chain`, with no
        carried tokens, where the claim's check (`ConversationState.carried_opening`)
        may have said `extended`. The turn's record, which
        its line is written from, then holds the opening the request sent,
        even when the first model call fails and the node's state is
        dropped. Nothing is recorded once the conversation holds another turn
        or the turn is recorded (`TurnDraft.recorded`)."""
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
    """The callable `make_charts` and `remove_cards` read the canvas's series ids
    through (`ConversationState.canvas_series_ids`), bound to a store and
    resolved to the conversation at CALL time, as `make_recall_part` is.
    Empty when there is no conversation."""

    def canvas_series() -> list[str]:
        key = current_conversation_key.get()
        conversation = store.current(*key) if key is not None else None
        return conversation.canvas_series_ids() if conversation is not None else []

    return canvas_series


def make_canvas_cards(store: StudioStore) -> Any:
    """The callable `make_charts` reads the cards it drew on the canvas through
    (`ConversationState.canvas_cards`), bound to a store and resolved to the
    conversation at CALL time, as `make_recall_part` is. Empty when there is
    no conversation."""

    def canvas_cards() -> list[dict[str, Any]]:
        key = current_conversation_key.get()
        conversation = store.current(*key) if key is not None else None
        return conversation.canvas_cards() if conversation is not None else []

    return canvas_cards


def make_cut_titles(store: StudioStore) -> Callable[[], list[CutTitle]]:
    """The callable `make_charts` reads the titles of the conversation's cut cards through
    (`ConversationState.cut_titles`), bound to a store and resolved to the conversation at
    CALL time, as `make_recall_part` is. Empty when there is no conversation."""

    def cut_titles() -> list[CutTitle]:
        key = current_conversation_key.get()
        conversation = store.current(*key) if key is not None else None
        return conversation.cut_titles() if conversation is not None else []

    return cut_titles


def make_remove_cards(store: StudioStore) -> Any:
    """The orchestrator's `remove_cards` function, bound to a store and resolved
    to the conversation at CALL time, as `make_recall_part` is. The removal
    is written as it happens, on the canvas as stored
    (`StudioStore.change_canvas`), which runs it once per committed write.

    A `SegmentLost` or `DatabaseUnavailable` there has the stream renew its
    lease at once (`renew_lease_now`) before it propagates. Raised inside
    the tool, it reaches the model as a failed call. The renewal then ends
    the turn's segment as lost, whether it finds the lease gone or cannot
    reach the database before the lease's deadline."""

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
