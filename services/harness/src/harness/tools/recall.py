"""The replies the orchestrator's `remove_cards` gives."""

from __future__ import annotations

from collections.abc import Collection, Sequence

from common.reading.lists import joined


def _nothing_removed_note(
    component_ids: Sequence[str],
    *,
    kept_pinned: Collection[str],
    already_off: Collection[str],
    missing: Collection[str],
    all_cards: bool,
) -> str:
    """What a `remove_cards` call that took nothing off met, a sentence per
    outcome: cards the user pinned, named cards already off the canvas, ids
    this conversation never held, and, for `all_cards`, a canvas with no
    card left to take off."""
    sentences: list[str] = []
    if kept_pinned:
        sentences.append(
            "The user pinned the cards in kept_pinned, so they stay on the canvas. The user "
            "can unpin one from the card's menu (Unpin from Canvas) and then ask again."
        )
    if already_off:
        sentences.append(
            "Those cards were already off the canvas."
            if len(already_off) == len(set(component_ids))
            else "The cards in already_off were already off the canvas."
        )
    if missing:
        sentences.append("No card of this conversation has the ids in not_in_conversation.")
    if all_cards and not kept_pinned:
        sentences.append("The canvas was already empty.")
    return " ".join(sentences)


_REMOVAL_KEYS = frozenset({"removed", "kept_pinned", "titles", "note"})


def _quoted_list(titles: Sequence[str]) -> str:
    """`titles` quoted and joined: "A", "A" and "B", or "A", "B", and "C"."""
    return joined([f'"{title}"' for title in titles])
