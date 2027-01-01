"""The plan card: a plan's fields with the keys in `PLAN_CARD_KEYS` beside them. Readers take those
keys out before reading the rest as a plan, so a card may add no other.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

from harness.plan.model.plan import Plan, plan_revision

PLAN_CARD_REQUIRED_KEYS: Final = frozenset({"summary", "revision"})
PLAN_CARD_KEYS: Final = PLAN_CARD_REQUIRED_KEYS | frozenset(
    {"refusal_note", "restarted", "new_plan", "moved", "switch_failed"}
)


def plan_card(
    plan: Plan,
    *,
    summary: str,
    refusal_note: str | None = None,
    restarted: bool = False,
    new_plan: bool = False,
    moved: Sequence[Mapping[str, Any]] | None = None,
    switch_failed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The card offering `plan`, with the `revision` the user's approval names.

    `restarted` marks a draft whose version counts from 1 again, `new_plan` a first draft that
    starts a new line of versions. `moved` is written even when empty.
    """
    card: dict[str, Any] = {
        **plan.model_dump(mode="json"),
        "summary": summary,
        "revision": plan_revision(plan),
    }
    if refusal_note:
        card["refusal_note"] = refusal_note
    if restarted:
        card["restarted"] = True
    if new_plan:
        card["new_plan"] = True
    if moved is not None:
        card["moved"] = list(moved)
    if switch_failed is not None:
        card["switch_failed"] = switch_failed
    return card
