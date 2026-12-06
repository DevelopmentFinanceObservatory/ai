"""The plan card: the payload the `approve` node pauses on.

A card is the plan as `Plan.model_dump(mode="json")` writes it, with the keys
in `PLAN_CARD_KEYS` beside its fields. Every node that offers a plan for
approval builds its card with `plan_card`, so these are the only keys a card
adds. Readers take them out before reading the rest as a plan
(`harness.studio_translate`, `harness.db.plan_rewrite`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

from harness.plan.model.plan import Plan, plan_revision

# The keys every card holds beside its plan.
PLAN_CARD_REQUIRED_KEYS: Final = frozenset({"summary", "revision"})
# Every key a card can hold beside its plan.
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
    """The card offering `plan`: its fields, `summary`, and `revision`
    (`plan_revision(plan)`), which the user's approval names.

    `refusal_note` is the sentence Studio shows before the card. `restarted`
    marks a draft whose version counts from 1 again, `new_plan` a first draft
    that starts a new line of plan versions. `moved` names the scope choices a
    switch moved and `switch_failed` the switch that did not apply. Each is
    written only when given (`moved` even when empty), true or non-empty.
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
