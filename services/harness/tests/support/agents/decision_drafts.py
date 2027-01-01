"""Canonical `Decision`s as a model writes them to `propose_plan`.

A `DecisionDraft`'s `fixes` names fields, and the values are read off the requirements citing it.
Only code writes `source_spec_id`, so a draft never names it.
"""

from __future__ import annotations

from collections.abc import Iterable

from harness.plan.model.decisions import Decision, DecisionDraft


def drafts(decisions: Iterable[Decision | object]) -> list[object]:
    return [
        DecisionDraft.model_validate(
            {
                **decision.model_dump(exclude={"fixes"}),
                "fixes": None
                if decision.fixes is None
                else [
                    field
                    for field, value in decision.fixes
                    if value is not None and field != "source_spec_id"
                ]
                or None,
            }
        )
        if isinstance(decision, Decision)
        else decision
        for decision in decisions
    ]
