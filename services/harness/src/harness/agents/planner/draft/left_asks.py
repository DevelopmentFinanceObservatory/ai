"""The parts of the question the plan leaves out, numbered after the asks an entry plans.

The brief lists them (`harness.agents.planner.prompt.brief`), so a draft says by number which of
them its steps now answer, as after a change that brings one back or a call that puts one in
other words. `EntryAsks.taken` puts those among the asks the plan accounts for, and the rest
stay left out (`harness.turn.slots.keys.ORCHESTRATOR_LEFT_ASKS_SLOT`).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from harness.agents.planner.draft.model import Draft, asks_served
from harness.plan.model.asks import AskBreakdown
from harness.plan.model.requirements import MAX_PLAN_ASKS
from harness.plan.state.plan_slots import (
    ASK_BREAKDOWNS_SLOT,
    ASKS_ACROSS_YEARS_SLOT,
    ASKS_SLOT,
)
from harness.turn.slots.keys import ORCHESTRATOR_LEFT_ASKS_SLOT


@dataclass
class EntryAsks:
    """The asks an entry opened on, with their breakdowns and which are across years, and the
    asks left out (`left`), as `ORCHESTRATOR_LEFT_ASKS_SLOT` holds them. `numbers` holds
    each left-out ask the last draft answers, by its number in the brief, with its number among
    the asks of the plan."""

    asks: tuple[str, ...]
    breakdowns: tuple[AskBreakdown, ...]
    across_years: tuple[int, ...]
    left: tuple[Mapping[str, Any], ...]
    numbers: dict[int, int] = field(default_factory=dict)

    @classmethod
    def of(cls, state: Mapping[str, Any]) -> EntryAsks:
        return cls(
            asks=ASKS_SLOT.read(state),
            breakdowns=ASK_BREAKDOWNS_SLOT.read(state),
            across_years=ASKS_ACROSS_YEARS_SLOT.read(state),
            left=ORCHESTRATOR_LEFT_ASKS_SLOT.read(state),
        )

    def listed(self) -> dict[int, Mapping[str, Any]]:
        """Each left-out ask by its number in the brief, as many as a plan has room for."""
        room = max(MAX_PLAN_ASKS - len(self.asks), 0)
        return dict(enumerate(self.left[:room], start=len(self.asks)))

    def taken(self, state: dict[str, Any], draft: Draft) -> Draft:
        """`draft` numbered as the plan it makes: the asks of `state` become the entry's own
        and, after them, each left-out ask a step answers. A draft owes a left-out ask
        nothing, so one it declines or removes is struck."""
        listed = self.listed()
        if not listed:
            return draft
        answered = sorted({ask for step in draft.steps for ask in step.ask} & listed.keys())
        self.numbers = {ask: len(self.asks) + place for place, ask in enumerate(answered)}
        self._write(state, answered)
        steps = tuple(
            step.model_copy(update={"ask": tuple(self.numbers.get(ask, ask) for ask in step.ask)})
            for step in draft.steps
        )
        return draft.model_copy(
            update={
                "steps": steps,
                "declined": tuple(each for each in draft.declined if each.ask not in listed),
                "removed_asks": tuple(ask for ask in draft.removed_asks if ask not in listed),
            }
        )

    def answered(self, draft: Draft, asks: Collection[int]) -> set[int]:
        """The left-out asks, by number, that a step of `draft` serving one of `asks` answers,
        where `draft` numbers its asks as the brief does."""
        serves = asks_served(draft)
        return {
            ask
            for step in draft.steps
            if set(serves[step.id]) & set(asks)
            for ask in step.ask
            if ask in self.listed()
        }

    def leave(self, state: dict[str, Any], answered: Collection[int]) -> None:
        """Keep in `state` the asks left out less those `answered`, by number."""
        if answered:
            listed = self.listed()
            kept = [each for number, each in listed.items() if number not in answered]
            ORCHESTRATOR_LEFT_ASKS_SLOT.write(state, [*kept, *self.left[len(listed) :]])

    def settle(self, state: dict[str, Any], *, planned: bool) -> None:
        """Leave in `state` the asks the entry came to: where its last draft is the plan
        (`planned`), the ones it answers, the rest still left out; else those it opened on."""
        if planned:
            self.leave(state, self.numbers)
        elif self.left:
            self._write(state, ())

    def _write(self, state: dict[str, Any], answered: Sequence[int]) -> None:
        added = [self.left[ask - len(self.asks)] for ask in answered]
        numbered = list(enumerate(added, start=len(self.asks)))
        ASKS_SLOT.write(state, [*self.asks, *(each["ask"] for each in added)])
        breakdowns = [each.model_dump(mode="json") for each in self.breakdowns]
        breakdowns += [
            {**each["breakdown"], "ask": number} for number, each in numbered if each["breakdown"]
        ]
        ASK_BREAKDOWNS_SLOT.write(state, breakdowns or None)
        across = [*self.across_years, *(n for n, each in numbered if each["across_years"])]
        ASKS_ACROSS_YEARS_SLOT.write(state, across or None)


def as_briefed(
    problems: Sequence[dict[str, Any]], numbers: Mapping[int, int]
) -> list[dict[str, Any]]:
    """`problems` with the asks each names, and those the steps of its fix answer, numbered as
    the brief lists them, where `numbers` are those `EntryAsks.taken` gave the left-out ones."""
    briefed = {taken: listed for listed, taken in numbers.items()}

    def renumbered(held: Mapping[str, Any], key: str) -> dict[str, Any]:
        asks = held.get(key)
        return {**held, key: [briefed.get(ask, ask) for ask in asks]} if asks else dict(held)

    return [
        renumbered(each, "asks")
        | ({"fix": [renumbered(step, "ask") for step in each["fix"]]} if each.get("fix") else {})
        for each in problems
    ]


def as_drafted(draft: Draft, numbers: Mapping[int, int]) -> Draft:
    """`draft` with the asks its steps answer numbered as the brief lists them, as `as_briefed`
    numbers those of a problem."""
    briefed = {taken: listed for listed, taken in numbers.items()}
    steps = tuple(
        step.model_copy(update={"ask": tuple(briefed.get(ask, ask) for ask in step.ask)})
        for step in draft.steps
    )
    return draft.model_copy(update={"steps": steps})
