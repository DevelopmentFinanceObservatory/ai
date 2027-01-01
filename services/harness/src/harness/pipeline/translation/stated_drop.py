"""A search answer that left out a scope choice its words state, and the question it puts to the
user.

The question offers only the readings a code path reaches. One is the answer as Search counted it: a
pick accepts every drop the question named, for the rest of the turn. The other is the stated option
in current prices, where Search holds back the answer's one drop for constant prices and no other
input of a calculation pins a dataset. Search names constant prices as the first reason it holds the
option back, so that reading may not exist, and the next search checks it.

Each set of drops is asked once a turn. The same set refused again closes the run.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Final, NamedTuple, cast

from pydantic import JsonValue

from harness.plan.model.phrasing import entities_phrase
from harness.plan.model.requirements import (
    DatasetRequirement,
    Entity,
    EvidenceRequirement,
    Unit,
    inputs_of,
)
from harness.plan.search.alternatives import answered_part, held_scope, stated_drops
from harness.plan.search.scope_choices import (
    PROVIDER_OPTION_LABELS,
    StatedDrop,
)
from harness.plan.state.slot import (
    SessionState,
    Slot,
    tuple_of_list,
    view_of_dict,
)
from harness.plan.terms.parties import flow_side

# A search's definite part left out a choice the searched words state.
STATED_DROP_STATUS = "stated_choice_not_applied"

# Code writes each option's label, so a pick of one is no words of the user's.
STATED_DROP_OPTION_PREFIX = "stated_drop:"
SERVED_READING = f"{STATED_DROP_OPTION_PREFIX}served"
CURRENT_PRICES_READING = f"{STATED_DROP_OPTION_PREFIX}current_prices"

STATED_DROP_STATE_KEY = "planner:stated_drop"
STATED_DROP_SLOT: Final[Slot[object, Mapping[str, Any] | None]] = Slot(STATED_DROP_STATE_KEY)
# The drops each question put to the user named, by the ask's call id.
ASKED_DROPS_STATE_KEY = "planner:stated_drops_asked"
ASKED_DROPS_SLOT: Final[Slot[Mapping[str, Any]]] = Slot(ASKED_DROPS_STATE_KEY, load=view_of_dict)
# The drops the user accepted this turn, each `[axis, requested, served]`.
ACCEPTED_DROPS_STATE_KEY = "planner:stated_drops_accepted"
ACCEPTED_DROPS_SLOT: Final[Slot[tuple[Any, ...], Sequence[Any]]] = Slot(
    ACCEPTED_DROPS_STATE_KEY, load=tuple_of_list
)

# Its axis, the option stated and the option served.
type DropKey = tuple[str, str, str | None]


def drop_key(drop: StatedDrop) -> DropKey:
    return (drop.axis, drop.requested, drop.served)


def _unit_words(unit: Unit) -> str:
    if unit.prices == "constant":
        return f"constant {unit.base_year} {unit.currency}"
    return f"current {unit.currency}"


def _capital(text: str) -> str:
    return f"{text[:1].upper()}{text[1:]}"


def figure_words(requirement: DatasetRequirement) -> str:
    """The figure `requirement` reads, in its words ("net ODA from Group of Seven to Africa")."""
    sides: dict[str | None, list[Entity]] = {"giving": [], "receiving": [], None: []}
    for entity in requirement.entities:
        sides[flow_side(entity.role) if entity.role else None].append(entity)
    parties = [
        f"{preposition} {entities_phrase(sides[side])}"
        for side, preposition in (("giving", "from"), ("receiving", "to"), (None, "for"))
        if sides[side]
    ]
    return " ".join([requirement.measure, *parties])


def offers_current_prices(requirement_id: str, requirements: Sequence[EvidenceRequirement]) -> bool:
    """Whether the planner can follow a pick of the stated option in current prices: a calculation
    over inputs in different prices is refused, and the pick moves this figure alone, so it must
    be the only dataset input of every calculation reading it.
    """
    by_id = {requirement.id: requirement for requirement in requirements}
    readers: dict[str, list[str]] = {}
    for requirement in requirements:
        for input_id in inputs_of(requirement):
            readers.setdefault(input_id, []).append(requirement.id)
    above: set[str] = set()
    walk = [requirement_id]
    while walk:
        for reader in readers.get(walk.pop(), ()):
            if reader not in above:
                above.add(reader)
                walk.append(reader)
    beneath: set[str] = set()
    walk = list(above)
    while walk:
        held = by_id.get(rid := walk.pop())
        if held is None or rid in beneath:
            continue
        beneath.add(rid)
        walk.extend(inputs_of(held))
    return not any(isinstance(by_id[rid], DatasetRequirement) for rid in beneath - {requirement_id})


class StatedDropAnswer(NamedTuple):
    """A definite answer to a search in the planner's words whose part `spec_id` left out choices
    those words state (`drops`). `current_prices` is whether the question offers the stated
    option in current prices.
    """

    spec_id: str
    drops: tuple[StatedDrop, ...]
    labels: Mapping[str, str]
    current_prices: bool = False

    def _label(self, option_id: str) -> str:
        return (
            PROVIDER_OPTION_LABELS.get(option_id)
            or self.labels.get(option_id)
            or option_id.partition(":")[2].replace("_", " ")
        )

    def readings(self, requirement: DatasetRequirement) -> list[dict[str, JsonValue]]:
        """The readings the question offers for `requirement`. `spec_id` is `None` for one no search
        has found.

        A label states the unit unless it already names the currency. A `search_unit` names no unit
        for the served reading, whose prices the plan settles.
        """
        unit = requirement.unit
        searched = unit or requirement.search_unit
        served = list(dict.fromkeys(drop.served for drop in self.drops if drop.served))
        readings: list[dict[str, JsonValue]] = []
        if served:
            words = ", ".join(self._label(option) for option in served)
            priced = unit is not None and re.search(rf"\b{unit.currency}\b", words) is not None
            readings.append(
                {
                    "id": SERVED_READING,
                    "label": f"{words}, in {_unit_words(unit)}" if unit and not priced else words,
                    "spec_id": self.spec_id,
                    "option_ids": cast("list[JsonValue]", served),
                    "confirmed": True,
                }
            )
        only = self.drops[0] if len(self.drops) == 1 else None
        if (
            self.current_prices
            and only is not None
            and only.why == "constant_prices"
            and searched is not None
            and searched.prices == "constant"
        ):
            current = Unit(currency=searched.currency, prices="current")
            readings.append(
                {
                    "id": CURRENT_PRICES_READING,
                    "label": f"{self._label(only.requested)}, in {_unit_words(current)}",
                    "spec_id": None,
                    "option_ids": [only.requested],
                    "confirmed": False,
                }
            )
        return readings

    def question(self, requirement: DatasetRequirement) -> str:
        """The question put to the user about `requirement`'s figure. It must be true whoever wrote
        the words that state an option.
        """
        said = []
        for drop in self.drops:
            stated = _capital(self._label(drop.requested))
            if drop.why == "constant_prices":
                said.append(f"{stated} is not published in constant prices.")
            elif drop.available:
                said.append(f"{stated} was not applied to the data found.")
            else:
                said.append(f"{stated} is not published for the data found.")
        said[0] = f"For {figure_words(requirement)}, {said[0][:1].lower()}{said[0][1:]}"
        readings = self.readings(requirement)
        if len(readings) == 1:
            said.append(f"Use {readings[0]['label']} instead?")
        else:
            said.append("Which should this figure use?")
        return " ".join(said)

    def reason(self, requirement: DatasetRequirement) -> str:
        stated = ", ".join(f"{drop.requested} ({drop.cause})" for drop in self.drops)
        served = ", ".join(drop.served for drop in self.drops if drop.served) or "other options"
        asked = (
            f"The words of {requirement.id!r} state {stated}, which Search's answer "
            f"{self.spec_id} does not count; it counts {served}, so it is not selectable."
        )
        readings = [str(reading["label"]) for reading in self.readings(requirement)]
        if not readings:
            return f"{asked} No reading counts it as stated; ask the user how to proceed."
        return f"{asked} Ask the user which reading to use: {'; '.join(readings)}."

    def detail(self, requirement: DatasetRequirement) -> dict[str, JsonValue]:
        return {
            "requirement_id": requirement.id,
            "spec_id": self.spec_id,
            "drops": [
                {
                    "axis": drop.axis,
                    "requested": drop.requested,
                    "served": drop.served,
                    "cause": drop.cause,
                    "why": drop.why,
                }
                for drop in self.drops
            ],
            "readings": cast("list[JsonValue]", self.readings(requirement)),
        }


def stated_drop_answer(
    spec_id: str,
    block: Mapping[str, Any] | None,
    *,
    answer: Mapping[str, Any] | None = None,
    accepted: Collection[DropKey] = (),
) -> StatedDropAnswer | None:
    """The stated choices a search's definite part left out in a way that changes what it counts,
    less those the user `accepted`; `None` where none is left.

    The part is `answer`, or the one `block` keeps. No search sends the conversation's context, so
    each stated entry is stated by the requirement's words.
    """
    part = answer or answered_part(block)
    if part is None:
        return None
    drops = tuple(drop for drop in stated_drops(part) if drop_key(drop) not in accepted)
    if not drops:
        return None
    held = held_scope(spec_id, block, answer=part)
    labels = {
        option.id: option.label
        for axis in (held.alternatives.axes if held is not None else ())
        for option in axis.options
    }
    return StatedDropAnswer(spec_id=spec_id, drops=drops, labels=labels)


def note_stated_drop(
    state: SessionState, requirement: DatasetRequirement, answer: StatedDropAnswer
) -> None:
    STATED_DROP_SLOT.write(
        state,
        {
            **answer.detail(requirement),
            "question": answer.question(requirement),
        },
    )


def load_stated_drop(state: SessionState) -> dict[str, Any] | None:
    held = STATED_DROP_SLOT.read(state)
    return dict(held) if isinstance(held, Mapping) else None


def clear_stated_drop(state: SessionState) -> None:
    STATED_DROP_SLOT.write(state, None)


def _keys(refusal: Mapping[str, Any]) -> list[list[str | None]]:
    return [
        [drop["axis"], drop["requested"], drop["served"]]
        for drop in refusal.get("drops") or ()
        if isinstance(drop, Mapping)
    ]


def note_asked(state: SessionState, call_id: str, refusal: Mapping[str, Any]) -> None:
    asked = dict(ASKED_DROPS_SLOT.read(state))
    asked[call_id] = _keys(refusal)
    ASKED_DROPS_SLOT.write(state, asked)


def asked_before(state: SessionState, refusal: Mapping[str, Any]) -> bool:
    named = sorted(map(tuple, _keys(refusal)), key=str)
    return any(
        sorted(map(tuple, keys), key=str) == named
        for keys in (ASKED_DROPS_SLOT.read(state)).values()
    )


def accept_stated_drops(state: SessionState, call_id: str, reply: Mapping[str, Any]) -> None:
    """Accept the drops the question of ask `call_id` named where the user picked the served
    reading. Any other answer accepts none.
    """
    if reply.get("kind") != "option" or reply.get("spec_id") != SERVED_READING:
        return
    named = ASKED_DROPS_SLOT.read(state).get(call_id) or []
    held = list(ACCEPTED_DROPS_SLOT.read(state))
    ACCEPTED_DROPS_SLOT.write(state, [*held, *(key for key in named if key not in held)])


def accepted_drops(state: SessionState) -> frozenset[DropKey]:
    return frozenset(
        (str(axis), str(requested), served)
        for axis, requested, served in ACCEPTED_DROPS_SLOT.read(state)
    )
