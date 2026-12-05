"""A search answer that left out a scope choice its words state, and the question it
puts to the user.

Search answers a search in the planner's words with a part whose scope choices it
records (`harness.scope_choices.PartScope`). An entry those words state that Search
did not apply, where the part counts another option on that axis, changes what the
part counts (`harness.scope_choices.measure_changing_drops`). Discovery
(`translator.discovery`) and admission (`submission.service._aligned_bases`, over a
search `planner.source_reads.pin_by_search` held) refuse such an answer as
`stated_choice_not_applied`, naming every drop, and each writes its refusal to one
state slot (`note_stated_drop`). The minimal planner reads that slot and puts the
question to the user in code (`planner.minimal.agent`), offering only the readings
a code path reaches:

- the served reading, the answered part as Search counted it. A pick of it accepts
  every drop the question named (`accept_stated_drops`), and both checks skip an
  accepted drop for the rest of the turn (`accepted_drops`), so the planner's
  unchanged read passes;
- the stated option in current prices, where it is the answer's one drop and Search
  holds it back for constant prices (`why` `constant_prices`). Search names constant
  prices as the first reason it holds the option back, so this reading may not exist:
  the planner reads it by changing the unit, and the next search checks it.

A stated option the part offers and Search did not apply is asked with the served
reading alone. Each set of drops is asked once a turn (`asked_before`): the same set
refused again after its question closes the run.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, NamedTuple, cast

from harness.scope_choices import StatedDrop, measure_changing_drops, part_scope
from planner.plan import SessionState, Unit
from pydantic import JsonValue

# The status a search held for an unpinned input states when its definite part left
# out a choice the searched words state (`submission.service.SearchedPin`).
STATED_DROP_STATUS = "stated_choice_not_applied"

# The ids of the options the question offers. Code writes each label, so a pick of
# one is no words of the user's (`harness.studio._answer_turn_lines`).
STATED_DROP_OPTION_PREFIX = "stated_drop:"
SERVED_READING = f"{STATED_DROP_OPTION_PREFIX}served"
CURRENT_PRICES_READING = f"{STATED_DROP_OPTION_PREFIX}current_prices"

# The refusal the last proposal met for a stated drop (`note_stated_drop`).
STATED_DROP_STATE_KEY = "planner:stated_drop"
# The drops each question put to the user named, by the ask's call id.
ASKED_DROPS_STATE_KEY = "planner:stated_drops_asked"
# The drops the user accepted this turn, each `[axis, requested, served]`.
ACCEPTED_DROPS_STATE_KEY = "planner:stated_drops_accepted"

# A drop as the turn keeps it: its axis, the option stated and the option served.
type DropKey = tuple[str, str, str | None]


def drop_key(drop: StatedDrop) -> DropKey:
    """The axis, stated option and served option of `drop`."""
    return (drop.axis, drop.requested, drop.served)


def _unit_words(unit: Unit) -> str:
    if unit.prices == "constant":
        return f"constant {unit.base_year} {unit.currency}"
    return f"current {unit.currency}"


def _capital(text: str) -> str:
    return f"{text[:1].upper()}{text[1:]}"


class StatedDropAnswer(NamedTuple):
    """A definite answer to a search in the planner's words whose part `spec_id` left
    out choices those words state (`drops`, each that changes what the part counts).
    `labels` holds each option's label on the part, by option id, the words the plan
    card shows for it."""

    spec_id: str
    drops: tuple[StatedDrop, ...]
    labels: Mapping[str, str]

    def _label(self, option_id: str) -> str:
        return self.labels.get(option_id) or option_id.partition(":")[2].replace("_", " ")

    def readings(self, unit: Unit | None) -> list[dict[str, JsonValue]]:
        """The readings the question offers (the module docstring), each with its
        option `id`, its `label` in the part's option labels and `unit`, the dataset it
        reads (`None` for one no search has found), the options it counts, and whether
        Search's answer shows it is served."""
        served = list(dict.fromkeys(drop.served for drop in self.drops if drop.served))
        readings: list[dict[str, JsonValue]] = []
        if served:
            words = ", ".join(self._label(option) for option in served)
            readings.append(
                {
                    "id": SERVED_READING,
                    "label": f"{words}, in {_unit_words(unit)}" if unit else words,
                    "spec_id": self.spec_id,
                    "option_ids": cast("list[JsonValue]", served),
                    "confirmed": True,
                }
            )
        only = self.drops[0] if len(self.drops) == 1 else None
        if (
            only is not None
            and only.why == "constant_prices"
            and unit is not None
            and unit.prices == "constant"
        ):
            current = Unit(currency=unit.currency, prices="current")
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

    def question(self) -> str:
        """The question put to the user: why each stated option is not what the data
        found counts, true whoever wrote the words that state it."""
        said = []
        for drop in self.drops:
            stated = _capital(self._label(drop.requested))
            if drop.why == "constant_prices":
                said.append(f"{stated} is not published in constant prices.")
            elif drop.available:
                said.append(f"{stated} was not applied to the data found.")
            else:
                said.append(f"{stated} is not published for the data found.")
        return f"{' '.join(said)} Which should this use?"

    def reason(self, requirement_id: str, unit: Unit | None) -> str:
        """Why the answer is refused, naming every drop and the readings, in the
        planner's terms."""
        stated = ", ".join(f"{drop.requested} ({drop.cause})" for drop in self.drops)
        served = ", ".join(drop.served for drop in self.drops if drop.served) or "other options"
        asked = (
            f"The words of {requirement_id!r} state {stated}, which Search's answer "
            f"{self.spec_id} does not count; it counts {served}, so it is not selectable."
        )
        readings = [str(reading["label"]) for reading in self.readings(unit)]
        if not readings:
            return f"{asked} No reading counts it as stated; ask the user how to proceed."
        return f"{asked} Ask the user which reading to use: {'; '.join(readings)}."

    def detail(self, requirement_id: str, unit: Unit | None) -> dict[str, JsonValue]:
        """The refusal's `detail`: every drop and the readings, as data."""
        return {
            "requirement_id": requirement_id,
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
            "readings": cast("list[JsonValue]", self.readings(unit)),
        }


def stated_drop_answer(
    spec_id: str, block: Mapping[str, Any] | None, *, accepted: Collection[DropKey] = ()
) -> StatedDropAnswer | None:
    """The stated choices `block`, the definite spec block of `spec_id` a search in the
    planner's words answered, left out in a way that changes what it counts
    (`harness.scope_choices.measure_changing_drops`), less the drops the user
    `accepted`; `None` where none is left.

    The words are the requirement's own: neither discovery nor
    `planner.source_reads.pin_by_search` sends the conversation's context, so each
    stated entry is stated by the search's own words. A block whose scope choices this
    release cannot read states none.
    """
    scope = part_scope(spec_id, block)
    if scope is None:
        return None
    drops = tuple(drop for drop in measure_changing_drops(scope) if drop_key(drop) not in accepted)
    if not drops:
        return None
    labels = {option.option_id: option.label for c in scope.choices for option in c.options}
    return StatedDropAnswer(spec_id=spec_id, drops=drops, labels=labels)


def note_stated_drop(
    state: SessionState, requirement_id: str, answer: StatedDropAnswer, unit: Unit | None
) -> None:
    """Hold the refusal of `answer` for `requirement_id` as the proposal's last: its
    `detail` and the question it puts to the user."""
    state[STATED_DROP_STATE_KEY] = {
        **answer.detail(requirement_id, unit),
        "question": answer.question(),
    }


def load_stated_drop(state: SessionState) -> dict[str, Any] | None:
    """The refusal `note_stated_drop` holds, or `None`."""
    held = state.get(STATED_DROP_STATE_KEY)
    return dict(held) if isinstance(held, Mapping) else None


def clear_stated_drop(state: SessionState) -> None:
    """Forget the refusal `note_stated_drop` holds."""
    state[STATED_DROP_STATE_KEY] = None


def _keys(refusal: Mapping[str, Any]) -> list[list[str | None]]:
    """The drops `refusal`, a held refusal, names, each `[axis, requested, served]`."""
    return [
        [drop["axis"], drop["requested"], drop["served"]]
        for drop in refusal.get("drops") or ()
        if isinstance(drop, Mapping)
    ]


def note_asked(state: SessionState, call_id: str, refusal: Mapping[str, Any]) -> None:
    """Note that the question of ask `call_id` named the drops `refusal` names."""
    asked = dict(state.get(ASKED_DROPS_STATE_KEY) or {})
    asked[call_id] = _keys(refusal)
    state[ASKED_DROPS_STATE_KEY] = asked


def asked_before(state: SessionState, refusal: Mapping[str, Any]) -> bool:
    """Whether a question this turn already named the drops `refusal` names."""
    named = sorted(map(tuple, _keys(refusal)), key=str)
    return any(
        sorted(map(tuple, keys), key=str) == named
        for keys in (state.get(ASKED_DROPS_STATE_KEY) or {}).values()
    )


def accept_stated_drops(state: SessionState, call_id: str, reply: Mapping[str, Any]) -> None:
    """Accept the drops the question of ask `call_id` named where `reply`, the user's
    answer to it, picks the served reading. Any other answer accepts none."""
    if reply.get("kind") != "option" or reply.get("spec_id") != SERVED_READING:
        return
    named = (state.get(ASKED_DROPS_STATE_KEY) or {}).get(call_id) or []
    held = list(state.get(ACCEPTED_DROPS_STATE_KEY) or [])
    state[ACCEPTED_DROPS_STATE_KEY] = [*held, *(key for key in named if key not in held)]


def accepted_drops(state: SessionState) -> frozenset[DropKey]:
    """The drops the user accepted this turn (`accept_stated_drops`)."""
    return frozenset(
        (str(axis), str(requested), served)
        for axis, requested, served in state.get(ACCEPTED_DROPS_STATE_KEY) or ()
    )
