"""The question put to the user when an entry ends without a plan and some of its asks are
sound: whether to go on with those, leaving the rest out.

The part offered is that of one draft (`harness.agents.planner.asks.soundest`), compiled on a
copy of the turn's state before the question is put (`offered`), so a part that translation
refuses is not offered; a part that compiles and answers every ask is the entry's plan, with no
question. Where the part is refused on a choice only the user settles, such as which of several
datasets or names they mean, that choice is put to them first (`Referred`), and the offer
follows the draft their pick settles. The
server holds the draft in the state under the question's call id
(`Offer`), and a pick of `GO_ON` compiles it again as any plan is, with no model call.

An offer holds while the draft lowers to the proposal it lowered to when it was made, for the
same asks (`stamp`). Other asks, readings, prices or draft vocabulary lower it to another
proposal or to none, and the caller plans the question again.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any, Final

from common.canonical import canonical_digest
from common.reading.lists import joined

from harness.agents.planner.asks import AskOutcome, asked_part, narrowed, user_why
from harness.agents.planner.carried import mapping, proposal_arguments
from harness.agents.planner.draft.lower import lower
from harness.agents.planner.draft.model import (
    Draft,
    DraftError,
    Readings,
    asks_served,
)
from harness.agents.planner.draft.program import drop_program, store_program
from harness.agents.planner.prompt.choices import Choice, unasked, with_picks
from harness.agents.planner.prompt.refusals import (
    CAUSE,
    admission_problems,
    translation_problems,
)
from harness.pipeline.results import Outcome
from harness.pipeline.translation.discovery.log import DiscoveryLog, save_log
from harness.plan.model.plan import Plan
from harness.plan.state.held_plan import load_plan
from harness.plan.state.plan_slots import (
    ASK_BREAKDOWNS_SLOT,
    ASKS_ACROSS_YEARS_SLOT,
    ASKS_SLOT,
    FOUND_SOURCES_SLOT,
    PLAN_ROUNDS_SLOT,
    PLANNED_SPECS_SLOT,
)
from harness.plan.state.slot import SessionState, Slot

# Admission, translation and compiling of `propose_plan` arguments on a state
# (`harness.agents.planner.tools.propose_and_translate`).
Compile = Callable[[dict[str, Any], dict[str, Any]], Awaitable[Mapping[str, Any]]]

# The ids of the question's options. Code writes each label, so a pick of one is no words
# of the user's (`harness.studio.answers.answer_turn_lines`).
OFFER_OPTION_PREFIX = "sound_asks:"
GO_ON = f"{OFFER_OPTION_PREFIX}go_on"
STOP = f"{OFFER_OPTION_PREFIX}stop"

# The turn's offer (`hold`), kept once answered so that no other is made.
OFFER_STATE_KEY = "planner:sound_asks_offer"
OFFER_SLOT: Final[Slot[Mapping[str, Any] | None]] = Slot(OFFER_STATE_KEY)

# Why an ask sound in another draft than the one offered is left out.
_APART = "it was planned only apart from the rest"
# What the card, the question or the refusal of an entry that planned again opens with.
STALE_NOTE = (
    "What the plan would have rested on changed after you were asked, so the question was "
    "planned again."
)


@dataclass(frozen=True)
class CompiledPart:
    """A part that compiled: the state it is recorded in, narrowed to its asks, its plan and
    the plan's summary (`harness.agents.planner.tools.declare_ready`)."""

    state: dict[str, Any]
    plan: Plan
    summary: Mapping[str, Any]


@dataclass(frozen=True)
class RefusedPart:
    """A part that did not compile: what refused it, and what each ask it fails came to:
    those the refusal names (`named`), or every ask where it names none; and the spec block
    of each dataset its translation `found`, by spec id."""

    answer: Mapping[str, Any]
    failed: tuple[AskOutcome, ...]
    named: bool
    found: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class Referred:
    """A choice only the user settles, put to them before any offer: the `choice`, the
    `translation` that referred it, and the spec `blocks` of the datasets that translation
    found."""

    choice: Choice
    translation: Mapping[str, Any]
    blocks: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class Offered:
    """The share of a draft that compiles: its compiled `part`, the `draft` it is of, with the
    user's picks stated, and the `asks` it answers."""

    part: CompiledPart
    draft: Draft
    asks: tuple[int, ...]


@dataclass(frozen=True)
class Offer:
    """An offer put to the user: the `draft`, the `asks` it would go on with, by number, each
    ask it would leave out with why (`left`), its `stamp`, and the refusal the entry ends on
    (`refused`, with what each ask came to under `said`) where the user does not take it."""

    draft: Draft
    asks: tuple[int, ...]
    left: tuple[Mapping[str, Any], ...]
    stamp: str
    refused: Mapping[str, Any]
    said: tuple[Mapping[str, Any], ...]

    def stored(self, call_id: str) -> dict[str, Any]:
        """The offer as `OFFER_SLOT` keeps it, under the question's `call_id`."""
        return {
            "call_id": call_id,
            "draft": self.draft.model_dump(mode="json", by_alias=True, exclude_defaults=True),
            "asks": list(self.asks),
            "left": [dict(each) for each in self.left],
            "stamp": self.stamp,
            "refused": dict(self.refused),
            "said": [dict(each) for each in self.said],
        }


async def compiled_part(
    state: Mapping[str, Any], draft: Draft, asks: Sequence[int], compile_: Compile
) -> CompiledPart | RefusedPart:
    """The part of `draft` that answers `asks`, admitted, translated and compiled on a copy of
    `state` narrowed to them. The program kept beside the plan is the part's own steps, where
    they lower to the plan; where they do not, the plan reads as one with none.

    Raises:
        DraftError: If the part does not lower.
    """
    _, arguments = asked_part(draft, state, asks)
    alone = narrowed(state, asks)
    PLAN_ROUNDS_SLOT.write(alone, 0)
    # The part is a proposal of its own, so the searches of an equal draft do not count
    # against its own.
    save_log(alone, DiscoveryLog())
    program = _program(draft, asks)
    answer = await compile_(alone, arguments)
    plan, summary = load_plan(alone), mapping(answer.get("summary"))
    if plan is None or summary is None:
        refused = _refused_part(answer, arguments, program, asks)
        return replace(refused, found=FOUND_SOURCES_SLOT.read(alone))
    drop_program(alone)
    with suppress(DraftError):
        if proposal_arguments(lower(program, Readings.from_state(alone))) == arguments:
            store_program(alone, plan, program)
    PLANNED_SPECS_SLOT.write(alone, list(dict.fromkeys(s.spec for s in program.steps if s.spec)))
    return CompiledPart(alone, plan, summary)


def _program(draft: Draft, asks: Sequence[int]) -> Draft:
    """The steps of `draft` that serve `asks`, which it numbers afresh in order."""
    number = {ask: index for index, ask in enumerate(sorted(asks))}
    serves = asks_served(draft)
    return Draft(
        steps=tuple(
            step.model_copy(update={"ask": tuple(number[ask] for ask in step.ask if ask in number)})
            for step in draft.steps
            if number.keys() & set(serves[step.id])
        )
    )


def _refused_part(
    answer: Mapping[str, Any], arguments: Mapping[str, Any], program: Draft, asks: Sequence[int]
) -> RefusedPart:
    """What the refusal `answer` makes of the part of `asks` that `arguments` state. A refusal
    is about the asks it names, or those the step it names serves."""
    ids = tuple(step.id for step in program.steps)
    serves = asks_served(program)
    translation = mapping(answer.get("translation")) or {}
    if answer.get("outcome") == Outcome.OK.value and "submission" not in answer:
        problems = translation_problems(translation, ids, program.steps, arguments=arguments)
    else:
        gate = mapping(answer.get("submission")) or answer
        problems = admission_problems(gate, arguments, ids, program.steps, serves=serves)
    listed, why = sorted(asks), user_why(answer)

    def failed(ask: int, found: Mapping[str, Any]) -> AskOutcome:
        reason = str(found.get(CAUSE) or found["say"])
        return AskOutcome(ask, code=found["code"], step=found["step"], reason=reason, why=why)

    named: dict[int, AskOutcome] = {}
    for each in problems:
        for number in each.get("asks") or serves.get(each["step"]) or ():
            named.setdefault(listed[number], failed(listed[number], each))
    if named:
        return RefusedPart(answer, tuple(named.values()), named=True)
    return RefusedPart(answer, tuple(failed(ask, problems[0]) for ask in listed), named=False)


async def offered(
    state: Mapping[str, Any],
    part: tuple[Draft, tuple[int, ...]],
    outcomes: Sequence[AskOutcome],
    compile_: Compile,
) -> tuple[Offered | Referred | None, tuple[AskOutcome, ...]]:
    """The largest share of `part`, a draft and its sound asks, that compiles, `None` where
    nothing of it does; and `outcomes` with each ask compiling refused now failed. A refusal
    that refers a choice to the user is met with the pick they made of it (`with_picks`), or
    gives the choice where no ask has put it to them (`unasked`). Any other takes off the asks
    it names, or the last one where it names none, so there is at most one compile for each ask
    and each pick."""
    draft, asks = part
    settled = {outcome.ask: outcome for outcome in outcomes}
    while asks:
        tried = await compiled_part(state, draft, asks, compile_)
        if isinstance(tried, CompiledPart):
            return Offered(tried, draft, asks), tuple(settled.values())
        translation = mapping(tried.answer.get("translation")) or {}
        if (picked := with_picks(draft, state, translation)) != draft:
            draft = picked
            continue
        if (choice := unasked(state, translation)) is not None:
            return Referred(choice, translation, tried.found), tuple(settled.values())
        failed = tried.failed if tried.named else tried.failed[-1:]
        settled |= {outcome.ask: outcome for outcome in failed}
        asks = tuple(ask for ask in asks if settled[ask].sound)
    return None, tuple(settled.values())


def left_out(
    state: Mapping[str, Any], outcomes: Sequence[AskOutcome], asks: Sequence[int]
) -> tuple[Mapping[str, Any], ...]:
    """Each ask `asks` leaves out, in the words it was put in, with why as the user reads it,
    whether a plan of it alone passes admission, the parties it breaks down by, and whether it is
    across years."""
    listed = ASKS_SLOT.read(state)
    breakdowns = {
        each.ask: each.model_dump(mode="json") for each in ASK_BREAKDOWNS_SLOT.read(state)
    }
    across = ASKS_ACROSS_YEARS_SLOT.read(state)
    return tuple(
        {
            "ask": listed[o.ask],
            "reason": _APART if o.sound else o.why,
            "could_be_planned": o.sound,
            "breakdown": breakdowns.get(o.ask),
            "across_years": o.ask in across,
        }
        for o in outcomes
        if o.ask not in asks
    )


def stamp(state: dict[str, Any], draft: Draft, asks: Sequence[int]) -> str:
    """A digest of what an offer of `draft` for `asks` rests on: every ask as put, the plan on
    record, and the proposal the part lowers to.

    Raises:
        DraftError: If the part does not lower.
    """
    _, arguments = asked_part(draft, state, asks)
    plan = load_plan(state)
    return canonical_digest(
        {
            "asks": list(ASKS_SLOT.read(state)),
            "breakdowns": [b.model_dump(mode="json") for b in ASK_BREAKDOWNS_SLOT.read(state)],
            "across_years": list(ASKS_ACROSS_YEARS_SLOT.read(state)),
            "plan": plan.model_dump(mode="json") if plan is not None else None,
            "proposal": arguments,
        }
    )


def held_offer(state: SessionState, call_id: str) -> Mapping[str, Any] | None:
    """The offer the question of `call_id` put to the user, as `hold` keeps it."""
    held = OFFER_SLOT.read(state)
    return held if held is not None and held["call_id"] == call_id else None


def standing_draft(state: dict[str, Any], held: Mapping[str, Any]) -> Draft | None:
    """The draft of the offer `held`, `None` where what it rests on has changed (`stamp`)."""
    try:
        draft = Draft.model_validate(held["draft"])
        return draft if stamp(state, draft, held["asks"]) == held["stamp"] else None
    except (DraftError, ValueError, LookupError):
        # The draft's vocabulary, or the asks it numbers, moved on.
        return None


def hold(state: dict[str, Any], offer: Offer) -> tuple[str, dict[str, Any]]:
    """Keep `offer` in `state`, with the asks it goes on with in words (`kept`), and give the
    id and arguments of the question that puts it to the user, as
    `harness.agents.planner.tools.hold_ask` takes them. The message alone names the asks, each
    once, and the options count them."""
    call_id = f"offer_{uuid.uuid4().hex}"
    listed = ASKS_SLOT.read(state)
    kept = quoted([listed[ask] for ask in offer.asks])
    OFFER_SLOT.write(state, {**offer.stored(call_id), "kept": kept})
    return call_id, {
        "message": f"{left_out_words(offer.left)} Go on with {kept} only?",
        "candidates": [],
        "options": [
            {"id": GO_ON, "label": _go_on(len(offer.asks))},
            {
                "id": STOP,
                "label": f"Do not go on without {'it' if len(offer.left) == 1 else 'them'}",
            },
        ],
        "recommended_spec_id": None,
        "rationale": None,
    }


def quoted(asks: Sequence[str]) -> str:
    """`asks` as an English list, each quoted whole, since two may differ only in their last
    words. `harness.plan.model.text.MAX_ASK_CHARS` bounds each."""
    return joined([f'"{ask.strip().rstrip(".")}"' for ask in asks])


def _go_on(kept: int) -> str:
    """The option to go on with the `kept` asks the question lists."""
    return "Go on with the other part" if kept == 1 else f"Go on with the other {kept} parts"


def left_out_words(left: Sequence[Mapping[str, Any]]) -> str:
    """What `left`, the asks a plan leaves out (`left_out`), come to as the user reads it."""
    return " ".join(left_out_sentences(left))


def left_out_sentences(left: Sequence[Mapping[str, Any]]) -> list[str]:
    """One sentence for the asks of `left` each reason leaves out."""
    alike: dict[tuple[bool, str], list[str]] = {}
    for each in left:
        alike.setdefault((each["could_be_planned"], each["reason"]), []).append(each["ask"])
    return [
        _apart_words(asks) if could_be_planned else f"{quoted(asks)} cannot be planned: {reason}."
        for (could_be_planned, reason), asks in alike.items()
    ]


def _apart_words(asks: Sequence[str]) -> str:
    if len(asks) == 1:
        return f"{quoted(asks)} is not in this plan: {_APART}."
    return f"{quoted(asks)} are not in this plan: they were planned only apart from the rest."


def refused_again(
    said: Sequence[Mapping[str, Any]], failed: Sequence[AskOutcome]
) -> list[dict[str, Any]]:
    """`said`, what each ask came to as the orchestrator reads it, with `failed` in place."""
    now = {outcome.ask: outcome for outcome in failed}
    return [
        outcome.said() if (outcome := now.get(each["number"])) is not None else dict(each)
        for each in said
    ]
