"""What each ask of a planner entry that ended without a plan came to, and why.

An ask is sound in a draft when the part of the draft that answers it is lowered and admitted by
itself, on a copy of the entry's state, so judging writes nothing the entry reads. A draft admitted
whole and then refused in translation also fails the asks the refused step serves, save on a choice
it refers to the user, which their pick settles.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from harness.agents.planner.carried import from_draft, mapping, proposal_arguments
from harness.agents.planner.draft.lower import Lowered, lowered_for
from harness.agents.planner.draft.model import (
    DECLINE_CODES,
    Draft,
    DraftError,
    Readings,
    asks_served,
)
from harness.agents.planner.prompt.refusals import CAUSE, USER_WHY, admission_problems
from harness.cards.plan_card.sentence_tables import (
    DECLINE_REASONS,
    referral_reason,
    refusal_clause,
)
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.translation.stated_drop import clear_stated_drop
from harness.plan.model.requirements import UnsupportedOperation
from harness.plan.state.plan_slots import (
    ASK_BREAKDOWNS_SLOT,
    ASKS_ACROSS_YEARS_SLOT,
    ASKS_SLOT,
    clear_plan,
    clear_unsupported,
)

logger = logging.getLogger(__name__)

Admit = Callable[[dict[str, Any], dict[str, Any]], Awaitable[Mapping[str, Any]]]
NOT_JUDGED = "not_judged"
NOT_DRAFTED_WHY = refusal_clause({"code": ProblemCode.INVALID_PLAN.value})


@dataclass
class SentDraft:
    draft: Draft | None = None
    problems: list[dict[str, Any]] = field(default_factory=list)
    admitted: bool = False
    referred: bool = False
    numbers: Mapping[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class AskOutcome:
    """What ask number `ask` of an entry came to. With a `code` of `None` it is sound in `draft`.
    Else it failed: `code` is empty where the planner declined it in words, and `step` where the
    refusal names none. `why` is the reason as the user reads it, naming no step, code or field.
    """

    ask: int
    draft: Draft | None = None
    code: str | None = None
    step: str = ""
    reason: str = ""
    why: str = NOT_DRAFTED_WHY

    @property
    def sound(self) -> bool:
        return self.code is None

    def said(self) -> dict[str, Any]:
        """The outcome as the orchestrator reads it. `for_next_brief` is not for the user."""
        told: dict[str, Any] = {"number": self.ask, "could_be_planned": self.sound}
        if not self.sound:
            told["reason"] = self.why
            if self.code:
                told["code"] = self.code
            if self.reason:
                told["for_next_brief"] = self.reason
        return told


def user_why(answer: Mapping[str, Any]) -> str:
    translation = mapping(answer.get("translation"))
    if translation and translation.get("outcome") != Outcome.OK.value:
        return referral_reason(
            translation.get("kind"),
            translation.get("constraint"),
            source_mismatch=translation.get("source_mismatch") is True,
            gap=translation.get("gap"),
        )
    return refusal_clause(mapping(answer.get("submission")) or answer)


def with_why(
    problems: Sequence[Mapping[str, Any]], answer: Mapping[str, Any]
) -> list[dict[str, Any]]:
    why = user_why(answer)
    return [{**each, USER_WHY: why} for each in problems]


async def ask_outcomes(
    sent: Sequence[SentDraft], state: Mapping[str, Any], admit: Admit
) -> tuple[AskOutcome, ...]:
    """The outcome of each ask over the drafts `sent`: sound in the last draft that settles it, else
    failed as the last draft that answers it failed, else declined as the last draft that
    declines it says.
    """
    return tuple(
        [await _outcome(ask, sent, state, admit) for ask in range(len(ASKS_SLOT.read(state)))]
    )


def refused_asks(sent: Sequence[SentDraft]) -> tuple[AskOutcome, ...]:
    if not sent:
        return ()
    last = sent[-1]
    named = {ask: found for found in reversed(last.problems) for ask in found.get("asks") or ()}
    return tuple(_failed(ask, last.draft, found) for ask, found in sorted(named.items()))


async def soundest(
    outcomes: Sequence[AskOutcome],
    sent: Sequence[SentDraft],
    state: Mapping[str, Any],
    admit: Admit,
) -> tuple[Draft, tuple[int, ...]] | None:
    last = {
        outcome.ask: index
        for outcome in outcomes
        if outcome.sound
        for index, each in enumerate(sent)
        if each.draft is outcome.draft
    }
    best: tuple[Draft, tuple[int, ...]] | None = None
    for index, each in reversed(list(enumerate(sent))):
        if each.draft is None:
            continue
        # An ask is judged from the last draft back, so none is sound past the draft it names.
        asks = tuple(
            [
                ask
                for ask, settled in last.items()
                if index == settled
                or (
                    index < settled
                    and any(ask in step.ask for step in each.draft.steps)
                    and await _judged(ask, each, each.draft, state, admit) is None
                )
            ]
        )
        if asks and (best is None or len(asks) > len(best[1])):
            best = each.draft, asks
    return best


async def _outcome(
    ask: int, sent: Sequence[SentDraft], state: Mapping[str, Any], admit: Admit
) -> AskOutcome:
    failed: AskOutcome | None = None
    declined: AskOutcome | None = None
    unread: AskOutcome | None = None
    for each in reversed(sent):
        if each.draft is None:
            if unread is None and each.problems:
                unread = _failed(ask, None, each.problems[0])
            continue
        if not any(ask in step.ask for step in each.draft.steps):
            why = next((d.why for d in each.draft.declined if d.ask == ask), None)
            if declined is None and why is not None:
                code, reason = _declined_as(why)
                declined = AskOutcome(ask, each.draft, code=code, why=reason)
            continue
        refused = await _judged(ask, each, each.draft, state, admit)
        if refused is None:
            return AskOutcome(ask, each.draft)
        failed = failed or _failed(ask, each.draft, refused)
    unanswered = AskOutcome(
        ask, code=ProblemCode.ASKS_UNACCOUNTED.value, reason="no draft answered or declined it"
    )
    return failed or declined or unread or unanswered


def _declined_as(why: str) -> tuple[str, str]:
    """The code of a decline for `why`, and its reason as the user reads it. The planner's words
    have no code, and read as the code lowering gives them, which claims no cause.
    """
    if why not in DECLINE_CODES:
        return "", DECLINE_REASONS[UnsupportedOperation.NO_OPERATION_COVERS]
    return why, DECLINE_REASONS[UnsupportedOperation(why)]


async def _judged(
    ask: int, sent: SentDraft, draft: Draft, state: Mapping[str, Any], admit: Admit
) -> Mapping[str, Any] | None:
    try:
        return await _refusal(ask, sent, draft, state, admit)
    except Exception:
        # The entry has ended; a fault here leaves the ask with no reason to state.
        logger.exception("ask %d could not be judged", ask)
        return {"code": NOT_JUDGED}


def _failed(ask: int, draft: Draft | None, found: Mapping[str, Any]) -> AskOutcome:
    return AskOutcome(
        ask,
        draft,
        code=str(found["code"]),
        step=str(found.get("step") or ""),
        reason=str(found.get(CAUSE) or found.get("say") or ""),
        why=str(found.get(USER_WHY) or NOT_DRAFTED_WHY),
    )


async def _refusal(
    ask: int, sent: SentDraft, draft: Draft, state: Mapping[str, Any], admit: Admit
) -> Mapping[str, Any] | None:
    serves = asks_served(draft)
    if sent.admitted and not sent.referred:
        for found in sent.problems:
            if ask in serves.get(found["step"], ()):
                return found
    own = [each for each in sent.problems if ask in each.get("asks", ())]
    try:
        part, arguments = asked_part(draft, state, (ask,))
    except DraftError as exc:
        return own[0] if own else from_draft(exc.problems[0])
    answer = await admit(narrowed(state, (ask,)), arguments)
    if answer.get("outcome") == Outcome.OK.value:
        return None
    ids = tuple(step.id for step in draft.steps)
    [found, *_] = admission_problems(
        answer, arguments, ids, draft.steps, unkeyed=part.unkeyed, serves=serves
    )
    found = next((each for each in own if each["code"] == found["code"]), found)
    return {**found, USER_WHY: user_why(answer)}


def asked_part(
    draft: Draft, state: Mapping[str, Any], asks: Collection[int]
) -> tuple[Lowered, dict[str, Any]]:
    """The part of `draft` that answers `asks`, and its arguments on a state narrowed to them."""
    part = lowered_for(draft, Readings.from_state(dict(state)), asks)
    arguments = proposal_arguments(part.proposal)
    number = {ask: index for index, ask in enumerate(sorted(asks))}
    answered = [{**each, "ask": number[each["ask"]]} for each in arguments["answered"]]
    return part, {**arguments, "answered": answered}


def narrowed(state: Mapping[str, Any], asks: Collection[int]) -> dict[str, Any]:
    number = {ask: index for index, ask in enumerate(sorted(asks))}
    alone = dict(state)
    clear_plan(alone)
    clear_unsupported(alone)
    clear_stated_drop(alone)
    listed = ASKS_SLOT.read(state)
    ASKS_SLOT.write(alone, [listed[ask] for ask in number])
    ASK_BREAKDOWNS_SLOT.write(
        alone,
        [
            each.model_copy(update={"ask": number[each.ask]}).model_dump(mode="json")
            for each in ASK_BREAKDOWNS_SLOT.read(state)
            if each.ask in number
        ]
        or None,
    )
    across = [number[ask] for ask in ASKS_ACROSS_YEARS_SLOT.read(state) if ask in number]
    ASKS_ACROSS_YEARS_SLOT.write(alone, across or None)
    return alone


__all__ = [
    "NOT_JUDGED",
    "AskOutcome",
    "SentDraft",
    "ask_outcomes",
    "asked_part",
    "narrowed",
    "refused_asks",
    "soundest",
    "user_why",
    "with_why",
]
