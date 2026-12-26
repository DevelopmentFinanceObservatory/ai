"""What each ask of a planner entry that ended without a plan came to: sound in the last
draft that settles it, or failed, and why.

An ask is sound in a draft when the part of the draft that answers it is lowered and
admitted by itself (`harness.agents.planner.draft.lower.lowered_for`). Admission runs on a
copy of the entry's state narrowed to that ask, so the judging writes nothing the entry
reads, and it translates nothing. A draft admitted whole and then refused in translation
also fails the asks that the refused step serves.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from harness.agents.planner.carried import from_draft, proposal_arguments
from harness.agents.planner.draft.lower import lowered_for
from harness.agents.planner.draft.model import Draft, DraftError, Readings, asks_served
from harness.agents.planner.prompt.refusals import CAUSE, admission_problems
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.translation.stated_drop import clear_stated_drop
from harness.plan.state.plan_slots import (
    ASK_BREAKDOWNS_SLOT,
    ASKS_ACROSS_YEARS_SLOT,
    ASKS_SLOT,
    clear_plan,
    clear_unsupported,
)

logger = logging.getLogger(__name__)

# Admission of `propose_plan` arguments on a state (`harness.agents.planner.tools`).
Admit = Callable[[dict[str, Any], dict[str, Any]], Awaitable[Mapping[str, Any]]]
# The code of an ask whose part of a draft could not be judged.
NOT_JUDGED = "not_judged"


@dataclass
class SentDraft:
    """One program the planner sent and what refused it: the `draft` as lowering took it,
    `None` where it was no program; the `problems` it was answered with, each with its
    `CAUSE` where it has one; and whether they came after admission took the whole draft
    (`admitted`)."""

    draft: Draft | None = None
    problems: list[dict[str, Any]] = field(default_factory=list)
    admitted: bool = False


@dataclass(frozen=True)
class AskOutcome:
    """What ask number `ask` of an entry came to. With no `code` it is sound in `draft`,
    whose part answering it `harness.agents.planner.draft.lower.lowered_for` gives. Else it
    failed: on `code`, at the draft's `step`, empty where the refusal names none, for
    `reason`, empty where the planner declined the ask."""

    ask: int
    draft: Draft | None = None
    code: str | None = None
    step: str = ""
    reason: str = ""

    @property
    def sound(self) -> bool:
        return self.code is None


async def ask_outcomes(
    sent: Sequence[SentDraft], state: Mapping[str, Any], admit: Admit
) -> tuple[AskOutcome, ...]:
    """The outcome of each ask `state` lists over the drafts `sent`, in order: sound in the
    last draft that settles it, else failed as the last draft that answers it failed, else
    declined as the last draft that declines it says."""
    return tuple(
        [await _outcome(ask, sent, state, admit) for ask in range(len(ASKS_SLOT.read(state)))]
    )


def refused_asks(sent: Sequence[SentDraft]) -> tuple[AskOutcome, ...]:
    """The asks the problems of the last of the drafts `sent` name, as failed."""
    if not sent:
        return ()
    last = sent[-1]
    named = {ask: found for found in reversed(last.problems) for ask in found.get("asks") or ()}
    return tuple(_failed(ask, last.draft, found) for ask, found in sorted(named.items()))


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
                declined = AskOutcome(ask, each.draft, code=why)
            continue
        try:
            refused = await _refusal(ask, each, each.draft, state, admit)
        except Exception:
            # The entry has ended; a fault here leaves the ask with no reason to state.
            logger.exception("ask %d could not be judged", ask)
            refused = {"code": NOT_JUDGED}
        if refused is None:
            return AskOutcome(ask, each.draft)
        failed = failed or _failed(ask, each.draft, refused)
    unanswered = AskOutcome(
        ask, code=ProblemCode.ASKS_UNACCOUNTED.value, reason="no draft answered or declined it"
    )
    return failed or declined or unread or unanswered


def _failed(ask: int, draft: Draft | None, found: Mapping[str, Any]) -> AskOutcome:
    return AskOutcome(
        ask,
        draft,
        code=str(found["code"]),
        step=str(found.get("step") or ""),
        reason=str(found.get(CAUSE) or found.get("say") or ""),
    )


async def _refusal(
    ask: int, sent: SentDraft, draft: Draft, state: Mapping[str, Any], admit: Admit
) -> Mapping[str, Any] | None:
    """The problem with the part of `draft` that answers `ask`; `None` where it is sound."""
    serves = asks_served(draft)
    if sent.admitted:
        for found in sent.problems:
            if not found["step"] or ask in serves.get(found["step"], ()):
                return found
    try:
        part = lowered_for(draft, Readings.from_state(dict(state)), {ask})
    except DraftError as exc:
        return from_draft(exc.problems[0])
    arguments = proposal_arguments(part.proposal)
    [answered] = arguments["answered"]
    answer = await admit(_narrowed(state, ask), {**arguments, "answered": [{**answered, "ask": 0}]})
    if answer.get("outcome") == Outcome.OK.value:
        return None
    ids = tuple(step.id for step in draft.steps)
    [found, *_] = admission_problems(answer, arguments, ids, unkeyed=part.unkeyed, serves=serves)
    # The whole draft's own problem with the ask, where it is this one, knows its other steps.
    return next(
        (
            each
            for each in sent.problems
            if each["code"] == found["code"] and ask in each.get("asks", ())
        ),
        found,
    )


def _narrowed(state: Mapping[str, Any], ask: int) -> dict[str, Any]:
    """A copy of `state` whose one ask is `ask`, holding no plan and no earned decline."""
    alone = dict(state)
    clear_plan(alone)
    clear_unsupported(alone)
    clear_stated_drop(alone)
    ASKS_SLOT.write(alone, [ASKS_SLOT.read(state)[ask]])
    ASK_BREAKDOWNS_SLOT.write(
        alone,
        [
            each.model_copy(update={"ask": 0}).model_dump(mode="json")
            for each in ASK_BREAKDOWNS_SLOT.read(state)
            if each.ask == ask
        ]
        or None,
    )
    ASKS_ACROSS_YEARS_SLOT.write(alone, [0] if ask in ASKS_ACROSS_YEARS_SLOT.read(state) else None)
    return alone


__all__ = ["NOT_JUDGED", "AskOutcome", "SentDraft", "ask_outcomes", "refused_asks"]
