"""The planner's tool bodies, over a `PlannerCall` and no agent framework.

A `propose_plan` whose translation compiles declares the plan ready in code, with no model call.
That approves nothing: whatever runs the planner withholds execution until the user's answer
arrives.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import (
    Callable,
    Mapping,
)
from typing import Any, Final, NamedTuple

from harness.agents.planner.authored import authored_answer
from harness.agents.planner.call import (
    CallSession,
    PlannerCall,
    answered_since_referral,
    candidate_ids,
)
from harness.agents.planner.reads.source_reads import with_source_reads
from harness.agents.planner.submit.chain import PROPOSE_PLAN as PROPOSE_PLAN_PROPOSER
from harness.agents.planner.submit.chain import Proposal, submit
from harness.agents.planner.submit.pins import COMBINATION_OPTIONS
from harness.agents.planner.translate.tool import Translate
from harness.pipeline.prices import PRICES_OPTIONS
from harness.pipeline.results import Action, Outcome, ProblemCode, ok, problem
from harness.pipeline.stated_scope import StatedScopeReader, read_stated_scope
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.referral import (
    USER_DECIDES,
    Referral,
    ReferralKind,
    clear_referral,
    load_referral,
)
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan, plan_revision, split_of
from harness.plan.state.held_plan import load_plan
from harness.plan.state.slot import SessionState, Slot
from harness.plan.texts import ASK_USER_NAME, PLANNER_ASK

logger = logging.getLogger(__name__)


def _approval_summary(plan: Plan) -> dict[str, object]:
    """The plan's decisions, requirements, sources and steps are absent on purpose: readers take
    them from the plan record, and a copy here could disagree with it.
    """
    workflow = plan.workflow
    assert workflow is not None
    return {
        "version": plan.version,
        "revision": plan_revision(plan),
        "warnings": [warning.model_dump(mode="json") for warning in workflow.warnings],
    }


def _execution_blocked(plan: Plan, call: PlannerCall) -> dict[str, object] | None:
    """The last check is an allowlist on `plan.status`: a plan seeded back from a failed run still
    has a workflow and its version, so it would pass every other check and reach the user as
    though it could be approved.
    """
    if plan.status is PlanStatus.REJECTED:
        return problem(
            ProblemCode.PLAN_REJECTED,
            "The current plan was rejected. Propose a new one before executing.",
            outcome=Outcome.REFUSED,
            action=PROPOSE_PLAN_PROPOSER.action(),
        )
    referral = load_referral(call.state)
    if referral is not None:
        asks_user = referral.kind in USER_DECIDES and not answered_since_referral(call)
        return problem(
            ProblemCode.REFERRAL_PENDING,
            "The translator referred this plan back; settle the referral with the user "
            "and propose again before executing.",
            outcome=Outcome.REFUSED,
            detail={"referral": authored_answer(referral.model_dump(mode="json"), split_of(plan))},
            action=Action(call=PLANNER_ASK) if asks_user else PROPOSE_PLAN_PROPOSER.action(),
        )
    if plan.status is PlanStatus.DRAFT or plan.workflow is None:
        # A draft has no workflow until it is translated, so approving one would approve nothing to
        # run.
        return problem(
            ProblemCode.WORKFLOW_MISSING,
            "This plan has not compiled into a workflow, so nothing can execute yet. "
            "Propose it again, with its `version` as `amends_version`, to have it "
            "translated.",
            outcome=Outcome.REFUSED,
            action=PROPOSE_PLAN_PROPOSER.action(),
        )
    if plan.status is not PlanStatus.PENDING_APPROVAL:
        return problem(
            ProblemCode.TRANSITION_REFUSED,
            f"This plan is {plan.status.value}, not awaiting approval, so it cannot be "
            "declared ready. Propose a new plan before executing.",
            outcome=Outcome.REFUSED,
            detail={"status": plan.status.value},
            action=PROPOSE_PLAN_PROPOSER.action(),
        )
    return None


def declare_ready(
    answer: dict[str, object],
    call: PlannerCall,
) -> dict[str, object]:
    """Declare the plan on record ready when the translation of `answer`, an accepted `propose_plan`
    answer, compiled.

    A ready plan adds `summary`, and a plan `_execution_blocked` stops adds its problem under
    `submission`. Declaring a plan ready approves nothing: whatever runs this agent waits for the
    user's answer, keyed on the summary's revision.
    """
    translation = answer.get("translation")
    if not isinstance(translation, dict) or translation.get("outcome") != Outcome.OK.value:
        return answer
    plan = load_plan(call.state)
    assert plan is not None, "a translation answers ok only for the plan on record"
    blocked = _execution_blocked(plan, call)
    if blocked is not None:
        return {**answer, "submission": blocked}
    return {**answer, "summary": _approval_summary(plan)}


# A call naming none of these changes nothing about the version it amends.
_PATCH_ARGUMENTS = (
    "decisions",
    "evidence_requirements",
    "removed_decisions",
    "removed_evidence_requirements",
    "declined",
    "answered",
    "removed_asks",
)


def _transient_retry(arguments: Mapping[str, Any], state: SessionState) -> Plan | None:
    """A transient referral (the data service did not answer) leaves the recorded plan as it was, so
    a call that amends that version and changes nothing records no new version and spends no plan
    round.
    """
    referral = load_referral(state)
    plan = load_plan(state)
    if (
        referral is None
        or referral.outcome is not Outcome.TRANSIENT
        or plan is None
        or arguments.get("amends_version") != plan.version
        or any(arguments.get(name) for name in _PATCH_ARGUMENTS)
    ):
        return None
    if arguments.get("question") not in (None, plan.question):
        return None
    if arguments.get("answer_mode") not in (None, plan.answer_mode):
        return None
    return plan


def ask_refusal(args: Mapping[str, Any]) -> dict[str, object] | None:
    """The model's arguments arrive unchecked, and Studio builds its question from the ones accepted
    here. `options` must be `COMBINATION_OPTIONS` or `PRICES_OPTIONS` exactly, without
    `candidates`.
    """
    if not isinstance(args.get("message"), str):
        return problem(
            ProblemCode.INVALID_ARGUMENTS,
            "`message` must be the question to show the user, as text.",
            outcome=Outcome.INVALID_INPUT,
        )
    candidates = args.get("candidates") or []
    if not isinstance(candidates, list) or not all(isinstance(c, dict) for c in candidates):
        return problem(
            ProblemCode.INVALID_ARGUMENTS,
            '`candidates` must be a list of `{"spec_id": ..., "label": ...}`.',
            outcome=Outcome.INVALID_INPUT,
        )
    options = args.get("options") or []
    fixed = ([dict(o) for o in COMBINATION_OPTIONS], [dict(o) for o in PRICES_OPTIONS])
    if options and (candidates or options not in fixed):
        return problem(
            ProblemCode.INVALID_ARGUMENTS,
            "`options` must be the ones a refusal's action carries, unchanged, "
            "and offered without `candidates`. With no such refusal, leave `options` "
            "out and ask in `message` alone.",
            outcome=Outcome.INVALID_INPUT,
        )
    offered = [str(c["spec_id"]) for c in candidates if c.get("spec_id")]
    recommended_spec_id = args.get("recommended_spec_id")
    if recommended_spec_id and recommended_spec_id not in offered:
        return problem(
            ProblemCode.INVALID_ARGUMENTS,
            f"recommended_spec_id {recommended_spec_id!r} names no candidate in {offered!r}",
            outcome=Outcome.INVALID_INPUT,
        )
    return None


def _entity_ask_unbound(referral: Referral | None, candidates: object) -> dict[str, object] | None:
    """Studio shows an ask as one single-select question, so one answer settles one entity. An id
    that names no pick would come back as an answer nothing reads, and an ask leaving a candidate
    out would make the planner's choice the user's.
    """
    if referral is None or referral.kind is not ReferralKind.ENTITY_NAME_AMBIGUOUS:
        return None
    offered = candidate_ids(candidates)
    readings = {
        candidate.pick: reading.entity
        for reading in referral.ambiguous_entities
        for candidate in reading.candidates
    }
    unknown = sorted(offered - readings.keys())
    if unknown:
        return problem(
            ProblemCode.INVALID_ARGUMENTS,
            f"spec_id {unknown[0]!r} is no candidate's `pick` in the pending referral's "
            "`ambiguous_entities`. Offer one reading's candidates, each under its `pick` "
            "unchanged.",
            outcome=Outcome.INVALID_INPUT,
        )
    touched = {readings[spec_id] for spec_id in offered}
    if len(touched) > 1:
        return problem(
            ProblemCode.INVALID_ARGUMENTS,
            "These candidates come from more than one reading in `ambiguous_entities`. Ask "
            f"about one reading per `{ASK_USER_NAME}` call, and the next once the user has "
            "answered.",
            outcome=Outcome.INVALID_INPUT,
        )
    if touched and offered != {pick for pick, entity in readings.items() if entity in touched}:
        return problem(
            ProblemCode.INVALID_ARGUMENTS,
            "These candidates leave out some of their reading's candidates in "
            "`ambiguous_entities`. Offer every candidate of the reading, each under its `pick`.",
            outcome=Outcome.INVALID_INPUT,
        )
    return None


def _ask_check(args: Mapping[str, Any], state: SessionState) -> dict[str, object] | None:
    """A history copy's referral is read as the model wrote the plan, so its picks are the origin's."""
    refusal = ask_refusal(args)
    if refusal is not None:
        return refusal
    referral = load_referral(state)
    plan = load_plan(state)
    if (
        referral is not None
        and plan is not None
        and (plan.rolling_copies or plan.party_copies or plan.share_copies)
    ):
        referral = Referral.model_validate(
            authored_answer(referral.model_dump(mode="json"), split_of(plan))
        )
    return _entity_ask_unbound(referral, args.get("candidates"))


# The name the tool's calls are stored under.
PROPOSE_PLAN = PROPOSE_PLAN_PROPOSER.call

# Where an accepted ask waits for the graph's planner node to put it to the user. `PlannerAdapter`
# clears it when the next entry starts.
PENDING_ASK_STATE_KEY = "planner:pending_ask"
PENDING_ASK_SLOT: Final[Slot[object, Mapping[str, Any] | None]] = Slot(PENDING_ASK_STATE_KEY)


class AcceptedAsk(NamedTuple):
    """The graph pauses under an interrupt id the turn loop mints, and the planner's tools read the
    answer to that pause as the answer to the ask call `call_id`.
    """

    call_id: str
    args: dict[str, Any]


def load_pending_ask(state: SessionState) -> AcceptedAsk | None:
    held = PENDING_ASK_SLOT.read(state)
    return AcceptedAsk(held["call_id"], dict(held["args"])) if isinstance(held, dict) else None


def hold_ask(state: SessionState, call_id: str, args: dict[str, Any]) -> None:
    """`args` are not checked: a question built in code has options no model may offer."""
    PENDING_ASK_SLOT.write(state, {"call_id": call_id, "args": args})


def clear_pending_ask(state: SessionState) -> None:
    PENDING_ASK_SLOT.write(state, None)


# The user's answer reaches the planner in the brief of the entry that resumes it.
ASK_ACCEPTED = ok(
    status="asked",
    message="The question is with the user. Their answer arrives with your next brief.",
)


# Ends the planner's run on a tool's answer, so that no model call follows.
type EndRun = Callable[[], None]


def ready_and_end(
    answer: dict[str, object], call: PlannerCall, end_run: EndRun
) -> dict[str, object]:
    declared = declare_ready(answer, call)
    if "summary" in declared:
        end_run()
    return declared


def ask_user(
    call: PlannerCall,
    end_run: EndRun,
    *,
    message: str,
    candidates: list[dict[str, str]],
    options: list[dict[str, str]],
    recommended_spec_id: str | None,
    rationale: str | None,
) -> dict[str, object]:
    """Record the ask as pending, and end the run once the calls beside it have answered."""
    # Copied here, so the durable record shares no list with the defaults or the model's call.
    args: dict[str, Any] = {
        "message": message,
        "candidates": copy.deepcopy(candidates),
        "options": copy.deepcopy(options),
        "recommended_spec_id": recommended_spec_id,
        "rationale": rationale,
    }
    state = call.state
    refusal = _ask_check(args, state)
    if refusal is not None:
        return refusal
    call_id = call.call_id
    assert call_id is not None, "every function call has an id"
    hold_ask(state, call_id, args)
    end_run()
    return dict(ASK_ACCEPTED)


def propose(
    call: PlannerCall,
    arguments: Mapping[str, Any],
) -> dict[str, object]:
    return submit(
        CallSession(call),
        Proposal(**arguments),
        proposer=PROPOSE_PLAN_PROPOSER,
    )


async def propose_reading_sources(
    call: PlannerCall,
    arguments: Mapping[str, Any],
    *,
    surface: ToolSurface | None,
    stated_scope: StatedScopeReader | None = None,
) -> dict[str, object]:
    """`propose`, after reading the turn's words with `stated_scope`, and again after making the
    source reads a refusal asks for with `surface`.
    """
    if stated_scope is not None:
        unread = await read_stated_scope(call.state, stated_scope)
        if unread is not None:
            return unread

    def draft() -> dict[str, object]:
        return propose(call, arguments)

    if surface is None:
        return draft()
    return await with_source_reads(draft, state=call.state, surface=surface)


async def propose_and_translate(
    call: PlannerCall,
    end_run: EndRun,
    *,
    arguments: Mapping[str, Any],
    translate: Translate,
    surface: ToolSurface | None,
    stated_scope: StatedScopeReader | None = None,
) -> dict[str, object]:
    """The proposal's `outcome` stays `ok` whatever the verdict, since the version is recorded."""
    retried = _transient_retry(arguments, call.state)
    if retried is not None:
        clear_referral(call.state)
        answer = ok(
            status=retried.status.value,
            version=retried.version,
            previous_version=retried.previous_version,
            question=retried.question,
            translation=await translate(call),
        )
        return ready_and_end(answer, call, end_run)
    result = await propose_reading_sources(
        call,
        arguments,
        surface=surface,
        stated_scope=stated_scope,
    )
    if result.get("outcome") != Outcome.OK.value:
        return result
    return ready_and_end({**result, "translation": await translate(call)}, call, end_run)
