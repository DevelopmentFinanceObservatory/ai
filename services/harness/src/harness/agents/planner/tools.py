"""The planner's tool bodies, over a `harness.agents.planner.call.PlannerCall` and no agent
framework.

`ask_user` and `propose` (with `propose_reading_sources` and
`propose_and_translate`) are what the planner's `ask_user` and `plan` tools run
(`harness.agents.planner.run`). Each reads its call's session state and steps through the
`PlannerCall` it is given, and a tool that ends the planner's run does so
through an `EndRun` the framework supplies.

A `propose_plan` whose translation compiles declares the plan ready for the
user's answer in code (`declare_ready`), with no model call. It runs
`_execution_blocked`'s checks (a rejected plan, a pending referral, an
uncompiled workflow, a status other than `PENDING_APPROVAL`) and, past those,
answers `_approval_summary(plan)` (the version and revision that tie the
answer to one content hash, and the compiler's warnings, the one thing on it a
caller cannot read off the plan record) under `summary`. `ready_and_end` ends
the run on an answer carrying `summary`. Declaring a plan ready approves
nothing. Whatever runs the planner withholds execution until the user's
answer arrives, which for the served path is the harness's own graph.

An ask the planner makes (`ask_user`) is recorded under
`PENDING_ASK_STATE_KEY` and answers `ASK_ACCEPTED`. The graph's planner node
puts it to the user once the run ends.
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
    """Return what a next call needs to know about the compiled `plan`.

    The version and revision, which tie a later answer to one content hash,
    and every warning the compiler let through (`Workflow.warnings`). The
    plan's own decisions, requirements, sources and steps are deliberately
    absent. `harness.studio.translate` builds the card the user approves from
    the plan record, through `harness.cards.plan_card.display`, and translation and
    `declare_ready` both read the record out of session state, so a copy here is
    a second description of one plan that can disagree with the first.

    Requires a plan that carries a workflow.
    """
    workflow = plan.workflow
    assert workflow is not None
    return {
        "version": plan.version,
        "revision": plan_revision(plan),
        "warnings": [warning.model_dump(mode="json") for warning in workflow.warnings],
    }


def _execution_blocked(plan: Plan, call: PlannerCall) -> dict[str, object] | None:
    """Return the problem that stops `declare_ready` on `plan`, or `None` to let it proceed.

    Checked in order: a rejected plan; a pending referral, which the planner
    settles by proposing again, after asking the user where the referral is of
    a kind in `USER_DECIDES` (the refusal's `action` names `PLANNER_ASK` until
    the user answers, `propose_plan` otherwise); a plan not yet translated and
    compiled; and, last, an allowlist
    on `plan.status` itself. Only `PENDING_APPROVAL` may be declared ready, so a
    plan already `APPROVED`, `EXECUTING`, `COMPLETED` or `FAILED` is refused
    too, even though none of those carries a message of its own above. A plan
    seeded back from a failed run (see `harness.graph`) still carries a workflow
    and the version it failed at, so it would otherwise pass every check above
    and reach the user as though it were still approvable.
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
        # A draft states the methodology. What runs arrives with translation,
        # so approving one would approve nothing to run.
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
    """Declare the plan on record ready when `answer`'s translation compiled.

    `answer` is an accepted `propose_plan` answer carrying its `translation`.
    A verdict other than `ok` leaves it unchanged. Past `_execution_blocked`,
    it gains `summary` (`_approval_summary`), and the run ends there
    (`ready_and_end`). The harness asks the user, so no model call follows to
    restate the plan the user already sees. A plan the gate blocks gains the
    gate's problem under `submission` instead, its `action` naming
    `propose_plan`, and the run goes on. Declaring a plan ready approves
    nothing. Whatever runs this agent gates on the user's answer, keyed on the
    summary's revision.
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


# The `propose_plan` arguments that patch a plan. A call naming none of them
# changes nothing about the version it amends.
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
    """The recorded plan a `propose_plan` call asks to have translated again, or `None`.

    A transient referral (the data service did not answer) leaves the
    recorded plan as it was. A call amending that version and changing
    nothing (`amends_version` alone, any restated `question` or
    `answer_mode` equal to the recorded one) asks only for that version to
    be translated again, so it records no new version and spends no plan
    round. Any other call is a proposal.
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
    """The refusal an ask earns on its arguments alone, or `None` for one that pauses.

    The model's arguments arrive unchecked. A refusal answers the
    call at once, so the run goes on and Studio asks nothing. An ask this
    accepts ends the planner's run, and the graph's planner node pauses on
    it with these arguments as its pause's `payload`
    (`harness.graph.nodes.planning.planner_ask_pause`), from which Studio builds its
    question (`harness.studio.translate.questions.planner_question`).
    `message` is the question as text. Each of `candidates` is a
    mapping, read by its `spec_id` and `label`. `options` are
    `COMBINATION_OPTIONS` or `PRICES_OPTIONS` exactly, as a refusal's action
    carries them, offered without `candidates`. A `recommended_spec_id` names
    one of `candidates`.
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
    """The refusal for an ask under an entity referral whose candidates are not one
    reading's picks, or `None`.

    While an `entity_name_ambiguous` referral is pending, an ask that offers
    candidates offers those of one reading in its `ambiguous_entities`, each
    under its `pick` (`harness.plan.terms.records.entity_pick`), and offers all of them.
    Studio shows an ask as one single-select question, so one answer settles
    one entity, an id that names no pick would come back as an answer nothing
    reads, and an ask leaving a candidate out would make the planner's choice
    the user's. An ask with no candidates, as for free text or a combination,
    passes.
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
    """The refusal an ask with `args` earns on its arguments and the pending
    referral, or `None` for one its tool accepts.

    A history copy's referral is read as the model wrote the plan
    (`harness.agents.planner.authored.authored_answer`), so its picks are the origin's.
    """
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


# The tool the planner proposes a plan through, as its calls are stored.
PROPOSE_PLAN = PROPOSE_PLAN_PROPOSER.call

# Where an accepted ask waits for the graph's planner node to put it to the
# user (`AcceptedAsk`). `harness.agents.host.adapter.PlannerAdapter` reads it once the
# planner's run ends and clears it when the next entry starts.
PENDING_ASK_STATE_KEY = "planner:pending_ask"
PENDING_ASK_SLOT: Final[Slot[object, Mapping[str, Any] | None]] = Slot(PENDING_ASK_STATE_KEY)


class AcceptedAsk(NamedTuple):
    """An ask the planner made and its tool accepted, waiting for the user.

    `call_id` is the id of the planner's ask call. The graph's
    planner node pauses on the ask under an interrupt id the turn loop mints,
    and the planner's tools read the user's answer to that pause as the
    answer to this call (`harness.agents.planner.session.session_steps`). `args` are the
    call's arguments, the question as Studio shows it
    (`harness.studio.translate.questions.planner_question`).
    """

    call_id: str
    args: dict[str, Any]


def load_pending_ask(state: SessionState) -> AcceptedAsk | None:
    """The ask waiting for the user, or `None`."""
    held = PENDING_ASK_SLOT.read(state)
    return AcceptedAsk(held["call_id"], dict(held["args"])) if isinstance(held, dict) else None


def hold_ask(state: SessionState, call_id: str, args: dict[str, Any]) -> None:
    """Hold the ask of call `call_id`, with `args`, as the one waiting for the user.
    `ask_user` holds the model's ask once `ask_refusal` accepts it. The planner run
    holds the question about a stated choice Search left out, built in code with
    options no model may offer (`harness.pipeline.translation.stated_drop`)."""
    PENDING_ASK_SLOT.write(state, {"call_id": call_id, "args": args})


def clear_pending_ask(state: SessionState) -> None:
    """Forget the ask waiting for the user."""
    PENDING_ASK_SLOT.write(state, None)


# What an accepted ask answers. Its call has a response, and the user's answer
# reaches the planner in the brief of the entry that resumes it.
ASK_ACCEPTED = ok(
    status="asked",
    message="The question is with the user. Their answer arrives with your next brief.",
)


# What a tool does to end the planner's run on its answer, so that no model
# call follows. The framework running the planner supplies it.
type EndRun = Callable[[], None]


def ready_and_end(
    answer: dict[str, object], call: PlannerCall, end_run: EndRun
) -> dict[str, object]:
    """`declare_ready` over `call`, ending the run once the plan is ready.

    An answer carrying `summary` is a plan declared ready, so `end_run` ends the
    run on it with no model call after. Any other answer leaves the run going.
    """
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
    """Record the planner's ask as pending and end the run, or refuse it.

    An accepted ask ends the run (`end_run`) once the calls made beside it
    have answered, as a plan declared ready does (`ready_and_end`).
    """
    # Copied here, so the durable record shares no list with the defaults
    # or the model's call.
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
    """Record the plan a `propose_plan` call's `arguments` state, or patch the one
    on record, over `call`'s session."""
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
    """`propose`. With a `stated_scope` reader, the turn's words are read first
    (`read_stated_scope`), and a read Search does not answer is the answer. With a
    `surface`, the source reads a refusal asks for are made, and the proposal is
    made again (`with_source_reads`)."""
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
    """`propose_reading_sources` over `arguments`, translating the plan it records.

    Translation runs once, on the version the proposal recorded, after any
    source reads. The proposal's own `outcome` stays `ok` whatever the verdict,
    since the version is recorded either way, and a verdict of `ok` declares
    the plan ready (`ready_and_end`). A proposal that records nothing
    translates nothing. A bare re-proposal after a transient verdict
    (`_transient_retry`) translates the recorded version again and records
    nothing.
    """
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
