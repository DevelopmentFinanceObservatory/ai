"""What the planner adapter reads and writes around a run."""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Final, Literal, NamedTuple, cast

from common.mcp.echoed_text import quoted_value

from harness.agents.host.events import GraphEvent
from harness.agents.host.switch_outcome import Applied, Redraft
from harness.agents.planner.call import CallSession, Step
from harness.agents.planner.draft.model import Draft, note_step, session_steps
from harness.agents.planner.prompt.refusals import problem
from harness.agents.planner.pydantic_run import PlannerAnswers, PlannerItem
from harness.agents.planner.run import TOOL_FAILED, MinimalRun
from harness.agents.planner.session import answers_record, response_record
from harness.agents.planner.submit.alignment.bases import SourceReadings, stated_drop_held
from harness.agents.planner.submit.alignment.pins import searched_pins
from harness.agents.planner.submit.pins import pinned_sources
from harness.agents.planner.tools import AcceptedAsk, clear_pending_ask
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card import steps, titles
from harness.cards.plan_card.sentence_tables import PlanWords, StopCode
from harness.cards.records.text import SearchReading
from harness.pipeline.execution.classify import RECOVERABLE_SPEC_CODES
from harness.pipeline.prices import PricesAnswers
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.surface.arguments import step_verbs
from harness.pipeline.translation.mechanical import clear_compile_failures
from harness.pipeline.translation.referral import ReferralKind
from harness.pipeline.translation.stated_drop import STATED_DROP_STATUS
from harness.plan.model.decisions import ResolvedBy
from harness.plan.model.plan import DecisionPick, Plan
from harness.plan.model.requirements import Unit, UnsupportedOperation
from harness.plan.model.text import MAX_QUESTION_CHARS, cut_user_text
from harness.plan.state.held_plan import load_plan, save_decision_pick
from harness.plan.state.plan_slots import (
    AMENDMENT_ENTRY_SLOT,
    PICKS_WARNED_ONE_TOTAL_SLOT,
    PICKS_WARNED_SLOT,
    PLAN_ROUNDS_SLOT,
    YEARS_APART_REASON,
    RefusedSpec,
    clear_plan,
    clear_unsupported,
    drop_release_tied_wholes,
    load_refused_specs,
    record_optional_decline,
    record_unsupported,
    save_refused_specs,
    windowed_origins,
)
from harness.plan.state.slot import SessionState, Slot
from harness.plan.state.standing import held_sources, standing_block
from harness.plan.terms.operations import OperationKind
from harness.plan.terms.records import EntityKey, EvidenceIssueCode, Severity, picked_entity
from harness.plan.terms.workflow import SelectedSource
from harness.turn.node import NodeCtx
from harness.turn.slots.asks import resume_answers
from harness.turn.slots.keys import (
    ORCHESTRATOR_PRIOR_LEDGER_SLOT,
    ORCHESTRATOR_SKILL_DESCRIPTIONS_SLOT,
    ORCHESTRATOR_SPECS_SLOT,
)
from harness.turn.slots.searches import conversation_readings, store_search

logger = logging.getLogger(__name__)


# A slot stored turns may have. No code writes or reads it; a resume clears it.
PAUSED_KEEP_STATE_KEY = "planner:stated_scope_keep_question"
PAUSED_KEEP_SLOT: Final[Slot[object]] = Slot(PAUSED_KEEP_STATE_KEY)


# The run-time refusal codes that mean no operation computes what the refused step was asked to. A
# replan over one starts with the `unsupported` answer recorded, so a plan may decline the ask. For
# `cross_frame_unit_unbound` a source declaring a unit would also clear it, and the decline leaves
# the planner free to pin one instead. Codes whose `fix` offers a choice (a common unit, a facet, a
# window, a denominator) are method choices and do not belong here.
_UNSUPPORTED_BY_RUN_TIME_CODE: Mapping[str, UnsupportedOperation] = {
    "cross_frame_unit_unbound": UnsupportedOperation.NO_OPERATION_COVERS,
}

# A step computing `share_of` answers these for two sides whose units it does not pair.
# `quotient_of` divides the same two sides, so they earn no decline.
_SHARE_UNIT_CODES = frozenset({"cross_frame_unit_unbound", "cross_frame_unit_mismatch"})


@dataclass(frozen=True)
class RevisionSession(CallSession):
    """The session a revision's proposal is checked against (`PlannerAdapter.revise`).

    The user's switch is the revision. A dataset that replaces one the user picked (`inherits`, the
    new spec_id to the one it replaces) counts as picked too, as does one the switch itself picked
    (`picked`), so the measure decision stays the user's. `units` maps a unit row's slot to the unit
    the switch picked. A revision that applies the pick by taking out what the decision stood for,
    as "show them separately" takes out a sum, sets `hold_pick` false: the revision is the pick.
    """

    inherits: Mapping[str, str] = field(default_factory=dict)
    picked: frozenset[str] = frozenset()
    units: Mapping[str, Unit] = field(default_factory=dict)
    hold_pick: bool = True

    def decision_pick(self) -> DecisionPick | None:
        return super().decision_pick() if self.hold_pick else None

    def switched_units(self) -> Mapping[str, Unit]:
        return self.units

    def revised_in_code(self) -> bool:
        """Always: the server applies the switch, and no model answers a refusal."""
        return True

    def user_spoke_since(self, version: int) -> bool:
        """Always: the revision answers the user's own switch."""
        del version
        return True

    def prices_answers(self) -> PricesAnswers:
        """The revision reads its switch (`units`), so unit rows stay as the plan states them."""
        return PricesAnswers(super().prices_answers().chosen)

    def elected_spec_ids(self) -> frozenset[str]:
        elected = super().elected_spec_ids()
        return elected | {new for new, old in self.inherits.items() if old in elected} | self.picked


@dataclass(frozen=True)
class PlannerEntry:
    question: str
    readings: Sequence[Mapping[str, Any]]
    prior_plan: dict[str, Any] | None
    seeded: Plan | None
    refusal: dict[str, Any] | None
    amendment: str | None
    canvas_digest: dict[str, Any] | None
    conversation_digest: dict[str, Any] | None
    pick: DecisionPick | None
    answer: dict[str, Any] | None
    restart: bool
    asked: AcceptedAsk | None

    @property
    def resuming(self) -> bool:
        return self.answer is not None

    @property
    def first_draft(self) -> bool:
        return self.restart or (
            self.prior_plan is None and self.refusal is None and self.amendment is None
        )


class RunEnd(NamedTuple):
    """How one planner run ended: a ready `plan` with its `summary`, the refusal it met (`refused`),
    or neither. Where neither, an ask pending in the state pauses the entry, and with no ask it
    ends on the closed bound of the turn's budget, else on `not_ready`.

    `served` is an answer in the graph's shape made with no model call, returned as it is. `note` is
    what the card opens with, or what follows a refusal's sentence. `final` marks a refusal no later
    plan of the turn may follow, whatever its code.
    """

    plan: Plan | None = None
    summary: Mapping[str, Any] | None = None
    refused: dict[str, Any] | None = None
    not_ready: dict[str, Any] | None = None
    served: dict[str, Any] | None = None
    asks: Sequence[Mapping[str, Any]] = ()
    note: str = ""
    final: bool = False


def open_entry(
    state: SessionState,
    *,
    amending: bool,
    pick: DecisionPick | None,
    refusal: dict[str, Any] | None,
    first_draft: bool,
) -> None:
    """Ready `state` for a planner entry that does not resume on an answer.

    `amending` is whether the user's words open the entry. The declines a refusal earns are read
    against the plan on record, the one the refused run ran, so they are read before a `first_draft`
    clears it.

    A `first_draft` clears the plan and its alignments, so no amendment of the new draft reads an
    input the old plan moved. It may decline an ask no requirement kind states, which no tool's
    answer could earn; a replan or an amendment earns each decline from a tool's answer.
    """
    PLAN_ROUNDS_SLOT.write(state, 0)
    for slot in (PICKS_WARNED_SLOT, PICKS_WARNED_ONE_TOTAL_SLOT):
        if slot.read(state):
            slot.write(state, [])
    AMENDMENT_ENTRY_SLOT.write(state, amending)
    save_decision_pick(state, pick)
    clear_unsupported(state)
    ran = load_plan(state) if refusal is not None else None
    verbs = step_verbs(ran.workflow if ran is not None else None)
    for operation in _earned_by_refusal(refusal, verbs=verbs):
        record_unsupported(state, operation)
    clear_compile_failures(state)
    drop_release_tied_wholes(state)
    if first_draft:
        clear_plan(cast(dict[str, Any], state))
        save_refused_specs(state, ())
        record_optional_decline(state, UnsupportedOperation.NO_OPERATION_COVERS, terminal=True)


RevisionStage = Literal["scope", "admission", "translation", "ready"]


_BUDGET_CODES = frozenset(
    {
        StopCode.TURN_MODEL_TIME_SPENT,
        StopCode.TURN_MODEL_CALLS_SPENT,
        StopCode.TURN_WALL_TIME_SPENT,
    }
)

_RUN_REFUSED = "run_refused"


@dataclass(frozen=True)
class Prepared:
    program: Draft | None = None
    outcome: Applied | Redraft | None = None


def pick_change(stated: Plan, pick: DecisionPick) -> str:
    decision = next((d for d in stated.decisions if d.slot == pick.slot), None)
    asked = decision.description.strip() if decision is not None else ""
    choice = f" for this choice on the plan card: {asked}" if asked else " on the plan card"
    return f"Change the plan to use {pick.chosen!r}{choice}"


def skill_descriptions(state: SessionState) -> dict[str, str]:
    earlier = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("skills") or {}
    return {**earlier, **ORCHESTRATOR_SKILL_DESCRIPTIONS_SLOT.read(state)}


def picks_not_held(prior: Plan, held: list[str]) -> RunEnd:
    """The refusal of an entry whose redraft would lose the user's picks `held`."""
    logger.error(
        "plan %s: no program holds the user's picks %s; entry refused", prior.version, held
    )
    return RunEnd(refused={"code": ProblemCode.USER_PICK_NOT_HELD.value, "detail": {}})


def emitter(ctx: NodeCtx[GraphEvent]) -> Callable[[PlannerItem], None]:
    def emit(item: PlannerItem) -> None:
        if isinstance(item, PlannerAnswers):
            ctx.transcript.append(answers_record(item.answers))
        else:
            ctx.transcript.append(response_record(item.parts))
        ctx.emit(item)

    return emit


def note_held_ask(state: dict[str, Any], asked: AcceptedAsk) -> None:
    """Note an `asked` recorded as a `PLANNER_ASK` call and no session step."""
    if any(step.kind == "call" and step.call_id == asked.call_id for step in session_steps(state)):
        return
    note_step(state, Step(kind="call", call_id=asked.call_id, args=asked.args))


def reply(answer: Mapping[str, Any]) -> Mapping[str, Any]:
    reply = (resume_answers(answer) or {}).get("q1")
    return reply if isinstance(reply, Mapping) else {"kind": "skipped"}


def said(state: Mapping[str, Any], asked: AcceptedAsk, reply: Mapping[str, Any]) -> str:
    if reply.get("kind") == "option":
        picked = str(reply.get("spec_id"))
        offered = [*(asked.args.get("candidates") or ()), *(asked.args.get("options") or ())]
        for option in offered:
            if isinstance(option, Mapping) and picked in (option.get("spec_id"), option.get("id")):
                return f"{option.get('label') or picked}{_name_kept(state, picked)}"
        return picked
    text = reply.get("text") if reply.get("kind") == "text" else None
    if isinstance(text, str) and text.strip():
        return text
    return "They left the question unanswered."


def _name_kept(state: Mapping[str, Any], pick: str) -> str:
    picked = picked_entity(pick)
    if picked is None or not any(
        EntityKey.model_validate(member) == picked.entity
        for step in session_steps(state)
        for member in step.body.get("members") or ()
    ):
        return ""
    name = quoted_value(picked.entity.name, cap=False)
    return f". The server now reads {name} as that, so still name it {name} in the program."


def refusal_problem(refusal: Mapping[str, Any]) -> dict[str, Any]:
    return problem("", "", str(refusal.get("code") or _RUN_REFUSED), _refusal_text(refusal))


def ended(run: MinimalRun) -> RunEnd:  # noqa: PLR0911 -- one return per way a run ends
    """How `run` ended, for the entry to answer the graph.

    An ask leaves its pending ask in the state for the entry to pause on. A refusal no earlier
    branch names goes under `not_ready`: a budget bound keeps its code, and any other is
    `StopCode.PLAN_NOT_READY`, with the code of the last refused `plan` call under `last_refusal`
    and the asks whose calculation stays refused for its years under `declined`.
    """
    if run.ending == "compiled":
        assert run.plan is not None and run.summary is not None
        return RunEnd(plan=run.plan, summary=run.summary)
    if run.ending == "asked":
        return RunEnd()
    if run.ending == "new_question":
        return RunEnd(
            refused={
                "code": ProblemCode.QUESTION_FIXED,
                "detail": {"new_question_in": run.new_question_in},
            }
        )
    if run.code == TOOL_FAILED:
        return RunEnd(
            refused={"code": StopCode.PLANNER_TOOL_FAILED, "detail": {"tool": run.failed_tool}}
        )
    asks = asks_said(run)
    if run.closing is not None:
        return RunEnd(refused=run.closing, asks=asks)
    if run.code == ProblemCode.USER_PICK_NOT_HELD:
        picks = _picks_in_words(run.plan, run.picks_not_held) if run.plan is not None else []
        return RunEnd(
            refused={"code": ProblemCode.USER_PICK_NOT_HELD.value, "detail": {"picks": picks}}
        )
    code = run.code if run.code in _BUDGET_CODES else StopCode.PLAN_NOT_READY
    logger.info("minimal planner refused: code=%s shown=%s", run.code, code)
    detail: dict[str, Any] = {}
    if run.last_refusal:
        detail["last_refusal"] = run.last_refusal
    if run.years_apart and code == StopCode.PLAN_NOT_READY:
        detail["declined"] = [
            {
                "ask": ask,
                "code": UnsupportedOperation.UNSUPPORTED_ASK.value,
                "reason": YEARS_APART_REASON,
            }
            for ask in run.years_apart
        ]
    return RunEnd(not_ready={"code": code, "detail": detail}, asks=asks)


def asks_said(run: MinimalRun) -> list[dict[str, Any]]:
    return [outcome.said() for outcome in run.ask_outcomes]


def _picks_in_words(plan: Plan, step_ids: Sequence[str]) -> list[str]:
    decisions = {decision.slot: decision for decision in plan.decisions}
    shares: dict[str, list[str]] = {}
    for requirement in plan.evidence_requirements:
        if requirement.id not in step_ids:
            continue
        for slot in requirement.decision_ids:
            decision = decisions.get(slot)
            if decision is None or decision.resolved_by is not ResolvedBy.USER:
                continue
            chosen = titles.card_choice_text(
                str(decision.chosen), plan, options=decision.options, decision=decision
            )
            question = titles.card_decision_text(
                decision.description, plan, decision=decision
            ).rstrip(".?")
            clause = f"{quoted_value(chosen, cap=False)} for {question[:1].lower()}{question[1:]}"
            label = steps.step_label(requirement.id, plan)
            if label not in shares.setdefault(clause, []):
                shares[clause].append(label)
    return [f"{clause}, on {' and '.join(labels)}" for clause, labels in shares.items()]


# The OpenTelemetry GenAI variable that says where message content goes.
_CONTENT_CAPTURE = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"


def content_on_spans() -> bool:
    """Whether message content goes on spans. Any value but the two listed keeps it off."""
    return os.environ.get(_CONTENT_CAPTURE, "").upper() in {"SPAN_ONLY", "SPAN_AND_EVENT"}


def forget_ask(state: SessionState) -> None:
    clear_pending_ask(state)


def revision_words(revision: Plan | None, prior: Plan, *, state: SessionState) -> PlanWords:
    if revision is None:
        return plan_display.plan_words(prior)
    return plan_display.plan_words(
        revision, shown_as=prior, pinned=_sources_by_spec_id(state, revision)
    )


def _spec_blocks(state: SessionState) -> dict[str, Mapping[str, Any]]:
    """The spec block to read for each spec_id: `standing_block` chooses between two."""
    specs = ORCHESTRATOR_SPECS_SLOT.read(state)
    blocks = dict(specs)
    for spec_id, held in held_sources(state).items():
        if (block := held.spec_block(spec_id)) is not None:
            blocks[spec_id] = standing_block(block, specs.get(spec_id))
    return blocks


def _sources_by_spec_id(state: SessionState, plan: Plan) -> dict[str, SelectedSource]:
    """The source each retrieval's pin reads. A windowed copy's pin reads its origin's block."""
    to_origin = windowed_origins(state)
    blocks = _spec_blocks(state)
    sources = SourceReadings(lambda spec_id: blocks.get(to_origin.get(spec_id, spec_id)))
    return pinned_sources(plan.evidence_requirements, sources)


def unanswered(referral: Mapping[str, Any]) -> dict[str, Any] | None:
    if referral.get("outcome") != Outcome.TRANSIENT.value:
        return None
    return {
        "code": StopCode.DISCOVERY_UNAVAILABLE
        if referral.get("kind") == ReferralKind.DISCOVERY_UNAVAILABLE
        else ProblemCode.SURFACE_UNAVAILABLE,
        "detail": {
            "requirement_id": referral.get("requirement_id"),
            "reason": referral.get("reason"),
        },
    }


def _refusal_text(refusal: Mapping[str, Any]) -> str:
    """A failed run's replan payload as JSON the planner reads, with every kind of error in it.

    Errors come first in each `issues` list. Past `MAX_QUESTION_CHARS` the other issues give way to
    counts, and past it again the rest of the refusal is cut and the errors follow under `Errors:`,
    so warnings never push errors out of the planner's sight.
    """
    split = _split(refusal)
    ordered = _issues_shown(split, warnings=True)
    if len(text := json.dumps(ordered)) <= MAX_QUESTION_CHARS:
        return text
    summarised = _issues_shown(split, warnings=False)
    if len(text := json.dumps(summarised)) <= MAX_QUESTION_CHARS:
        return text
    stopped = [split, *(one for one in split.also_stopped or () if isinstance(one, _Split))]
    failing = [
        {key: issue[key] for key in _ERROR_FIELDS if key in issue}
        for one in stopped
        for issue in one.failing
    ]
    rest = cut_user_text(
        json.dumps(_issues_shown(split, warnings=False, errors=False)), MAX_QUESTION_CHARS
    )
    return f"{rest}\n{_errors_listed(failing)}" if failing else rest


_ERROR_FIELDS = ("code", "requirement_id", "detail", "required")

# The characters `_errors_listed` fills past the first error of each requirement and code. A grain
# or coverage error comes once per series, so a retrieval over hundreds of series would otherwise
# put hundreds of errors in one prompt.
_ERRORS_BUDGET = 2 * MAX_QUESTION_CHARS


def _errors_listed(failing: Sequence[Mapping[str, Any]]) -> str:
    """The `Errors:` lines of `_refusal_text`.

    The first error of each `(requirement_id, code)` is always listed, so every requirement and kind
    of error reaches the planner. Further errors follow within `_ERRORS_BUDGET`, and the rest are
    counted by code.
    """
    seen: set[tuple[object, object]] = set()
    firsts: list[int] = []
    for index, error in enumerate(failing):
        key = (error.get("requirement_id"), error.get("code"))
        if key not in seen:
            seen.add(key)
            firsts.append(index)
    kept = set(firsts)
    room = _ERRORS_BUDGET
    for index, error in enumerate(failing):
        if index in kept:
            continue
        size = len(json.dumps(error)) + 2
        if size > room:
            break
        kept.add(index)
        room -= size
    listed = [error for index, error in enumerate(failing) if index in kept]
    left_out = Counter(
        str(error.get("code")) for index, error in enumerate(failing) if index not in kept
    )
    text = f"Errors: {json.dumps(listed)}"
    return f"{text}\nErrors left out: {json.dumps(dict(left_out))}" if left_out else text


@dataclass(frozen=True, slots=True)
class _Split:
    refusal: Mapping[str, Any]
    failing: list[Mapping[str, Any]]
    others: list[Mapping[str, Any]]
    also_stopped: list[_Split | Any] | None


def _split(refusal: Mapping[str, Any]) -> _Split:
    failing: list[Mapping[str, Any]] = []
    others: list[Mapping[str, Any]] = []
    issues = refusal.get("issues")
    for issue in issues if isinstance(issues, list) else ():
        if isinstance(issue, dict):
            (failing if issue.get("severity") == Severity.ERROR.value else others).append(issue)
    siblings = refusal.get("also_stopped")
    return _Split(
        refusal=refusal,
        failing=failing,
        others=others,
        also_stopped=[_split(one) if isinstance(one, dict) else one for one in siblings]
        if isinstance(siblings, list)
        else None,
    )


def _issues_shown(split: _Split, *, warnings: bool, errors: bool = True) -> dict[str, Any]:
    """The refusal with its errors first. What is left out is counted by code."""
    shown = dict(split.refusal)
    if "issues" in shown:
        failing, others = split.failing, split.others
        shown["issues"] = [*(failing if errors else ()), *(others if warnings else ())]
        if others and not warnings:
            shown["warnings_left_out"] = dict(Counter(str(issue.get("code")) for issue in others))
        if failing and not errors:
            shown["errors_listed"] = dict(Counter(str(issue.get("code")) for issue in failing))
    if split.also_stopped is not None:
        shown["also_stopped"] = [
            _issues_shown(one, warnings=warnings, errors=errors) if isinstance(one, _Split) else one
            for one in split.also_stopped
        ]
    return shown


def store_searched_pin_readings(state: SessionState) -> None:
    """Store each dataset Search settled on for a calculation's input the planner pinned none for as
    a reading of the conversation, under the words it was searched as.

    A pin compiled for a calculation's input (`AlignedPin`) is no reading, since admission derives
    it again on every proposal.

    A search that left out a choice its words state is no reading while the user has not accepted
    that drop: it counts another option than those words ask for.
    """
    searched = [
        pin
        for pin in searched_pins(state)
        if pin.spec_id
        and pin.digest
        and (pin.status != STATED_DROP_STATUS or stated_drop_held(pin, state=state) is None)
    ]
    if not searched:
        return
    stored = {
        SearchReading.model_validate(reading).spec_id for reading in conversation_readings(state)
    }
    for found in searched:
        if found.spec_id in stored or found.digest is None:
            continue
        store_search(
            state,
            found.digest,
            asked=[found.asked_roles],
            held_open=[found.open_roles],
        )
        stored.add(found.spec_id)


def _stops(refusal: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(refusal, dict):
        return []
    also_stopped = refusal.get("also_stopped")
    payloads = [refusal, *(also_stopped if isinstance(also_stopped, list) else ())]
    return [payload for payload in payloads if isinstance(payload, dict)]


def _share_units_refused(stop: dict[str, Any], *, verbs: Mapping[str, str]) -> bool:
    """Whether `stop` is a step computing `share_of` refusing its two sides on their units.

    The verb is read from `verbs` by step id, since a step whose op is `share_of` may compute
    `quotient_of`. A stop with no step id, or one `verbs` lacks, reads its op. The payload may name
    a step the split added by the step the model wrote in its place. Those are retrievals and sums,
    so no renamed step reads `share_of`.
    """
    step_id = stop.get("step_id")
    verb = verbs.get(step_id, stop.get("tool")) if isinstance(step_id, str) else stop.get("tool")
    return verb == OperationKind.SHARE_OF and stop.get("code") in _SHARE_UNIT_CODES


def _earned_by_refusal(
    refusal: dict[str, Any] | None, *, verbs: Mapping[str, str]
) -> set[UnsupportedOperation]:
    """The declines a replan's `refusal` earns, one per stop whose `code` is in
    `_UNSUPPORTED_BY_RUN_TIME_CODE`. The unit refusal of a `share_of` earns none.
    """
    return {
        _UNSUPPORTED_BY_RUN_TIME_CODE[code]
        for stop in _stops(refusal)
        if isinstance(code := stop.get("code"), str)
        and code in _UNSUPPORTED_BY_RUN_TIME_CODE
        and not _share_units_refused(stop, verbs=verbs)
    }


def record_refusal(state: SessionState, refusal: dict[str, Any] | None, *, resumed: bool) -> None:
    """Record each spec_id `refusal` names as refused now, with its code.

    A spec_id refused before is refused from now, so a search made before this refusal does not lift
    it. One named more than once takes a code outside `RECOVERABLE_SPEC_CODES` when any of its codes
    is, so no search lifts it. A `resumed` entry answers the refusal it recorded when it began, and
    keeps the recorded time.
    """
    held = {spec.spec_id: spec for spec in load_refused_specs(state)}
    codes: dict[str, str | None] = {}
    for spec in _refused_specs(refusal):
        if resumed and spec.spec_id in held:
            continue
        if spec.spec_id not in codes or codes[spec.spec_id] in RECOVERABLE_SPEC_CODES:
            codes[spec.spec_id] = spec.code
    if not codes:
        return
    now = datetime.now(UTC)
    for spec_id, code in codes.items():
        held[spec_id] = RefusedSpec(spec_id=spec_id, code=code, refused_at=now)
    save_refused_specs(state, held.values())


class _RefusedSource(NamedTuple):
    spec_id: str
    code: str | None


def _refused_specs(refusal: dict[str, Any] | None) -> list[_RefusedSource]:
    if not isinstance(refusal, dict):
        return []
    also_stopped = refusal.get("also_stopped")
    payloads = [refusal, *(also_stopped if isinstance(also_stopped, list) else ())]
    return [spec for payload in payloads for spec in _one_refused_spec(payload)]


# The source's data states no unit the harness can read, so a replan that needs a unit cannot use
# it. A `Refused` stop blocks a spec_id for every replan only on an error finding of this code with
# nothing in `found`: a source whose unit text names no recognisable currency has that text in
# `found` and is not blocked. The other unit codes describe one requirement against a source that
# reads fine, and a replan fixes the remaining codes on the same source.
_SOURCE_FAULT_CODES = frozenset({EvidenceIssueCode.UNIT_UNVERIFIED.value})


def _one_refused_spec(payload: object) -> list[_RefusedSource]:
    """The spec one refusal payload names as refused. A `Refused` one names it only on an error
    finding of `_SOURCE_FAULT_CODES` with no `found`.
    """
    if not isinstance(payload, dict):
        return []
    spec_id = payload.get("spec_id")
    if not isinstance(spec_id, str) or not spec_id:
        return []
    if payload.get("kind") != "refused":
        nested = payload.get("refusal")
        code = nested.get("code") if isinstance(nested, dict) else None
        return [_RefusedSource(spec_id, code if isinstance(code, str) and code else None)]
    issues = payload.get("issues")
    reported = [
        issue for issue in (issues if isinstance(issues, list) else ()) if isinstance(issue, dict)
    ]
    faults = [
        issue
        for issue in reported
        if issue.get("severity") == Severity.ERROR.value
        and issue.get("code") in _SOURCE_FAULT_CODES
        and issue.get("found") is None
    ]
    if not faults:
        return []
    return [_RefusedSource(spec_id, EvidenceIssueCode.UNIT_UNVERIFIED.value)]
