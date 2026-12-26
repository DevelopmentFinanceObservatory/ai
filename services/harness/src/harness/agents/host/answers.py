"""What the planner adapter reads and writes around a run: entry and run-end records, refusal answers and the helpers that state them."""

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


# A session slot a stored turn may hold a keep question in (whether to keep a dataset
# counted as published), beside the ask the turn paused on. No code writes or reads
# it; a resume clears it.
PAUSED_KEEP_STATE_KEY = "planner:stated_scope_keep_question"
PAUSED_KEEP_SLOT: Final[Slot[object]] = Slot(PAUSED_KEEP_STATE_KEY)


# The run-time refusal codes that mean no operation computes what the refused
# step was asked to, each with the `unsupported` answer it stands for. A replan
# entry over one starts with that answer recorded (`_earned_by_refusal`), so a
# plan may decline the ask it served, as it may after `propose_plan` or its
# translation answers `unsupported`. `cross_frame_unit_unbound`: one side of a
# `compare` or `sum_of` declares no unit while the other does, so no operation
# combines the two. A source declaring a unit would also clear it, and the
# decline leaves the planner free to pin one instead. Codes whose `fix` offers
# a choice (a common unit, a facet, matching periods, a window, a denominator,
# an entity) are method choices, and a stop
# (`harness.pipeline.execution.classify.STOP_CODES`) never replans.
_UNSUPPORTED_BY_RUN_TIME_CODE: Mapping[str, UnsupportedOperation] = {
    "cross_frame_unit_unbound": UnsupportedOperation.NO_OPERATION_COVERS,
}

# The run-time refusal codes a step computing `share_of` answers for two sides whose
# units it does not pair. `quotient_of` divides the same two sides, so a replan
# over one carries the repair translation gives `SHARE_UNITS_DIFFER` and earns
# no decline.
_SHARE_UNIT_CODES = frozenset({"cross_frame_unit_unbound", "cross_frame_unit_mismatch"})


@dataclass(frozen=True)
class RevisionSession(CallSession):
    """The session a revision's proposal is checked against (`PlannerAdapter.revise`).

    The user has spoken since the plan it amends was recorded: their switch
    is the revision. A dataset that replaces one the user picked answering
    an ask (`inherits`, the new spec_id to the one it replaces) counts as
    picked too, so the measure decision a pin of it states stays theirs, and
    so does one the switch itself picked (`picked`), another count chosen on
    the card. A switch of a unit row states the unit it picked by the row's
    slot (`units`, `switched_units`). A revision that applies the user's pick
    by taking out what the picked decision stood for, as "show them
    separately" on a sum takes the sum out, holds no pick (`hold_pick`): the
    revision is the pick.
    """

    inherits: Mapping[str, str] = field(default_factory=dict)
    picked: frozenset[str] = frozenset()
    units: Mapping[str, Unit] = field(default_factory=dict)
    hold_pick: bool = True

    def decision_pick(self) -> DecisionPick | None:
        """The pick the entry holds, unless the revision applies it by a removal
        (`hold_pick`)."""
        return super().decision_pick() if self.hold_pick else None

    def switched_units(self) -> Mapping[str, Unit]:
        """The unit each unit row the switch moved is in now, by the row's slot."""
        return self.units

    def revised_in_code(self) -> bool:
        """Always: the server applies the switch, and no model answers a refusal."""
        return True

    def user_spoke_since(self, version: int) -> bool:
        """Always: the revision answers the user's own switch."""
        del version
        return True

    def prices_answers(self) -> PricesAnswers:
        """The prices the user chose, with no part answered and nothing said
        since the plan the revision amends: the revision reads that plan and
        its own switch (`units`), so every unit row holds as the plan states it."""
        return PricesAnswers(super().prices_answers().chosen)

    def elected_spec_ids(self) -> frozenset[str]:
        """The spec_ids the user picked, each that replaces one of them, and
        each the switch picked."""
        elected = super().elected_spec_ids()
        return elected | {new for new, old in self.inherits.items() if old in elected} | self.picked


@dataclass(frozen=True)
class PlannerEntry:
    """One entry into the planner, as `PlannerAdapter.__call__` hands it to the
    planner's run (`PlannerAdapter._run_planner`): the graph's arguments, the plan the
    entry changes as a `Plan` (`seeded`), and the ask an earlier run of the entry ended
    on, read before the entry clears it."""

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
        """Whether the entry resumes on the user's answer to its ask."""
        return self.answer is not None

    @property
    def first_draft(self) -> bool:
        """Whether the entry drafts the question afresh: a restart, which drafts it
        again because the graph's plan could not be read or rests on a stale whole
        (`harness.graph.nodes.planning`), or the graph's first draft, with no plan, refusal
        or amendment. A caller may omit the plan on a real amendment, whose draft in
        progress must not be wiped."""
        return self.restart or (
            self.prior_plan is None and self.refusal is None and self.amendment is None
        )


class RunEnd(NamedTuple):
    """How one planner run ended, for `PlannerAdapter.__call__` to answer the graph:
    the plan declared ready with its summary (the mapping
    `harness.agents.planner.tools.declare_ready` answers under `summary`), the refusal the run met,
    or neither, where an ask pending in the state pauses the entry and no ask ends it on the
    closed bound of the turn's budget, else on `not_ready`. `served` is an answer in
    the graph's own shape the run made with no model call (a pick the server
    revised), returned as it is. `asks` says what each ask of a run that planned
    nothing came to (`asks_said`). `note` is what the card opens with, or, on a
    refusal, what follows its sentence. `final` marks a refusal no later plan of the turn
    may follow, whatever its code."""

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

    `PLAN_ROUNDS_SLOT` resets the refer-and-repropose budget `MAX_PLAN_ROUNDS`
    bounds. `amending` is whether the user's own words open the entry, which
    `propose_plan` reads to accept the steps its `across_years` names
    (`harness.agents.planner.submit.chain.admit`). `pick` is the option the user
    picked on the card, which admission holds the plan to
    (`harness.agents.planner.submit.chain._picked_decision`); any
    other entry clears it. The unsupported answers go, less those the refusal earned
    (`_earned_by_refusal`) against the plan on record, the one the refused run ran,
    and the compile failures with them, and the wholes tied to the release they were
    minted under (`harness.plan.state.plan_slots.drop_release_tied_wholes`).

    A `first_draft` clears the plan on record and its alignments (`clear_plan`), so
    no amendment of the new draft reads an input the old plan moved, and the spec_ids
    the earlier plan's runs refused. It may decline an ask no requirement kind
    states, which no tool's answer could earn
    (`harness.agents.planner.submit.pins._declinable`); a replan or an amendment earns each decline
    from a tool's answer.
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


# The stage of a revision (`PlannerAdapter.revise`) that refused it: the provider
# option the turn's words state, read before admission (`scope`); admission
# (`admission`); the translation of the plan admission recorded (`translation`); or
# the gate declaring it ready (`ready`).
RevisionStage = Literal["scope", "admission", "translation", "ready"]


# The codes a run's ending keeps for the user: a bound of the turn's budget that closed
# a model call. A tool that raised and a draft that could not hold the user's picks end
# on their own codes (`ended`); every other refusal of the run's own is
# `StopCode.PLAN_NOT_READY`.
_BUDGET_CODES = frozenset(
    {
        StopCode.TURN_MODEL_TIME_SPENT,
        StopCode.TURN_MODEL_CALLS_SPENT,
        StopCode.TURN_WALL_TIME_SPENT,
    }
)

# The problem code a repair entry's run-time refusal is shown under when it states none.
_RUN_REFUSED = "run_refused"


@dataclass(frozen=True)
class Prepared:
    """What the planner reads of the plan an entry changes before the entry writes
    (`PlannerAdapter._prepare`): the program it redrafts from, `None`
    where the run drafts from the card's steps in words or there is no plan, and how
    the server meets a pick on the card
    (`harness.agents.host.switch_outcome.switch_outcome`),
    `None` on an entry with no pick."""

    program: Draft | None = None
    outcome: Applied | Redraft | None = None


def pick_change(stated: Plan, pick: DecisionPick) -> str:
    """The change a card `pick` asks of `stated`, the plan as the planner states it,
    in the user's words, for the planner to draft where the server does not apply it:
    the option picked and what the decision chose, by its description."""
    decision = next((d for d in stated.decisions if d.slot == pick.slot), None)
    asked = decision.description.strip() if decision is not None else ""
    choice = f" for this choice on the plan card: {asked}" if asked else " on the plan card"
    return f"Change the plan to use {pick.chosen!r}{choice}"


def skill_descriptions(state: SessionState) -> dict[str, str]:
    """The description of each skill a reading names, by id: the earlier turns'
    (`ORCHESTRATOR_PRIOR_LEDGER_KEY`), then this turn's, which decide."""
    earlier = ORCHESTRATOR_PRIOR_LEDGER_SLOT.read(state).get("skills") or {}
    return {**earlier, **ORCHESTRATOR_SKILL_DESCRIPTIONS_SLOT.read(state)}


def picks_not_held(prior: Plan, held: list[str]) -> RunEnd:
    """The refusal of an entry that would redraft `prior`, which holds the user's
    picks `held` and projects to no program: a redraft from the card's words would
    lose them (`ProblemCode.USER_PICK_NOT_HELD`). The entry answers it as any refusal
    of its own, or under the switched row on a pick's replan
    (`PlannerAdapter._entry_answer`)."""
    logger.error(
        "plan %s: no program holds the user's picks %s; entry refused", prior.version, held
    )
    return RunEnd(refused={"code": ProblemCode.USER_PICK_NOT_HELD.value, "detail": {}})


def emitter(ctx: NodeCtx[GraphEvent]) -> Callable[[PlannerItem], None]:
    """What a run hands each model response and each response's answers to: the
    turn's transcript, as a record
    (`harness.agents.planner.session.response_record`, `answers_record`), and the node's events, for
    Studio's status lines."""

    def emit(item: PlannerItem) -> None:
        if isinstance(item, PlannerAnswers):
            ctx.transcript.append(answers_record(item.answers))
        else:
            ctx.transcript.append(response_record(item.parts))
        ctx.emit(item)

    return emit


def note_held_ask(state: dict[str, Any], asked: AcceptedAsk) -> None:
    """Note `asked` as the session's ask where its steps do not hold it: an ask
    recorded as a `PLANNER_ASK` call and no session step."""
    if any(step.kind == "call" and step.call_id == asked.call_id for step in session_steps(state)):
        return
    note_step(state, Step(kind="call", call_id=asked.call_id, args=asked.args))


def reply(answer: Mapping[str, Any]) -> Mapping[str, Any]:
    """The answer to the ask's one question, `q1`, as Studio sent it, or a skip where
    the user dismissed the pause or sent no answer to it."""
    reply = (resume_answers(answer) or {}).get("q1")
    return reply if isinstance(reply, Mapping) else {"kind": "skipped"}


def said(state: Mapping[str, Any], asked: AcceptedAsk, reply: Mapping[str, Any]) -> str:
    """What the user answered, as the brief shows it: the label of the option or
    candidate they picked, the words they typed, or that they left it. A pick of who a
    name means says what it settles (`_name_kept`)."""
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
    """The sentence that has a draft keep the user's name for who `pick` says it means, where
    that name is one a step leaves out or keeps (`note_name_referral`): the server writes the
    nodes on it (`harness.agents.planner.draft.model.Readings.nodes`). Empty for any other
    pick, a read's party among them, which a draft names anew."""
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
    """A run-time `refusal` as the one problem a repair entry is asked to fix."""
    return problem("", "", str(refusal.get("code") or _RUN_REFUSED), _refusal_text(refusal))


def ended(run: MinimalRun) -> RunEnd:  # noqa: PLR0911 -- one return per way a run ends
    """How `run` ended, for the entry to answer the graph (`PlannerAdapter.__call__`):
    the compiled plan, a new question handed back (`QUESTION_FIXED` with
    `new_question_in`), a tool that raised (`StopCode.PLANNER_TOOL_FAILED`, naming
    it), the refusal that ends the entry (`MinimalRun.closing`: admission's
    `ProblemCode.NOTHING_TO_PLAN`, naming the asks, or a translation's
    `harness.agents.planner.entry_ends.closing_refusal`), a draft that could not hold
    the user's picks (`ProblemCode.USER_PICK_NOT_HELD`, as `picks_not_held` refuses
    before a run), or neither. An ask leaves its pending ask for the entry to pause on. Each
    refusal of the run's own is no refusal here: the entry ends it on the closed bound
    of the turn's budget, else on `not_ready`, its code where it is a bound's, else
    `StopCode.PLAN_NOT_READY`, naming under `last_refusal` the code the last `plan`
    call was refused on, when one was, however the run then ended
    (`MinimalRun.last_refusal`), and under `declined` each ask whose calculation stays refused
    for its years (`MinimalRun.years_apart`), as `NOTHING_TO_PLAN` names a decline. A run that
    planned nothing says what each ask came to beside its refusal (`RunEnd.asks`,
    `asks_said`)."""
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
    """What each ask of `run` came to (`MinimalRun.ask_outcomes`), as the orchestrator reads
    it (`harness.agents.planner.asks.AskOutcome.said`)."""
    return [outcome.said() for outcome in run.ask_outcomes]


def _picks_in_words(plan: Plan, step_ids: Sequence[str]) -> list[str]:
    """Each pick on `plan`'s card of the share each of `step_ids` lowered to, as the
    card words it: the option chosen, quoted, for the decision's question, then "on"
    and the labels of the shares holding that pick, joined by "and", each a step
    label no other step shares (`harness.cards.plan_card.titles.card_choice_text`,
    `card_decision_text`, `step_label`). A share cites the decision of its
    denominator, the requirement keeping the step's id."""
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


# The OpenTelemetry GenAI variable that says where message content goes,
# which `common.telemetry.tracing` sets when a backend comes up.
_CONTENT_CAPTURE = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"


def content_on_spans() -> bool:
    """Whether `_CONTENT_CAPTURE` puts message content on spans: `SPAN_ONLY` or
    `SPAN_AND_EVENT`. Any other value, or none, keeps it off them."""
    return os.environ.get(_CONTENT_CAPTURE, "").upper() in {"SPAN_ONLY", "SPAN_AND_EVENT"}


def forget_ask(state: SessionState) -> None:
    """Clear the ask the planner's run ended on."""
    clear_pending_ask(state)


def revision_words(revision: Plan | None, prior: Plan, *, state: SessionState) -> PlanWords:
    """How a sentence about `revision`, which did not compile, names its
    requirements (`harness.cards.plan_card.display.plan_words`): each `prior`, the plan the
    card shows, holds by its name there, and each new one by its own, read off
    the source Search answered for its pin (`_sources_by_spec_id`)."""
    if revision is None:
        return plan_display.plan_words(prior)
    return plan_display.plan_words(
        revision, shown_as=prior, pinned=_sources_by_spec_id(state, revision)
    )


def _spec_blocks(state: SessionState) -> dict[str, Mapping[str, Any]]:
    """Every spec block `state` holds a pin's source in, by spec_id: the one on
    record for each spec_id a pin may name (`held_sources`), as admission and
    translation read it, and this turn's searches' (`ORCHESTRATOR_SPECS_KEY`)
    for each spec_id none is on record for. A pin of a shown dataset reads
    the block it was shown with. Where both hold a block for one spec_id,
    `harness.plan.state.standing.standing_block` decides which says more about its scope
    choices: the one on record on a tie, with the scope content of this
    turn's search where that says more."""
    specs = ORCHESTRATOR_SPECS_SLOT.read(state)
    blocks = dict(specs)
    for spec_id, held in held_sources(state).items():
        if (block := held.spec_block(spec_id)) is not None:
            blocks[spec_id] = standing_block(block, specs.get(spec_id))
    return blocks


def _sources_by_spec_id(state: SessionState, plan: Plan) -> dict[str, SelectedSource]:
    """The source each spec_id a retrieval of `plan` pins reads, by spec_id,
    from the block `state` holds for it (`_spec_blocks`). A pin copied over
    its requirement's window (`harness.plan.state.plan_slots.WINDOWED_PINS_SLOT`) reads its
    origin's block. A block not readable as a source is left out, so the
    retrieval is named by its composed label."""
    to_origin = windowed_origins(state)
    blocks = _spec_blocks(state)
    sources = SourceReadings(lambda spec_id: blocks.get(to_origin.get(spec_id, spec_id)))
    return pinned_sources(plan.evidence_requirements, sources)


def unanswered(referral: Mapping[str, Any]) -> dict[str, Any] | None:
    """The refusal a revision ends on for a transient referral, or `None` for
    any other: Search not answering as `StopCode.DISCOVERY_UNAVAILABLE`, and
    any other service, such as the calculation service, as
    `ProblemCode.SURFACE_UNAVAILABLE`. Each carries the requirement the
    referral is about and its reason."""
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
    """`refusal`, a failed run's replan payload, as JSON the planner reads, with every kind of error in it.

    Each `issues` list, the refusal's own and each `also_stopped` entry's,
    lists its errors first. Past `MAX_QUESTION_CHARS`, the issues that are
    not errors give way to a count of each code under `warnings_left_out`.
    Still past it, the rest of the refusal is cut to `MAX_QUESTION_CHARS`
    (`harness.plan.model.text.cut_user_text`) and the errors follow it under `Errors:`
    (`_errors_listed`), so four `window_short` warnings never push the
    `entity_missing` errors behind them out of the planner's sight.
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


# The fields of an evidence error `_refusal_text` keeps when it lists the errors
# on their own: what failed, where, and what the plan asked for.
_ERROR_FIELDS = ("code", "requirement_id", "detail", "required")

# The characters past the first error of each requirement and code that
# `_errors_listed` fills with further errors before it counts the rest. A
# grain or coverage error comes once per series, so a retrieval over hundreds
# of series would otherwise put hundreds of errors in one prompt.
_ERRORS_BUDGET = 2 * MAX_QUESTION_CHARS


def _errors_listed(failing: Sequence[Mapping[str, Any]]) -> str:
    """The `Errors:` lines of `_refusal_text`: each error whole that the bound allows, and the rest counted.

    The first error of each `(requirement_id, code)` is always listed, so
    every requirement and every kind of error reaches the planner. Further
    errors follow in order while the list stays within `_ERRORS_BUDGET`
    characters past those firsts, and the rest are counted by code under
    `Errors left out:`.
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
    """A replan refusal with its evidence issues split once by severity, for `_issues_shown`.

    `failing` holds the issues whose severity is `error` and `others` the
    rest, each in the refusal's order; both are empty when `issues` is not a
    list. `also_stopped` holds each `also_stopped` entry split the same way,
    an entry that is not a dict as it is, and is `None` when the refusal's
    `also_stopped` is not a list.
    """

    refusal: Mapping[str, Any]
    failing: list[Mapping[str, Any]]
    others: list[Mapping[str, Any]]
    also_stopped: list[_Split | Any] | None


def _split(refusal: Mapping[str, Any]) -> _Split:
    """`refusal` and each of its `also_stopped`, their issues split by severity in one pass."""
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
    """`split`'s refusal and each of its `also_stopped` with its issues' errors first, then,
    when `warnings`, the rest; otherwise the rest counted by code under `warnings_left_out`.
    Without `errors`, the errors are counted by code under `errors_listed` too."""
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
    """Store each dataset Search settled on for a calculation's input the planner
    pinned none for as a reading of the conversation.

    `state` holds those searches
    (`harness.agents.planner.submit.alignment.pins.searched_pins`),
    each with Search's answer as a digest. One no reading of the conversation
    names yet joins this turn's readings through `store_search`, as the
    `switch` node stores a switched one: under the words it was searched as,
    with the parties the search named and held open, its block marking every
    axis those words settled as the planner's.

    A pin compiled for a calculation's input
    (`harness.plan.state.plan_slots.AlignedPin`) is no reading: admission derives
    it again on every proposal, a switch of the axis it moved, or of a row of a
    requirement pinning it directly, resubmits from the compile itself
    (`harness.graph.nodes.switch`), and a later turn reads its spec_id as any
    source the translator found
    (`harness.cards.records.plan.PlanRecord.source_readings`).

    A search whose part left out a choice its words state
    (`harness.pipeline.translation.stated_drop.STATED_DROP_STATUS`) is no reading
    either while the user has not accepted that drop: it counts another option
    than those words ask for. One whose drops the user accepted this turn
    (`harness.agents.planner.submit.alignment.bases.stated_drop_held`) is a reading
    like any other definite search.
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
    """Each stop in a replan's `refusal`: the primary's, then its `also_stopped` siblings'."""
    if not isinstance(refusal, dict):
        return []
    also_stopped = refusal.get("also_stopped")
    payloads = [refusal, *(also_stopped if isinstance(also_stopped, list) else ())]
    return [payload for payload in payloads if isinstance(payload, dict)]


def _share_units_refused(stop: dict[str, Any], *, verbs: Mapping[str, str]) -> bool:
    """Whether `stop` is a step computing `share_of` refusing its two sides on their units.

    `MethodChoiceNeeded`'s shape (`harness.graph.nodes.execute`'s `_refusal_shape`) names the
    refusing step and its op (`tool`). The verb the step computes is read from `verbs`,
    by step id (`harness.pipeline.surface.arguments.step_verbs`), so a `share_of` dividing its sides
    reads `quotient_of`. A stop with no step id, or one `verbs` lacks, reads its op.

    The payload names a step the split added by the step the model wrote in its place
    (`plan_done.authored_report`): a rolling copy by its origin, an added sum by its
    whole. Both are steps of the plan, so the lookup reads the named step's verb. A
    copy and its origin are retrievals, and a whole and the sum over it a retrieval and
    an `aggregate`, so no renamed step reads `share_of` under either id.
    """
    step_id = stop.get("step_id")
    verb = verbs.get(step_id, stop.get("tool")) if isinstance(step_id, str) else stop.get("tool")
    return verb == OperationKind.SHARE_OF and stop.get("code") in _SHARE_UNIT_CODES


def _earned_by_refusal(
    refusal: dict[str, Any] | None, *, verbs: Mapping[str, str]
) -> set[UnsupportedOperation]:
    """The declines a replan's `refusal` earns: one per stop in it, the
    primary's or an `also_stopped` sibling's, whose `code` is in
    `_UNSUPPORTED_BY_RUN_TIME_CODE`. The unit refusal of a step computing
    `share_of`, by `verbs`, earns none (`_share_units_refused`).

    Only `MethodChoiceNeeded`'s shape (`harness.graph.nodes.execute`'s
    `_refusal_shape`) carries a tool's `code` at its top level.
    """
    return {
        _UNSUPPORTED_BY_RUN_TIME_CODE[code]
        for stop in _stops(refusal)
        if isinstance(code := stop.get("code"), str)
        and code in _UNSUPPORTED_BY_RUN_TIME_CODE
        and not _share_units_refused(stop, verbs=verbs)
    }


def record_refusal(state: SessionState, refusal: dict[str, Any] | None, *, resumed: bool) -> None:
    """Hold each spec_id `refusal` names (`_refused_specs`) as refused now, with its code.

    A spec_id refused before is held from now, so a search made before this
    refusal does not lift it. A spec_id the refusal names more than once takes a
    code outside `harness.pipeline.execution.classify.RECOVERABLE_SPEC_CODES` when
    any of its codes is, so no search lifts it. A `resumed` entry answers the
    refusal it recorded when it began, and keeps the time held for each spec_id.
    Nothing is written when `refusal` names no spec_id.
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
    """A spec_id a refusal names as refused, and its code."""

    spec_id: str
    code: str | None


def _refused_specs(refusal: dict[str, Any] | None) -> list[_RefusedSource]:
    """Every `spec_id` a refusal names as refused, with its code: the primary's own,
    then each of its `also_stopped` siblings' (`harness.graph.nodes.execute`'s `_replan_refusal`),
    in that order.

    Reads `refusal` and each `also_stopped` entry as an opaque per-kind dict. A
    `RediscoveryNeeded` names its spec_id at the top level, with its code in its nested
    `refusal`; a `Refused` `REQUIREMENT_UNMET` names it at the top level too, where unit
    error findings fault the source (`_one_refused_spec`).
    Any other `Refused` names none. A `Refused` stop on a windowed copy names
    the copy's origin (`_refusal_shape`).
    """
    if not isinstance(refusal, dict):
        return []
    also_stopped = refusal.get("also_stopped")
    payloads = [refusal, *(also_stopped if isinstance(also_stopped, list) else ())]
    return [spec for payload in payloads for spec in _one_refused_spec(payload)]


# The finding code that says the source's own data states no unit. A `Refused`
# stop holds a spec_id for every replan only on an error finding of this code
# with nothing found (`found` is None). Such a source states no unit the harness
# can read, so a replan that needs a unit cannot use it. A source whose unit
# text names no recognisable currency carries that text in `found` and holds
# nothing. The other unit codes describe one requirement against a source that
# reads fine, and the remaining codes (window, coverage, entity, grain,
# membership) a replan fixes on the same source, so none of those holds a
# spec_id either. A retrieval with no rows carries no unit finding
# (`harness.pipeline.evidence.check.check_evidence`), so it holds nothing.
_SOURCE_FAULT_CODES = frozenset({EvidenceIssueCode.UNIT_UNVERIFIED.value})


def _one_refused_spec(payload: object) -> list[_RefusedSource]:
    """The spec one refusal payload names as refused, if any.

    A `RediscoveryNeeded` payload names it as it stands. A `Refused` payload names
    it only when an error finding (`_SOURCE_FAULT_CODES`) with no `found` says the
    source states no unit it can read.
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
