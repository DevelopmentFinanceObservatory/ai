"""The graph's planner adapter and the entry of the planner it hosts in the
`planner` node (`harness.graph.planning`).

`PlannerAdapter.__call__` is one entry into the planner: one run of
`planner.minimal.agent.run_minimal_planner`, in the node's own task, with the turn's
state as the run's state, the effects around it every entry has, and the translation
of how the run ended into `harness.graph.interfaces.PlannerModel`'s contract.
`PlannerAdapter.revise` amends a plan by the user's switch on the card and translates
it, calling no model. This module builds no `Plan` itself. An entry that ends without
a plan ready ends on a refusal whose sentence comes from `harness.sentences`.

What a run drafts, by the entry:

- a first draft drafts the question the orchestrator handed over;
- an amendment drafts the whole program again from the plan on the card, as a draft
  (`planner.draft.project`) or as the card's steps in words, with the user's change;
- a repair (`execute`'s replan) drafts it again with the run-time refusal as the
  problem to fix, the specs the executor refused held out of the pins and the
  declines the refusal earned recorded (`_earned_by_refusal`);
- a pick of a decision on the card is applied by the server, with no model call. A
  plan the planner compiled keeps its program beside it
  (`planner.draft.store_program`): the pick edits that program by its slot's site
  and lowers it again (`planner.draft.edited`), and the revision states what the
  edit changes (`PlannerAdapter.revise`); the edited program is stored against the
  revised plan. A plan an earlier planner wrote through `propose_plan`, which stores
  none, is revised where the decision fixes one field a draft carries as a pick, or a
  part's prices (`harness.switch_outcome.picked_revision`). A pick the server cannot
  apply, and any refusal that revision meets, ends the entry, shown under the row the
  user switched, in the plan's words (`PlannerAdapter._revision_refused`), save a
  part's prices that admission refused short of a final refusal or the server cannot
  state. Those draft the program again with the pick stated as the change
  (`pick_change`), which is the server's sentence and no amendment of the user's
  words, and admission holds each draft to the prices picked
  (`submission.service._picked_decision`, `submission.prices_choice`), which lowering
  writes on the read (`planner.draft.user_units`, over admission's
  `submission.service.held_units`). A switch of a part's prices is noted among the
  session's steps as the entry opens (`harness.switch_outcome.note_switch`), whoever
  applies it;
- the user's picks on the card travel into each redraft on the steps of the stored
  program they belong to (`planner.draft.Step.picked`), or of a plan with none as
  `planner.draft.project` states it, carried by step id
  (`planner.minimal.agent.carried_picks`), where only the user's words on an
  amendment change or remove one. A plan with no stored program holding the user's
  picks that projects to no program refuses the entry, as final
  (`ProblemCode.USER_PICK_NOT_HELD`, `_picks_not_held`): a redraft from the card's
  words would lose them. That refusal, and that of a pick the server cannot apply,
  comes before the entry writes anything (`PlannerAdapter._prepare`), which also
  makes the server's revision for a pick;
- the resume of an ask notes the user's answer as the session's answer to it and runs
  again, the question and the answer in the brief, the pick's change kept on a pick's
  replan. A turn paused on an ask an earlier planner put, which recorded it as a
  `PLANNER_ASK` call and no session step, is resumed the same way: its pending ask is
  noted as the session's ask first (`_note_held_ask`). A pick of the served reading
  on the question about a stated choice Search left out accepts the drops it named
  for the turn (`translator.stated_drop.accept_stated_drops`).

Each model response of the run, and the answers of its calls, go to the turn's
transcript as records and to the node's events (`planner.pydantic_agent.PlannerResponse`,
`PlannerAnswers`), so Studio shows status lines for them (`harness.studio_translate`).
The run's spans carry the messages where `content_on_spans` says so. The run's model
calls go through `harness.gemini_wire.GeminiStream` (`planner.model.planner_model`),
so each is kept to the turn's budget, sent against the shared prefix cache and logged
under the planner's role (`role="minimal_planner"`) and agent name
(`planner.minimal.agent.MINIMAL_AGENT_NAME`). A stream google-genai resumed over
output no continuation token covers fails the entry with `StreamResumedError`.

The run's endings answer the graph's contract: a compiled plan, the ask it paused on,
a new question handed back (`QUESTION_FIXED` with `new_question_in`), or a refusal
(`_ended`). Each refusal of the run's own (`no_call`, `generations_spent`,
`plan_not_compiled`, `declined_answered_ask`) is `StopCode.PLAN_NOT_READY` to the
user, a run that spent its `plan` calls naming the code its last one was refused on,
unless a bound of the turn's budget closed, at the entry's start or by its end,
whose code it then carries; a tool that raised refuses `StopCode.PLANNER_TOOL_FAILED`,
naming it; and a draft that could not hold the user's picks (`user_pick_not_held`, on
a repair or a pick's replan) refuses as final, `ProblemCode.USER_PICK_NOT_HELD`,
naming each pick in the card's words.

The brief describes each skill a reading names, this turn's
(`ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY`) and those of the earlier turns' readings
(`ORCHESTRATOR_PRIOR_LEDGER_KEY`).

`ctx.state["plan"]` is the graph's own authoritative record;
`planner.plan.save_plan`/`load_plan` read and write a second, namespaced key
(`planner.plan.PLAN_STATE_KEY`, `"planner:plan"`) in that same `ctx.state`
for the planner's own drafting state, so one store holds both keys. The turn
loop writes the state with the turn's cursor at the node's boundary, a pause
on the planner's ask included.
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from typing import Any, Literal, NamedTuple, cast

from common.telemetry.tracing import current_trace_id
from google.genai import Client

from harness import plan_display
from harness.agents.host import switch_outcome
from harness.agents.host.decision_pick import DecisionPick
from harness.agents.host.events import GraphEvent
from harness.agents.host.surface import build_studio_surface
from harness.agents.host.switch_outcome import (
    Applied,
    Redraft,
    Refused,
    _priced,
    _user_picks,
    note_switch,
    switch_context,
)
from harness.agents.models.gemini_model import refuse_vertex_ai
from harness.agents.models.gemini_wire import StreamResumedError
from harness.agents.models.settings import AgentSettings
from harness.agents.models.surface import resolved_model_name
from harness.agents.planner.call import PLAN_READ_STATE_KEY, CallSession, Step
from harness.agents.planner.draft.model import Draft, note_step, session_steps
from harness.agents.planner.draft.program import store_program
from harness.agents.planner.entry_ends import (
    PlannerAdapterError,
    closing_refusal,
    not_ready,
    referral_of,
)
from harness.agents.planner.prompt.refusals import problem
from harness.agents.planner.pydantic_run import PlannerAnswers, PlannerItem
from harness.agents.planner.reads.source_reads import with_source_reads
from harness.agents.planner.run import (
    PLAN_CALLS_SPENT,
    TOOL_FAILED,
    MinimalRun,
    run_minimal_planner,
)
from harness.agents.planner.session import SessionCall, answers_record, response_record
from harness.agents.planner.submit.alignment.bases import SourceReadings, stated_drop_held
from harness.agents.planner.submit.alignment.pins import searched_pins
from harness.agents.planner.submit.chain import PROPOSE_PLAN as PROPOSE_PLAN_PROPOSER
from harness.agents.planner.submit.chain import Proposal, submit
from harness.agents.planner.submit.pins import pinned_sources
from harness.agents.planner.tools import (
    PROPOSE_PLAN,
    AcceptedAsk,
    clear_pending_ask,
    declare_ready,
    load_pending_ask,
)
from harness.agents.planner.translate.tool import Translate, build_translate
from harness.graph import switch as switch_module
from harness.graph.state import (
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY,
    ORCHESTRATOR_SPECS_KEY,
    conversation_readings,
    resume_answers,
    store_search,
    stored_mapping,
)
from harness.pipeline.execution.classify import RECOVERABLE_SPEC_CODES
from harness.pipeline.prices import PricesAnswers
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.stated_scope import StatedScopeReader, read_stated_scope
from harness.pipeline.surface.arguments import step_verbs
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import CutCalls, current_cut_calls
from harness.pipeline.translation.discovery.resolution import resolving_once
from harness.pipeline.translation.mechanical import clear_compile_failures
from harness.pipeline.translation.referral import ReferralKind
from harness.pipeline.translation.stated_drop import STATED_DROP_STATUS, accept_stated_drops
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import PlanStatus, ResolvedBy
from harness.plan.model.plan import Plan, load_plan, save_decision_pick, save_plan
from harness.plan.model.requirements import Unit, UnsupportedOperation
from harness.plan.model.text import MAX_QUESTION_CHARS, cut_user_text
from harness.plan.state.plan_slots import (
    PICKS_WARNED_ONE_TOTAL_STATE_KEY,
    PICKS_WARNED_STATE_KEY,
    RefusedSpec,
    SessionState,
    clear_plan,
    clear_unsupported,
    current_discovery_time_left,
    load_refused_specs,
    record_optional_decline,
    record_unsupported,
    save_amendment_entry,
    save_plan_rounds,
    save_refused_specs,
    windowed_origins,
)
from harness.plan.state.standing import held_sources, standing_block
from harness.plan.terms.operations import OperationKind
from harness.plan.terms.records import EvidenceIssueCode, Severity
from harness.plan.terms.workflow import SelectedSource
from harness.sentences import (
    PlanWords,
    StopCode,
    refusal_reason,
    refusal_sentence,
)
from harness.settings import Settings
from harness.turn.node import NodeCtx
from harness.turn_budget import TurnBudget, current_turn_budget
from harness.turn_records import SearchReading

logger = logging.getLogger(__name__)


# A session slot an earlier planner held a question in, whether to keep a dataset
# counted as published, beside the ask a turn paused on. No code writes or reads it;
# a resume clears it.
_PAUSED_KEEP_STATE_KEY = "planner:stated_scope_keep_question"


# The run-time refusal codes that mean no operation computes what the refused
# step was asked to, each with the `unsupported` answer it stands for. A replan
# entry over one starts with that answer recorded (`_earned_by_refusal`), so a
# plan may decline the ask it served, as it may after `propose_plan` or its
# translation answers `unsupported`. `cross_frame_unit_unbound`: one side of a
# `compare` or `sum_of` declares no unit while the other does, so no operation
# combines the two. A source declaring a unit would also clear it, and the
# decline leaves the planner free to pin one instead. Codes whose `fix` offers
# a choice (a common unit, a facet, matching periods, a window, a denominator,
# an entity) are method choices, and a stop (`harness.pipeline.execution.classify.STOP_CODES`)
# never replans.
_UNSUPPORTED_BY_RUN_TIME_CODE: Mapping[str, UnsupportedOperation] = {
    "cross_frame_unit_unbound": UnsupportedOperation.NO_OPERATION_COVERS,
}

# The run-time refusal codes a step computing `share_of` answers for two sides whose
# units it does not pair. `quotient_of` divides the same two sides, so a replan
# over one carries the repair translation gives `SHARE_UNITS_DIFFER` and earns
# no decline.
_SHARE_UNIT_CODES = frozenset({"cross_frame_unit_unbound", "cross_frame_unit_mismatch"})


@dataclass(frozen=True)
class _RevisionSession(CallSession):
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
        (`harness.graph.planning`), or the graph's first draft, with no plan, refusal
        or amendment. A caller may omit the plan on a real amendment, whose draft in
        progress must not be wiped."""
        return self.restart or (
            self.prior_plan is None and self.refusal is None and self.amendment is None
        )


class RunEnd(NamedTuple):
    """How one planner run ended, for `PlannerAdapter.__call__` to answer the graph:
    the plan declared ready with its summary (the mapping `planner.tools.declare_ready`
    answers under `summary`), the refusal the run met, or neither,
    where an ask pending in the state pauses the entry and no ask ends it on the
    closed bound of the turn's budget, else on `not_ready`. `served` is an answer in
    the graph's own shape the run made with no model call (a pick the server
    revised), returned as it is."""

    plan: Plan | None = None
    summary: Mapping[str, Any] | None = None
    refused: dict[str, Any] | None = None
    not_ready: dict[str, Any] | None = None
    served: dict[str, Any] | None = None


def open_entry(
    state: SessionState,
    *,
    amending: bool,
    pick: DecisionPick | None,
    refusal: dict[str, Any] | None,
    first_draft: bool,
) -> None:
    """Ready `state` for a planner entry that does not resume on an answer.

    `save_plan_rounds` resets the refer-and-repropose budget `MAX_PLAN_ROUNDS`
    bounds. `amending` is whether the user's own words open the entry, which
    `propose_plan` reads to accept the steps its `across_years` names
    (`submission.service.admit`). `pick` is the option the user picked on the card,
    which admission holds the plan to (`submission.service._picked_decision`); any
    other entry clears it. The unsupported answers go, less those the refusal earned
    (`_earned_by_refusal`) against the plan on record, the one the refused run ran,
    and the compile failures with them.

    A `first_draft` clears the plan on record and its alignments (`clear_plan`), so
    no amendment of the new draft reads an input the old plan moved, and the spec_ids
    the earlier plan's runs refused. It may decline an ask no
    requirement kind states, which no tool's answer could earn
    (`submission.service._declinable`); a replan or an amendment earns each decline
    from a tool's answer.
    """
    save_plan_rounds(state, 0)
    for key in (PICKS_WARNED_STATE_KEY, PICKS_WARNED_ONE_TOTAL_STATE_KEY):
        if state.get(key):
            state[key] = []
    save_amendment_entry(state, amending)
    save_decision_pick(state, pick)
    clear_unsupported(state)
    ran = load_plan(state) if refusal is not None else None
    verbs = step_verbs(ran.workflow if ran is not None else None)
    for operation in _earned_by_refusal(refusal, verbs=verbs):
        record_unsupported(state, operation)
    clear_compile_failures(state)
    if first_draft:
        clear_plan(cast(dict[str, Any], state))
        save_refused_specs(state, ())
        record_optional_decline(state, UnsupportedOperation.NO_OPERATION_COVERS, terminal=True)


# The stage of a revision (`PlannerAdapter.revise`) that refused it: the provider
# option the turn's words state, read before admission (`scope`); admission
# (`admission`); the translation of the plan admission recorded (`translation`); or
# the gate declaring it ready (`ready`).
RevisionStage = Literal["scope", "admission", "translation", "ready"]


class PlannerAdapter:
    """`harness.graph.interfaces.PlannerModel`, implemented by `src/planner` and
    the translation it runs (the module docstring).

    `__call__` is the planner entry: `_prepare` reads what the run needs before any
    write, `_run_planner` is the brief and the model run, and `__call__` has every
    effect around them. What an entry does, marked shared (in `__call__`) or the
    planner's own (in `_prepare` and `_run_planner`):

    - the planner's own, before any write: what its run reads of the plan the entry
      changes, and a refusal that ends the entry with the state as it found it
      (`_prepare`, answered by `_prepared_refusal`);
    - shared: the plan the entry changes, where it changes one, is saved as the plan
      on record on every entry, a resume included;
    - shared: the pending ask is read, then cleared, so every entry starts with no ask
      waiting (`_forget_ask`);
    - shared, unless resuming (`open_entry`): the round count is reset, the entry is
      marked as opened by the user's amendment or not, the pick admission holds the
      plan to, the user's switch on the card, is saved, or cleared
      (`submission.service._picked_decision`), the unsupported answers are cleared
      and those the refusal earned recorded, and the compile failures cleared;
    - shared, on a first draft or restart (`PlannerEntry.first_draft`): the plan on
      record and the refused specs are cleared, and the `NO_OPERATION_COVERS` decline
      is permitted;
    - shared: the request's wall-clock bound is what a discovery call may take
      (`current_discovery_time_left`), a call that bound cuts is kept in the entry's
      `CutCalls` (`current_cut_calls`) and cancelled on the way out, and a
      `resolve_definition` call this turn made is served its answer
      (`resolving_once`);
    - shared: the run-time refusal is recorded (`_record_refusal`);
    - shared: the datasets Search settled on for unpinned inputs are stored as
      readings however the entry ends (`store_searched_pin_readings`);
    - shared: an entry that raises leaves no ask, and a stream resumed over output no
      continuation token covers is logged with the turn and its trace;
    - shared: the run's end is answered (`_entry_answer`): an ask pending with no plan
      or refusal pauses the entry; neither ends on the closed bound of the turn's
      budget, else the run's `not_ready`; a pick's refusal goes through
      `_revision_refused` with the plan's words, any other through `_refused`; a plan
      not awaiting approval raises `PlannerAdapterError`;
    - the planner's own: a pin source for every reading on record
      (`save_pin_sources`), the transcript records and events of its responses and answers, its usage logs, the
      spans of its run naming the conversation (`gen_ai.conversation.id`), a tool's
      failure as `StopCode.PLANNER_TOOL_FAILED`, and a stream resumed over output
      raised as `StreamResumedError`; the keep question's slot cleared on a resume
      (`_PAUSED_KEEP_STATE_KEY`).
    """

    def __init__(
        self,
        *,
        settings: Settings,
        agent_settings: AgentSettings | None = None,
        surface: ToolSurface | None = None,
        translate: Translate | None = None,
        client: Client | None = None,
        stated_scope: StatedScopeReader | None = None,
        records: list[MinimalRun] | None = None,
    ) -> None:
        # `records`, when given, gets each run's record as the run starts
        # (`run_minimal_planner`), which the planner-entry eval reads.
        #
        # `translate` replaces the translation a proposal runs. `client` is the
        # google-genai client the planner's model calls go through. None builds one
        # from the environment on the first run. A planner whose client uses Vertex
        # AI, the given one or the one the environment selects, or whose model's
        # name is a Vertex AI resource path, is refused
        # (`harness.agents.models.gemini_model.refuse_vertex_ai`). The planner's model sets its retries
        # on each request (`harness.agents.models.gemini_wire`).
        #
        # `stated_scope` is Search's reader of the provider scope the user's
        # words state, which a proposal and `revise` read before admission
        # (`harness.pipeline.stated_scope.read_stated_scope`); `None` reads none.
        self._client = client
        self._stated_scope = stated_scope
        self._records = records
        agent = agent_settings if agent_settings is not None else AgentSettings()
        self._thinking_level = agent.planner_thinking_level
        model_name = agent.planner_model_name
        # The planner runs only the Gemini model the name resolves to, under
        # the name the orchestrator resolves it to
        # (`harness.agents.models.surface.resolved_model_name`), and both checks run before
        # anything is built.
        gemini_name = resolved_model_name(model_name, setting="PLANNER_MODEL_NAME")
        refuse_vertex_ai(gemini_name, client)
        self._model_name = gemini_name
        # The surface and translation a proposal runs, kept for `revise`, which
        # records a proposal of its own with no model call.
        self._surface = surface if surface is not None else build_studio_surface(settings=settings)
        self._translate = (
            translate if translate is not None else build_translate(surface=self._surface)
        )

    async def __call__(
        self,
        *,
        ctx: NodeCtx[GraphEvent],
        question: str,
        readings: Sequence[Mapping[str, Any]],
        prior_plan: dict[str, Any] | None = None,
        refusal: dict[str, Any] | None = None,
        amendment: str | None = None,
        canvas_digest: dict[str, Any] | None = None,
        conversation_digest: dict[str, Any] | None = None,
        pick: DecisionPick | None = None,
        answer: dict[str, Any] | None = None,
        restart: bool = False,
    ) -> dict[str, Any]:
        """One entry into the planner: the shared effects the class docstring lists,
        around one run of `_run_planner`.

        `readings` is the search readings of the conversation's earlier turns and
        then this turn's, as `harness.orchestrator_tools` stores them. `answer` is the
        user's answer to the ask an earlier run of this entry ended on, which the
        planner node paused on, or None for an entry the node opened afresh: one
        `__call__` is one entry, except the resume by that answer, which keeps what
        the entry opened. The graph's "amend" and "replan" edges re-enter afresh,
        with no answer.
        """
        state = cast(SessionState, ctx.state)
        entry = PlannerEntry(
            question=question,
            readings=readings,
            prior_plan=prior_plan,
            seeded=Plan.model_validate(prior_plan) if prior_plan is not None else None,
            refusal=refusal,
            amendment=amendment,
            canvas_digest=canvas_digest,
            conversation_digest=conversation_digest,
            pick=pick,
            answer=answer,
            restart=restart,
            asked=load_pending_ask(state),
        )
        # Whatever the planner reads before the entry writes, and a refusal it meets
        # there, which ends the entry with the state as it found it.
        prepared = self._prepare(ctx, entry)
        if isinstance(prepared, RunEnd):
            return self._prepared_refusal(entry, prepared)
        # The plan the entry changes is the graph's record, reseeded every entry. A
        # resume finds it there already: a run that asks leaves the plan the user
        # changed on record (`harness.agents.planner.run._Run.end`). The ask is put to the
        # user once, so every entry starts with none waiting.
        if entry.seeded is not None:
            save_plan(state, entry.seeded)
        _forget_ask(state)
        if not entry.resuming:
            open_entry(
                state,
                amending=bool(amendment),
                pick=pick,
                refusal=refusal,
                first_draft=entry.first_draft,
            )
        budget = current_turn_budget.get()
        time_left_token = current_discovery_time_left.set(
            budget.wall_left if budget is not None else None
        )
        cut_calls = CutCalls()
        cut_calls_token = current_cut_calls.set(cut_calls)
        with resolving_once(state):
            try:
                # The executor's refusals accumulate across the replans after a first
                # draft, and the ones no later search lifted stay out of the pins
                # (`harness.agents.planner.submit.chain.refused_in_force`). A resume passes this
                # call's refusal again, which adds nothing.
                _record_refusal(state, refusal, resumed=entry.resuming)
                ran = await self._run_planner(ctx, entry, prepared)
                return self._entry_answer(entry, ran, state=state, budget=budget)
            except BaseException as exc:
                # An entry that raises asks nothing: the turn ends on the failure.
                _forget_ask(state)
                if isinstance(exc, StreamResumedError):
                    logger.warning(
                        "planner stream resumed over output turn=%s trace_id=%s: %s",
                        ctx.key,
                        current_trace_id(),
                        exc,
                    )
                raise
            finally:
                try:
                    store_searched_pin_readings(state)
                finally:
                    current_cut_calls.reset(cut_calls_token)
                    current_discovery_time_left.reset(time_left_token)
                    await cut_calls.close()

    def _prepare(self, ctx: NodeCtx[GraphEvent], entry: PlannerEntry) -> _Prepared | RunEnd:
        """The program `entry` redrafts from and, for a pick on its card, how the server
        meets it (`harness.switch_outcome.switch_outcome`), read before the entry
        writes anything (`_Prepared`); or the refusal of an entry nothing serves
        without losing the user's picks (`ProblemCode.USER_PICK_NOT_HELD`), which ends
        it with the state as it found it (`_prepared_refusal`).

        A plan the planner compiled has its program stored beside it
        (`planner.draft.load_program`). A plan with no stored program, as an earlier
        planner left one, is read as that planner wrote it
        (`harness.switch_outcome.program_of`), and logged. Such a plan holding the
        user's picks that projects to no program refuses every entry but a pick the
        server applies. The card offers only a pick that comes out `Applied` or
        `Redraft`, and the approval node sends no other, so a `Refused` pick here is
        logged as an error."""
        prior = None if entry.restart else entry.seeded
        if prior is None:
            return _Prepared()
        pick = entry.pick if not entry.resuming else None
        context = switch_context(ctx.state, prior)
        program = context.program
        if program is None:
            logger.info(
                "plan %s holds no stored program; the entry reads it as the plan states it",
                prior.version,
            )
            program = switch_outcome._program(prior, ctx.state)
            unheld = _user_picks(prior) if program is None else []
            if pick is None and unheld:
                return _picks_not_held(prior, unheld)
        outcome = switch_outcome.switch_outcome(context, pick) if pick is not None else None
        if isinstance(outcome, Refused):
            assert pick is not None
            logger.error(
                "plan %s: the card sent a switch of %s the server refuses: %s",
                prior.version,
                pick.slot,
                outcome.why,
            )
            return _picks_not_held(prior, [pick.slot])
        return _Prepared(program, outcome)

    def _prepared_refusal(self, entry: PlannerEntry, ran: RunEnd) -> dict[str, Any]:
        """The graph's answer to an entry `_prepare` refused, with no write: on a
        pick's replan under the row the user switched, in the plan's words, else as
        any refusal that ends an entry (`_refused`)."""
        refused = ran.refused if ran.refused is not None else not_ready(None)
        if entry.pick is not None and entry.seeded is not None:
            return self._revision_refused(refused, words=plan_display.plan_words(entry.seeded))
        return self._refused(refused)

    def _entry_answer(
        self,
        entry: PlannerEntry,
        ran: RunEnd,
        *,
        state: SessionState,
        budget: TurnBudget | None,
    ) -> dict[str, Any]:
        """The graph's answer to `entry` from how its run ended (`RunEnd`).

        A run that ended on an accepted ask pauses the entry on it
        (`harness.graph.planning`); no call after the ask runs, so no plan or
        refusal comes beside it (`_ended`). A run that ends with none of the three
        ends on the bound of the turn's budget that closed
        (`harness.turn_budget.TurnBudget.closed`), else on its own `not_ready`. A
        refusal of a pick's replan says why under the row the user switched, in
        the plan's words, as a switch revised in code does (`_revision_refused`).
        """
        if ran.served is not None:
            return ran.served
        refused = ran.refused
        if ran.plan is None and refused is None:
            asking = load_pending_ask(state)
            if asking is not None:
                return {"asked": asking._asdict()}
            closed = budget.closed if budget is not None else None
            refused = dict(closed) if closed is not None else (ran.not_ready or not_ready(None))
        if refused is not None:
            if entry.pick is not None:
                return self._revision_refused(
                    refused,
                    words=_revision_words(load_plan(state), entry.seeded, state=state)
                    if entry.seeded is not None
                    else PlanWords(),
                )
            return self._refused(refused)
        plan = ran.plan
        assert plan is not None and ran.summary is not None
        if plan.status is not PlanStatus.PENDING_APPROVAL:
            # `declare_ready` enforces this (`harness.agents.planner.tools._execution_blocked`), as the
            # minimal planner's compile does; repeated here so a gap reaches the
            # graph as a loud `PlannerAdapterError`, not a plan shown as approvable.
            raise PlannerAdapterError(
                f"a plan that is {plan.status.value} was declared ready, not "
                "pending_approval; refusing to report it ready"
            )
        return {"plan": plan.model_dump(mode="json"), "summary": ran.summary}

    async def _run_planner(
        self, ctx: NodeCtx[GraphEvent], entry: PlannerEntry, prepared: _Prepared
    ) -> RunEnd:
        """The planner's run of `entry` (the module docstring) from the program
        `_prepare` read; the entry's effects around it are `__call__`'s. The brief
        reads the question, asks and readings off the turn's state
        (`planner.minimal.brief`), and shows neither digest."""
        state = cast(SessionState, ctx.state)
        prior = None if entry.restart else entry.seeded
        if entry.pick is not None and _priced(entry.pick):
            # Admission reads the user's prices off the switch of their row
            # (`harness.agents.planner.call.prices_answers`), whether the server or the planner
            # applies it, and a later entry of the turn reads it too.
            note_switch(ctx.state, entry.pick, resuming=entry.resuming)
        if entry.resuming and ctx.state.get(PICKS_WARNED_ONE_TOTAL_STATE_KEY):
            # The resumed run's model reads only the brief, never the one-total problems
            # the earlier run answered, so each is said again; a left-out step's warning
            # carries.
            ctx.state[PICKS_WARNED_ONE_TOTAL_STATE_KEY] = []
        amendment = entry.amendment
        if amendment and not entry.resuming:
            # The user's change typed on the card is their speaking since the plan on
            # record (`harness.agents.planner.call.user_spoke_since_recorded`).
            note_step(ctx.state, Step(kind="answer", body={"result": {"amendment": amendment}}))
        if entry.pick is not None:
            card = entry.seeded
            assert card is not None, "a pick replans the plan on the card"
            stated = switch_module._statement_of(card, state)
            if not entry.resuming and (
                served := await self._picked(ctx, card, entry.pick, prepared)
            ):
                return RunEnd(served=served)
            amendment = pick_change(stated, entry.pick)
        answered: tuple[str, str] | None = None
        reply: Mapping[str, Any] | None = None
        if entry.asked is not None and entry.answer is not None:
            # A turn paused on an earlier planner's ask may hold its keep question
            # beside it; the planner drafts again from the user's reply, which the
            # brief carries, and the question is dropped.
            if state.get(_PAUSED_KEEP_STATE_KEY) is not None:
                state[_PAUSED_KEEP_STATE_KEY] = None
            _note_held_ask(ctx.state, entry.asked)
            reply = _reply(entry.answer)
            # A pick of the served reading the question about a stated choice Search
            # left out offered accepts the drops it named, for this turn.
            accept_stated_drops(state, entry.asked.call_id, reply)
            answered = (str(entry.asked.args.get("message") or ""), _said(entry.asked, reply))
        run = await run_minimal_planner(
            ctx.state,
            client=self._genai_client,
            model=self._model_name,
            thinking_level=self._thinking_level,
            tools=self._surface,
            translate=self._translate,
            skill_descriptions=_skill_descriptions(state),
            stated_scope=self._stated_scope,
            prior_plan=prior,
            prior_program=prepared.program,
            change=amendment or None,
            answered=answered,
            reply=reply,
            problems=[_refusal_problem(entry.refusal)] if entry.refusal is not None else (),
            records=self._records,
            emit=_emitter(ctx),
            content_on_spans=content_on_spans(),
            conversation_id=ctx.key.conversation_id,
        )
        return _ended(run)

    async def _picked(
        self, ctx: NodeCtx[GraphEvent], card: Plan, pick: DecisionPick, prepared: _Prepared
    ) -> dict[str, Any] | None:
        """The plan on the `card` with `pick` applied by the server through `revise`,
        as `_prepare` found it applies (`harness.switch_outcome.Applied`), or the
        refusal that revision met, which the card shows under the row the user
        switched; `None` where the planner drafts it (`Redraft`).

        The edited program, where the plan has one, is stored against the revised
        plan. Any refusal the revision meets ends the entry, and no model redrafts it,
        save admission's refusal short of final of a revision that may go to a redraft
        (`Applied.may_redraft`, a part's prices on a plan whose redraft keeps the
        user's picks): the planner drafts it, and the state the revision wrote is put
        back as the switch node puts back a failed switch
        (`harness.graph.switch._restore`). Every `Applied` refused is logged with its
        stage."""
        outcome = prepared.outcome
        if isinstance(outcome, Redraft):
            return None
        assert isinstance(outcome, Applied)
        before = switch_module._restorable_state(ctx)
        revised = await self.revise(
            ctx=ctx, prior_plan=card.model_dump(mode="json"), inherits={}, **outcome.revision
        )
        refusal = revised.get("refused")
        if refusal is None:
            # Where the plan was recorded, as a `propose_plan` response marks it, so a
            # later entry of the turn reads whether the user spoke since
            # (`harness.agents.planner.call.user_spoke_since_recorded`).
            version = revised["plan"]["version"]
            note_step(
                ctx.state, Step(kind="response", name=PROPOSE_PLAN, body={"version": version})
            )
            if outcome.program is not None:
                store_program(ctx.state, Plan.model_validate(revised["plan"]), outcome.program)
            return revised
        logger.warning(
            "card switch of %s the server applies was refused: stage=%s code=%s",
            pick.slot,
            refusal.get("stage"),
            refusal.get("code"),
        )
        if refusal.get("final") or not outcome.may_redraft or refusal.get("stage") != "admission":
            return revised
        switch_module._restore(ctx, before)
        logger.info("card pick of %s not applied by the server; the planner drafts it", pick.slot)
        return None

    async def revise(
        self,
        *,
        ctx: NodeCtx[GraphEvent],
        prior_plan: dict[str, Any],
        evidence_requirements: Sequence[Mapping[str, Any]],
        inherits: Mapping[str, str],
        picked: Collection[str] = (),
        units: Mapping[str, Unit] | None = None,
        decisions: Sequence[Mapping[str, Any]] = (),
        removed_evidence_requirements: Sequence[str] = (),
        removed_decisions: Sequence[str] = (),
        answered: Sequence[Mapping[str, Any]] = (),
        answer_mode: AnswerMode | None = None,
        hold_pick: bool = True,
    ) -> dict[str, Any]:
        """Amend `prior_plan` with `evidence_requirements` and translate it, calling no model.

        `harness.graph.PlannerModel.revise`'s contract. The proposal runs
        the chain `propose_plan` runs (`submission.service.submit`), reading
        each first year it needs and compiling each input a calculation needs
        on another basis or provider scope
        (`planner.source_reads.with_source_reads`), then the translation, and
        the plan is ready when `declare_ready` says so.
        A dataset requirement re-pinned to another spec_id cites the
        decisions that pin states and drops those of the one it left, which
        go with it. The proposal opens its own round count, as a planner
        entry does. `inherits` maps each new spec_id to the one it
        replaces, `picked` holds those the user picked by the switch, and
        `units` the unit a switch of a unit row picked, by the row's slot
        (`_RevisionSession`). `decisions` are decisions the amendment replaces,
        keyed by slot, as a proposal states them (`planner.plan.DecisionDraft`):
        a planner decision the user switched on the card (`_picked`). A card
        switch the server applies to the planner's stored program may also take
        requirements and decisions out (`removed_evidence_requirements`,
        `removed_decisions`), answer asks otherwise (`answered`) and move the plan's
        answer mode (`answer_mode`, `None` keeping it); one applied by such a
        removal holds no pick (`hold_pick`, `_RevisionSession`).

        Returns `{"plan", "summary"}` once the revised plan awaits approval,
        or `{"refused": ...}` as `__call__` refuses, with `reason` and the
        `RevisionStage` that refused it beside (`_revision_refused`), the revision recording
        a version or not; the caller restores what it keeps. A translation
        that refers the plan back refuses as an entry ending on that
        referral does: on its closing refusal
        (`harness.planner_run.closing_refusal`), on the service that did not
        answer for a transient one, which no later round proposes again
        (`_unanswered`), or as `StopCode.PLAN_NOT_READY` with the referral's
        reason (`harness.planner_run.not_ready`), since no model is there to
        settle it.

        A plan the revision records is marked read at the draft session's step
        count (`planner.call.PLAN_READ_STATE_KEY`), the clock the draft session's
        steps are numbered on (`planner.draft.session_steps`), so an answer noted
        after it is fresh and one before it is not.

        Every caller runs it inside `translator.discovery.resolving_once` over the
        turn's state, the switch node (`harness.graph.switch.switch_node`) and a
        pick's entry (`__call__`), so a `resolve_definition` call this turn already
        made is served its answer.
        """
        revised = await self._revised(
            ctx=ctx,
            prior_plan=prior_plan,
            evidence_requirements=evidence_requirements,
            inherits=inherits,
            picked=frozenset(picked),
            units=dict(units or {}),
            decisions=list(decisions),
            removed_evidence_requirements=list(removed_evidence_requirements),
            removed_decisions=list(removed_decisions),
            answered=list(answered),
            answer_mode=answer_mode,
            hold_pick=hold_pick,
        )
        if "plan" in revised:
            ctx.state[PLAN_READ_STATE_KEY] = len(session_steps(ctx.state))
        return revised

    async def _revised(
        self,
        *,
        ctx: NodeCtx[GraphEvent],
        prior_plan: dict[str, Any],
        evidence_requirements: Sequence[Mapping[str, Any]],
        inherits: Mapping[str, str],
        picked: frozenset[str],
        units: Mapping[str, Unit],
        decisions: Sequence[Mapping[str, Any]] = (),
        removed_evidence_requirements: Sequence[str] = (),
        removed_decisions: Sequence[str] = (),
        answered: Sequence[Mapping[str, Any]] = (),
        answer_mode: AnswerMode | None = None,
        hold_pick: bool = True,
    ) -> dict[str, Any]:
        """`revise`'s answer, inside the turn's answers."""
        state = cast(SessionState, ctx.state)
        prior = Plan.model_validate(prior_plan)
        save_plan(state, prior)
        save_plan_rounds(state, 0)
        call = SessionCall(ctx.transcript.records, state, None)
        view = _RevisionSession(
            call=call, inherits=dict(inherits), picked=picked, units=units, hold_pick=hold_pick
        )
        proposal = Proposal(
            decisions=list(decisions),
            evidence_requirements=list(evidence_requirements),
            removed_evidence_requirements=list(removed_evidence_requirements),
            removed_decisions=list(removed_decisions),
            answered=list(answered),
            answer_mode=answer_mode,
            amends_version=prior.version,
        )
        if self._stated_scope is not None:
            unread = await read_stated_scope(state, self._stated_scope)
            if unread is not None:
                return self._revision_refused(
                    unread, words=plan_display.plan_words(prior), stage="scope"
                )
        recorded = await with_source_reads(
            lambda: submit(
                view,
                proposal,
                proposer=PROPOSE_PLAN_PROPOSER,
            ),
            state=state,
            surface=self._surface,
        )
        store_searched_pin_readings(state)
        if recorded.get("outcome") != Outcome.OK.value:
            return self._revision_refused(
                recorded, words=plan_display.plan_words(prior), stage="admission"
            )
        translation = await self._translate(call)
        referral = referral_of(translation)
        if referral is not None:
            return self._revision_refused(
                closing_refusal(referral) or _unanswered(referral) or not_ready(referral),
                words=_revision_words(load_plan(state), prior, state=state),
                stage="translation",
            )
        # No run to end: the revision calls no model.
        answer = declare_ready({**recorded, "translation": translation}, call)
        plan = load_plan(state)
        if "summary" not in answer or plan is None:
            blocked = answer.get("submission") or answer.get("translation")
            return self._revision_refused(
                cast(dict[str, Any], blocked if isinstance(blocked, dict) else answer),
                words=_revision_words(plan, prior, state=state),
                stage="ready",
            )
        return {"plan": plan.model_dump(mode="json"), "summary": answer["summary"]}

    @cached_property
    def _genai_client(self) -> Client:
        """The client the planner's calls go through: the one given, or one
        built from the environment."""
        return self._client if self._client is not None else Client()

    # Refusal codes after which no other plan for the same ask can succeed
    # in this turn: a fault in the system, a plan that failed the same way
    # twice, a question whose every ask is declined, a data service that is
    # not answering, or a request that spent a bound of its budget.
    _FINAL_CODES = frozenset(
        {
            StopCode.TURN_MODEL_TIME_SPENT,
            StopCode.TURN_MODEL_CALLS_SPENT,
            StopCode.TURN_WALL_TIME_SPENT,
            StopCode.TRANSLATION_INTERNAL_FAILURE,
            StopCode.TRANSLATION_REPEATED,
            StopCode.DISCOVERY_UNAVAILABLE,
            StopCode.PLANNER_TOOL_FAILED,
            ProblemCode.NOTHING_TO_PLAN,
            ProblemCode.STATED_SCOPE_UNREADABLE,
            ProblemCode.STATED_SCOPE_UNAVAILABLE,
            ProblemCode.STATED_COMPILE_UNREACHABLE,
            # A plan holding the user's picks that no redraft can hold: a fresh
            # draft holds none of them either.
            ProblemCode.USER_PICK_NOT_HELD,
        }
    )

    @staticmethod
    def _refused(refused: dict[str, Any]) -> dict[str, Any]:
        """What `__call__` answers for a refusal that ends the entry: its plain
        sentence (`harness.sentences.refusal_sentence`), which the planner and
        the orchestrator read, whether another plan for the same ask could
        succeed, and its code. A `QUESTION_FIXED` refusal also carries,
        under `new_question_in`, which of the user's messages the call named
        as asking the new question, when it named one, and a run that spent its
        `plan` calls, under `last_refusal`, the code the last one was refused on
        (`_ended`)."""
        detail = refused.get("detail")
        detail = detail if isinstance(detail, Mapping) else {}
        source, last = detail.get("new_question_in"), detail.get("last_refusal")
        return {
            "refused": {
                "text": refusal_sentence(refused),
                "final": refused.get("code") in PlannerAdapter._FINAL_CODES,
                "code": refused.get("code"),
                **({"new_question_in": source} if isinstance(source, str) else {}),
                **({"last_refusal": last} if isinstance(last, str) else {}),
            }
        }

    @staticmethod
    def _revision_refused(
        refused: dict[str, Any], *, words: PlanWords, stage: RevisionStage | None = None
    ) -> dict[str, Any]:
        """What `revise` answers for a refusal: `_refused`'s, with why alone
        as one sentence for the user (`harness.sentences.refusal_reason`),
        naming requirements by `words` (`harness.plan_display.plan_words`), under `reason`, which
        a switch that did not apply shows under its choice, and, for a refusal a
        revision met, the `stage` that refused it under `stage`.

        Logs the refusal's code and its detail as they came, before `reason`
        rewrites them for the user: for a compile issue, the issue's code
        (`constraint`) and the compiler's own reason, so a refused switch is
        diagnosable from the logs."""
        detail = refused.get("detail")
        detail = detail if isinstance(detail, Mapping) else {}
        logger.info(
            "plan revision refused: code=%s constraint=%s reason=%.500s",
            refused.get("code"),
            detail.get("constraint"),
            detail.get("reason"),
        )
        answer = PlannerAdapter._refused(refused)
        answer["refused"]["reason"] = refusal_reason(refused, words=words)
        if stage is not None:
            answer["refused"]["stage"] = stage
        return answer


# The codes a run's ending keeps for the user: a bound of the turn's budget that closed
# a model call. A tool that raised and a draft that could not hold the user's picks end
# on their own codes (`_ended`); every other refusal of the run's own is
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
class _Prepared:
    """What the planner reads of the plan an entry changes before the entry writes
    (`PlannerAdapter._prepare`): the program it redrafts from, `None`
    where the run drafts from the card's steps in words or there is no plan, and how
    the server meets a pick on the card (`harness.switch_outcome.switch_outcome`),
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


def _skill_descriptions(state: SessionState) -> dict[str, str]:
    """The description of each skill a reading names, by id: the earlier turns'
    (`ORCHESTRATOR_PRIOR_LEDGER_KEY`), then this turn's, which decide."""
    earlier = stored_mapping(state, ORCHESTRATOR_PRIOR_LEDGER_KEY).get("skills") or {}
    return {**earlier, **(state.get(ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY) or {})}


def _picks_not_held(prior: Plan, held: list[str]) -> RunEnd:
    """The refusal of an entry that would redraft `prior`, which holds the user's
    picks `held` and projects to no program: a redraft from the card's words would
    lose them (`ProblemCode.USER_PICK_NOT_HELD`). The entry answers it as any refusal
    of its own, or under the switched row on a pick's replan
    (`PlannerAdapter._entry_answer`)."""
    logger.error(
        "plan %s: no program holds the user's picks %s; entry refused", prior.version, held
    )
    return RunEnd(refused={"code": ProblemCode.USER_PICK_NOT_HELD.value, "detail": {}})


def _emitter(ctx: NodeCtx[GraphEvent]) -> Callable[[PlannerItem], None]:
    """What a run hands each model response and each response's answers to: the
    turn's transcript, as a record (`planner.session.response_record`,
    `answers_record`), and the node's events, for Studio's status lines."""

    def emit(item: PlannerItem) -> None:
        if isinstance(item, PlannerAnswers):
            ctx.transcript.append(answers_record(item.answers))
        else:
            ctx.transcript.append(response_record(item.parts))
        ctx.emit(item)

    return emit


def _note_held_ask(state: dict[str, Any], asked: AcceptedAsk) -> None:
    """Note `asked` as the session's ask where its steps do not hold it: an ask an
    earlier planner put, which recorded it as a `PLANNER_ASK` call and no session
    step."""
    if any(step.kind == "call" and step.call_id == asked.call_id for step in session_steps(state)):
        return
    note_step(state, Step(kind="call", call_id=asked.call_id, args=asked.args))


def _reply(answer: Mapping[str, Any]) -> Mapping[str, Any]:
    """The answer to the ask's one question, `q1`, as Studio sent it, or a skip where
    the user dismissed the pause or sent no answer to it."""
    reply = (resume_answers(answer) or {}).get("q1")
    return reply if isinstance(reply, Mapping) else {"kind": "skipped"}


def _said(asked: AcceptedAsk, reply: Mapping[str, Any]) -> str:
    """What the user answered, as the brief shows it: the label of the option or
    candidate they picked, the words they typed, or that they left it."""
    if reply.get("kind") == "option":
        picked = str(reply.get("spec_id"))
        offered = [*(asked.args.get("candidates") or ()), *(asked.args.get("options") or ())]
        for option in offered:
            if isinstance(option, Mapping) and picked in (option.get("spec_id"), option.get("id")):
                return str(option.get("label") or picked)
        return picked
    text = reply.get("text") if reply.get("kind") == "text" else None
    if isinstance(text, str) and text.strip():
        return text
    return "They left the question unanswered."


def _refusal_problem(refusal: Mapping[str, Any]) -> dict[str, Any]:
    """A run-time `refusal` as the one problem a repair entry is asked to fix."""
    return problem("", "", str(refusal.get("code") or _RUN_REFUSED), _refusal_text(refusal))


def _ended(run: MinimalRun) -> RunEnd:  # noqa: PLR0911 -- one return per way a run ends
    """How `run` ended, for the entry to answer the graph (`PlannerAdapter.__call__`):
    the compiled plan, a new question handed back (`QUESTION_FIXED` with
    `new_question_in`), a tool that raised (`StopCode.PLANNER_TOOL_FAILED`, naming
    it), the refusal that ends the entry (`MinimalRun.closing`: admission's
    `ProblemCode.NOTHING_TO_PLAN`, naming the asks, or a translation's
    `harness.planner_run.closing_refusal`), a draft that could not hold the user's
    picks (`ProblemCode.USER_PICK_NOT_HELD`, as `_picks_not_held` refuses before a
    run), or neither. An ask leaves its pending ask for the entry to pause on. Each
    refusal of the run's own is no refusal here: the entry ends it on the closed bound
    of the turn's budget, else on `not_ready`, its code where it is a bound's, else
    `StopCode.PLAN_NOT_READY`, naming under `last_refusal` the code the last `plan`
    call was refused on when the run spent its `plan` calls
    (`MinimalRun.last_refusal`)."""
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
    if run.closing is not None:
        return RunEnd(refused=run.closing)
    if run.code == ProblemCode.USER_PICK_NOT_HELD:
        picks = _picks_in_words(run.plan, run.picks_not_held) if run.plan is not None else []
        return RunEnd(
            refused={"code": ProblemCode.USER_PICK_NOT_HELD.value, "detail": {"picks": picks}}
        )
    code = run.code if run.code in _BUDGET_CODES else StopCode.PLAN_NOT_READY
    logger.info("minimal planner refused: code=%s shown=%s", run.code, code)
    last = run.last_refusal if run.code == PLAN_CALLS_SPENT else None
    return RunEnd(not_ready={"code": code, "detail": {"last_refusal": last} if last else {}})


def _picks_in_words(plan: Plan, step_ids: Sequence[str]) -> list[str]:
    """Each pick on `plan`'s card of the share each of `step_ids` lowered to, as the
    card words it: the option chosen, quoted, for the decision's question, then "on"
    and the labels of the shares holding that pick, joined by "and", each a step
    label no other step shares (`plan_display.card_choice_text`,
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
            chosen = plan_display.card_choice_text(
                str(decision.chosen), plan, options=decision.options, decision=decision
            )
            question = plan_display.card_decision_text(
                decision.description, plan, decision=decision
            ).rstrip(".?")
            clause = f'"{chosen}" for {question[:1].lower()}{question[1:]}'
            label = plan_display.step_label(requirement.id, plan)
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


def _forget_ask(state: SessionState) -> None:
    """Clear the ask the planner's run ended on."""
    clear_pending_ask(state)


def _revision_words(revision: Plan | None, prior: Plan, *, state: SessionState) -> PlanWords:
    """How a sentence about `revision`, which did not compile, names its
    requirements (`harness.plan_display.plan_words`): each `prior`, the plan the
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
    `planner.plan.standing_block` decides which says more about its scope
    choices: the one on record on a tie, with the scope content of this
    turn's search where that says more."""
    specs = stored_mapping(state, ORCHESTRATOR_SPECS_KEY)
    blocks = dict(specs)
    for spec_id, held in held_sources(state).items():
        if (block := held.spec_block(spec_id)) is not None:
            blocks[spec_id] = standing_block(block, specs.get(spec_id))
    return blocks


def _sources_by_spec_id(state: SessionState, plan: Plan) -> dict[str, SelectedSource]:
    """The source each spec_id a retrieval of `plan` pins reads, by spec_id,
    from the block `state` holds for it (`_spec_blocks`). A pin copied over
    its requirement's window (`planner.plan.windowed_pins`) reads its
    origin's block. A block not readable as a source is left out, so the
    retrieval is named by its composed label."""
    to_origin = windowed_origins(state)
    blocks = _spec_blocks(state)
    sources = SourceReadings(lambda spec_id: blocks.get(to_origin.get(spec_id, spec_id)))
    return pinned_sources(plan.evidence_requirements, sources)


def _unanswered(referral: Mapping[str, Any]) -> dict[str, Any] | None:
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
    (`planner.plan.cut_user_text`) and the errors follow it under `Errors:`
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

    `state` holds those searches (`submission.service.searched_pins`),
    each with Search's answer as a digest. One no reading of the conversation
    names yet joins this turn's readings through `store_search`, as the
    `switch` node stores a switched one: under the words it was searched as,
    with the parties the search named and held open, its block marking every
    axis those words settled as the planner's.

    A pin compiled for a calculation's input (`submission.service.AlignedPin`)
    is no reading: admission derives it again on every proposal, a switch of
    the axis it moved, or of a row of a requirement pinning it directly,
    resubmits from the compile itself (`harness.graph.switch`), and a later
    turn reads its spec_id as any source the translator found
    (`harness.turn_records.PlanRecord.source_readings`).

    A search whose part left out a choice its words state
    (`translator.stated_drop.STATED_DROP_STATUS`) is no reading either while the
    user has not accepted that drop: it counts another option than those words ask
    for. One whose drops the user accepted this turn (`submission.service.stated_drop_held`)
    is a reading like any other definite search.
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

    `MethodChoiceNeeded`'s shape (`harness.graph.execute`'s `_refusal_shape`) names the
    refusing step and its op (`tool`). The verb the step computes is read from `verbs`,
    by step id (`compiler.arguments.step_verbs`), so a `share_of` dividing its sides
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

    Only `MethodChoiceNeeded`'s shape (`harness.graph.execute`'s `_refusal_shape`)
    carries a tool's `code` at its top level.
    """
    return {
        _UNSUPPORTED_BY_RUN_TIME_CODE[code]
        for stop in _stops(refusal)
        if isinstance(code := stop.get("code"), str)
        and code in _UNSUPPORTED_BY_RUN_TIME_CODE
        and not _share_units_refused(stop, verbs=verbs)
    }


def _record_refusal(state: SessionState, refusal: dict[str, Any] | None, *, resumed: bool) -> None:
    """Hold each spec_id `refusal` names (`_refused_specs`) as refused now, with its code.

    One refused before is held from now, so a search earlier than this
    refusal lifts it no longer. A spec_id the refusal names more than once
    takes a code outside `executor.classify.RECOVERABLE_SPEC_CODES` when any
    of its codes is, so no search lifts it. A `resumed` entry answers
    the refusal it recorded when it began, and keeps the time held for each
    spec_id. Nothing is written when `refusal` names no spec_id.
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
    then each of its `also_stopped` siblings' (`harness.graph.execute`'s `_replan_refusal`),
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


__all__ = [
    "PlannerAdapter",
    "PlannerAdapterError",
    "PlannerEntry",
    "RunEnd",
    "open_entry",
    "pick_change",
]
