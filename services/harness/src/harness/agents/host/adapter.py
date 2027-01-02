"""The graph's planner adapter and the entry of the planner it hosts in the
`planner` node (`harness.graph.nodes.planning`).

`PlannerAdapter.__call__` is one entry into the planner: one run of
`harness.agents.planner.run.run_minimal_planner`, in the node's own task, with the
turn's state as the run's state, the effects around it every entry has, and the
translation of how the run ended into `harness.graph.interfaces.PlannerModel`'s
contract. `PlannerAdapter.revise` amends a plan by the user's switch on the card and
translates it, calling no model. This module builds no `Plan` itself. An entry that
ends without a plan ready ends on a refusal whose sentence comes from
`harness.cards.plan_card.sentence_tables`.

What a run drafts, by the entry:

- a first draft drafts the question the orchestrator handed over;
- an amendment drafts the whole program again from the plan on the card, as a draft
  (`harness.agents.planner.draft.project.project`) or as the card's steps in words,
  with the user's change;
- a repair (`execute`'s replan) drafts it again with the run-time refusal as the
  problem to fix, the specs the executor refused held out of the pins and the
  declines the refusal earned recorded (`_earned_by_refusal`);
- a pick of a decision on the card is applied by the server, with no model call. A
  plan the planner compiled keeps its program beside it
  (`harness.agents.planner.draft.program.store_program`): the pick edits that program
  by its slot's site and lowers it again
  (`harness.agents.planner.draft.program.edited`), and the revision states what the
  edit changes (`PlannerAdapter.revise`); the edited program is stored against the
  revised plan. A plan with no stored program, written through `propose_plan`, is
  revised where the decision fixes one field a draft carries as a pick, or a part's
  prices (`harness.agents.host.switch_outcome.picked_revision`). A pick the server
  cannot apply, and any refusal that revision meets, ends the entry, shown under the
  row the user switched, in the plan's words (`PlannerAdapter._revision_refused`),
  save a part's prices that admission refused short of a final refusal or the server
  cannot state. Those draft the program again with the pick stated as the change
  (`pick_change`), which is the server's sentence and no amendment of the user's
  words, and admission holds each draft to the prices picked
  (`harness.agents.planner.submit.chain._picked_decision`, `harness.pipeline.prices`),
  which lowering writes on the read
  (`harness.agents.planner.draft.model.user_units`, over admission's
  `harness.agents.planner.submit.held.held_units`). A switch of a part's prices is
  noted among the session's steps as the entry opens
  (`harness.agents.host.switch_outcome.note_switch`), whoever applies it;
- the user's picks on the card travel into each redraft on the steps of the stored
  program they belong to (`harness.agents.planner.draft.model.Step.picked`), or of a
  plan with none as `harness.agents.planner.draft.project.project` states it, carried
  by step id (`harness.agents.planner.carried.carried_picks`), where only the user's
  words on an amendment change or remove one. A plan with no stored program holding
  the user's picks that projects to no program refuses the entry, as final
  (`ProblemCode.USER_PICK_NOT_HELD`, `picks_not_held`): a redraft from the card's
  words would lose them. That refusal, and that of a pick the server cannot apply,
  comes before the entry writes anything (`PlannerAdapter._prepare`), which also
  makes the server's revision for a pick;
- the resume of an ask notes the user's answer as the session's answer to it and runs
  again, the question and the answer in the brief, the pick's change kept on a pick's
  replan. A turn paused on an ask recorded as a `PLANNER_ASK` call and no session step
  is resumed the same way: its pending ask is noted as the session's ask first
  (`note_held_ask`). A pick of the served reading on the question about a stated
  choice Search left out accepts the drops it named for the turn
  (`harness.pipeline.translation.stated_drop.accept_stated_drops`).

Each model response of the run, and the answers of its calls, go to the turn's
transcript as records and to the node's events
(`harness.agents.planner.pydantic_run.PlannerResponse`, `PlannerAnswers`), so Studio
shows status lines for them (`harness.studio.translate`). The run's spans carry the
messages where `content_on_spans` says so. The run's model calls go through
`harness.agents.models.gemini_wire.GeminiStream`
(`harness.agents.models.gemini_model.gemini_model`), so each is kept to the turn's
budget, sent in the one request form Gemini's implicit cache matches on
(`harness.agents.models.gemini_wire.in_canonical_form`) and logged under the
planner's role (`role="minimal_planner"`) and agent name
(`harness.agents.planner.run.MINIMAL_AGENT_NAME`). A stream google-genai resumed over
output no continuation token covers fails the entry with `StreamResumedError`.

The run's endings answer the graph's contract: a compiled plan, the ask it paused on,
a new question handed back (`QUESTION_FIXED` with `new_question_in`), or a refusal
(`ended`). Each refusal of the run's own (`no_call`, `generations_spent`,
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
`harness.plan.state.held_plan.save_plan`/`load_plan` read and write a second, namespaced
key (`harness.plan.state.plan_slots.PLAN_STATE_KEY`, `"planner:plan"`) in that same
`ctx.state` for the planner's own drafting state, so one store holds both keys. The
turn loop writes the state with the turn's cursor at the node's boundary, a pause on
the planner's ask included.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Collection, Mapping, Sequence
from functools import cached_property
from typing import Any, cast

from common.telemetry.tracing import current_trace_id
from google.genai import Client

from harness.agents.host import switch_outcome
from harness.agents.host.answers import (
    PAUSED_KEEP_SLOT,
    PlannerEntry,
    Prepared,
    RevisionSession,
    RevisionStage,
    RunEnd,
    content_on_spans,
    emitter,
    ended,
    forget_ask,
    note_held_ask,
    open_entry,
    pick_change,
    picks_not_held,
    record_refusal,
    refusal_problem,
    reply,
    revision_words,
    said,
    skill_descriptions,
    store_searched_pin_readings,
    unanswered,
)
from harness.agents.host.events import GraphEvent
from harness.agents.host.surface import build_studio_surface
from harness.agents.host.switch_outcome import (
    Applied,
    Redraft,
    Refused,
    note_switch,
    priced,
    switch_context,
    user_picks,
)
from harness.agents.models.gemini_wire import StreamResumedError
from harness.agents.models.settings import AgentSettings
from harness.agents.models.surface import resolved_model_name
from harness.agents.planner.call import PLAN_READ_SLOT, Step
from harness.agents.planner.draft.left_asks import EntryAsks
from harness.agents.planner.draft.model import Draft, note_name_referral, note_step, session_steps
from harness.agents.planner.draft.program import store_program
from harness.agents.planner.entry_ends import (
    PlannerAdapterError,
    closing_refusal,
    not_ready,
    referral_of,
)
from harness.agents.planner.offer import (
    GO_ON,
    OFFER_SLOT,
    STALE_NOTE,
    CompiledPart,
    Offer,
    Offered,
    Referred,
    compiled_part,
    held_offer,
    hold,
    left_out,
    offered,
    refused_again,
    stamp,
    standing_draft,
)
from harness.agents.planner.prompt.choices import choice_question, hold_sources
from harness.agents.planner.reads.source_reads import with_source_reads
from harness.agents.planner.run import (
    DraftCall,
    MinimalRun,
    refuse_vertex_ai,
    run_minimal_planner,
)
from harness.agents.planner.session import SessionCall
from harness.agents.planner.submit.chain import PROPOSE_PLAN as PROPOSE_PLAN_PROPOSER
from harness.agents.planner.submit.chain import Proposal, submit
from harness.agents.planner.tools import (
    PROPOSE_PLAN,
    declare_ready,
    hold_ask,
    load_pending_ask,
    propose_and_translate,
)
from harness.agents.planner.translate.tool import Translate, build_translate
from harness.cards.plan_card import display as plan_display
from harness.cards.plan_card.sentence_tables import (
    PlanWords,
    StopCode,
    declined_because,
    refusal_reason,
    refusal_sentence,
    search_timed_out,
)
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.stated_scope import StatedScopeReader, read_stated_scope
from harness.pipeline.surface.tool_surface import ToolSurface
from harness.pipeline.translation.discovery.deadline import CutCalls, current_cut_calls
from harness.pipeline.translation.discovery.resolution import resolving_once
from harness.pipeline.translation.stated_drop import accept_stated_drops
from harness.plan.checks.references import AnswerMode
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import DecisionPick, Plan
from harness.plan.model.requirements import Unit
from harness.plan.state.held_plan import load_plan, save_plan
from harness.plan.state.plan_slots import (
    EDITED_PRICES_SLOT,
    PICKS_WARNED_ONE_TOTAL_SLOT,
    PLAN_ROUNDS_SLOT,
    clear_plan,
    current_discovery_time_left,
)
from harness.plan.state.slot import SessionState
from harness.settings import Settings
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.node import NodeCtx
from harness.turn.price_gate import plan_prices
from harness.turn.slots.keys import ORCHESTRATOR_LEFT_ASKS_SLOT

logger = logging.getLogger(__name__)


def _planned(
    state: dict[str, Any], part: CompiledPart, draft: Draft, asks: Sequence[int]
) -> RunEnd:
    """The end of an entry on the plan of `part`, the share of `draft` that answers `asks`,
    which `state` takes on. An ask left out before that a step of it answers is left out no
    longer."""
    entry = EntryAsks.of(state)
    clear_plan(state)
    state.update(part.state)
    entry.leave(state, entry.answered(draft, asks))
    return RunEnd(plan=part.plan, summary=part.summary)


class PlannerAdapter:
    """`harness.graph.interfaces.PlannerModel`, implemented by the planner in
    `harness.agents.planner` and the translation it runs (the module docstring).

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
      waiting (`forget_ask`);
    - shared, unless resuming (`open_entry`): the round count is reset, the entry is
      marked as opened by the user's amendment or not, the pick admission holds the
      plan to, the user's switch on the card, is saved, or cleared
      (`harness.agents.planner.submit.chain._picked_decision`), the unsupported answers are cleared
      and those the refusal earned recorded, and the compile failures cleared;
    - shared, on a first draft or restart (`PlannerEntry.first_draft`): the plan on
      record and the refused specs are cleared, and the `NO_OPERATION_COVERS` decline
      is permitted;
    - shared: the request's wall-clock bound is what a discovery call may take
      (`current_discovery_time_left`), a call that bound cuts is kept in the entry's
      `CutCalls` (`current_cut_calls`) and cancelled on the way out, and a
      `resolve_definition` call this turn made is served its answer
      (`resolving_once`);
    - shared: the run-time refusal is recorded (`record_refusal`);
    - shared: the datasets Search settled on for unpinned inputs are stored as
      readings however the entry ends (`store_searched_pin_readings`);
    - shared: an entry that raises leaves no ask, and a stream resumed over output no
      continuation token covers is logged with the turn and its trace;
    - shared: the run's end is answered (`_entry_answer`): an ask pending with no plan
      or refusal pauses the entry; neither ends on the closed bound of the turn's
      budget, else the run's `not_ready`; a pick's refusal goes through
      `_revision_refused` with the plan's words, any other through `_refused`; a plan
      not awaiting approval raises `PlannerAdapterError`;
    - the planner's own: a first draft that ends refused with some asks sound asks the
      user whether to go on with those (`_offering`), and the resume by their answer
      compiles the part offered with no model call, ends on the refusal, or drafts again
      where the offer no longer stands (`_offer_answered`);
    - the planner's own: a pin source for every reading on record
      (`PIN_SOURCES_SLOT`), the transcript records and events of its responses and
      answers, its usage logs, the spans of its run naming the conversation
      (`gen_ai.conversation.id`), a tool's failure as `StopCode.PLANNER_TOOL_FAILED`,
      and a stream resumed over output raised as `StreamResumedError`; the keep
      question's slot cleared on a resume (`PAUSED_KEEP_STATE_KEY`).
    """

    def __init__(
        self,
        *,
        settings: Settings,
        agent_settings: AgentSettings,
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
        # (`harness.agents.planner.run.refuse_vertex_ai`). The planner's model sets
        # its retries on each request (`harness.agents.models.gemini_wire`).
        #
        # `stated_scope` is Search's reader of the provider scope the user's
        # words state, which a proposal and `revise` read before admission
        # (`harness.pipeline.stated_scope.read_stated_scope`); `None` reads none.
        self._client = client
        self._stated_scope = stated_scope
        self._records = records
        self._thinking_level = agent_settings.planner_thinking_level
        model_name = agent_settings.planner_model_name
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
        then this turn's, as `harness.tools` stores them. `answer` is the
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
        forget_ask(state)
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
                record_refusal(state, refusal, resumed=entry.resuming)
                ran = await self._run_planner(ctx, entry, prepared)
                return self._entry_answer(entry, ran, state=state, budget=budget)
            except BaseException as exc:
                # An entry that raises asks nothing: the turn ends on the failure.
                forget_ask(state)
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

    def _prepare(self, ctx: NodeCtx[GraphEvent], entry: PlannerEntry) -> Prepared | RunEnd:
        """The program `entry` redrafts from and, for a pick on its card, how the server
        meets it (`harness.agents.host.switch_outcome.switch_outcome`), read before the entry
        writes anything (`Prepared`); or the refusal of an entry nothing serves
        without losing the user's picks (`ProblemCode.USER_PICK_NOT_HELD`), which ends
        it with the state as it found it (`_prepared_refusal`).

        A plan the planner compiled has its program stored beside it
        (`harness.agents.planner.draft.program.load_program`). A plan with no stored
        program is read as `propose_plan` wrote it
        (`harness.agents.host.switch_outcome.program_of`), and logged. Such a plan holding the
        user's picks that projects to no program refuses every entry but a pick the
        server applies. The card offers only a pick that comes out `Applied` or
        `Redraft`, and the approval node sends no other, so a `Refused` pick here is
        logged as an error."""
        prior = None if entry.restart else entry.seeded
        if prior is None:
            return Prepared()
        pick = entry.pick if not entry.resuming else None
        context = switch_context(ctx.state, prior)
        program = context.program
        if program is None:
            logger.info(
                "plan %s holds no stored program; the entry reads it as the plan states it",
                prior.version,
            )
            program = switch_outcome.program(prior, ctx.state)
            unheld = user_picks(prior) if program is None else []
            if pick is None and unheld:
                return picks_not_held(prior, unheld)
        outcome = switch_outcome.switch_outcome(context, pick) if pick is not None else None
        if isinstance(outcome, Refused):
            assert pick is not None
            logger.error(
                "plan %s: the card sent a switch of %s the server refuses: %s",
                prior.version,
                pick.slot,
                outcome.why,
            )
            return picks_not_held(prior, [pick.slot])
        return Prepared(program, outcome)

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
        (`harness.graph.nodes.planning`); no call after the ask runs, so no plan or
        refusal comes beside it (`ended`). A run that ends with none of the three
        ends on the bound of the turn's budget that closed
        (`harness.turn.budget.TurnBudget.closed`), else on its own `not_ready`. A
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
                    words=revision_words(load_plan(state), entry.seeded, state=state)
                    if entry.seeded is not None
                    else PlanWords(),
                )
            return self._refused(refused, ran.asks, note=ran.note, final=ran.final)
        plan = ran.plan
        assert plan is not None and ran.summary is not None
        if plan.status is not PlanStatus.PENDING_APPROVAL:
            # `declare_ready` enforces this
            # (`harness.agents.planner.tools._execution_blocked`), as the minimal
            # planner's compile does; repeated here so a gap reaches the graph as a
            # loud `PlannerAdapterError`, not a plan shown as approvable.
            raise PlannerAdapterError(
                f"a plan that is {plan.status.value} was declared ready, not "
                "pending_approval; refusing to report it ready"
            )
        noted = {"note": ran.note} if ran.note else {}
        return {"plan": plan.model_dump(mode="json"), "summary": ran.summary, **noted}

    async def _run_planner(
        self, ctx: NodeCtx[GraphEvent], entry: PlannerEntry, prepared: Prepared
    ) -> RunEnd:
        """The planner's run of `entry` (the module docstring) from the program
        `_prepare` read; the entry's effects around it are `__call__`'s. The brief
        reads the question, asks and readings off the turn's state
        (`harness.agents.planner.prompt.brief`), and shows neither digest."""
        state = cast(SessionState, ctx.state)
        prior = None if entry.restart else entry.seeded
        if entry.pick is not None and priced(entry.pick):
            # Admission reads the user's prices off the switch of their row
            # (`harness.agents.planner.call.prices_answers`), whether the server or the planner
            # applies it, and a later entry of the turn reads it too.
            note_switch(ctx.state, entry.pick, resuming=entry.resuming)
        if entry.resuming and PICKS_WARNED_ONE_TOTAL_SLOT.read(ctx.state):
            # The resumed run's model reads only the brief, never the one-total problems
            # the earlier run answered, so each is said again; a left-out step's warning
            # carries.
            PICKS_WARNED_ONE_TOTAL_SLOT.write(ctx.state, [])
        amendment = entry.amendment
        if amendment and not entry.resuming:
            # The user's change typed on the card is their speaking since the plan on
            # record (`harness.agents.planner.call.user_spoke_since_recorded`).
            note_step(ctx.state, Step(kind="answer", body={"result": {"amendment": amendment}}))
        if entry.pick is not None:
            card = entry.seeded
            assert card is not None, "a pick replans the plan on the card"
            stated = switch_outcome.statement_of(card, state)
            if not entry.resuming and (
                served := await self._picked(ctx, card, entry.pick, prepared)
            ):
                return RunEnd(served=served)
            amendment = pick_change(stated, entry.pick)
        answered: tuple[str, str] | None = None
        planner_reply: Mapping[str, Any] | None = None
        held = held_offer(state, entry.asked.call_id) if entry.asked is not None else None
        if held is not None and entry.answer is not None:
            settled = await self._offer_answered(state, held, reply(entry.answer))
            if settled is not None:
                return settled
        elif entry.asked is not None and entry.answer is not None:
            # A turn paused on an earlier planner's ask may hold its keep question
            # beside it; the planner drafts again from the user's reply, which the
            # brief carries, and the question is dropped.
            if PAUSED_KEEP_SLOT.read(state) is not None:
                PAUSED_KEEP_SLOT.write(state, None)
            note_held_ask(ctx.state, entry.asked)
            planner_reply = reply(entry.answer)
            # A pick of the served reading the question about a stated choice Search
            # left out offered accepts the drops it named, for this turn.
            accept_stated_drops(state, entry.asked.call_id, planner_reply)
            answered = (
                str(entry.asked.args.get("message") or ""),
                said(ctx.state, entry.asked, planner_reply),
            )
        run = await run_minimal_planner(
            ctx.state,
            client=self._genai_client,
            model=self._model_name,
            thinking_level=self._thinking_level,
            tools=self._surface,
            translate=self._translate,
            skill_descriptions=skill_descriptions(state),
            stated_scope=self._stated_scope,
            prior_plan=prior,
            prior_program=prepared.program,
            change=amendment or None,
            answered=answered,
            reply=planner_reply,
            problems=[refusal_problem(entry.refusal)] if entry.refusal is not None else (),
            records=self._records,
            emit=emitter(ctx),
            content_on_spans=content_on_spans(),
            conversation_id=ctx.key.conversation_id,
        )
        end = ended(run)
        if entry.amendment is None and entry.refusal is None and entry.pick is None:
            end = await self._offering(state, run, end)
        if held is None:
            return end
        if (asking := load_pending_ask(state)) is not None:
            message = f"{STALE_NOTE} {asking.args['message']}"
            hold_ask(state, asking.call_id, {**asking.args, "message": message})
        return end._replace(note=STALE_NOTE)

    async def _compile(self, state: dict[str, Any], arguments: dict[str, Any]) -> Mapping[str, Any]:
        """`arguments` admitted, translated and compiled on `state`, as a `plan` call's are."""
        return await propose_and_translate(
            DraftCall(state),
            lambda: None,
            arguments=arguments,
            translate=self._translate,
            surface=self._surface,
            stated_scope=self._stated_scope,
        )

    async def _offering(self, state: SessionState, run: MinimalRun, end: RunEnd) -> RunEnd:
        """`end`, how the first draft `run` ended, or, where it planned nothing and one of
        its drafts holds a part that compiles: that part's plan, where it answers every ask,
        else a question pending in `state`, whether to go on with it
        (`harness.agents.planner.offer`), or first a choice in it only they settle
        (`harness.agents.planner.prompt.choices`). The turn puts no further question once the user
        has answered an offer, and an entry with no time left tries no part. A fault here leaves
        the entry on its own refusal."""
        budget = current_turn_budget.get()
        spent = budget is not None and (budget.closed or budget.spent_bound()) is not None
        if run.sound_part is None or spent:
            return end
        turn = cast(dict[str, Any], state)
        try:
            found, outcomes = await offered(turn, run.sound_part, run.ask_outcomes, self._compile)
            end = end._replace(asks=refused_again(end.asks, [o for o in outcomes if not o.sound]))
            if isinstance(found, Offered) and len(found.asks) == len(outcomes):
                return _planned(turn, found.part, found.draft, found.asks)
            if found is None or (OFFER_SLOT.read(state) or {}).get("answered"):
                return end
            if isinstance(found, Referred):
                note_name_referral(turn, found.translation)
                hold_sources(turn, found.choice, found.blocks)
                hold_ask(state, f"choice_{uuid.uuid4().hex}", choice_question(found.choice))
                return RunEnd()
            offer = Offer(
                draft=found.draft,
                asks=found.asks,
                left=left_out(turn, outcomes, found.asks),
                stamp=stamp(turn, found.draft, found.asks),
                refused=end.refused or end.not_ready or not_ready(None),
                said=tuple(end.asks),
            )
        except Exception:
            logger.exception("the sound part of a refused draft could not be offered")
            return end
        hold_ask(state, *hold(turn, offer))
        return RunEnd()

    async def _offer_answered(
        self, state: SessionState, held: Mapping[str, Any], answer: Mapping[str, Any]
    ) -> RunEnd | None:
        """How the entry ends on the user's `answer` to the offer `held`: the plan of the part
        offered, where they take it and it compiles; the refusal it met, where it does not;
        the refusal the entry had met, on any other answer, which ends the turn's planning, so
        no later plan holds the part they declined. `None` where they take an offer
        that no longer stands (`harness.agents.planner.offer.standing_draft`), which is dropped
        for the planner to draft again."""
        turn = cast(dict[str, Any], state)
        kept = held["kept"]
        if answer.get("kind") != "option" or answer.get("spec_id") != GO_ON:
            OFFER_SLOT.write(state, {**held, "answered": True})
            note = f"Asked whether to go on with {kept} only, the user did not agree."
            return RunEnd(refused=dict(held["refused"]), asks=held["said"], note=note, final=True)
        draft = standing_draft(turn, held)
        if draft is None:
            logger.info("the offer the user took no longer stands; the planner drafts again")
            OFFER_SLOT.write(state, None)
            return None
        OFFER_SLOT.write(state, {**held, "answered": True})
        tried = await compiled_part(turn, draft, held["asks"], self._compile)
        if isinstance(tried, CompiledPart):
            planned = _planned(turn, tried, draft, held["asks"])
            earlier = ORCHESTRATOR_LEFT_ASKS_SLOT.read(state)
            ORCHESTRATOR_LEFT_ASKS_SLOT.write(state, [*earlier, *held["left"]])
            return planned
        logger.warning("the part the user agreed to did not compile: %.500s", tried.answer)
        referral = referral_of(cast(dict[str, Any] | None, tried.answer.get("translation")))
        return RunEnd(
            refused=dict(tried.answer)
            if referral is None
            else closing_refusal(referral) or unanswered(referral) or not_ready(referral),
            asks=refused_again(held["said"], tried.failed),
            note=f"The user agreed to go on with {kept} only, which could not be planned either.",
        )

    async def _picked(
        self, ctx: NodeCtx[GraphEvent], card: Plan, pick: DecisionPick, prepared: Prepared
    ) -> dict[str, Any] | None:
        """The plan on the `card` with `pick` applied by the server through `revise`,
        as `_prepare` found it applies (`harness.agents.host.switch_outcome.Applied`), or the
        refusal that revision met, which the card shows under the row the user
        switched; `None` where the planner drafts it (`Redraft`).

        The edited program, where the plan has one, is stored against the revised
        plan. Any refusal the revision meets ends the entry, and no model redrafts it,
        save admission's refusal short of final of a revision that may go to a redraft
        (`Applied.may_redraft`, a part's prices on a plan whose redraft keeps the
        user's picks): the planner drafts it, and the state the revision wrote is put
        back as the switch node puts back a failed switch
        (`harness.agents.host.switch_outcome.restore`). Every `Applied` refused is logged with its
        stage."""
        outcome = prepared.outcome
        if isinstance(outcome, Redraft):
            return None
        assert isinstance(outcome, Applied)
        before = switch_outcome.restorable_state(ctx)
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
        switch_outcome.restore(ctx, before)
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

        `harness.graph.interfaces.PlannerModel.revise`'s contract. The proposal runs
        the chain `propose_plan` runs (`harness.agents.planner.submit.chain.submit`),
        reading each first year it needs and compiling each input a calculation needs
        on another basis or provider scope
        (`harness.agents.planner.reads.source_reads.with_source_reads`), then the
        translation, and
        the plan is ready when `declare_ready` says so.
        A dataset requirement re-pinned to another spec_id cites the
        decisions that pin states and drops those of the one it left, which
        go with it. The proposal opens its own round count, as a planner
        entry does. `inherits` maps each new spec_id to the one it
        replaces, `picked` holds those the user picked by the switch, and
        `units` the unit a switch of a unit row picked, by the row's slot
        (`RevisionSession`). `decisions` are decisions the amendment replaces,
        keyed by slot, as a proposal states them (`harness.plan.model.decisions.DecisionDraft`):
        a planner decision the user switched on the card (`_picked`). A card
        switch the server applies to the planner's stored program may also take
        requirements and decisions out (`removed_evidence_requirements`,
        `removed_decisions`), answer asks otherwise (`answered`) and move the plan's
        answer mode (`answer_mode`, `None` keeping it); one applied by such a
        removal holds no pick (`hold_pick`, `RevisionSession`).

        Returns `{"plan", "summary"}` once the revised plan awaits approval,
        or `{"refused": ...}` as `__call__` refuses, with `reason` and the
        `RevisionStage` that refused it beside (`_revision_refused`), the revision recording
        a version or not; the caller restores what it keeps. A translation
        that refers the plan back refuses as an entry ending on that
        referral does: on its closing refusal
        (`harness.agents.planner.entry_ends.closing_refusal`), on the service that
        did not answer for a transient one, which no later round proposes again
        (`unanswered`), or as `StopCode.PLAN_NOT_READY` with the referral's reason
        (`harness.agents.planner.entry_ends.not_ready`), since no model is there to
        settle it.

        A plan the revision records is marked read at the draft session's step
        count (`harness.agents.planner.call.PLAN_READ_STATE_KEY`), the clock the draft
        session's steps are numbered on
        (`harness.agents.planner.draft.model.session_steps`), so an answer noted
        after it is fresh and one before it is not.

        Every caller runs it inside
        `harness.pipeline.translation.discovery.resolution.resolving_once` over the
        turn's state, the switch node (`harness.graph.nodes.switch`) and a pick's
        entry (`__call__`), so a `resolve_definition` call this turn already made is
        served its answer.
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
            PLAN_READ_SLOT.write(ctx.state, len(session_steps(ctx.state)))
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
        EDITED_PRICES_SLOT.write(state, plan_prices(state, prior))
        PLAN_ROUNDS_SLOT.write(state, 0)
        call = SessionCall(ctx.transcript.records, state, None)
        view = RevisionSession(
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
                closing_refusal(referral) or unanswered(referral) or not_ready(referral),
                words=revision_words(load_plan(state), prior, state=state),
                stage="translation",
            )
        # No run to end: the revision calls no model.
        answer = declare_ready({**recorded, "translation": translation}, call)
        plan = load_plan(state)
        if "summary" not in answer or plan is None:
            blocked = answer.get("submission") or answer.get("translation")
            return self._revision_refused(
                cast(dict[str, Any], blocked if isinstance(blocked, dict) else answer),
                words=revision_words(plan, prior, state=state),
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
    # twice, a question whose every ask is declined (save on a search that ran out
    # of time, `search_timed_out`), a data service that is not answering, or a
    # request that spent a bound of its budget.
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
    def _refused(
        refused: dict[str, Any],
        asks: Sequence[Mapping[str, Any]] = (),
        *,
        note: str = "",
        final: bool = False,
    ) -> dict[str, Any]:
        """What `__call__` answers for a refusal that ends the entry: its plain
        sentence (`harness.cards.plan_card.sentence_tables.refusal_sentence`), which the planner and
        the orchestrator read, whether another plan for the same ask could
        succeed (`final` or a code of `_FINAL_CODES` says none may), and its code. A `QUESTION_FIXED` refusal also carries,
        under `new_question_in`, which of the user's messages the call named
        as asking the new question, when it named one, and a run that
        made no plan, under `last_refusal`, the code its last draft was refused on
        (`ended`), and one that declines every ask, or that ran out of drafts on an ask whose
        calculation stays refused for its years, under `because`, the one cause its declines
        share (`declined_because`). A run that planned nothing says, under `asks_planned`, what
        each ask came to (`harness.agents.host.answers.asks_said`). `note` follows the sentence."""
        detail = refused.get("detail")
        detail = detail if isinstance(detail, Mapping) else {}
        source, last = detail.get("new_question_in"), detail.get("last_refusal")
        return {
            "refused": {
                "text": f"{refusal_sentence(refused)} {note}".rstrip(),
                "final": final
                or (
                    refused.get("code") in PlannerAdapter._FINAL_CODES
                    and not search_timed_out(detail)
                ),
                "code": refused.get("code"),
                **({"new_question_in": source} if isinstance(source, str) else {}),
                **({"last_refusal": last} if isinstance(last, str) else {}),
                **({"because": because} if (because := declined_because(detail)) else {}),
                **({"asks_planned": list(asks)} if asks else {}),
            }
        }

    @staticmethod
    def _revision_refused(
        refused: dict[str, Any], *, words: PlanWords, stage: RevisionStage | None = None
    ) -> dict[str, Any]:
        """What `revise` answers for a refusal: `_refused`'s, with why alone
        as one sentence for the user (`harness.cards.plan_card.sentence_tables.refusal_reason`),
        naming requirements by `words` (`harness.cards.plan_card.display.plan_words`),
        under `reason`, which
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
        answer["refused"]["reason"] = refusal_reason(
            refused, words=words, switched=stage == "translation"
        )
        if stage is not None:
            answer["refused"]["stage"] = stage
        return answer


__all__ = [
    "PlannerAdapter",
]
