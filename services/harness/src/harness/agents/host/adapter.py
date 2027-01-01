"""The graph's planner adapter: the entry of the planner the `planner` node hosts.

An entry drafts the whole program again, save a pick of a decision on the card, which the server
applies with no model call where it can. A redraft keeps the user's picks by step id, and only the
user's words on an amendment change or remove one. Where no redraft can keep them, the entry is
refused as final (`USER_PICK_NOT_HELD`).

`ctx.state["plan"]` is the graph's authoritative record. The planner's drafting state is a second
key, `PLAN_STATE_KEY`, in the same `ctx.state`.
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
    """`part` is the share of `draft` that answers `asks`. An ask left out before is left out no
    longer once a step of the plan answers it.
    """
    entry = EntryAsks.of(state)
    clear_plan(state)
    state.update(part.state)
    entry.leave(state, entry.answered(draft, asks))
    return RunEnd(plan=part.plan, summary=part.summary)


class PlannerAdapter:
    """`PlannerModel`, implemented by the planner in `harness.agents.planner`.

    The order of an entry matters. `_prepare` reads what the run needs and may refuse before any
    write. Then the pending ask is cleared, so every entry starts with none waiting. Entry state is
    reset unless resuming, since a resume keeps what the entry opened.

    The datasets Search settled on for unpinned inputs are stored however the entry ends. An entry
    that raises leaves no ask, and calls its time bound cut are cancelled on the way out.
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
        # `records` gets each run's record as the run starts. `client` of `None` builds one from the
        # environment on the first run. A planner on Vertex AI, by its client or its model's name,
        # is refused. `stated_scope` of `None` reads no provider scope from the user's words.
        self._client = client
        self._stated_scope = stated_scope
        self._records = records
        self._thinking_level = agent_settings.planner_thinking_level
        model_name = agent_settings.planner_model_name
        # The planner runs only the Gemini model the name resolves to, and both checks run before
        # anything is built.
        gemini_name = resolved_model_name(model_name, setting="PLANNER_MODEL_NAME")
        refuse_vertex_ai(gemini_name, client)
        self._model_name = gemini_name
        # Kept for `revise`, which records a proposal with no model call.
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
        """One entry into the planner.

        `readings` is the search readings of the conversation's earlier turns and then this turn's.
        `answer` is the user's answer to the ask an earlier run of this entry ended on, and `None`
        for an entry opened afresh, which the graph's "amend" and "replan" edges also are.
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
        # A refusal met here ends the entry with the state as it found it.
        prepared = self._prepare(ctx, entry)
        if isinstance(prepared, RunEnd):
            return self._prepared_refusal(entry, prepared)
        # The plan is reseeded every entry. A resume finds it on record already, since a run that
        # asks leaves the plan the user changed there.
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
                # Refusals accumulate across the replans after a first draft, and those no later
                # search lifted stay out of the pins. A resume passes this call's refusal again,
                # which adds nothing.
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
        """The program `entry` redrafts from and how the server meets a pick, read before the entry
        writes anything.

        A plan with no stored program is read as `propose_plan` wrote it. If it has the user's picks
        and projects to no program, every entry is refused but a pick the server applies. The card
        offers only a pick that comes out `Applied` or `Redraft`, so a `Refused` pick is logged as
        an error.
        """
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
        """The graph's answer to an entry `_prepare` refused, with no write."""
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
        """The graph's answer to `entry` from how its run ended.

        No call after an accepted ask runs, so no plan or refusal comes beside it. A run that ends
        with no plan, ask or refusal ends on the bound of the turn's budget that closed, else on its
        `not_ready`.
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
            # `declare_ready` enforces this. It is repeated here so that a gap is a loud
            # `PlannerAdapterError`, not a plan shown as approvable.
            raise PlannerAdapterError(
                f"a plan that is {plan.status.value} was declared ready, not "
                "pending_approval; refusing to report it ready"
            )
        noted = {"note": ran.note} if ran.note else {}
        return {"plan": plan.model_dump(mode="json"), "summary": ran.summary, **noted}

    async def _run_planner(
        self, ctx: NodeCtx[GraphEvent], entry: PlannerEntry, prepared: Prepared
    ) -> RunEnd:
        """The brief shows neither digest, and reads the question, asks and readings off the turn's
        state.
        """
        state = cast(SessionState, ctx.state)
        prior = None if entry.restart else entry.seeded
        if entry.pick is not None and priced(entry.pick):
            # Admission reads the user's prices off the switch of their row, whether the server or
            # the planner applies it, and a later entry of the turn reads it too.
            note_switch(ctx.state, entry.pick, resuming=entry.resuming)
        if entry.resuming and PICKS_WARNED_ONE_TOTAL_SLOT.read(ctx.state):
            # The resumed run's model reads only the brief, never the one-total problems the earlier
            # run answered, so each is said again. A left-out step's warning is kept.
            PICKS_WARNED_ONE_TOTAL_SLOT.write(ctx.state, [])
        amendment = entry.amendment
        if amendment and not entry.resuming:
            # The user's change typed on the card counts as their speaking since the plan on record.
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
            # A turn paused on an earlier planner's ask may have its keep question beside it. The
            # planner drafts again from the user's reply, and the question is dropped.
            if PAUSED_KEEP_SLOT.read(state) is not None:
                PAUSED_KEEP_SLOT.write(state, None)
            note_held_ask(ctx.state, entry.asked)
            planner_reply = reply(entry.answer)
            # On the question about a stated choice Search left out, a pick of the served reading
            # accepts the drops it named, for this turn.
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
        """Admitted, translated and compiled as a `plan` call's arguments are."""
        return await propose_and_translate(
            DraftCall(state),
            lambda: None,
            arguments=arguments,
            translate=self._translate,
            surface=self._surface,
            stated_scope=self._stated_scope,
        )

    async def _offering(self, state: SessionState, run: MinimalRun, end: RunEnd) -> RunEnd:
        """`end`, or what a part of a refused first draft that compiles offers instead: its plan
        where it answers every ask, else a pending question whether to go on with it, or first a
        choice in it only the user settles.

        The turn puts no further question once the user has answered an offer, and an entry with no
        time left tries no part. A fault here leaves the entry on its refusal.
        """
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
        """How the entry ends on the user's `answer` to the offer `held`.

        Any answer but taking the offer ends the turn's planning on the refusal the entry had met,
        so no later plan has the part they declined. `None` where they take an offer that no longer
        stands, which is dropped for the planner to draft again.
        """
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
        """The plan on the `card` with `pick` applied through `revise`, or the refusal that revision
        met. `None` where the planner drafts it.

        No model redrafts a refused revision, save one with `Applied.may_redraft` that admission
        refused short of final. The state the revision wrote is then put back.
        """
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
            # Recorded so that a later entry of the turn reads whether the user spoke since.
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

        A requirement re-pinned to another spec_id drops the decisions of the one it left.
        `inherits` maps each new spec_id to the one it replaces, `picked` has those the user picked,
        and `units` the unit picked for each row's slot. `answer_mode` of `None` keeps the plan's.

        Returns `{"plan", "summary"}`, or `{"refused": ...}` with `reason` and the `RevisionStage`.
        A refused revision may have recorded a version, so the caller restores what it keeps. Call
        it inside `resolving_once` over the turn's state, so a `resolve_definition` call this turn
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
        return self._client if self._client is not None else Client()

    # Refusal codes after which no other plan for the same ask can succeed in this turn. A question
    # whose every ask is declined is one, save on a search that ran out of time.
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
            # A fresh draft has none of the user's picks either.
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
        """What `__call__` answers for a refusal that ends the entry.

        `final`, or a code of `_FINAL_CODES`, says that no other plan for the same ask could
        succeed. `note` follows the sentence.
        """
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
        """`_refused`'s answer, with why alone as one sentence under `reason`, which a switch that
        did not apply shows under its choice.

        Logs the refusal's code and detail as they came, before `reason` rewrites them for the user.
        """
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
