"""The `PlannerModel` Studio's `planner` node runs: the minimal planner (`planner.minimal`).

`MinimalPlannerAdapter` answers each planner entry of the graph
(`harness.graph.planning`) by one run of `planner.minimal.agent.run_minimal_planner`,
in the node's own task, with the turn's state as the run's state:

- a first draft drafts the question the orchestrator handed over;
- an amendment drafts the whole program again from the plan on the card, as a draft
  (`planner.draft.project`) or as the card's steps in words, with the user's change;
- a repair (`execute`'s replan) drafts it again with the run-time refusal as the
  problem to fix, the specs the executor refused held out of the pins and the
  declines the refusal earned recorded (`planner_adapter._earned_by_refusal`);
- a pick of a decision on the card is applied by the server, with no model call. A
  plan the minimal planner compiled keeps its program beside it
  (`planner.draft.store_program`): the pick edits that program by its slot's site
  and lowers it again (`planner.draft.edited`), and the revision states what the
  edit changes (`PlannerAdapter.revise`); the edited program is stored against the
  revised plan. A plan the Pydantic AI planner wrote, which stores none, is revised
  where the decision fixes one field a draft carries as a pick, or a part's prices
  (`picked_revision`). A pick the server cannot apply, and any refusal that revision
  meets, ends the entry, shown under the row the user switched, in the plan's words
  (`PlannerAdapter._revision_refused`), save a part's prices that admission refused
  short of a final refusal or the server cannot state. Those draft the program again
  with the pick stated as the change (`pick_change`), which is the server's sentence
  and no amendment of the user's words, and admission holds each draft to the prices
  picked (`submission.service._picked_decision`, `submission.prices_choice`), which
  lowering writes on the read (`planner.draft.user_units`, over admission's
  `submission.service.held_units`). A switch of a part's prices is noted among the
  session's steps as the entry opens (`note_switch`), whoever applies it;
- the user's picks on the card travel into each redraft on the steps of the stored
  program they belong to (`planner.draft.Step.picked`), or of a plan with none as
  `planner.draft.project` states it, carried by step id
  (`planner.minimal.agent.carried_picks`), where only the user's words on an
  amendment change or remove one. A plan with no stored program holding the user's
  picks that projects to no program refuses the entry, as final
  (`ProblemCode.USER_PICK_NOT_HELD`, `_picks_not_held`): a redraft from the card's
  words would lose them. That refusal, and that of a pick the server cannot apply,
  comes before the entry writes anything (`_prepare`), which also makes the server's
  revision for a pick;
- the resume of an ask notes the user's answer as the session's answer to it and runs
  again, the question and the answer in the brief, the pick's change kept on a pick's
  replan. A turn paused on an ask the Pydantic AI planner (`PlannerAdapter._run`) put is
  resumed the same way: its pending ask is noted as the session's ask first
  (`_note_held_ask`).

Each model response of the run, and the answers of its calls, go to the turn's
transcript as records and to the node's events as the Pydantic AI planner's run sends them
(`planner.pydantic_agent.PlannerResponse`, `PlannerAnswers`), so Studio shows the same
status lines for them (`harness.studio_translate`). The run is a Pydantic AI run
(`planner.pydantic_agent.run_planner`), so its spans are Pydantic AI's, carrying the
messages as the Pydantic AI planner's do (`harness.planner_adapter.content_on_spans`).

The run's model calls go through `harness.gemini_wire.GeminiStream`
(`planner.model.planner_model`), so each is kept to the turn's budget, sent against
the shared prefix cache and logged under the minimal planner's own role
(`role="minimal_planner"`) and agent name (`planner.minimal.agent.MINIMAL_AGENT_NAME`). A stream
google-genai resumed over output no continuation token covers fails the entry with
`StreamResumedError`.
The run's endings answer the graph's contract
(`harness.graph.interfaces.PlannerModel`): a compiled plan, the ask it paused on, a
new question handed back (`QUESTION_FIXED` with `new_question_in`), or a refusal. Each
refusal of the run's own (`no_call`, `generations_spent`, `plan_not_compiled`,
`declined_answered_ask`) is `StopCode.PLAN_NOT_READY` to the user, unless a bound of
the turn's budget closed, at the entry's start or by its end, whose code it then
carries; a tool that raised refuses `StopCode.PLANNER_TOOL_FAILED`, naming it; and a
draft that could not hold the user's picks (`user_pick_not_held`, on a repair or a
pick's replan) refuses as final, `ProblemCode.USER_PICK_NOT_HELD`, naming each pick in
the card's words.

`MinimalPlannerAdapter` implements `PlannerAdapter._prepare` and `_run`: the
entry's effects around the run (its opening, the context a discovery call reads, the
searched pins stored however it ends, and the answer the graph gets) are
`PlannerAdapter.__call__`'s, shared with the Pydantic AI planner.

The brief describes each skill a reading names, this turn's
(`ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY`) and those of the earlier turns' readings
(`ORCHESTRATOR_PRIOR_LEDGER_KEY`). `PlannerAdapter.revise`, the switch node's revision, is inherited unchanged.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast, override

from planner.call import PLAN_READ_STATE_KEY, Step
from planner.draft import (
    Draft,
    note_step,
    session_steps,
    store_program,
)
from planner.minimal.agent import TOOL_FAILED, MinimalRun, run_minimal_planner
from planner.minimal.refusals import problem
from planner.plan import (
    PICKS_WARNED_ONE_TOTAL_STATE_KEY,
    DecisionPick,
    Plan,
    ResolvedBy,
    SessionState,
)
from planner.pydantic_agent import PlannerAnswers, PlannerItem
from planner.session import answers_record, response_record
from planner.settings import AgentSettings
from planner.specs import PROPOSE_PLAN
from planner.tool_results import ProblemCode
from planner.tools import AcceptedAsk

from harness import plan_display, switch_outcome
from harness.graph import switch as switch_module
from harness.graph.events import GraphEvent
from harness.graph.state import (
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SKILL_DESCRIPTIONS_KEY,
    resume_answers,
    stored_mapping,
)
from harness.planner_adapter import (
    PlannerAdapter,
    PlannerEntry,
    RunEnd,
    _paused_keep,
    _refusal_text,
    content_on_spans,
)
from harness.prefix_cache import PrefixCache
from harness.sentences import StopCode
from harness.settings import Settings
from harness.switch_outcome import (
    Applied,
    Redraft,
    Refused,
    _priced,
    _user_picks,
    note_switch,
    picked_revision,
    program_of,
    switch_context,
)
from harness.turn.node import NodeCtx

logger = logging.getLogger(__name__)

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


class MinimalPlannerAdapter(PlannerAdapter):
    """`harness.graph.interfaces.PlannerModel` over the minimal planner (the module
    docstring)."""

    def __init__(
        self,
        *,
        settings: Settings,
        agent_settings: AgentSettings | None = None,
        prefix_cache: PrefixCache | None = None,
        records: list[MinimalRun] | None = None,
        **kwargs: Any,
    ) -> None:
        # `records`, when given, gets each run's record as the run starts
        # (`run_minimal_planner`), which the planner-entry eval reads.
        agent = agent_settings if agent_settings is not None else AgentSettings()
        super().__init__(
            settings=settings, agent_settings=agent, prefix_cache=prefix_cache, **kwargs
        )
        self._thinking_level = agent.planner_thinking_level
        self._records = records

    @override
    def _prepare(self, ctx: NodeCtx[GraphEvent], entry: PlannerEntry) -> PlannerEntry | RunEnd:
        """The program `entry` redrafts from and, for a pick on its card, how the server
        meets it (`harness.switch_outcome.switch_outcome`), read before the entry
        writes anything (`_Prepared`); or the refusal of an entry nothing serves
        without losing the user's picks (`ProblemCode.USER_PICK_NOT_HELD`), which ends
        it with the state as it found it.

        A plan the minimal planner compiled has its program stored beside it
        (`planner.draft.load_program`). A plan with no stored program, as the Pydantic
        AI planner left one, is read as that planner wrote it (`program_of`), and
        logged. Such a plan holding the user's picks that projects to no program
        refuses every entry but a pick the server applies. The card offers only a
        pick that comes out `Applied` or `Redraft`, and the approval node sends no
        other, so a `Refused` pick here is logged as an error."""
        prior = None if entry.restart else entry.seeded
        if prior is None:
            return replace(entry, prepared=_Prepared())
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
        return replace(entry, prepared=_Prepared(program, outcome))

    async def _run(self, ctx: NodeCtx[GraphEvent], entry: PlannerEntry) -> RunEnd:
        """The minimal planner's run of `entry` (the module docstring) from the program
        `_prepare` read; the entry's effects around it are `PlannerAdapter.__call__`'s.
        The brief reads the question, asks and readings off the turn's state
        (`planner.minimal.brief`), and shows neither digest."""
        state = cast(SessionState, ctx.state)
        prepared = entry.prepared
        assert isinstance(prepared, _Prepared), "the entry's program is read before its run"
        prior = None if entry.restart else entry.seeded
        if entry.pick is not None and _priced(entry.pick):
            # Admission reads the user's prices off the switch of their row
            # (`planner.call.prices_answers`), whether the server or the planner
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
            # record (`planner.call.user_spoke_since_recorded`).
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
            # A turn paused on the Pydantic AI planner's keep question resumes here
            # once the minimal planner serves Studio. The slot is read once and
            # cleared, as that planner reads it; the minimal planner drafts again
            # from the user's reply, which the brief carries.
            _paused_keep(state, call_id=entry.asked.call_id, answer=entry.answer)
            _note_held_ask(ctx.state, entry.asked)
            reply = _reply(entry.answer)
            answered = (str(entry.asked.args.get("message") or ""), _said(entry.asked, reply))
        run = await run_minimal_planner(
            ctx.state,
            client=self._genai_client,
            model=self._model_name,
            prefix_cache=self._prefix_cache,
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
            # (`planner.call.user_spoke_since_recorded`).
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

    @override
    async def revise(self, *, ctx: NodeCtx[GraphEvent], **kwargs: Any) -> dict[str, Any]:
        """`PlannerAdapter.revise`, with a plan it records marked read at the draft
        session's step count (`planner.call.PLAN_READ_STATE_KEY`), the clock the
        draft session's steps are numbered on (`planner.draft.session_steps`), so an
        answer noted after it is fresh and one before it is not."""
        revised = await super().revise(ctx=ctx, **kwargs)
        if "plan" in revised:
            ctx.state[PLAN_READ_STATE_KEY] = len(session_steps(ctx.state))
        return revised


@dataclass(frozen=True)
class _Prepared:
    """What the minimal planner reads of the plan an entry changes before the entry
    writes (`MinimalPlannerAdapter._prepare`): the program it redrafts from, `None`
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
    """Note `asked` as the session's ask where its steps do not hold it: an ask the
    Pydantic AI planner (`PlannerAdapter._run`) put, which records it as a `PLANNER_ASK`
    call and no session step."""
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


def _ended(run: MinimalRun) -> RunEnd:
    """How `run` ended, for the entry to answer the graph (`PlannerAdapter.__call__`):
    the compiled plan, a new question handed back (`QUESTION_FIXED` with
    `new_question_in`), a tool that raised (`StopCode.PLANNER_TOOL_FAILED`, naming
    it), a draft that could not hold the user's picks
    (`ProblemCode.USER_PICK_NOT_HELD`, as `_picks_not_held` refuses before a run), or
    neither. An ask leaves its pending ask for the entry to pause on. Each
    refusal of the run's own is no refusal here: the entry ends it on the closed bound
    of the turn's budget, else on `not_ready`, its code where it is a bound's, else
    `StopCode.PLAN_NOT_READY`."""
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
    if run.code == ProblemCode.USER_PICK_NOT_HELD:
        picks = _picks_in_words(run.plan, run.picks_not_held) if run.plan is not None else []
        return RunEnd(
            refused={"code": ProblemCode.USER_PICK_NOT_HELD.value, "detail": {"picks": picks}}
        )
    code = run.code if run.code in _BUDGET_CODES else StopCode.PLAN_NOT_READY
    logger.info("minimal planner refused: code=%s shown=%s", run.code, code)
    return RunEnd(not_ready={"code": code, "detail": {}})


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


__all__ = [
    "MinimalPlannerAdapter",
    "note_switch",
    "pick_change",
    "picked_revision",
    "program_of",
]
