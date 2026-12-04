"""The graph's planner adapter, backed by the planner agent, and the run of
the planner it hosts in the `planner` node (`harness.graph.planning`).

An adapter over the planner, a Pydantic AI agent
(`planner.pydantic_agent`), on one set of tools with translation attached to
`propose_plan`. Each entry runs the planner in the `planner` node's own task
(`PlannerAdapter._propose`), with the turn's state as the planner's state,
and translates what the run leaves there into
`harness.graph.interfaces.PlannerModel`'s contract.

The planner's own tools settle methodology and carry it to a compiled
workflow (`propose_plan`, whose `translation` is either the compiled outcome
or the `Referral` translation stopped on); a translation that compiles
declares the plan ready for the user's answer in code
(`planner.tools.declare_ready`), and ends the planner's run. This module builds no
`Plan` itself. An entry that ends without a plan ready ends on a
refusal whose sentence comes from `harness.sentences`.

`ctx.state["plan"]` is the graph's own authoritative record;
`planner.plan.save_plan`/`load_plan` read and write a second, namespaced key
(`planner.plan.PLAN_STATE_KEY`, `"planner:plan"`) in that same `ctx.state`
for the planner's own drafting state, so one store holds both keys. The turn
loop writes the state with the turn's cursor at the node's boundary, a pause
on the planner's ask included.

A run's records go to the turn's transcript as they happen
(`planner.session.response_record`, `answers_record`): each model response
before its calls run, and the answers of its calls once they all answered.
The planner's tools read the transcript through `planner.session.SessionCall`
for what the user was asked and answered, and the node emits each record's
item (`planner.pydantic_agent.PlannerResponse`, `PlannerAnswers`) for Studio.

Every call renders the full brief: the search readings, the skill pages an
earlier call for the same plan read, the canvas and conversation digests, the
plan being changed, the question, and the amendment or refusal ask that
opened the call. The run sends the model only the turn's question and that
brief. A call sees nothing an earlier call was sent or read, so an amend or
replan needs the plan it changes and the skills already read in front of it.
The entry the user's answer to a planner-side ask resumes renders the brief
again, with the question and the answer added (`_answer_text`).

`_plan_context` renders the plan being changed as a digest, and
`_READINGS_BUDGET` holds the search readings. With a realistic
nine-requirement plan, compiled, and readings at their whole budget, the plan
section is 8,438 characters where its raw JSON is 22,609, and the readings
section is 3,486. The whole brief renders 12,627 characters, and
`test_context_budget.py` holds it to a `BRIEF_CEILING` of 15,800, 25%
above that. These are character counts of the brief alone.
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cached_property
from typing import Any, Literal, NamedTuple, cast

from common.telemetry import current_trace_id
from compiler.compile import CompileIssueCode
from compiler.surface import ToolSurface
from data_mcp.skills_client import name_get_skill_in_call_lines
from executor.classify import RECOVERABLE_SPEC_CODES
from google.genai import Client, types
from planner.call import CallSession
from planner.instruction import planner_instruction
from planner.model import planner_model, refuse_vertex_ai
from planner.operations import OperationKind
from planner.plan import (
    MAX_QUESTION_CHARS,
    PICKS_WARNED_ONE_TOTAL_STATE_KEY,
    PICKS_WARNED_STATE_KEY,
    AnswerMode,
    AskBreakdown,
    PinSource,
    Plan,
    PlanStatus,
    RefusedSpec,
    SessionState,
    Unit,
    UnsupportedOperation,
    clear_plan,
    clear_unsupported,
    current_discovery_time_left,
    cut_user_text,
    held_sources,
    load_ask_breakdowns,
    load_asks,
    load_asks_across_years,
    load_plan,
    load_refused_specs,
    record_optional_decline,
    record_unsupported,
    save_amendment_entry,
    save_answered_in_words,
    save_decision_pick,
    save_pin_sources,
    save_plan,
    save_plan_rounds,
    save_refused_specs,
    standing_block,
    truncate,
    warning_codes,
    windowed_origins,
    without_stated_coverage,
    without_whole_sums,
)
from planner.pydantic_agent import (
    PlannerAnswers,
    PlannerDeps,
    PydanticPlanner,
    planner_agent,
    run_planner,
)
from planner.records import EvidenceIssueCode, Severity
from planner.session import SessionCall, answers_record, response_record
from planner.settings import AGENT_NAME, AgentSettings
from planner.skills import (
    SKILLS_READ_STATE_KEY,
    skill_page_key,
    skills_read,
)
from planner.source_reads import with_source_reads
from planner.specs import PROPOSE_PLAN, planner_specs
from planner.stated_scope import StatedScopeReader, read_stated_scope, stated_scope_record
from planner.tool_results import Outcome, ProblemCode
from planner.tool_spec import ToolSpec
from planner.tools import (
    AcceptedAsk,
    clear_pending_ask,
    declare_ready,
    load_pending_ask,
)
from planner.workflow import ElectedMeasure, SelectedSource
from submission.prices_choice import PricesAnswers
from submission.service import PROPOSE_PLAN as PROPOSE_PLAN_PROPOSER
from submission.service import (
    Proposal,
    SourceReadings,
    pinned_sources,
    refused_in_force,
    searched_pins,
    stated_scope_line,
    submit,
)
from translator.discovery import CutCalls, current_cut_calls, resolving_once
from translator.mechanical import clear_compile_failures
from translator.referral import ReferralKind
from translator.tool import Translate, build_translate, permitted_repair

from harness import gemini_wire, plan_display
from harness.agents import build_studio_surface
from harness.decision_pick import DecisionPick
from harness.gemini_wire import StreamResumedError, Usage, resumed_over_output
from harness.graph.events import GraphEvent
from harness.graph.state import (
    ORCHESTRATOR_PRIOR_LEDGER_KEY,
    ORCHESTRATOR_SEARCHES_KEY,
    ORCHESTRATOR_SPEC_WARNINGS_KEY,
    ORCHESTRATOR_SPECS_KEY,
    conversation_readings,
    resume_answers,
    store_search,
    stored_mapping,
    stored_sequence,
)
from harness.planner_run import (
    Ask,
    Directive,
    PlannerAdapterError,
    PlannerRun,
    Stop,
    closing_refusal,
    not_ready,
    referral_of,
)
from harness.prefix_cache import PrefixCache
from harness.sentences import (
    PlanWords,
    StopCode,
    refusal_reason,
    refusal_sentence,
)
from harness.settings import Settings
from harness.surface import resolved_model_name
from harness.turn.node import NodeCtx
from harness.turn_budget import TurnBudget, current_turn_budget
from harness.turn_events import PLANNER_ASK
from harness.turn_records import (
    SETTLED_STATUSES,
    CandidateReading,
    RenderedReadings,
    SearchReading,
    measure_choice_text,
    named_spec_ids,
    newest_per_spec_id,
    render_readings,
)
from harness.usage import log_usage

logger = logging.getLogger(__name__)

# Gemini requires a `thought_signature` on a generation's first `functionCall`
# part and answers a request replaying one without it with a 400. This is
# the documented placeholder that makes the API skip validation for a call
# injected outside a model turn.
SKIP_THOUGHT_SIGNATURE = b"skip_thought_signature_validator"

# The opening of the planner's brief: the search readings of the
# conversation, which name every spec_id a pin may take without a referral.
_READINGS_CONTEXT = """\
Context for this question. These are the readings of the searches this \
conversation ran, earlier turns' included, oldest first: each part's \
status and spec_id, what it resolved \
to, its window, the observations in its most recent years, its warnings \
(! marks one under which its source answers a narrower question than the \
ask) and what a fetch of it \
returned. A candidate a referral names for a requirement is an allowed \
source for that requirement -- pin it from its own discovery. Never invent \
a spec_id or a source that neither these readings nor a referral has named.

{readings}
"""

# The characters the search readings may take in the planner's brief. The
# largest recorded turn, four readings with whole resolved sentences, renders
# in 2,124 characters (`tests/fixtures/
# turn_records_recorded.json`, `kenya_sectors`), and each definite reading's
# recent-year counts add about 80 more. A turn of that size renders whole,
# and a longer one sheds sentences before it folds or drops any reading
# (`render_readings`).
_READINGS_BUDGET = 3_000
# The ledger `PlannerAdapter._message` renders when its caller passes none.
_NO_READINGS = RenderedReadings("", ())

# How many of the skill pages the planner read for this plan
# (`planner.skills.SKILLS_READ_STATE_KEY`) it read before the current entry.
# The planner node sends the model no earlier call's history, so those pages
# render in the brief (`_skills_section`); a page read in this run is in the
# run's own history already. Set on every entry and on its resume by the user's answer,
# which runs the planner again, and a first draft clears the pages themselves.
_SKILLS_BEFORE_ENTRY_STATE_KEY = "planner:skills_before_entry"
# The last translation's referral the planner's run saw before it ended on an
# ask, as `propose_plan` answered it, or None.
_ASKED_REFERRAL_STATE_KEY = "planner:asked_referral"
# A session slot holding a question whether to keep a dataset counted as published,
# which a turn may be paused on. No code writes it. A turn paused on it is answered
# from it once (`_paused_keep`), and the slot is cleared.
_PAUSED_KEEP_STATE_KEY = "planner:stated_scope_keep_question"
# The option of that question that kept the datasets as published.
_KEEP_PUBLISHED_OPTION = "keep as published"
# The opening of the brief's section for those pages.
_SKILLS_CONTEXT = """
Skills you read on an earlier call for this plan, as data-mcp answered. A \
skill loaded here is starred where the Skills named line lists it. Draft from \
this text and do not read a page shown here again.
"""

# Every later amend or replan call leaves the spec_ids in
# `REFUSED_SPECS_STATE_KEY` that no later search lifted
# (`submission.service.refused_in_force`) out of the pin sources and names
# them in its brief's avoid sentence (`_avoid_sentence`). This is why that sentence says
# a spec in `REFUSED_SPECS_STATE_KEY` was refused, when this call's refusal
# does not name it.
_REFUSED_EARLIER = "on an earlier run"

# A decision's `description` and `rationale` are prose no validator compares,
# so they are the two fields this render may shorten. Every other plan field
# is rendered in full. `chosen`, `options` and every requirement field are
# what a restated plan is checked against, and shortening any of them would
# change the plan itself, not only the text the model reads.
_PLAN_DESCRIPTION_CAP = 200
_PLAN_RATIONALE_CAP = 300

# A compiled source's `sentence` is the resolved reading in search's own
# words. Capped so a nine-source plan cannot let one verbose sentence carry
# the section.
_PLAN_SOURCE_SENTENCE_CAP = 160
# A compiled source's measure and the other ways of counting it, each with
# its spec_id (`_measure_choice_text`). An alternative past the cap is left
# out whole, since a cut spec_id pins nothing.
_PLAN_MEASURE_CHOICE_CAP = 240

# The run-time refusal codes that mean no operation computes what the refused
# step was asked to, each with the `unsupported` answer it stands for. A replan
# entry over one starts with that answer recorded (`_earned_by_refusal`), so a
# plan may decline the ask it served, as it may after `propose_plan` or its
# translation answers `unsupported`. `cross_frame_unit_unbound`: one side of a
# `compare` or `sum_of` declares no unit while the other does, so no operation
# combines the two. A source declaring a unit would also clear it, and the
# decline leaves the planner free to pin one instead. Codes whose `fix` offers
# a choice (a common unit, a facet, matching periods, a window, a denominator,
# an entity) are method choices, and a stop (`executor.classify.STOP_CODES`)
# never replans.
_UNSUPPORTED_BY_RUN_TIME_CODE: Mapping[str, UnsupportedOperation] = {
    "cross_frame_unit_unbound": UnsupportedOperation.NO_OPERATION_COVERS,
}

# The run-time refusal codes a `share_of` step answers for two sides whose
# units it does not pair. `quotient_of` divides the same two sides, so a replan
# over one carries the repair translation gives `SHARE_UNITS_DIFFER` and earns
# no decline.
_SHARE_UNIT_CODES = frozenset({"cross_frame_unit_unbound", "cross_frame_unit_mismatch"})

# The run-time refusal code a `share_of` or `compare` step answers for two
# sides that read one measure from two sources. analysis-mcp's message speaks
# of frames. The repair in plan terms is the planner's.
_FACET_MISMATCH_CODE = "cross_frame_facet_mismatch"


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
    planner's run (`PlannerAdapter._run`): the graph's arguments, the plan the entry
    changes as a `Plan` (`seeded`), and the ask an earlier run of the entry ended on,
    with the referral that run saw last, read before the entry clears them."""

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
    asked_referral: Mapping[str, Any] | None
    # What the planner's `PlannerAdapter._prepare` read for its run, such as the
    # program the entry redrafts from; `None` where it reads nothing.
    prepared: object = None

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
    the plan declared ready with its summary, the refusal the run met, or neither,
    where an ask pending in the state pauses the entry and no ask ends it on the
    closed bound of the turn's budget, else on `not_ready`. `served` is an answer in
    the graph's own shape the run made with no model call (a pick the server
    revised), returned as it is."""

    plan: Plan | None = None
    summary: str | None = None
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
    (`_earned_by_refusal`), and the compile failures with them.

    A `first_draft` clears the plan on record and its alignments (`clear_plan`), so
    no amendment of the new draft reads an input the old plan moved, the spec_ids the
    earlier plan's runs refused, and the skill pages read. It may decline an ask no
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
    for operation in _earned_by_refusal(refusal):
        record_unsupported(state, operation)
    clear_compile_failures(state)
    if first_draft:
        clear_plan(cast(dict[str, Any], state))
        save_refused_specs(state, ())
        state[SKILLS_READ_STATE_KEY] = []
        record_optional_decline(state, UnsupportedOperation.NO_OPERATION_COVERS, terminal=True)


# The stage of a revision (`PlannerAdapter.revise`) that refused it: the provider
# option the turn's words state, read before admission (`scope`); admission
# (`admission`); the translation of the plan admission recorded (`translation`); or
# the gate declaring it ready (`ready`).
RevisionStage = Literal["scope", "admission", "translation", "ready"]


class PlannerAdapter:
    """`harness.graph.interfaces.PlannerModel`, implemented by `src/planner` and
    the translation it runs.

    `__call__` is the one planner entry, for the Pydantic AI planner and the minimal one
    (`harness.minimal_planner.MinimalPlannerAdapter`). Each planner implements
    `_run`, its brief and its model run; `__call__` has every effect
    around the run. What an entry does, marked shared (in `__call__`, for both
    planners) or the Pydantic AI planner's only (in this class's `_run`, `_propose`
    and `_run_planner`):

    - each planner's own, before any write: what its run reads of the plan the entry
      changes, and a refusal that ends the entry with the state as it found it
      (`_prepare`, answered by `_prepared_refusal`);
    - shared: the plan the entry changes is saved as the plan on record, unless the
      entry resumes on the user's answer, which keeps what it drafted before asking;
    - shared: the pending ask and the referral kept with it are read, then cleared, so
      every entry starts with no ask waiting (`_forget_ask`);
    - shared, unless resuming (`open_entry`): the round count is reset, the entry is
      marked as opened by the user's amendment or not, the pick admission holds the
      plan to, the user's switch on the card, is saved, or cleared
      (`submission.service._picked_decision`), the unsupported answers are cleared
      and those the refusal earned recorded, and the compile failures cleared;
    - shared, on a first draft or restart (`PlannerEntry.first_draft`): the plan on
      record, the refused specs and the skill reads are cleared, and the
      `NO_OPERATION_COVERS` decline is permitted;
    - shared: whether the run reads the user's own-words answer is recorded
      (`save_answered_in_words`);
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
    - each planner's own: the pins its brief shows (`save_pin_sources`), the
      transcript records and events of its responses and answers, its usage logs, the
      spans of its run naming the conversation (`gen_ai.conversation.id`), a tool's
      failure as `StopCode.PLANNER_TOOL_FAILED`, and a stream resumed over output
      raised as `StreamResumedError`; the keep question's slot read and cleared on
      a resume (`_paused_keep`), which the Pydantic AI planner answers from and the
      minimal one drafts past from the user's reply;
    - the Pydantic AI planner's only: the skill pages
      read before the entry (`_SKILLS_BEFORE_ENTRY_STATE_KEY`), the referral the run
      saw last kept beside its ask (`_ASKED_REFERRAL_STATE_KEY`), and the run's
      directives: the user-decided ask, the tool-answer cap and the model turn
      answering a call a bound closed (`PlannerRun.next_request`).

    `_run`, `_propose` and `_run_planner` here are the Pydantic AI planner's run, which
    `harness.wiring.build_planner` does not build: Studio runs the minimal planner.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        agent_settings: AgentSettings | None = None,
        surface: ToolSurface | None = None,
        prefix_cache: PrefixCache | None = None,
        translate: Translate | None = None,
        specs: Sequence[ToolSpec] | None = None,
        client: Client | None = None,
        on_tool_answered: Callable[[str, dict[str, Any] | None], None] | None = None,
        stated_scope: StatedScopeReader | None = None,
    ) -> None:
        # `translate` replaces the translation `propose_plan` runs, and `specs`
        # the tools (`planner.specs.planner_specs` over the surface and that
        # translation). `client` is the google-genai client the planner's
        # model calls go through. None builds one from the environment on the
        # first run. A planner whose client uses Vertex AI, the given one or
        # the one the environment selects, or whose model's name is a Vertex
        # AI resource path, is refused (`planner.model.refuse_vertex_ai`).
        # The planner's model sets its retries on each request
        # (`harness.gemini_wire`).
        #
        # `on_tool_answered` observes each planner tool's name and the answer
        # the model reads for the call (`PlannerRun.tool_answered`).
        #
        # `stated_scope` is Search's reader of the provider scope the user's
        # words state, which `propose_plan` and `revise` read before admission
        # (`planner.stated_scope.read_stated_scope`); `None` reads none.
        self._client = client
        self._stated_scope = stated_scope
        self._on_tool_answered = on_tool_answered
        model_name = (
            agent_settings if agent_settings is not None else AgentSettings()
        ).planner_model_name
        # The planner runs only the Gemini model the name resolves to, under
        # the name the surface and the orchestrator resolve it to
        # (`harness.surface.resolved_model_name`), and both checks run before
        # anything is built.
        gemini_name = resolved_model_name(model_name, setting="PLANNER_MODEL_NAME")
        refuse_vertex_ai(gemini_name, client)
        self._model_name = gemini_name
        self._prefix_cache = prefix_cache
        # The surface and translation `propose_plan` runs, kept for `revise`,
        # which records a proposal of its own with no model call.
        self._surface = surface if surface is not None else build_studio_surface(settings=settings)
        self._translate = (
            translate if translate is not None else build_translate(surface=self._surface)
        )
        # The orchestrator states the plan's question in its brief
        # (`harness.graph.state.ORCHESTRATOR_BRIEF_KEY`) before the planner
        # ever runs, so this adapter's planner restarts no plan for another
        # question. `starts_new_plan` is refused with `QUESTION_FIXED`, handled
        # below as `BUDGET_EXHAUSTED` is. The orchestrator reads the user's
        # words and marks its asks (across years). The planner reads them only
        # in an entry the user's amendment opens, which `save_amendment_entry`
        # records below, and only there does `propose_plan` read its
        # `across_years`.
        self._specs = tuple(
            specs
            if specs is not None
            else planner_specs(
                translate=self._translate,
                surface=self._surface,
                stated_scope=stated_scope,
            )
        )
        # Built once and shared by every run, each of which names its own
        # model. Its spans carry the run's messages when the environment
        # puts message content on spans (`content_on_spans`), read here.
        self._planner = pydantic_planner(
            self._specs, instruction=planner_instruction(), include_content=content_on_spans()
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
        """One entry into the planner, for either planner: the shared effects the class
        docstring lists, around one run of `_run`.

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
            asked_referral=state.get(_ASKED_REFERRAL_STATE_KEY),
        )
        # Whatever the planner reads before the entry writes, and a refusal it meets
        # there, which ends the entry with the state as it found it.
        prepared = self._prepare(ctx, entry)
        if isinstance(prepared, RunEnd):
            return self._prepared_refusal(entry, prepared)
        entry = prepared
        # The plan the entry changes is the graph's record, reseeded every entry; a
        # resume keeps what the entry drafted before it asked. The ask is put to the
        # user once, so every entry starts with none waiting.
        if entry.seeded is not None and not entry.resuming:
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
        # Whether this run reads the user's own-words answer, which a restart may name
        # as the message asking a new question (`submission.service._restart_blocked`).
        save_answered_in_words(
            state,
            entry.asked is not None and answer is not None and _typed_reply(answer) is not None,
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
                # (`submission.service.refused_in_force`). A resume passes this
                # call's refusal again, which adds nothing.
                _record_refusal(state, refusal, resumed=entry.resuming)
                ran = await self._run(ctx, entry)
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

    def _prepare(self, ctx: NodeCtx[GraphEvent], entry: PlannerEntry) -> PlannerEntry | RunEnd:
        """What the planner reads before the entry writes anything: `entry`, with
        what it read under `PlannerEntry.prepared`, or the refusal that ends the entry
        before any write (`_prepared_refusal`). Writes nothing. The Pydantic AI
        planner reads nothing here."""
        del ctx
        return entry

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
        (`harness.graph.planning`), unless a plan declared ready beside it answers
        the entry or a refusal the run met ends it. A run that ends with neither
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
        _forget_ask(state)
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
            # `declare_ready` enforces this (`planner.tools._execution_blocked`), as the
            # minimal planner's compile does; repeated here so a gap reaches the
            # graph as a loud `PlannerAdapterError`, not a plan shown as approvable.
            raise PlannerAdapterError(
                f"a plan that is {plan.status.value} was declared ready, not "
                "pending_approval; refusing to report it ready"
            )
        return {"plan": plan.model_dump(mode="json"), "summary": ran.summary}

    async def _run(self, ctx: NodeCtx[GraphEvent], entry: PlannerEntry) -> RunEnd:
        """The Pydantic AI planner's run of `entry`: its brief, then one agent run
        (`_propose`). Each planner implements this; `__call__` does the rest.

        The brief reads the ask the entry resumes on with the referral its run saw
        last and the keep question's answer, every spec_id the brief shows less the
        refused ones, written as the pins `propose_plan` reads
        (`PIN_SOURCES_STATE_KEY`), and each page read before this entry, with its
        text (`planner.skills.skill_page_key`).
        """
        state = cast(SessionState, ctx.state)
        answer = entry.answer
        changing = load_plan(state) if entry.resuming else entry.seeded
        answered = (
            _Answered(
                entry.asked,
                answer,
                entry.asked_referral,
                # A turn paused on the keep question (`_PAUSED_KEEP_STATE_KEY`)
                # resumes on the user's answer to it.
                keep=_paused_keep(state, call_id=entry.asked.call_id, answer=answer),
            )
            if entry.asked is not None and answer is not None
            else None
        )
        ctx.state[_SKILLS_BEFORE_ENTRY_STATE_KEY] = len(skills_read(state))
        excluded = sorted(refused_in_force(state, entry.readings))
        skills = [
            {**page, "text": ctx.state[skill_page_key(page)]}
            for page in skills_read(state)[: ctx.state.get(_SKILLS_BEFORE_ENTRY_STATE_KEY, 0)]
        ]
        ledger = _readings_ledger(
            entry.readings,
            skills_read={page["skill_id"] for page in skills if page["path"] is None},
        )
        sources = pin_sources(ctx.state, entry.readings, ledger.spec_ids, excluded=excluded)
        save_pin_sources(state, sources)
        stated_line = await self._stated_scope_line(state, sources)
        message = self._message(
            question=entry.question,
            stated_line=stated_line,
            prior_plan=as_authored(changing),
            refusal=entry.refusal,
            refused=excluded,
            amendment=entry.amendment,
            pick=entry.pick,
            answered=answered,
            canvas_digest=entry.canvas_digest,
            conversation_digest=entry.conversation_digest,
            ledger=ledger,
            skills=skills,
            asks=load_asks(state),
            ask_breakdowns=load_ask_breakdowns(state),
            asks_across_years=load_asks_across_years(state),
            dropped=changing.dropped_asks if changing is not None else (),
        )
        return await self._propose(ctx=ctx, message=message)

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
        a planner decision the user switched on the card
        (`harness.minimal_planner.MinimalPlannerAdapter._picked`). A card switch
        the minimal planner applies to its stored program may also take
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

        A `resolve_definition` call this turn already made is served its
        answer (`translator.discovery.resolving_once`).
        """
        with resolving_once(cast(SessionState, ctx.state)):
            return await self._revised(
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

    # -- one agent run ------------------------------------------------------

    async def _propose(self, *, ctx: NodeCtx[GraphEvent], message: str) -> RunEnd:
        """Run the planner once on the turn's question and `message`, the
        brief, in the planner node's own task.

        The run reports to this call's `PlannerRun` as it goes: each tool's
        answer, a call the turn's budget closed, and before each request
        whether the run asks or stops instead (`PlannerRun.next_request`). An
        ask or a stop is answered with a model turn in place of a request
        (`directive_turn`), which ends the run the way a normal turn ends (a
        model response with no further function call), so the transcript it
        leaves behind has an answer recorded for every call.

        Answers the plan declared ready with its summary, or the refusal the run
        ended on. A run that ends with neither ends as `__call__` ends it, its own
        `not_ready` carrying the referral the last translation answered, if any
        (`harness.planner_run.not_ready`).

        A discovery call inside the run may take what is left of the request's
        wall-clock bound, which `__call__` sets (`planner.plan.discovery_time_left`).
        """
        run = PlannerRun(on_tool_answered=self._on_tool_answered)
        await self._run_planner(ctx, run, budget=current_turn_budget.get(), brief=message)
        state = cast(SessionState, ctx.state)
        asked = load_pending_ask(state) is not None
        # The referral the run saw last, which the brief of the run the
        # user's answer resumes shows, since that run sees none of this one's
        # calls (`_answer_text`).
        ctx.state[_ASKED_REFERRAL_STATE_KEY] = run.last_referral if asked else None
        submitted = run.submitted
        return RunEnd(
            plan=load_plan(state) if submitted is not None else None,
            summary=submitted["summary"] if submitted is not None else None,
            refused=run.refused,
            not_ready=not_ready(run.last_referral),
        )

    async def _run_planner(
        self, ctx: NodeCtx[GraphEvent], run: PlannerRun, *, budget: TurnBudget | None, brief: str
    ) -> None:
        """Run the planner once on `brief`, after the turn's question, in the
        node's task, with the turn's state as the planner's state.

        Each model response with parts and each response's answers go to the
        turn's transcript as a record (`planner.session.response_record`,
        `answers_record`) and to the node's events as the item the run
        yielded. A response with no parts, an empty or a blocked one, leaves
        neither. A tool call reads the transcript as it stands when the call
        runs (`planner.session.SessionCall`).

        The turn's question is its message (`ctx.inputs["message"]`), the
        text the user sent.

        Raises:
            StreamResumedError: google-genai resumed a stream over output no
                continuation token covers (`harness.gemini_wire.resumed_over_output`),
                a dropped connection, so the turn ends as a dropped Gemini call
                ends it (`compiler.surface.transient`).
        """

        def before_request() -> types.Content | None:
            return directive_turn(run.next_request())

        def after_response(closed_by: StopCode | None, usage: Usage | None) -> types.Content | None:
            # A call a bound closed is logged with the usage its chunks
            # reported before the cut.
            if usage is not None:
                log_usage(AGENT_NAME, usage)
            if closed_by is not None:
                return directive_turn(run.model_answered(closed_by))
            return None

        def tool_failed(name: str, error: BaseException) -> dict[str, Any]:
            logger.error(
                "planner tool %s raised %s turn=%s trace_id=%s",
                name,
                type(error).__name__,
                ctx.key,
                current_trace_id(),
                exc_info=error,
            )
            return run.tool_failed(name, error)

        model = planner_model(
            self._model_name,
            client=self._genai_client,
            budget=budget,
            prefix_cache=self._prefix_cache,
            before_request=before_request,
            after_response=after_response,
        )
        deps = PlannerDeps(
            state=ctx.state,
            call_for=lambda state, call_id: SessionCall(ctx.transcript.records, state, call_id),
            tool_answered=run.tool_answered,
            tool_failed=tool_failed,
        )
        items = run_planner(
            self._planner,
            deps,
            model=model,
            question=str(ctx.inputs["message"]),
            brief=brief,
            conversation_id=ctx.key.conversation_id,
        )
        # Closed here, in the node's task, when a Stop cancels the node, so
        # the run's spans and context variables end in the task that opened
        # them.
        try:
            async with aclosing(items):
                async for item in items:
                    if isinstance(item, PlannerAnswers):
                        ctx.transcript.append(answers_record(item.answers))
                    elif item.parts:
                        ctx.transcript.append(response_record(item.parts))
                    else:
                        continue
                    ctx.emit(item)
        except Exception as exc:
            if not resumed_over_output(exc):
                raise
            # `__call__` logs it with the turn.
            raise StreamResumedError(str(exc)) from exc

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
        as asking the new question, when it named one."""
        detail = refused.get("detail")
        source = detail.get("new_question_in") if isinstance(detail, Mapping) else None
        return {
            "refused": {
                "text": refusal_sentence(refused),
                "final": refused.get("code") in PlannerAdapter._FINAL_CODES,
                "code": refused.get("code"),
                **({"new_question_in": source} if isinstance(source, str) else {}),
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

    # -- messages -----------------------------------------------------------

    async def _stated_scope_line(self, state: SessionState, shown: Mapping[str, PinSource]) -> str:
        """The brief's line on the provider option the turn's words state
        (`submission.service.stated_scope_line`), read at entry through the
        stated-scope reader (`read_stated_scope`). A read Search does not answer,
        and any fault reading or rendering it, renders nothing. `propose_plan` reads
        the words again only after a first failure that can pass (a 5xx or a
        timeout); otherwise it answers the refusal held for the turn, and the plan
        card names a figure the plan counts otherwise."""
        if self._stated_scope is None:
            return ""
        try:
            if await read_stated_scope(state, self._stated_scope) is not None:
                return ""
            return stated_scope_line(stated_scope_record(state), shown)
        except Exception:
            # The line is a hint, so a fault here costs only the line.
            logger.exception("stated scope line not rendered")
            return ""

    def _message(
        self,
        *,
        question: str,
        prior_plan: dict[str, Any] | None,
        refusal: dict[str, Any] | None,
        amendment: str | None,
        canvas_digest: dict[str, Any] | None,
        conversation_digest: dict[str, Any] | None,
        ledger: RenderedReadings = _NO_READINGS,
        stated_line: str = "",
        skills: Sequence[Mapping[str, Any]] = (),
        refused: Sequence[str] = (),
        pick: DecisionPick | None = None,
        answered: _Answered | None = None,
        asks: Sequence[str] = (),
        ask_breakdowns: Sequence[AskBreakdown] = (),
        asks_across_years: Sequence[int] = (),
        dropped: Sequence[int] = (),
    ) -> str:
        """The brief for one `_propose` call: the search readings, the skill
        pages read on earlier calls for this plan, the canvas and conversation
        digests, the plan being changed, the question, the asks, and then what
        the call asks for (`_ask_text`).

        `ledger` is the rendered search readings (`_readings_ledger`), the
        brief's opening section, closed by `stated_line`, the line on the provider
        scope the turn's words state (`_stated_scope_line`). `skills` holds the
        skill pages read on earlier calls (`planner.skills.SKILLS_READ_STATE_KEY`), which follow
        it verbatim (`_skills_section`). A compiled source of the plan being
        changed states no measure choice the ledger already names
        (`_plan_context`). `asks`, the outputs the orchestrator's brief lists
        (`planner.plan.ASKS_STATE_KEY`), render numbered after the question,
        each with the parties `ask_breakdowns` says it breaks down by and
        marked when `asks_across_years` numbers it or `dropped`, the plan
        being changed's `planner.plan.Plan.dropped_asks`, does. `refused` is
        every spec_id the executor refused since the entry's first draft
        that no later search lifted, which the ask names (`_ask_text`).

        The question is the user's own words. Nothing bounds its length on the
        wire, so it renders cut to `MAX_QUESTION_CHARS`
        (`planner.plan.cut_user_text`), the size `Plan.question` holds.

        `prior_plan` is the plan being changed as the model wrote it
        (`as_authored`), and renders as a digest, through `_plan_context`. The
        instruction above the readings keeps its own wording. It is what
        stops the model inventing a `spec_id`.
        """
        return "".join(
            [
                _READINGS_CONTEXT.format(readings=ledger.text),
                stated_line,
                _skills_section(skills),
                _section("What is already on the user's canvas", canvas_digest),
                _section("Earlier turns in this conversation", conversation_digest),
                _plan_context(prior_plan, stated=ledger.other_counts),
                f"\nQuestion: {cut_user_text(question, MAX_QUESTION_CHARS)}\n",
                _asks_section(
                    asks, ask_breakdowns, asks_across_years, dropped, amending=bool(amendment)
                ),
                _ask_text(
                    amendment=amendment,
                    refusal=refusal,
                    pick=pick,
                    refused=refused,
                    removed=bool(asks) and bool(dropped),
                ),
                _answer_text(answered) if answered is not None else "",
            ]
        )


def _ask_text(
    *,
    amendment: str | None,
    refusal: dict[str, Any] | None,
    pick: DecisionPick | None,
    refused: Sequence[str] = (),
    removed: bool = False,
) -> str:
    """What a call asks the planner for, closing its brief: the user's
    `amendment`, or else the `refusal` a replan answers, and then the option
    `pick` the user picked on the plan card, on a line of its own. Empty for
    a first draft. `removed` says the asks section marks an ask the user
    removed, which a replan's failed-run sentence then names
    (`_failed_run_sentence`).

    One sentence names every spec the executor refused, the ones `refusal`
    names and the earlier `refused` ones (`_avoid_sentence`). A replan's
    sentence follows its refusal. Any other call with an earlier refused spec
    states it on a line of its own after the amendment.

    The amendment is the user's own words and a refusal carries text from
    the run that failed. Each renders cut to `MAX_QUESTION_CHARS`
    (`planner.plan.cut_user_text`), except a refusal's errors, which render
    whole (`_refusal_text`).
    """
    avoid = _avoid_sentence(_refused_with_earlier(refusal, refused))
    ask = ""
    if amendment:
        ask = (
            "\nThe user asks for this change to the plan: "
            f"{cut_user_text(amendment, MAX_QUESTION_CHARS)}\n"
            f"Call {PROPOSE_PLAN} again with the revised decisions and evidence "
            "requirements -- the change has to alter what a requirement "
            "actually states, not only a decision's rationale -- which has "
            "it translated and compiled again.\n"
        )
    elif refusal:
        repairs = (
            _earned_decline_sentence(_earned_by_refusal(refusal))
            + _share_units_repair_sentence(refusal)
            + _facet_repair_sentence(refusal)
        )
        stop = {key: value for key, value in refusal.items() if key != "computed_asks"}
        ask = (
            f"\n{_failed_run_sentence(refusal.get('computed_asks'), removed=removed)} "
            f"Refusal: {_refusal_text(stop)}\n"
            f"Call {PROPOSE_PLAN} again with a plan that avoids it.{avoid}{repairs}\n"
        )
        avoid = ""
    if avoid:
        ask += f"\n{avoid.lstrip()}\n"
    if pick is not None:
        ask += (
            f"\nOn the plan card the user picked {pick.chosen!r} for decision "
            f"{pick.slot!r}. Call {PROPOSE_PLAN} again with that decision's `chosen` "
            f"set to {pick.chosen!r} and the evidence requirements citing it changed to "
            "state what that option asks for, which has it translated and compiled again. "
            "Change only that decision and the requirements that cite it. Carry every other "
            "requirement, with its id, its content and its citations, and every other "
            "decision exactly as the plan card has them. Keep the id of any replaced "
            "requirement that another requirement reads. Cite that decision, and every "
            "decision of the user's that all the replaced requirements cited, from each "
            "requirement you add, and cite any other decision of the user's a replaced "
            "requirement cited from at least one of them.\n"
        )
    return ask


# The OpenTelemetry GenAI variable that says where message content goes,
# which `common.telemetry` sets when a backend comes up.
_CONTENT_CAPTURE = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"


def content_on_spans() -> bool:
    """Whether `_CONTENT_CAPTURE` puts message content on spans: `SPAN_ONLY` or
    `SPAN_AND_EVENT`. Any other value, or none, keeps it off them."""
    return os.environ.get(_CONTENT_CAPTURE, "").upper() in {"SPAN_ONLY", "SPAN_AND_EVENT"}


def pydantic_planner(
    specs: Sequence[ToolSpec], *, instruction: str, include_content: bool
) -> PydanticPlanner:
    """The planner on `specs` and `instruction`, named
    `planner.settings.AGENT_NAME`, its spans carrying message content when
    `include_content`. It has no model of its own, since each run names one
    (`PlannerAdapter._run_planner`). Built once, it serves every run."""
    return planner_agent(
        specs, instruction=instruction, name=AGENT_NAME, include_content=include_content
    )


def directive_turn(directive: Directive | None) -> types.Content | None:
    """The model turn `directive` stands for, or `None` to keep the model's own.

    An ask is one `PLANNER_ASK` call with the ask's arguments, under a call id
    of the form the wire gives a call the model sent without one
    (`harness.gemini_wire.client_call_id`), so the resume pairs the user's
    answer with it the way it pairs one with a model-issued ask
    (`planner.call.elected_spec_ids`). A stop is the sentence of the refusal
    the run ends on (`harness.sentences.refusal_sentence`).
    """
    match directive:
        case Ask(args=args):
            call = types.FunctionCall(id=gemini_wire.client_call_id(), name=PLANNER_ASK, args=args)
            part = types.Part(function_call=call, thought_signature=SKIP_THOUGHT_SIGNATURE)
        case Stop(refusal=refusal):
            part = types.Part(text=f"Stopping this turn: {refusal_sentence(refusal)}")
        case None:
            return None
    return types.Content(role="model", parts=[part])


def _forget_ask(state: SessionState) -> None:
    """Clear the ask the planner's run ended on and the referral kept with it."""
    clear_pending_ask(state)
    state[_ASKED_REFERRAL_STATE_KEY] = None


# The line before the referral `_answer_text` renders.
_ASKED_REFERRAL_INTRO = (
    "Before you asked, the last translation of the plan referred it back, as "
    "`propose_plan` answered:"
)


class _Answered(NamedTuple):
    """The ask the planner's last run ended on, the user's answer to it, the
    referral that run saw last, as `propose_plan` answered it, if any, and, where
    `propose_plan` raised the ask itself, the keep question's answer."""

    ask: AcceptedAsk
    answer: object
    referral: Mapping[str, Any] | None
    keep: _KeepAnswer | None = None


class _KeepAnswer(NamedTuple):
    """The user's answer to the keep question a turn paused on
    (`_paused_keep`): the pins it asked about, whether they were kept as published, and
    the arguments of the `propose_plan` call it paused."""

    pins: tuple[str, ...]
    kept: bool
    proposal: Mapping[str, Any] | None


def _paused_keep(state: SessionState, *, call_id: str, answer: object) -> _KeepAnswer | None:
    """The user's `answer` to the keep question the pause of `propose_plan` call
    `call_id` asked (`_PAUSED_KEEP_STATE_KEY`), or `None` where that call asked none.
    The slot is cleared either way. A pick of `_KEEP_PUBLISHED_OPTION` keeps the pins;
    any other answer, a skip or a dismissal included, does not."""
    held = state.get(_PAUSED_KEEP_STATE_KEY)
    if held is None:
        return None
    state[_PAUSED_KEEP_STATE_KEY] = None
    if not isinstance(held, Mapping) or held.get("asked_call_id") != call_id:
        return None
    reply = (resume_answers(answer) or {}).get("q1") or {}
    proposal = held.get("proposal")
    return _KeepAnswer(
        pins=tuple(dict.fromkeys(str(pair[0]) for pair in held.get("asked") or ())),
        kept=reply.get("kind") == "option" and reply.get("spec_id") == _KEEP_PUBLISHED_OPTION,
        proposal=proposal if isinstance(proposal, Mapping) else None,
    )


def _typed_reply(answer: object) -> str | None:
    """The text the user typed in `answer`, the resume value of the
    planner's ask (`resume_answers`), whose one question is `q1`, or `None`
    when they typed none: a pick of an option, or a skip."""
    reply = (resume_answers(answer) or {}).get("q1") or {}
    text = reply.get("text") if reply.get("kind") == "text" else None
    return text if isinstance(text, str) and text.strip() else None


def _answer_text(answered: _Answered) -> str:
    """The close of the brief of the entry the user's answer resumes: the
    referral the run that asked saw last, the question it asked, then what the
    user picked, by its label and id, what they wrote, or that they left it.
    The resumed run sees none of the asking run's calls, so the referral
    renders as `propose_plan` answered it.

    The answer is the `result` `harness.studio`'s `/interrupt` route resumes
    with, one answer per question id (`harness.graph.state.resume_answers`);
    the planner's ask is one question, `q1`. The question and the user's own
    words render cut to `MAX_QUESTION_CHARS` (`planner.plan.cut_user_text`).
    """
    args = answered.ask.args
    offered = {
        str(choice.get("spec_id", choice.get("id"))): str(choice.get("label", ""))
        for choice in [*(args.get("candidates") or ()), *(args.get("options") or ())]
        if isinstance(choice, dict)
    }
    reply = (resume_answers(answered.answer) or {}).get("q1") or {}
    picked = str(reply.get("spec_id")) if reply.get("kind") == "option" else None
    text = _typed_reply(answered.answer)
    if picked is not None:
        said = f"They picked {offered.get(picked, picked)!r}, id `{picked}`."
    elif text is not None:
        said = f"They answered in their own words: {cut_user_text(text, MAX_QUESTION_CHARS)}"
    elif answered.keep is not None:
        # Leaving the keep question unanswered settles it: the dataset is not kept,
        # which `_keep_text` says.
        said = "They left the question unanswered."
    else:
        said = "They left the question unanswered, so nothing it asked is settled by them."
    question = cut_user_text(str(args.get("message", "")), MAX_QUESTION_CHARS)
    referral = (
        f"\n{_ASKED_REFERRAL_INTRO}\n{json.dumps(answered.referral)}\n"
        if answered.referral is not None
        else ""
    )
    asker = (
        f"`{PROPOSE_PLAN}` put to them"
        if answered.keep is not None
        else f"you asked through `{PLANNER_ASK}`"
    )
    settled = _keep_text(answered.keep) if answered.keep is not None else ""
    chose = (
        "What they chose is the user's decision. "
        if picked is not None or text is not None or answered.keep is None
        else ""
    )
    return (
        f"{referral}\nThe user answered the question {asker}: "
        f"{question}\n{said}\n{settled}{chose}Carry on from it.\n"
    )


def _keep_text(keep: _KeepAnswer) -> str:
    """What the user's answer to the keep question settles, for the brief of the
    entry it resumes: a kept pin is admitted as published, so the paused proposal is
    the plan to propose again; a pin not kept, after a skip or a dismissal too,
    cannot be proposed again for the figures it counts, so each is pinned again or
    declined. The resumed run saw none of the asking run's calls, so the paused
    proposal's requirements and decisions render as `propose_plan` was given them."""
    pins = ", ".join(keep.pins)
    held = {
        key: keep.proposal[key]
        for key in ("evidence_requirements", "decisions")
        if keep.proposal is not None and keep.proposal.get(key)
    }
    proposal = json.dumps(held, ensure_ascii=False) if held else None
    if keep.kept:
        paused = (
            f" Propose them again as the question paused the proposal: {proposal}"
            if proposal
            else ""
        )
        return (
            f"They kept {pins} counted as published, so propose it declaring no other "
            f"option for the figures it counts.{paused}\n"
        )
    paused = f" The paused proposal held these, to change as above: {proposal}" if proposal else ""
    return (
        f"They did not keep {pins} counted as published, so do not propose it again for the "
        "figures it counts: pin each such figure on a dataset counted the way they asked, "
        "declaring that option in `scope_options`, or remove it and record the part of the question asking for it in `declined` with "
        f"code {UnsupportedOperation.UNSUPPORTED_ASK.value!r}.{paused}\n"
    )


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


def _failed_run_sentence(computed: Sequence[int] | None, *, removed: bool = False) -> str:
    """What a replan's failed run computed: the asks its finished terminal
    steps answer (`harness.graph.execute._computed_asks`), by number, or
    `None` for a plan held to no asks. The new plan runs from the start, so
    it still answers every ask the user kept (`_asks_section`), which the sentence
    words as every ask not marked removed when `removed` says the asks
    section marks one. The list of numbers is cut at `MAX_QUESTION_CHARS`."""
    if computed is None:
        return "Executing the approved plan failed, and the new plan runs from the start."
    if not computed:
        return "Executing the approved plan failed before it computed any ask."
    numbers = cut_user_text(", ".join(str(number) for number in computed), MAX_QUESTION_CHARS)
    kept = f"every ask not marked{_REMOVED_MARK}" if removed else "every ask"
    return (
        f"Executing the approved plan failed after it computed asks {numbers}. The new plan "
        f"runs from the start, so it still answers {kept}."
    )


def _asks_section(
    asks: Sequence[str],
    breakdowns: Sequence[AskBreakdown] = (),
    across_years: Sequence[int] = (),
    dropped: Sequence[int] = (),
    *,
    amending: bool = False,
) -> str:
    """The asks the answer is held to, numbered as `propose_plan` names them. Empty when none.

    An ask in `breakdowns` names the parties it breaks down by (`by`), and
    the section then states the rule `planner.plan.Plan` holds its answer
    to. The parties an ask totals across (`over`) are not shown: the plan
    holds a share's whole to them, and its refusal names the party.
    An ask in `across_years` is marked as one figure over its years taken
    together, and the section then says no other ask is. An ask in
    `dropped`, the plan being changed's `planner.plan.Plan.dropped_asks`, is
    marked as removed by the user. In the user's amendment (`amending`) the
    section says it stays out unless the change asks for it again, and that
    answering it puts it back. In any other entry it says to leave it out.
    """
    if not asks:
        return ""
    by = {breakdown.ask: breakdown.by for breakdown in breakdowns if breakdown.by}
    lines = "".join(
        f"{number}. {ask}"
        + (f" (by {', '.join(by[number])})" if number in by else "")
        + (" (across years)" if number in across_years else "")
        + (_REMOVED_MARK if number in dropped else "")
        + "\n"
        for number, ask in enumerate(asks)
    )
    rule = (
        "An ask marked with a party, as in (by creditor), lists each member of that party "
        "one by one, so its answer keeps the party: name its members as `entities` with "
        "that role when the question names them; otherwise pin a source whose reading above "
        "holds it open and name the party in the dataset requirement's `across`. Carry it "
        "to the answer through a rank whose `axis` is that party or no aggregate that sums "
        "it away. Decline that part with code 'breakdown_not_kept' when the source this "
        "ask's answer pins cannot hold the party open.\n"
        + (
            "An ask marked with several parties is one result: one output keeps them all.\n"
            if any(len(roles) > 1 for roles in by.values())
            else ""
        )
        if by
        else ""
    )
    if across_years:
        rule += (
            "An ask marked (across years) asks for one figure, or one ranking, over its "
            "years taken together. No other ask does: its answer keeps each year or reads "
            "one year.\n"
        )
    if dropped and amending:
        rule += (
            f"An ask marked{_REMOVED_MARK} stays out of the plan unless the user's change "
            "asks for it again; answer it in `answered` to put it back.\n"
        )
    elif dropped:
        rule += (
            f"An ask marked{_REMOVED_MARK} was taken out of the plan by the user's "
            "amendment: leave it out of `answered` and `declined`.\n"
        )
    return (
        "The answer is held to these asks. Account for each exactly once: answer it in "
        "`answered`, or, when `declined` permits its decline, "
        "decline it in `declined` with its number as `ask_ref`. When the plan computes "
        "part of an ask, do both: answer it with what is computed and decline the rest, "
        "naming that part in the decline's `ask`.\n" + rule + lines
    )


# How `_asks_section` marks an ask the user's amendment removed.
_REMOVED_MARK = " (removed by the user)"


def _readings_ledger(
    readings: Sequence[Mapping[str, Any]], *, skills_read: Collection[str] = ()
) -> RenderedReadings:
    """The conversation's search readings as the planner's brief renders
    them, each spec_id by its newest reading only, with the spec_ids
    that text names (`render_readings`). Over `_READINGS_BUDGET` the oldest
    readings are folded, then dropped and counted. The skills named line
    stars each id in `skills_read`."""
    if not readings:
        return RenderedReadings("(no search has run in this conversation)", ())
    return render_readings(
        newest_per_spec_id([SearchReading.model_validate(reading) for reading in readings]),
        budget=_READINGS_BUDGET,
        skills_read=skills_read,
    )


def _skills_section(pages: Sequence[Mapping[str, Any]]) -> str:
    """The skill pages read on earlier calls for this plan, each under the
    call that read it and in full, or nothing when there are none. A page's
    printed call lines name `get_skill`, the planner's one skill tool, however
    it was stored (`data_mcp.skills_client.name_get_skill_in_call_lines`)."""
    if not pages:
        return ""
    rendered = []
    for page in pages:
        if page["path"] is None:
            call = f"get_skill({page['skill_id']!r})"
        else:
            call = (
                f"get_skill({page['skill_id']!r}, path={page['path']!r}, offset={page['offset']})"
            )
        rendered.append(f"\n{call}:\n{name_get_skill_in_call_lines(page['text'])}\n")
    return _SKILLS_CONTEXT + "".join(rendered)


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
    """
    searched = [pin for pin in searched_pins(state) if pin.spec_id and pin.digest]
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


def pin_sources(
    state: SessionState,
    readings: Sequence[Mapping[str, Any]],
    shown: Sequence[str],
    *,
    excluded: Collection[str] = (),
) -> dict[str, PinSource]:
    """A `PinSource` for each of `shown` less `excluded`, the pins a planner
    entry over `state` admits (`_reading_pin_sources`). An earlier turn's
    spec_id pins from the block its own turn stored; this turn's search of
    one replaces it."""
    prior = stored_mapping(state, ORCHESTRATOR_PRIOR_LEDGER_KEY)
    blocks = stored_mapping(state, ORCHESTRATOR_SPECS_KEY)
    searched = {*_named(stored_sequence(state, ORCHESTRATOR_SEARCHES_KEY)), *blocks}
    sources = _reading_pin_sources(
        readings,
        shown,
        blocks=blocks,
        earlier=_named(prior.get("readings", ())) - searched,
        warnings={
            **prior.get("warnings", {}),
            **(state.get(ORCHESTRATOR_SPEC_WARNINGS_KEY) or {}),
        },
    )
    return {spec_id: source for spec_id, source in sources.items() if spec_id not in excluded}


def _named(readings: Iterable[Mapping[str, Any]]) -> set[str]:
    """Every spec_id `readings` name, as their own or as a candidate."""
    return {
        spec_id
        for reading in readings
        for spec_id in named_spec_ids(SearchReading.model_validate(reading))
    }


def _reading_pin_sources(
    readings: Sequence[Mapping[str, Any]],
    shown: Sequence[str],
    *,
    blocks: Mapping[str, Any],
    earlier: Collection[str],
    warnings: Mapping[str, Any],
) -> dict[str, PinSource]:
    """A `PinSource` for each of `shown`, from the block and warnings `search` stored for it.

    A spec_id in `earlier`, which an earlier turn's reading names and no
    search this turn returned, is marked `earlier_turn` and holds no block:
    a pin of it reads the one that turn stored (`PinSource.spec_block`), so
    the turn's session never re-stores it. Any other takes this turn's block
    (`blocks`). Settled when a reading with a `SETTLED_STATUSES` status
    holds it as its own spec_id; a spec_id only ever offered as a candidate
    is not. A spec_id that only readings of another count settle
    (`SearchReading.other_count_of`) names the source that offered it. Each
    keeps the parties its settling reading asked for. A fetched price sibling
    (`SearchReading.sibling_of` on axis `unit`) settles as its own source,
    since its block elects the count search elected for the source that
    offered it.
    """
    settled = [
        parsed
        for parsed in (SearchReading.model_validate(reading) for reading in readings)
        if parsed.status in SETTLED_STATUSES
    ]
    elected = {reading.spec_id for reading in settled if reading.other_count_of is None}
    counts_of = {
        reading.spec_id: reading.other_count_of
        for reading in settled
        if reading.other_count_of is not None
    }
    sources: dict[str, PinSource] = {}
    for spec_id in shown:
        from_earlier = spec_id in earlier
        reading = next((r for r in reversed(settled) if r.spec_id == spec_id), None)
        sources[spec_id] = PinSource(
            provenance_ref=reading.provenance_ref if reading else None,
            provenance_account=reading.provenance_account if reading else None,
            block=None if from_earlier else blocks.get(spec_id),
            warnings=warning_codes(warnings.get(spec_id)),
            settled=spec_id in elected or spec_id in counts_of,
            earlier_turn=from_earlier,
            other_count_of=None if spec_id in elected else counts_of.get(spec_id),
            asked_roles=tuple(reading.asked_roles) if reading else (),
        )
    return sources


def as_authored(plan: Plan | None) -> dict[str, Any] | None:
    """`plan` as the model wrote it, for `_plan_context` to render.

    A stored plan holds the copies the split of whole-history reads added
    (`Plan.rolling_copies`) and the sums `propose_plan` added over a whole's
    open side (`Plan.whole_sums`), which the model did not write and cannot
    patch by name. The render shows the plan without them
    (`plan_display.shown_plan`, `planner.plan.without_whole_sums`), each
    reader of a sum reading its whole, and the stored plan is saved as it is.
    A whole stored with the `entities` and `across` its part settles shows
    without them (`without_stated_coverage`), since a proposal stating them is
    refused.
    """
    if plan is None:
        return None
    shown = plan_display.shown_plan(plan)
    return shown.model_copy(
        update={
            "evidence_requirements": tuple(
                without_stated_coverage(requirement)
                for requirement in without_whole_sums(shown.evidence_requirements, shown.whole_sums)
            ),
            "whole_sums": (),
        }
    ).model_dump(mode="json")


def _plan_context(prior_plan: dict[str, Any] | None, *, stated: Collection[str] = ()) -> str:
    """The plan being changed, rendered field by field as a digest.

    `stated` are the spec_ids of other counts the search readings above
    already name (`RenderedReadings.other_counts`); a compiled source
    offering only those states no measure choice of its own.

    The title above it comes from `_section`, matching the name `_message`'s
    docstring and the tests that read the brief use for that section. This
    function supplies only the body.

    Every field the model states is rendered. This renderer shrinks only the
    text. The planner's model decides an amendment from what it reads here,
    and it cannot read session state, so a field dropped here is a field the
    next proposal cannot preserve. `Decision.description` and
    `Decision.rationale` are the only two cut, and they are the only two
    `planner.plan` compares against nothing; `chosen` is checked against
    `options`. A decision's `fixes` renders as the names of the fields it
    fixes, the form `propose_plan` takes; their values are on the
    requirements citing it. `source_spec_id` is left out, since code writes
    it. A shortened `description` or `rationale` is prose the model is being
    asked to rewrite anyway. A shortened `measure` would be a different plan.
    """
    if not prior_plan:
        return ""
    # The leading newline is what `_section` puts before its own title, so
    # this section is spaced off whatever digest precedes it the same way.
    lines = ["\nThe plan being changed:"]
    question = prior_plan.get("question")
    if question:
        lines.append(f"Question: {question}")
    version = prior_plan.get("version")
    previous = prior_plan.get("previous_version")
    lineage = f"version {version}" if version is not None else "a plan"
    if previous is not None:
        lineage += f" (amended from version {previous})"
    lines.append(lineage)
    lines.extend(
        f"{key}: {_scalar(prior_plan[key])}"
        for key in ("status", "approved_revision")
        if prior_plan.get(key) is not None
    )

    decisions = prior_plan.get("decisions") or []
    lines.append(f"Decisions ({len(decisions)}):")
    for decision in decisions:
        if not isinstance(decision, dict):
            lines.append(f"- {_scalar(decision)}")
            continue
        lines.append(f"- {_scalar(decision.get('slot'))}: {_scalar(decision.get('chosen'))}")
        description = truncate(str(decision.get("description") or ""), _PLAN_DESCRIPTION_CAP)
        if description:
            lines.append(f"  description: {description}")
        options = decision.get("options") or []
        lines.append("  options: " + _list_text(options))
        rationale = truncate(str(decision.get("rationale") or ""), _PLAN_RATIONALE_CAP)
        if rationale:
            lines.append(f"  rationale: {rationale}")
        lines.append(f"  resolved_by: {_scalar(decision.get('resolved_by'))}")
        fixes = decision.get("fixes")
        if isinstance(fixes, dict) and (
            named := [k for k, v in fixes.items() if v is not None and k != "source_spec_id"]
        ):
            lines.append("  fixes: " + _list_text(named))

    requirements = prior_plan.get("evidence_requirements") or []
    lines.append(f"Evidence requirements ({len(requirements)}):")
    for requirement in requirements:
        if not isinstance(requirement, dict):
            lines.append(f"- {_scalar(requirement)}")
            continue
        kind = _scalar(requirement.get("kind"))
        req_id = _scalar(requirement.get("id"))
        cites = _list_text(requirement.get("decision_ids") or [])
        lines.append(f"- {req_id} ({kind}) cites {cites}")
        lines.append("  " + _field_line(requirement))

    # `translation` and `workflow` render as a summary. Together they are
    # 13,883 chars of a nine-requirement plan, more than every other field
    # combined. `_workflow_lines` keeps the two parts a later proposal has a
    # decision to make about: `workflow.sources`, the datasets the user
    # approved, on which a requirement's `source_spec_id` pin has to rest;
    # and `workflow.evidence_bindings`, which say which requirement each
    # source answers. The compiler's own mechanics are left out: each step's
    # tool, its literal `args` and `bindings`, and the operations they were
    # built from. `_FLASH_PLANNING` tells the planner to "decide the methodology and
    # leave the mechanics alone: which data and which operations carry your
    # decisions out is worked out separately, after you propose, so name no
    # tool", and `Plan.amend` sets both fields to `None`, so the translator
    # recompiles them from whatever this prompt produces.
    workflow = prior_plan.get("workflow")
    if isinstance(workflow, dict):
        lines.extend(_workflow_lines(workflow, stated=stated))

    known = {
        "question",
        "version",
        "previous_version",
        "status",
        "approved_revision",
        "approved_at",
        "decisions",
        "evidence_requirements",
        "translation",
        "workflow",
        # Code writes both (`Plan.rolling_copies`, `Plan.first_years`), so the
        # digest leaves them out.
        "rolling_copies",
        "first_years",
        # Code writes these from the user's words (`Plan.scope_words`,
        # `Plan.named_years`, `Plan.projection_asked`), so the digest leaves them out.
        "scope_words",
        "named_years",
        "projection_asked",
        # The asks section marks each ask the user removed (`_asks_section`).
        "dropped_asks",
    }
    lines.extend(f"{key}: {_scalar(prior_plan[key])}" for key in sorted(set(prior_plan) - known))
    return "\n".join(lines) + "\n"


def _field_line(requirement: dict[str, Any]) -> str:
    """Every field of one requirement but `id`, `kind` and its citation list."""
    skip = {"id", "kind", "decision_ids"}
    return " ".join(
        f"{key}={_scalar(value)}" for key, value in requirement.items() if key not in skip
    )


def _workflow_lines(workflow: dict[str, Any], *, stated: Collection[str] = ()) -> list[str]:
    """A compiled workflow's selected sources and its evidence bindings.

    `SelectedSource.sentence` is kept. It is the resolved reading, in the
    words search answered, and a proposal that changes a requirement's
    measure has to see what the approved source said it was. `searched_as`
    and `has_data` are dropped. Both are discovery's own bookkeeping, and the
    step and binding wiring is the mechanic above.

    A source whose measure offers other ways of counting the flow or other
    prices names each with its spec_id (`_measure_choice_text`), so an
    amendment asking for one pins it, unless every one is in `stated`. A windowed copy carries
    its origin's `elected_measure`, so the choice a reading of the origin
    states is not stated again.
    """
    sources = workflow.get("sources")
    if not isinstance(sources, list) or not sources:
        lines = ["Compiled sources: (none)"]
    else:
        named = []
        for source in sources:
            if not isinstance(source, dict):
                named.append(_scalar(source))
                continue
            sentence = truncate(str(source.get("sentence") or ""), _PLAN_SOURCE_SENTENCE_CAP)
            spec_id = _scalar(source.get("spec_id"))
            name = f"{spec_id} -- {sentence}" if sentence else spec_id
            named.append(name + _measure_choice_text(source.get("elected_measure"), stated))
        lines = ["Compiled sources:", *(f"  {name}" for name in named)]
    bindings = workflow.get("evidence_bindings")
    if isinstance(bindings, list):
        lines.extend(_binding_line(binding) for binding in bindings)
    return lines


def _measure_choice_text(elected: Any, stated: Collection[str]) -> str:
    """A source's `elected_measure`, each other count and each other prices,
    with its spec_id (`measure_choice_text`).

    For example "; counted as gross disbursements; other counts: net
    disbursements [spec_…]; other prices: constant prices [spec_…]", the
    choice at most `_PLAN_MEASURE_CHOICE_CAP` characters. Empty when it
    offers none, none fits, or `stated` holds every one.
    """
    if not isinstance(elected, dict):
        return ""
    measure = ElectedMeasure.model_validate(elected)
    counts = measure.other_counts()
    prices = [
        CandidateReading(spec_id=other.spec_id, label=other.label)
        for other in measure.alternatives
        if other.axis == "unit"
    ]
    if all(other.spec_id in stated for other in [*counts, *prices]):
        return ""
    text = measure_choice_text(
        measure.label, counts, other_prices=prices, cap=_PLAN_MEASURE_CHOICE_CAP
    )
    return f"; {text}" if text else ""


def _binding_line(binding: Any) -> str:
    """One evidence binding, naming which requirement's evidence came from which source.

    A pinned dataset requirement carries its own `source_spec_id`, which
    `_field_line` already renders, so its source is readable without this
    line. An unpinned requirement states `source_spec_id` as null, and
    `Workflow.sources` is in the compiler's canonical retrieval order
    (`compiler.compile`'s `_index_operations`) rather than the order
    requirements are declared in, so for those nothing else relates the two.
    """
    if not isinstance(binding, dict):
        return f"- evidence: {_scalar(binding)}"
    requirement_id = _scalar(binding.get("requirement_id"))
    spec_id = _scalar(binding.get("spec_id"))
    step_id = _scalar(binding.get("step_id"))
    return f"- evidence: {requirement_id} from {spec_id} (step {step_id})"


def _scalar(value: Any) -> str:
    """One value as compact text, JSON for anything with structure.

    Non-ASCII characters are written as they are, so a rendered value has as
    many characters as `Plan` counted for it
    (`planner.plan.MAX_PLAN_RECORD_CHARS`).
    """
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str, separators=(",", ":"), ensure_ascii=False)


def _list_text(values: Any) -> str:
    """A list as a comma-joined run of scalars, JSON for anything nested."""
    if not isinstance(values, list):
        return _scalar(values)
    return ", ".join(_scalar(value) for value in values) if values else "(none)"


def _stops(refusal: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Each stop in a replan's `refusal`: the primary's, then its `also_stopped` siblings'."""
    if not isinstance(refusal, dict):
        return []
    also_stopped = refusal.get("also_stopped")
    payloads = [refusal, *(also_stopped if isinstance(also_stopped, list) else ())]
    return [payload for payload in payloads if isinstance(payload, dict)]


def _share_units_refused(stop: dict[str, Any]) -> bool:
    """Whether `stop` is a `share_of` step refusing its two sides on their units.

    `MethodChoiceNeeded`'s shape (`harness.graph.execute`'s `_refusal_shape`) names the
    refusing step's tool by its name on analysis-mcp, which is the verb.
    """
    return stop.get("tool") == OperationKind.SHARE_OF and stop.get("code") in _SHARE_UNIT_CODES


def _earned_by_refusal(refusal: dict[str, Any] | None) -> set[UnsupportedOperation]:
    """The declines a replan's `refusal` earns: one per stop in it, the
    primary's or an `also_stopped` sibling's, whose `code` is in
    `_UNSUPPORTED_BY_RUN_TIME_CODE`. A `share_of` step's unit refusal earns
    none (`_share_units_refused`).

    Only `MethodChoiceNeeded`'s shape (`harness.graph.execute`'s `_refusal_shape`)
    carries a tool's `code` at its top level.
    """
    return {
        _UNSUPPORTED_BY_RUN_TIME_CODE[code]
        for stop in _stops(refusal)
        if isinstance(code := stop.get("code"), str)
        and code in _UNSUPPORTED_BY_RUN_TIME_CODE
        and not _share_units_refused(stop)
    }


def _share_units_repair_sentence(refusal: dict[str, Any] | None) -> str:
    """The repair a replan's message gives each `share_of` step that refused
    its sides on their units, as translation gives it for `SHARE_UNITS_DIFFER`.
    Empty when none did. The list of steps is cut at `MAX_QUESTION_CHARS`, as
    `_avoid_sentence` cuts its list of specs."""
    steps = [stop.get("step_id") for stop in _stops(refusal) if _share_units_refused(stop)]
    if not steps:
        return ""
    named = cut_user_text(", ".join(f"{step!r}" for step in steps), MAX_QUESTION_CHARS)
    return (
        f" To repair the share {named} refused: "
        f"{permitted_repair(CompileIssueCode.SHARE_UNITS_DIFFER)}."
    )


def _facet_repair_sentence(refusal: dict[str, Any] | None) -> str:
    """The repair a replan's message gives each step that refused its sides
    as one measure read from two sources (`_FACET_MISMATCH_CODE`). Empty when
    none did. The list of steps is cut at `MAX_QUESTION_CHARS`, as
    `_share_units_repair_sentence` cuts its own."""
    steps = [
        stop.get("step_id") for stop in _stops(refusal) if stop.get("code") == _FACET_MISMATCH_CODE
    ]
    if not steps:
        return ""
    named = cut_user_text(", ".join(f"{step!r}" for step in steps), MAX_QUESTION_CHARS)
    return (
        f" The step {named} read one measure from two sources on its two sides. To repair "
        "it, give every requirement on that measure the same source, by `source` or "
        "`source_spec_id`, the one either side already holds, and leave every other "
        "requirement's source alone."
    )


def _earned_decline_sentence(earned: Collection[UnsupportedOperation]) -> str:
    """What a replan's message says about the declines its refusal earned. Empty when none."""
    if not earned:
        return ""
    codes = ", ".join(f"`{operation.value}`" for operation in sorted(earned))
    return (
        f" The refusal means no operation computes what that step was asked to, so the "
        f"plan may decline the ask it served in `declined` with code {codes}."
    )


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
    """A spec_id a refusal names as refused, its code, and why in the refusal's own words."""

    spec_id: str
    code: str | None
    detail: str


def _refused_specs(refusal: dict[str, Any] | None) -> list[_RefusedSource]:
    """Every `spec_id` a refusal names as refused, and why: the primary's own,
    then each of its `also_stopped` siblings' (`harness.graph.execute`'s `_replan_refusal`),
    in that order.

    Reads `refusal` and each `also_stopped` entry as the opaque per-kind dict
    `_message`'s `elif refusal:` branch already treats them as. A `RediscoveryNeeded`
    names its spec_id at the top level, with why in its nested `refusal.message`;
    a `Refused` `REQUIREMENT_UNMET` names it at the top level too, with why in the
    unit error findings that fault the source (`_one_refused_spec`).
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
# (`compiler.evidence.check_evidence`), so it holds nothing.
_SOURCE_FAULT_CODES = frozenset({EvidenceIssueCode.UNIT_UNVERIFIED.value})


def _one_refused_spec(payload: object) -> list[_RefusedSource]:
    """The spec one refusal payload names as refused, if any.

    A `RediscoveryNeeded` payload names it as it stands. A `Refused` payload names
    it only when an error finding (`_SOURCE_FAULT_CODES`) with no `found` says the
    source states no unit it can read. The detail names every such finding.
    """
    if not isinstance(payload, dict):
        return []
    spec_id = payload.get("spec_id")
    if not isinstance(spec_id, str) or not spec_id:
        return []
    if payload.get("kind") != "refused":
        nested = payload.get("refusal")
        code = nested.get("code") if isinstance(nested, dict) else None
        message = nested.get("message") if isinstance(nested, dict) else None
        detail = message if isinstance(message, str) and message else "refused"
        return [_RefusedSource(spec_id, code if isinstance(code, str) and code else None, detail)]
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
    details = [
        detail for fault in faults if isinstance(detail := fault.get("detail"), str) and detail
    ]
    return [
        _RefusedSource(
            spec_id, EvidenceIssueCode.UNIT_UNVERIFIED.value, "; ".join(details) or "refused"
        )
    ]


def _refused_with_earlier(
    refusal: dict[str, Any] | None, earlier: Sequence[str]
) -> list[tuple[str, str]]:
    """Every spec the executor refused, and why: the ones `refusal` names
    (`_refused_specs`), each once, then each spec_id in `earlier` it does
    not name, refused on an earlier run of the entry."""
    named = {spec.spec_id: spec.detail for spec in _refused_specs(refusal)}
    return [
        *named.items(),
        *((spec_id, _REFUSED_EARLIER) for spec_id in earlier if spec_id not in named),
    ]


def _avoid_sentence(refused: list[tuple[str, str]]) -> str:
    """The sentence naming every spec the executor refused, which the planner
    must not propose again."""
    if not refused:
        return ""
    if len(refused) == 1:
        spec_id, detail = refused[0]
        detail = cut_user_text(detail, MAX_QUESTION_CHARS)
        return (
            f" Do not propose {spec_id!r} as a source again -- the executor refused it ({detail})."
        )
    named = "; ".join(f"{spec_id!r} ({detail})" for spec_id, detail in refused)
    named = cut_user_text(named, MAX_QUESTION_CHARS)
    return f" Do not propose any of these sources again -- the executor refused each: {named}."


def _section(title: str, body: dict[str, Any] | None) -> str:
    return f"\n{title}:\n{json.dumps(body)}\n" if body else ""


__all__ = [
    "PlannerAdapter",
    "PlannerAdapterError",
    "PlannerEntry",
    "RunEnd",
    "as_authored",
    "open_entry",
    "pin_sources",
]
