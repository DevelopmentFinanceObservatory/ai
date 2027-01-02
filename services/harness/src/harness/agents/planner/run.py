"""The minimal planner's run: a Pydantic AI run over the planner's Gemini model.

`run_minimal_planner` renders the brief (`harness.agents.planner.prompt.brief`), then calls the
model with the instruction and the three tools until a program compiles, the user
is asked, or the run gives up:

- `plan` parses the draft program (`harness.agents.planner.draft.model.Draft`), resolves through
Search
  the years of each read no reading serves and that states none, lowers the program
  (`harness.agents.planner.draft.lower.lower`), and runs production's proposal chain on it:
  admission, translation and compiling (`harness.agents.planner.tools.propose_and_translate`). Each
  call is a whole program: a first draft on a state holding no plan, or on an amendment a patch
  replacing the plan the user changed (`on_record`). A compiled program ends the run
  with no further model call. Otherwise the call answers every problem found at that
  stage at once, each as `{step, field, code, say, fix}`, at most `MAX_PROBLEMS`. A
  problem whose one fix is the step without the fields it may not state, or a read with
  the `last` of the read it is paired with, is applied by the server, which records it under `server_set`. A second `plan` call in one
  generation is refused unread. After `MAX_PLAN_CALLS` first calls that did not
  compile, the run ends on a typed refusal. A program of declines with no steps, which
  lowering takes only where they cover every ask, goes to admission as a plan stating
  no requirement; where admission finds every decline earned it answers
  `ProblemCode.NOTHING_TO_PLAN`, which ends the run refused on that answer, naming
  the declined asks. The first time a run declines an ask for a reason no code states,
  with a `plan` call left, the answer asks for the steps or the same decline again
  (`_Run._unexplained`), beside the draft's other problems; a draft that compiled is kept,
  and is the run's plan where no later one compiles (`_Compiled`). A translation whose referral closes the entry
  (`harness.agents.planner.entry_ends.closing_refusal`: a failure repeated, an internal one, or one
  past a bound of the turn's budget) ends the run refused on that refusal. A
  proposal refused because Search left out a scope choice the read's words state
  (`harness.pipeline.translation.stated_drop`) shows the model no problem: the run puts the question
  to the user in code and ends asked, or, where a question this turn named the same
  drops, ends refused on them (`_Run._stated_drop`).
- `get_skill` reads a page through data-mcp (`harness.pipeline.surface.skills.read_skill_page`), and
  the run records which generation asked for it.
- `ask_user` takes one question and stores it as the planner's pending ask, in the
  shape the planner node pauses on (`harness.agents.planner.tools.ask_user`): its question as the
  message, an option naming a spec_id as a candidate, any other option by label.
  An accepted ask ends the run. A second `ask_user` call in one generation is refused
  unread, whatever became of the first: the user answers one question at a time.

On an amendment the run drafts the whole program again, from the prior program as a
draft, or, where the draft vocabulary cannot state it, from the prior plan's card
steps in words (`replanned`). A `plan` call with `new_question` and no steps ends the
run as a hand-back: nothing is recorded, and the run names the words to hand on, the
user's answer on a run that resumed on one, else the change. A program that declines
an ask the prior plan answered is not offered: the run ends refused, and the prior
plan stays the one pending.

The user's picks on the prior program travel on its steps (`carried_picks`). On a
repair or a pick's replan, a draft making a picked share a share of one total, which
holds no picked share denominator, ends the run refused,
`ProblemCode.USER_PICK_NOT_HELD`, naming the steps (`scope_picks_not_held`). On an
amendment such a draft is answered once naming the pick, as a picked step the draft
leaves out is; sent again, it is the change asking for one total, and the pick goes.

A generation that calls no tool is answered once with `NO_CALL_NUDGE`; a second
ends the run refused, `no_call`. Admission's and translation's refusals are said in
the draft's vocabulary (`harness.agents.planner.prompt.refusals`), naming the draft step a lowered
requirement came from.

Every generation is streamed, and its seconds and token counts are recorded. A
generation the turn's budget (`harness.turn.budget.current_turn_budget`) closes while
the run is going ends it refused, on the code of the bound that closed it. The budget
closes a generation only where the client's stream is kept to it
(`harness.agents.models.gemini_wire.GeminiStream`), as the planner served in Studio is
(`harness.agents.host.adapter`).
"""

from __future__ import annotations

import copy
import logging
import os
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, Literal

from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from common.mcp.search_gap import Gap
from common.telemetry.tracing import current_trace_id
from google.genai import Client, types
from pydantic import ValidationError
from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage
from pydantic_ai.tool_manager import ToolManager

from harness.agents.models.gemini_agent import declared_tool
from harness.agents.models.gemini_model import gemini_model
from harness.agents.models.gemini_wire import StreamResumedError, added_usage, resumed_over_output
from harness.agents.models.settings import agent_thinking_config
from harness.agents.models.usage import log_usage
from harness.agents.planner import tools as planner_tools
from harness.agents.planner.asks import (
    AskOutcome,
    SentDraft,
    ask_outcomes,
    refused_asks,
    soundest,
    with_why,
)
from harness.agents.planner.call import Step
from harness.agents.planner.carried import (
    DECLARED,
    MAX_PROBLEMS,
    PROBLEMS,
    SECOND_ASK,
    EntryKind,
    GetSkillArguments,
    answered_asks,
    card_lines,
    entry_kind,
    fixed_options,
    handed_back,
    lowered_draft,
    mapping,
    patched_whole,
    problems_answer,
    proposal_arguments,
    replacing,
    requirement_problems,
    scope_picks_not_held,
    search_part,
    unknown_tool,
    validation_problems,
    warned_steps,
)
from harness.agents.planner.draft.left_asks import EntryAsks, as_briefed, as_drafted
from harness.agents.planner.draft.lower import Lowered, unexplained_declines
from harness.agents.planner.draft.model import (
    LATEST,
    Draft,
    Op,
    Readings,
    asks_served,
    note_name_referral,
    note_step,
    picked_candidates,
    raw_steps,
    session_steps,
    year_of,
)
from harness.agents.planner.draft.model import Step as DraftStep
from harness.agents.planner.draft.paired_years import (
    LAST_NOT_SHARED,
    shares_apart,
    with_unnamed_years_moving,
)
from harness.agents.planner.draft.program import load_program, store_program
from harness.agents.planner.entry_ends import closing_refusal, failed_tool_answer, referral_of
from harness.agents.planner.prompt.brief import Brief, render_brief
from harness.agents.planner.prompt.choices import choice_question, choices, hold_sources
from harness.agents.planner.prompt.declaration import NOT_RUN, PLAN_NAME, declarations
from harness.agents.planner.prompt.instruction import INSTRUCTION
from harness.agents.planner.prompt.refusals import (
    USER_WHY,
    WORDS,
    admission_problems,
    draft_step,
    no_series_words,
    problem,
    tool_problem,
    translation_problems,
)
from harness.agents.planner.pydantic_run import (
    PlannerAnswers,
    PlannerDeps,
    PlannerItem,
    PlannerResponse,
    gemini_planner,
    run_planner,
)
from harness.agents.planner.reads.reading_pins import HeldReadings, pin_sources
from harness.agents.planner.reads.source_reads import run_together
from harness.agents.planner.submit.chain import Proposal, refused_in_force
from harness.agents.planner.tools import PROPOSE_PLAN
from harness.agents.planner.translate.tool import Translate
from harness.cards.plan_card.sentence_tables import StopCode, referral_reason
from harness.cards.records.chips import named_spec_ids
from harness.cards.records.search import newest_per_spec_id
from harness.pipeline.compilation.issues import CompileIssueCode
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.evidence.named_prices import prices_for_data
from harness.pipeline.results import Outcome, ProblemCode
from harness.pipeline.stated_scope import (
    StatedScopeReader,
    settle_stated_scope_read,
    years_named,
)
from harness.pipeline.surface.skills import read_skill_page
from harness.pipeline.surface.tool_surface import ToolSurface, ToolSurfaceUnavailableError
from harness.pipeline.translation.discovery.deadline import search_within_entry
from harness.pipeline.translation.discovery.resolution import refusal_retryable
from harness.pipeline.translation.referral import ReferralKind
from harness.pipeline.translation.stated_drop import (
    asked_before,
    clear_stated_drop,
    load_stated_drop,
    note_asked,
)
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.answer import answered_gap, served_years
from harness.plan.state.held_plan import load_plan, save_plan
from harness.plan.state.plan_slots import (
    AMENDMENT_ENTRY_SLOT,
    ASKS_SLOT,
    DECLINE_REASONS_SLOT,
    EDITED_PRICES_SLOT,
    FOUND_SOURCES_SLOT,
    ONE_SECTOR_REASON,
    PICKS_WARNED_ONE_TOTAL_SLOT,
    PICKS_WARNED_SLOT,
    PIN_SOURCES_SLOT,
    PLAN_ROUNDS_SLOT,
    PLANNED_SPECS_SLOT,
    READ_GAPS_SLOT,
    UNSPLIT_SECTOR_REASON,
    UNSTATED_REASON,
    YEARS_APART_REASON,
    clear_plan,
    windowed_origins,
)
from harness.plan.state.slot import Slot
from harness.plan.texts import ASK_USER_NAME, GET_SKILL_NAME
from harness.settings import ThinkingLevelName
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.price_gate import plan_prices
from harness.turn.slots.asks import AskQuestion
from harness.turn.slots.keys import ORCHESTRATOR_BRIEF_SLOT

logger = logging.getLogger(__name__)

# A spec id as text states it.
_SPEC_ID = re.compile(r"spec_[0-9a-f]{32}")
# The most `plan` calls one run makes before it refuses.
MAX_PLAN_CALLS = 3
# The most generations one run makes, skill reads included.
MAX_GENERATIONS = 6
# The longest a `bad_question` problem quotes of the validation's text.
_SAY_CHARS = 300
# What a generation that called no tool is answered with, once.
NO_CALL_NUDGE = "Call plan. To decline every ask, send each in declined, with no reads or steps."
# The answer to a call made after an earlier call of its response ended the run. The
# run sends no further request, so the model never reads it.
RUN_ENDED: dict[str, Any] = {"outcome": NOT_RUN}
# The name the planner's runs, spans and usage lines carry.
MINIMAL_AGENT_NAME = "dfo_minimal_planner"

# How a run ended: a compiled program, a question for the user, a new question
# handed back, or a refusal.
type Ending = Literal["compiled", "asked", "new_question", "refused"]
# Why a run whose tool raised ended, the tool named on its record (`MinimalRun.failed_tool`).
TOOL_FAILED = "tool_failed"
# Why a run whose `MAX_PLAN_CALLS` `plan` calls compiled nothing ended.
PLAN_CALLS_SPENT = "plan_not_compiled"
# What the answer to a draft says of an ask it declines for a reason no code states.
DECLINE_UNEXPLAINED = "decline_unexplained"
_DECLINE_UNEXPLAINED_TEXT = (
    "Nothing found so far rules these asks out. A step can take the result of another step, "
    "so a share, ratio or difference can be worked out of two changes or two sums. Send the "
    "steps that answer them, or, where no steps can, the same decline again."
)
# Why a program that declines an ask the prior plan answered is not offered.
DECLINED_ANSWERED = "declined_answered_ask"
DECLINED_ANSWERED_TEXT = (
    "The changed plan could not answer every question the plan before it answered, "
    "so the plan before it stands."
)


@dataclass(frozen=True)
class _NoYears:
    """Why Search gives no years for a read that states none: the `gap`, the referral
    `kind` of a call that failed, or, where it found data, years it does not settle
    (`unsettled`), as where several datasets fit."""

    gap: Gap = Gap.UNKNOWN
    kind: ReferralKind = ReferralKind.NO_DATA
    unsettled: bool = False

    def problem(self, step_id: str) -> dict[str, Any]:
        """The problem of the read `step_id`, with why as the user reads it."""
        if self.unsettled:
            say = (
                "Search settles no years for this read. State from and to as years, or read a "
                "listed reading."
            )
            why = "the years to read could not be settled"
            return problem(step_id, "from", "window_unknown", "", remedy=say) | {USER_WHY: why}
        if self.kind is ReferralKind.NO_DATA:
            code = "no_data_found" if self.gap is Gap.NO_DATA else self.gap.value
            say = no_series_words(self.gap)
        else:
            code, say = self.kind.value, WORDS[self.kind.value]
        why = referral_reason(self.kind, gap=self.gap.value)
        return problem(step_id, "measure", code, "", remedy=say) | {USER_WHY: why}


@dataclass(frozen=True)
class Generation:
    """One model call: its number (from 1), seconds to the whole answer, token
    counts as the API reported them, and the tools it called, in order."""

    number: int
    seconds: float
    prompt_tokens: int | None
    cached_tokens: int | None
    output_tokens: int | None
    thinking_tokens: int | None
    called: tuple[str, ...]


@dataclass(frozen=True)
class SkillRead:
    """One `get_skill` call: what it read, the generation that asked for it, and
    the page's text as data-mcp answered."""

    skill_id: str
    path: str | None
    offset: int
    generation: int
    page: str


@dataclass
class MinimalRun:
    """What one run did and how it ended.

    `code` names the refusal of a run that ended `refused`. `plan` is the plan on
    record at the end, compiled when the run ended `compiled`. `translation` is the
    last translation's answer. `drafts` are the `plan` calls' arguments, and
    `second_plans` the indexes in `drafts` of those refused unread as a second `plan`
    call in one generation. `asks` are the `ask_user` calls' arguments. `proposals` holds one entry
    per `plan` call: what it was sent to admission as, with admission's answer (its outcome, code
    and message, and the requirement kinds it sent); for a call answered before admission, that
    answer's outcome and first problem code (`_unadmitted`); `None` for a call cut off before it
    answered. `last_refusal` is the code the last `plan` call counted toward `MAX_PLAN_CALLS`
    was answered with, at whatever stage refused it (`_refusal_code`), `None` where it
    was refused on none; a second call in one generation never sets it.
    `years_apart` holds the asks whose share or ratio a draft was refused for as its amounts
    cover different years (`YEARS_APART_REASON`), and no later draft stated again.
    `ask_outcomes` says, for a run that ended refused, what each ask came to: sound
    in a draft, which it holds, or failed, with the code, the step and why
    (`harness.agents.planner.asks.AskOutcome`, `_Run.judge`), and `sound_part` the draft that
    settles most of them with the asks sound in it, on a first draft where any is
    (`harness.agents.planner.asks.soundest`).
    `problems` counts the codes every `plan` answer listed, and `answers` keeps
    each answer's problems whole, with their `say` and `fix`. `unknown_calls` names
    each call of a tool the planner does not declare, in order, each answered with
    an `unknown_tool` problem. `asked` is the question
    an accepted `ask_user` put to the user. `replanned` marks an amendment drafted
    from the prior plan's card steps, the vocabulary not stating its program.
    `new_question` holds the words a hand-back passes on, and `new_question_in`
    names their message, `amendment` or `answer`. `refusal` is the text a run that
    ended refused leaves the user. `summary` is the mapping a compiled run's `plan`
    call was answered under `summary` (`harness.agents.planner.tools.declare_ready`: the version,
    revision and warnings), as the planner node passes it on. `failed_tool` names the tool
    that raised, ending the run `refused` on `TOOL_FAILED`, and `tool_error` is what it
    raised. `picks_not_held` names the user's picks a draft could not hold, ending
    the run `refused` on `ProblemCode.USER_PICK_NOT_HELD`, by step id. `closing` is
    the refusal that ended the run `refused` on its own code, which ends the entry
    final (`harness.agents.host.adapter.PlannerAdapter._FINAL_CODES`): admission's answer
    to a program declining every ask (`ProblemCode.NOTHING_TO_PLAN`), or what a
    translation's referral ends the entry on
    (`harness.agents.planner.entry_ends.closing_refusal`), such as a failure repeated.
    """

    brief: Brief
    ending: Ending = "refused"
    code: str | None = None
    plan: Plan | None = None
    translation: Mapping[str, Any] | None = None
    generations: list[Generation] = field(default_factory=list)
    skill_reads: list[SkillRead] = field(default_factory=list)
    drafts: list[Mapping[str, Any]] = field(default_factory=list)
    asks: list[Mapping[str, Any]] = field(default_factory=list)
    second_plans: list[int] = field(default_factory=list)
    picks_not_held: list[str] = field(default_factory=list)
    proposals: list[dict[str, Any] | None] = field(default_factory=list)
    last_refusal: str | None = None
    years_apart: tuple[str, ...] = ()
    ask_outcomes: tuple[AskOutcome, ...] = ()
    sound_part: tuple[Draft, tuple[int, ...]] | None = None
    problems: Counter[str] = field(default_factory=Counter)
    answers: list[list[dict[str, Any]]] = field(default_factory=list)
    unknown_calls: list[str] = field(default_factory=list)
    server_set: list[dict[str, str]] = field(default_factory=list)
    lowering_s: float = 0.0
    asked: str | None = None
    replanned: bool = False
    new_question: str | None = None
    new_question_in: Literal["amendment", "answer"] | None = None
    refusal: str | None = None
    summary: dict[str, Any] | None = None
    failed_tool: str | None = None
    tool_error: Exception | None = field(default=None, repr=False)
    closing: dict[str, Any] | None = None


@dataclass
class DraftCall:
    """The `harness.agents.planner.call.PlannerCall` one tool call of the run is served under.

    The session's history it reads is the steps the entry keeps in its state
    (`harness.agents.planner.draft.model.session_steps`): each combination refusal admission gave,
    each ask the user was put, and the user's answer to it."""

    state: dict[str, Any]
    call_id: str | None = None

    def steps(self) -> Sequence[Step]:
        return session_steps(self.state)

    def records_read(self) -> int:
        """The draft session's step count: a plan this call records is read at it
        (`harness.agents.planner.call.PLAN_READ_STATE_KEY`), on the clock its steps are numbered on
        (`harness.agents.planner.draft.model.session_steps`)."""
        return len(session_steps(self.state))


def takes_searched_years(step: DraftStep) -> bool:
    """Whether `step` is a read no reading serves whose years Search's window settles:
    one that leaves an end out, or counts it from `latest`, or counts its
    latest years (`last`)."""
    fixed = all(end is not None and end.isdigit() for end in (step.from_, step.to))
    return step.op is Op.READ and step.spec is None and step.measure is not None and not fixed


def with_window(step: DraftStep, window: tuple[int, int]) -> DraftStep:
    """`step` with each end it leaves out taken from `window`, the years Search finds
    for it, and each it counts from `latest` counted back from the
    window's end. The latest years it counts (`last`) are the window's own last ones."""
    if step.last is not None:
        start = max(window[0], window[1] - step.last + 1)
        years = {"from_": str(start), "to": str(window[1]), "last": None}
        return step.model_copy(update=years)

    def bound(text: str | None, default: int) -> str:
        if text is None:
            return str(default)
        year = year_of(text, latest=window[1])
        return text if year is None else str(year)

    return step.model_copy(
        update={"from_": bound(step.from_, window[0]), "to": bound(step.to, window[1])}
    )


# A step stating no id, as `harness.agents.planner.carried.validation_problems` names it.
_UNNAMED_STEP = re.compile(r"(?:reads|steps)\[\d+\]")
_STEP_FIELDS = frozenset(name.rstrip("_") for name in DraftStep.model_fields)


def problem_place(said: Mapping[str, Any], drafts: Sequence[Mapping[str, Any]]) -> str:
    """Where the problem `said` lies in the last of `drafts`, in no words of the model's:
    the step's place, reads first, and the field where a step declares one of that name."""
    step = str(said["step"])
    if not step:
        place = "the plan"
    elif _UNNAMED_STEP.fullmatch(step):
        place = step
    else:
        sent = (raw_steps(drafts[-1]) if drafts else None) or ()
        ids = [str(raw.get("id")) if isinstance(raw, Mapping) else None for raw in sent]
        place = f"step {ids.index(step) + 1}" if step in ids else "a step it does not hold"
    return f"{place}.{said['field']}" if said["field"] in _STEP_FIELDS else place


def stated_years(draft: Draft) -> str:
    """The years each step of `draft` states, by the step's place and operation. A bound
    that is no year is `?`: it and the step's id are words that can quote the user."""

    def bound(text: str) -> str:
        return text if text.isdigit() or LATEST.match(text) else "?"

    said = []
    for place, step in enumerate(draft.steps, 1):
        years = [f"last={step.last}"] if step.last is not None else []
        ends = (("from", step.from_), ("to", step.to))
        years += [f"{name}={bound(text)}" for name, text in ends if text is not None]
        if years:
            said.append(f"{place} {step.op}({', '.join(years)})")
    return "; ".join(said) or "none"


def lowered_years(requirements: Sequence[Mapping[str, Any]]) -> str:
    """The years each of `requirements` keeps, by its place and kind, each that follows the
    newest year with the years it lies from it:
    `1 dataset(2021..2025, open); 2 filter(gte 2021@-4, lte 2025@0)`."""

    def year(value: object, relative: Mapping[str, Any] | None) -> str:
        return f"{value}@{relative['offset']}" if relative else str(value)

    kept = []
    for place, requirement in enumerate(requirements, 1):
        years: list[str] = []
        if (period := requirement.get("period")) is not None:
            years.append(f"{period['start']}..{period['end']}")
            years += ["open"] if requirement.get("period_end_open") else []
        if requirement.get("window_start") is not None:
            rolling = requirement.get("rolling") or {}
            ends = (year(requirement[n], rolling.get(n)) for n in ("window_start", "window_end"))
            years.append("..".join(ends))
        years += [
            f"{predicate['op']} {year(predicate['year'], predicate.get('rolling'))}"
            for predicate in requirement.get("predicates") or ()
            if predicate["kind"] == "period_threshold"
        ]
        if years:
            kept.append(f"{place} {requirement['kind']}({', '.join(years)})")
    return "; ".join(kept) or "none"


def note_answer(
    state: dict[str, Any], text: str, *, reply: Mapping[str, Any] | None = None
) -> None:
    """Note the user's `text` as the answer to the last ask the session's steps hold:
    the option or candidate whose label or id it states, else their own words.
    `reply` is the answer as Studio sends it to the ask's one question
    (`harness.turn.slots.asks.resume_answers`, `q1`), noted as it stands where given."""
    asked = next((step for step in reversed(session_steps(state)) if step.kind == "call"), None)
    if asked is None:
        return
    if reply is not None:
        note_step(
            state,
            Step(
                kind="answer",
                call_id=asked.call_id,
                args=asked.args,
                body={"result": {"answers": {"q1": dict(reply)}}},
            ),
        )
        return
    args = asked.args or {}
    said = text.strip().casefold()
    offered = [
        *((str(o.get("id") or o["label"]), o) for o in args.get("options") or ()),
        *((str(c["spec_id"]), c) for c in args.get("candidates") or ()),
    ]
    picked = next(
        (
            choice
            for choice, option in offered
            if said in {choice.casefold(), str(option.get("label") or "").casefold()}
        ),
        None,
    )
    answer = (
        {"kind": "option", "spec_id": picked}
        if picked is not None
        else {"kind": "text", "text": text}
    )
    note_step(
        state,
        Step(
            kind="answer",
            call_id=asked.call_id,
            args=asked.args,
            body={"result": {"answers": {"q1": answer}}},
        ),
    )


def _save_pin_sources(state: dict[str, Any], held: HeldReadings) -> None:
    """Write the entry's pin sources (`harness.plan.state.plan_slots.PIN_SOURCES_SLOT`,
    `_pin_sources`).
    The rest of the entry's opening is `harness.agents.host.answers.open_entry`'s."""
    PIN_SOURCES_SLOT.write(state, _pin_sources(state, held))


def _pin_sources(state: dict[str, Any], held: HeldReadings | None = None) -> dict[str, Any]:
    """A pin source for each spec_id the newest reading of each spec id names, in the
    order the brief lists readings (`newest_per_spec_id`), less those a run refused
    that no later search lifted, by `harness.agents.planner.reads.reading_pins.pin_sources`, the
    derivation the draft vocabulary's readings share
    (`harness.agents.planner.draft.model.Readings.from_state`). A pin of a reading the brief holds
    back (`harness.agents.planner.prompt.brief.listed_readings`) admits as one it lists does. `held`
    are the readings `state` holds (`harness.agents.planner.reads.reading_pins.HeldReadings`), read
    from `state` when not given."""
    held = held if held is not None else HeldReadings.from_state(state)
    named = list(
        dict.fromkeys(
            spec_id
            for reading in newest_per_spec_id(held.readings)
            for spec_id in named_spec_ids(reading)
        )
    )
    return pin_sources(state, held, named, excluded=refused_in_force(state, held.readings))


def _referenced_spec_ids(
    state: dict[str, Any],
    *,
    prior_plan: Plan | None,
    prior_program: Draft | None,
    resuming: bool,
) -> frozenset[str]:
    """The spec ids live state references, whose readings the brief lists whatever
    their age (`harness.agents.planner.prompt.brief.listed_readings`): each the plan being changed
    pins, a windowed copy also by the spec id it copies
    (`harness.plan.state.plan_slots.windowed_origins`); on an entry `resuming` on the user's answer,
    each candidate the ask it answers offered, the last the session's steps hold, which
    `note_answer` answers; and each candidate the user picked answering an earlier ask
    (`harness.agents.planner.draft.model.picked_candidates`); and each the orchestrator's brief
    names, as it names the user's choice of one."""
    held = (
        next((step for step in reversed(session_steps(state)) if step.kind == "call"), None)
        if resuming
        else None
    )
    offered = {
        str(candidate["spec_id"])
        for candidate in ((held.args or {}).get("candidates") or () if held else ())
        if isinstance(candidate, Mapping) and candidate.get("spec_id")
    }
    stated = {
        str(step.spec) for step in (prior_program.steps if prior_program else ()) if step.spec
    }
    stated |= {
        requirement.source_spec_id
        for requirement in (prior_plan.evidence_requirements if prior_plan else ())
        if isinstance(requirement, DatasetRequirement) and requirement.source_spec_id
    }
    origins = windowed_origins(state)
    return frozenset(
        stated
        | {origins[spec_id] for spec_id in stated if spec_id in origins}
        | offered
        | set(picked_candidates(state))
        | set(_brief_spec_ids(state))
    )


async def run_minimal_planner(
    state: dict[str, Any],
    *,
    client: Client,
    model: str,
    thinking_level: ThinkingLevelName,
    tools: ToolSurface,
    translate: Translate,
    skill_descriptions: Mapping[str, str],
    stated_scope: StatedScopeReader | None = None,
    prior_plan: Plan | None = None,
    prior_program: Draft | None = None,
    change: str | None = None,
    answered: tuple[str, str] | None = None,
    reply: Mapping[str, Any] | None = None,
    problems: Sequence[Mapping[str, Any]] = (),
    records: list[MinimalRun] | None = None,
    emit: Callable[[PlannerItem], None] | None = None,
    content_on_spans: bool = False,
    conversation_id: str | None = None,
) -> MinimalRun:
    """Draft a plan for the question `state` holds, a planner entry's session state
    after the orchestrator's hand-off (`harness.graph.nodes.planning.plan_start`), once the
    entry has opened it (`harness.agents.host.adapter.PlannerAdapter.__call__`: the
    round count, the amendment mark, the held pick, the earned declines, the first
    draft's clearing, and the context a discovery call reads).

    On an amendment, `change` is the user's words, `prior_plan` the plan they
    changed and `prior_program` that plan as a draft, when the draft vocabulary states
    it; the run drafts the whole program again, from the card's steps in words where
    `prior_program` is `None`. `answered` is the question an earlier run asked and the user's
    answer to it, for the run that resumes on it, and `reply` that answer as Studio sent
    it, where it did (`note_answer`). `problems` are the problems a repair entry is
    asked to fix, shown in the brief. The user's picks on the card travel on the steps
    of `prior_program` they belong to (`harness.agents.planner.draft.model.Step.picked`), and the
    server carries them to each draft by step id (`carried_picks`).

    `tools` serves `get_skill`, Search for a read no reading serves, and the source
    reads admission asks for; `translate` is production's translation
    (`harness.agents.planner.translate.tool.build_translate`). `skill_descriptions`
    gives each skill's description by id, for the brief. `stated_scope` reads the
    provider scope the user's words state, which admission reads. `records`, when
    given, gets the run's record before its first generation, so a caller the run
    raises to, or whose time limit cancels it, still holds what it did.

    The run is a Pydantic AI run (`harness.agents.planner.pydantic_run.run_planner`) on the
    planner's model (`harness.agents.models.gemini_model.gemini_model`): `client` is
    the google-genai client its calls go through, each kept to the turn's budget.
    `emit`, when given, takes each model response with parts as it arrives and the
    answers of its calls once they are in
    (`harness.agents.planner.pydantic_run.PlannerResponse`, `PlannerAnswers`), for
    Studio's status lines. The run traces as Pydantic AI's instrumentation does, its
    spans carrying the messages with `content_on_spans`, and naming
    `conversation_id`.

    A new question hands back `change` only on an entry the user's own words opened
    (`harness.plan.state.plan_slots.AMENDMENT_ENTRY_SLOT`): a pick's change on the plan card is the
    server's sentence (`harness.agents.host.answers.pick_change`).
    """
    referenced = _referenced_spec_ids(
        state,
        prior_plan=prior_plan,
        prior_program=prior_program,
        resuming=answered is not None,
    )
    # Kept before the run can end with no program sent.
    _keep_planned(state, _brief_spec_ids(state))
    # The conversation's readings, validated once, and one index of the blocks
    # earlier turns stored, which the pin sources, the brief's list and lowering's
    # readings all read, and the reads of the blocks admission's prices make.
    held = HeldReadings.from_state(state)
    with held.current():
        _save_pin_sources(state, held)
        if answered is not None:
            note_answer(state, answered[1], reply=reply)
        replanned = prior_plan is not None and prior_program is None
        brief = render_brief(
            state,
            referenced=referenced,
            skill_descriptions=skill_descriptions,
            prior_program=prior_program,
            prior_lines=card_lines(prior_plan) if replanned and prior_plan is not None else (),
            change=change,
            problems=problems,
            answered=answered,
            held=held,
        )
    run = _Run(
        state=state,
        client=client,
        model=model,
        thinking_level=thinking_level,
        tools=tools,
        translate=translate,
        stated_scope=stated_scope,
        record=MinimalRun(brief=brief, replanned=replanned),
        emit=emit,
        content_on_spans=content_on_spans,
        handed_back=handed_back(change if AMENDMENT_ENTRY_SLOT.read(state) else None, answered),
        prior_plan=prior_plan,
        prior_answered=answered_asks(prior_plan),
        prior_reasons=DECLINE_REASONS_SLOT.read(state),
        prior_program=prior_program,
        entry_asks=EntryAsks.of(state),
        kind=entry_kind(state),
        conversation_id=conversation_id,
    )
    if records is not None:
        records.append(run.record)
    try:
        await run.drive()
    except Exception:
        if run.compiled is None:
            raise
        # The model could not be asked again; the draft it compiled stands.
        logger.exception("the planner stopped after a draft compiled")
        run.end("refused", TOOL_FAILED)
    finally:
        run.entry_asks.settle(state, planned=run.record.ending == "compiled")
    await run.judge()
    return run.record


def _keep_planned(state: dict[str, Any], spec_ids: Sequence[str]) -> None:
    """Add `spec_ids` to the series the turn plans with (`PLANNED_SPECS_SLOT`)."""
    if spec_ids:
        held = PLANNED_SPECS_SLOT.read(state)
        PLANNED_SPECS_SLOT.write(state, list(dict.fromkeys([*held, *spec_ids])))


def _brief_spec_ids(state: Mapping[str, Any]) -> list[str]:
    """The spec ids the orchestrator's brief names, in its order."""
    return _SPEC_ID.findall(str(ORCHESTRATOR_BRIEF_SLOT.read(state) or ""))


def _specs_read(draft: Draft) -> list[str]:
    """The spec id of each reading `draft` reads, once."""
    return list(dict.fromkeys(step.spec for step in draft.steps if step.spec is not None))


@dataclass(frozen=True)
class _PicksNotHeld:
    """The user's picks a draft cannot hold (`scope_picks_not_held`)."""

    picks: tuple[str, ...]


@dataclass(frozen=True)
class _Compiled:
    """A compiled draft whose unexplained declines the model is asked about, as it stood:
    the turn's state, the draft as stored beside its plan, and what the run records of it."""

    state: Mapping[str, Any]
    program: Draft | None
    numbers: dict[int, int]
    translation: Mapping[str, Any] | None
    summary: dict[str, Any] | None


@dataclass
class _Run:
    state: dict[str, Any]
    client: Client
    model: str
    thinking_level: ThinkingLevelName
    tools: ToolSurface
    translate: Translate
    stated_scope: StatedScopeReader | None
    record: MinimalRun
    # Takes each model response and each response's answers as the run has them.
    emit: Callable[[PlannerItem], None] | None
    # Whether the run's spans carry its messages.
    content_on_spans: bool
    # The words a new question hands back and the message they are, `None` on an
    # entry no change of the user's opened.
    handed_back: tuple[str, Literal["amendment", "answer"]] | None
    # The plan the user's change amends, `None` on a first draft.
    prior_plan: Plan | None
    # The asks, by text, the prior plan answered.
    prior_answered: frozenset[str]
    # The asks the entry opened on and those left out, which a draft may answer.
    entry_asks: EntryAsks
    ended: bool = False
    # Whether a generation that called no tool was answered with `NO_CALL_NUDGE`.
    nudged: bool = False
    # The plan the user's change amends as a draft, whose steps carry the user's picks.
    prior_program: Draft | None = None
    # Who opened the entry (`entry_kind`), read once as the run starts.
    kind: EntryKind = "repair"
    conversation_id: str | None = None
    # The step ids of the last program `plan` was sent, to name a problem's step by.
    draft_ids: tuple[str, ...] = ()
    # Why each share of the last program lowered answers no party apart
    # (`harness.agents.planner.draft.lower.Lowered.unkeyed`).
    unkeyed: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    # That program as it was sent, for the steps a refusal is said about.
    draft: Draft | None = None
    # Why the last program lowered declines each ask no code explains
    # (`harness.agents.planner.draft.lower.Lowered.reasons`), and why the prior plan does.
    decline_reasons: Mapping[int, str] = field(default_factory=dict)
    prior_reasons: Mapping[int, str] = field(default_factory=dict)
    # The asks whose unexplained decline an answer has asked about (`_unexplained`), and
    # the compiled draft kept while the model answers. A run resumed on the user's answer
    # opens with neither, since its model reads none of the earlier run's answers.
    questioned: set[int] = field(default_factory=set)
    compiled: _Compiled | None = None
    # Each program `plan` was sent, with what refused it, for the asks' outcomes.
    sent: list[SentDraft] = field(default_factory=list)
    # The asks each step of the last program serves (`asks_served`).
    serves: Mapping[str, Sequence[int]] = field(default_factory=dict)
    # The last program lowered, exactly as `lower` took it, which a compiled run
    # stores beside its plan (`harness.agents.planner.draft.program.store_program`).
    program: Draft | None = None
    # The picked steps the answers of the response being answered name as dropped,
    # by the state key of the reason (a step left out, a share of one total), warned
    # of once the model reads those answers (`warn`).
    warning: dict[Slot[Sequence[str] | None, Sequence[str]], set[str]] = field(default_factory=dict)
    # Whether one of the calls of the response being answered was `plan` or `ask_user`.
    planned: bool = False
    asked: bool = False
    # The state as the response's calls found it, for the keys they wrote.
    before: dict[str, Any] = field(default_factory=dict)
    # When the current model call's first attempt started, and the usage its last
    # attempt reported.
    started: float | None = None
    usage: types.GenerateContentResponseUsageMetadata | None = None

    def end(self, ending: Ending, code: str | None = None) -> None:
        """End the run. An amendment that asked or was refused leaves the plan the user
        changed on record, as the plan they hold, in place of whatever patch of it
        admission last saw (`patched_whole`). A run refused after a draft compiled ends
        on that draft's plan (`_Compiled`)."""
        if ending == "refused" and self.compiled is not None:
            self._restore(self.compiled)
            return
        if self.prior_plan is not None and ending in ("asked", "refused"):
            save_plan(self.state, self.prior_plan)
            DECLINE_REASONS_SLOT.write(self.state, self.prior_reasons)
        self.ended = True
        self.record.ending = ending
        self.record.code = code
        self.record.plan = load_plan(self.state)
        asks = ASKS_SLOT.read(self.state)
        self.record.years_apart = tuple(
            asks[ask]
            for ask, gap in sorted(READ_GAPS_SLOT.read(self.state).items())
            if gap == YEARS_APART_REASON and ask < len(asks)
        )

    def _compiled(self, answer: Mapping[str, Any]) -> dict[str, Any]:
        """End the run on the draft `answer` compiled, or keep it and ask about its
        unexplained declines, for the run to end on where no later draft compiles."""
        translation, summary = mapping(answer.get("translation")), mapping(answer["summary"])
        if unexplained := self._unexplained():
            self.compiled = _Compiled(
                state=copy.deepcopy(dict(self.state)),
                program=self.program,
                numbers=dict(self.entry_asks.numbers),
                translation=translation,
                summary=summary,
            )
            clear_plan(self.state)
            return self._answer(unexplained)
        self._end_compiled(translation, summary)
        return {"outcome": Outcome.OK.value}

    def _restore(self, kept: _Compiled) -> None:
        """End the run compiled on the draft `kept`, its state in place of what later
        drafts wrote, and none of their refusals on the record."""
        self.compiled = None
        clear_plan(self.state)
        clear_stated_drop(self.state)
        self.state.update(kept.state)
        self.program = kept.program
        self.entry_asks.numbers = kept.numbers
        self.record.closing = None
        self.record.refusal = None
        self.record.picks_not_held = []
        self._end_compiled(kept.translation, kept.summary)

    def _end_compiled(
        self, translation: Mapping[str, Any] | None, summary: dict[str, Any] | None
    ) -> None:
        """End the run on the compiled plan the state holds."""
        self.record.translation = translation
        self.record.summary = summary
        self.end("compiled")
        if self.record.plan is not None and self.program is not None:
            # The next entry on this plan edits this program.
            store_program(self.state, self.record.plan, self.program)
            PLANNED_SPECS_SLOT.write(self.state, _specs_read(self.program))

    async def drive(self) -> None:
        """Run the planner until a program compiles, the user is asked, or the run
        gives up. A response with no call ends a Pydantic AI run; the first is answered
        with `NO_CALL_NUDGE` by a run that goes on from the first's messages, so the
        model reads it as the next user turn."""
        budget = current_turn_budget.get()
        if budget is not None and budget.closed is not None:
            # No call goes to the model past a closed bound.
            self.end("refused", str(budget.closed["code"]))
            return
        model = gemini_model(
            self.model,
            client=self.client,
            budget=budget,
            before_request=self._before_request,
            after_response=self._after_response,
            role="minimal_planner",
        )
        planner = gemini_planner(
            [
                declared_tool(
                    self._tool(declaration.name or ""),
                    name=declaration.name or "",
                    declaration=declaration,
                )
                for declaration in declarations()
            ],
            instruction=INSTRUCTION,
            thinking=agent_thinking_config(self.thinking_level),
            name=MINIMAL_AGENT_NAME,
            include_content=self.content_on_spans,
            unknown=unknown_tool,
        )
        deps = PlannerDeps()
        prompt = self.record.brief.text
        history: list[ModelMessage] = []
        while True:
            messages: list[ModelMessage] = []
            try:
                with ToolManager.parallel_execution_mode("sequential"):
                    async with aclosing(
                        run_planner(
                            planner,
                            deps,
                            brief=prompt,
                            model=model,
                            conversation_id=self.conversation_id,
                            history=history,
                            messages=messages,
                        )
                    ) as items:
                        async for item in items:
                            self._take(item, deps, budget)
            except Exception as exc:
                if resumed_over_output(exc):
                    raise StreamResumedError(str(exc)) from exc
                raise
            if self.ended:
                return
            # The run ended on a response that called no tool.
            if self.nudged:
                self.end("refused", "no_call")
                return
            if len(self.record.generations) >= MAX_GENERATIONS:
                self.end("refused", "generations_spent")
                return
            self.nudged = True
            history, prompt = messages, NO_CALL_NUDGE

    async def judge(self) -> None:
        """Record what each ask came to (`MinimalRun.ask_outcomes`) on a run that ended
        without a plan. An entry changing a plan records only the asks its last draft was
        refused on, since its drafts are admitted as patches of that plan. A run stopped by
        the turn's budget, by a tool that raised or by a pick it cannot hold records none."""
        record = self.record
        if record.ending != "refused" or record.picks_not_held:
            return
        for each in self.sent:
            # Every draft is judged by the numbers of the brief, which its left-out asks keep
            # from one draft to the next.
            each.problems = as_briefed(each.problems, each.numbers)
            if each.draft is not None and each.numbers:
                each.draft = as_drafted(each.draft, each.numbers)
        budget = current_turn_budget.get()
        if record.failed_tool is not None or (budget is not None and budget.closed is not None):
            return
        if self.prior_plan is not None:
            own = range(len(self.entry_asks.asks))
            record.ask_outcomes = tuple(o for o in refused_asks(self.sent) if o.ask in own)
            return

        async def admit(state: dict[str, Any], arguments: dict[str, Any]) -> Mapping[str, Any]:
            return await planner_tools.propose_reading_sources(
                DraftCall(state), arguments, surface=self.tools, stated_scope=self.stated_scope
            )

        record.ask_outcomes = await ask_outcomes(self.sent, self.state, admit)
        record.sound_part = await soundest(record.ask_outcomes, self.sent, self.state, admit)

    def _take(self, item: PlannerItem, deps: PlannerDeps, budget: TurnBudget | None) -> None:
        """Read one item of the Pydantic AI run: a model response, or its calls'
        answers. A closed bound of the turn's budget, a spent generation or `plan`
        count, or a call that ended the run stops it before the next request."""
        if isinstance(item, PlannerResponse):
            self._responded(item)
            if budget is not None and budget.closed is not None:
                self.end("refused", str(budget.closed["code"]))
        else:
            if (
                not self.ended
                and self.planned
                and (len(self.record.drafts) - len(self.record.second_plans) >= MAX_PLAN_CALLS)
            ):
                self.end("refused", PLAN_CALLS_SPENT)
            if not self.ended and len(self.record.generations) >= MAX_GENERATIONS:
                self.end("refused", "generations_spent")
            self.warn()
            self._answered(item)
        if self.ended:
            deps.end_run()

    def warn(self) -> None:
        """Keep in the state, for the rest of the entry, the picked steps the answers
        just given name as dropped (`warning`, `carried_picks`), where the model reads
        them: a run that ended on the response never sends its answers on."""
        warning, self.warning = self.warning, {}
        if self.ended:
            return
        for slot, steps in warning.items():
            slot.write(self.state, sorted({*warned_steps(self.state, slot), *steps}))

    def _responded(self, response: PlannerResponse) -> None:
        """Record one model call (`Generation`) and hand `emit` its response."""
        usage = self.usage
        started = self.started if self.started is not None else time.perf_counter()
        calls = [part.function_call for part in response.parts if part.function_call]
        self.record.generations.append(
            Generation(
                number=len(self.record.generations) + 1,
                seconds=round(time.perf_counter() - started, 3),
                prompt_tokens=usage.prompt_token_count if usage else None,
                cached_tokens=usage.cached_content_token_count if usage else None,
                output_tokens=usage.candidates_token_count if usage else None,
                thinking_tokens=usage.thoughts_token_count if usage else None,
                called=tuple(call.name or "" for call in calls),
            )
        )
        self.started, self.usage = None, None
        self.planned = False
        self.asked = False
        self.before = dict(self.state)
        if self.emit is not None and response.parts:
            self.emit(response)

    def _answered(self, answers: PlannerAnswers) -> None:
        """Hand `emit` the answers of one response's calls, with the value of each key
        of the state the calls wrote, and whether they ended the run. The calls write the
        state itself, not the run's view of it, so the keys are read against the
        state as the calls found it. A call of a tool the planner does not declare is recorded
        (`unknown_calls`)."""
        self.record.unknown_calls.extend(
            answer.name or "" for answer in answers.answers if answer.name not in DECLARED
        )
        if self.emit is None or not answers.answers:
            return
        written = [
            key
            for key, value in self.state.items()
            if key not in self.before or self.before[key] is not value
        ]
        self.emit(
            PlannerAnswers(
                answers=answers.answers,
                state={key: copy.deepcopy(self.state[key]) for key in written},
                ended=self.ended,
            )
        )

    def _before_request(self) -> None:
        if self.started is None:
            self.started = time.perf_counter()

    def _after_response(
        self, closed_by: StopCode | None, usage: types.GenerateContentResponseUsageMetadata | None
    ) -> types.Content | None:
        del closed_by
        if usage is not None:
            log_usage(MINIMAL_AGENT_NAME, usage)
        # A call `GeminiStream` sent again after a malformed function call reports
        # each attempt; the model call's generation is billed for both.
        self.usage = added_usage(self.usage, usage)
        return None

    def _tool(self, name: str) -> Callable[..., Any]:
        """The function Pydantic AI calls for the tool `name`: its answer, or, once the
        run has ended, `RUN_ENDED`, which the model never reads."""

        async def call(ctx: RunContext[PlannerDeps], **raw: Any) -> dict[str, Any]:
            answer = RUN_ENDED if self.ended else await self._served(name, raw, ctx.tool_call_id)
            if self.ended:
                ctx.deps.end_run()
            return answer

        call.__name__ = name
        return call

    async def _served(self, name: str, args: dict[str, Any], call_id: str | None) -> dict[str, Any]:
        """Answer one call. A tool that raises ends the run refused on `TOOL_FAILED`,
        answered by `harness.agents.planner.entry_ends.failed_tool_answer`."""
        serving = DraftCall(self.state, call_id)
        try:
            if name == PLAN_NAME and self.planned:
                return self._second_plan(args)
            if name == PLAN_NAME:
                self.planned = True
                return await self._plan(args, serving)
            if name == GET_SKILL_NAME:
                return await self._get_skill(args, len(self.record.generations))
            if name == ASK_USER_NAME:
                self.record.asks.append(dict(args))
                return self._ask_user(args, serving)
            return unknown_tool(name, ())
        except Exception as exc:
            # A fault in the system, which no other draft gets past.
            logger.exception("minimal planner tool %s raised trace_id=%s", name, current_trace_id())
            self.record.failed_tool = name
            self.record.tool_error = exc
            self.end("refused", TOOL_FAILED)
            return failed_tool_answer(name, exc)

    async def _plan(self, args: Mapping[str, Any], call: DraftCall) -> dict[str, Any]:
        """Answer one `plan` call, and give it its entry in `MinimalRun.proposals`.
        The plan an earlier call recorded is cleared first, so a run ending on this
        call holds this call's plan or none. A call cut off before it answered, by
        a translation that raised or by the caller's time limit, has its entry too: its
        proposal where admission took it, else `None`."""
        clear_plan(self.state)
        # A decline the program carries from the plan being changed keeps its reason.
        if self.prior_reasons:
            DECLINE_REASONS_SLOT.write(self.state, self.prior_reasons)
        proposed = len(self.record.proposals)
        answer: dict[str, Any] | None = None
        try:
            answer = await self._planned(args, call)
        finally:
            if len(self.record.proposals) == proposed:
                self.record.proposals.append(None if answer is None else _unadmitted(answer))
            self.record.last_refusal = None if answer is None else _refusal_code(answer)
        return answer

    def _second_plan(self, args: Mapping[str, Any]) -> dict[str, Any]:
        """Refuse a second `plan` call in one generation, recorded as a plan call that
        listed a problem. It counts toward no limit, and a replay skips it."""
        self.record.second_plans.append(len(self.record.drafts))
        self.record.drafts.append(dict(args))
        answer = self._answer([problem("", "", "one_plan_a_turn", "Send one plan call.")])
        self.record.proposals.append(_unadmitted(answer))
        return answer

    async def _planned(self, args: Mapping[str, Any], call: DraftCall) -> dict[str, Any]:
        self.record.drafts.append(dict(args))
        args = dict(args)
        if args.pop("new_question", False):
            return self._new_question(args)
        started = time.perf_counter()
        self.sent.append(SentDraft())
        proposal = await self._proposal(args)
        self.record.lowering_s += time.perf_counter() - started
        if isinstance(proposal, _PicksNotHeld):
            # The user's pick, which the server keeps and this draft cannot hold: the
            # entry ends refused once, the plan they hold kept (`end`).
            logger.error("the draft holds no room for %d of the user's picks", len(proposal.picks))
            self.record.picks_not_held = list(proposal.picks)
            self.end("refused", ProblemCode.USER_PICK_NOT_HELD.value)
            return {"outcome": "refused", "code": ProblemCode.USER_PICK_NOT_HELD.value}
        if not isinstance(proposal, Proposal):
            return self._refused(proposal)
        if self._declines_answered(proposal):
            # On a first draft no plan stays on record; on an amendment `end` puts back
            # the plan the user changed.
            clear_plan(self.state)
            self.record.refusal = DECLINED_ANSWERED_TEXT
            self.end("refused", DECLINED_ANSWERED)
            return {"outcome": "refused", "code": DECLINED_ANSWERED}
        return await self._submit(proposal, call)

    async def _submit(self, proposal: Proposal, call: DraftCall) -> dict[str, Any]:
        """Run production's proposal chain on `proposal`: admission, translation and
        compiling. A compiled plan ends the run; otherwise the answer lists the problems
        found at the stage it stopped at."""
        arguments = on_record(proposal, self.state, prior_plan=self.prior_plan)
        if isinstance(arguments, list):
            return self._refused(arguments)
        before = load_plan(self.state)
        held_reasons = DECLINE_REASONS_SLOT.read(self.state)
        # Admission reads them to judge a decline, and records the plan they belong to.
        DECLINE_REASONS_SLOT.write(self.state, self.decline_reasons)
        clear_stated_drop(self.state)
        try:
            answer = await planner_tools.propose_and_translate(
                call,
                lambda: None,
                arguments=arguments,
                translate=self.translate,
                surface=self.tools,
                stated_scope=self.stated_scope,
            )
        except BaseException:
            # Cut off in translation: the plan admission recorded is its proposal's.
            recorded = load_plan(self.state)
            if recorded is not None and recorded != before:
                self._proposed(arguments, {"outcome": Outcome.OK.value})
            raise
        if load_plan(self.state) == before:
            DECLINE_REASONS_SLOT.write(self.state, held_reasons)
        self._proposed(arguments, answer)
        if answer.get("code") == ProblemCode.COMBINATION_UNASKED.value:
            # The refusal an ask about the sum is read against, as a served turn's
            # transcript holds its response (`harness.agents.planner.call.combination_picks`).
            note_step(self.state, Step(kind="response", name=PROPOSE_PLAN, body=answer))
        outcome = answer.get("outcome")
        translation = mapping(answer.get("translation")) or {}
        note_name_referral(self.state, translation)
        if "summary" not in answer and outcome == Outcome.OK.value:
            self.sent[-1].admitted = True
            self.sent[-1].referred = bool(choices(translation))
            self.sent[-1].problems = self._naming_asks(
                with_why(
                    translation_problems(
                        translation, self.draft_ids, self._steps(), arguments=arguments
                    ),
                    answer,
                )
            )
        if (ending := self._ending(answer, call)) is not None:
            return ending
        if "summary" in answer:
            return self._compiled(answer)
        if outcome != Outcome.OK.value:
            detail = mapping(answer.get("detail")) or {}
            if detail.get("issue") == YEARS_APART_REASON:
                share = draft_step(str(detail["requirement_id"]), self.draft_ids)
                self._note_gap(share, YEARS_APART_REASON)
            return self._refused(self._admission(answer, arguments))
        self.record.translation = translation
        gap = translation.get("gap")
        if translation.get("constraint") == CompileIssueCode.SECTOR_UNDIVIDED.value:
            gap = ONE_SECTOR_REASON
        elif translation.get("constraint") == CompileIssueCode.SECTOR_UNSPLIT.value:
            gap = UNSPLIT_SECTOR_REASON
        elif (
            translation.get("kind") == ReferralKind.REQUIREMENT_UNMEETABLE.value
            and translation.get("stop_code") == HarnessCode.UNIT_NOT_SERVED.value
        ):
            gap = (mapping(translation.get("unit_refused")) or {}).get(
                "gap"
            ) or Gap.UNIT_NOT_AVAILABLE.value
        if gap:
            requirement_id = str(translation.get("requirement_id") or "")
            self._note_gap(draft_step(requirement_id, self.draft_ids), str(gap))
        if (gate := mapping(answer.get("submission"))) is not None:
            # The plan compiled, and the execution gate held it back.
            return self._refused(self._admission(gate, arguments))
        return self._refused(self.sent[-1].problems or self._admission(answer, arguments))

    def _steps(self) -> tuple[DraftStep, ...]:
        """The steps of the last program sent, whose asks are numbered as the plan's."""
        return self.draft.steps if self.draft is not None else ()

    def _admission(
        self, answer: Mapping[str, Any], arguments: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        """Admission's refusal `answer` of `arguments`, the last program's, as problems."""
        problems = admission_problems(
            answer,
            arguments,
            self.draft_ids,
            self._steps(),
            unkeyed=self.unkeyed,
            serves=self.serves,
        )
        return with_why(problems, answer)

    def _ending(self, answer: Mapping[str, Any], call: DraftCall) -> dict[str, Any] | None:
        """How the run ends on a `plan` call's `answer` before any problem is listed:
        asked about a stated choice Search left out (`_stated_drop`), or refused on a
        refusal that ends the entry; `None` where the answer leaves the run going."""
        dropped = load_stated_drop(self.state)
        if dropped is not None and _stated_drop_refused(answer):
            return self._stated_drop(dropped, call)
        if answer.get("code") == ProblemCode.NOTHING_TO_PLAN.value and (
            unexplained := self._unexplained()
        ):
            clear_plan(self.state)
            return self._answer(unexplained)
        closing = (
            # Every ask declined, each decline earned: no other draft answers more.
            dict(answer)
            if answer.get("code") == ProblemCode.NOTHING_TO_PLAN.value
            # A repeated, internal or out-of-budget failure: the next translation
            # stops where this one did.
            else closing_refusal(referral_of(mapping(answer.get("translation"))))
        )
        return self._closed(closing) if closing is not None else None

    def _stated_drop(self, refused: Mapping[str, Any], call: DraftCall) -> dict[str, Any]:
        """Put the question about the stated choices Search left out to the user, as
        `refused` holds it (`harness.pipeline.translation.stated_drop.note_stated_drop`), and end
        the run asked; or, where a question this turn already named the same drops, close the
        run on the readings, so no answer is asked twice."""
        readings = list(refused.get("readings") or ())
        if asked_before(self.state, refused):
            return self._closed(
                {
                    "code": ProblemCode.STATED_CHOICE_NOT_APPLIED.value,
                    "detail": {"readings": [reading["label"] for reading in readings]},
                }
            )
        assert call.call_id is not None, "every function call has an id"
        question = str(refused["question"])
        args: dict[str, Any] = {
            "message": question,
            "candidates": [],
            "options": [{"id": reading["id"], "label": reading["label"]} for reading in readings],
            "recommended_spec_id": None,
            "rationale": None,
        }
        planner_tools.hold_ask(self.state, call.call_id, args)
        note_step(self.state, Step(kind="call", call_id=call.call_id, args=args))
        note_asked(self.state, call.call_id, refused)
        self.asked = True
        self._asked(question)
        return dict(planner_tools.ASK_ACCEPTED)

    def _closed(self, refusal: dict[str, Any]) -> dict[str, Any]:
        """End the run refused on `refusal`, which ends the entry (`MinimalRun.closing`)."""
        self.record.closing = refusal
        self.end("refused", str(refusal.get("code")))
        return {"outcome": "refused", "code": refusal.get("code")}

    def _proposed(self, arguments: Mapping[str, Any], answer: Mapping[str, Any]) -> None:
        """Record what `arguments` were sent as and admission's `answer`."""
        message = answer.get("message")
        self.record.proposals.append(
            {
                "outcome": answer.get("outcome"),
                "code": answer.get("code"),
                "message": message[:600] if isinstance(message, str) else None,
                "kinds": [r["kind"] for r in arguments.get("evidence_requirements") or ()],
                "args": dict(arguments),
            }
        )

    def _new_question(self, args: Mapping[str, Any]) -> dict[str, Any]:
        """End the run as a hand-back of the change's words, or the problem with the call."""
        if raw_steps(args):
            return self._answer(
                [
                    problem(
                        "", "steps", "steps_with_new_question", "Send no steps with new_question."
                    )
                ]
            )
        if self.handed_back is None:
            return self._answer(
                [
                    problem(
                        "",
                        "new_question",
                        "no_change",
                        "No change of the user's is being planned; plan the question.",
                    )
                ]
            )
        clear_plan(self.state)
        self.record.new_question, self.record.new_question_in = self.handed_back
        self.end("new_question")
        return {"outcome": Outcome.OK.value}

    def _declines_answered(self, proposal: Proposal) -> bool:
        """Whether `proposal` declines an ask the prior plan answered."""
        asks = ASKS_SLOT.read(self.state)
        refs = [(mapping(decline) or {}).get("ask_ref") for decline in proposal.declined]
        declined = {asks[ref] for ref in refs if isinstance(ref, int) and ref < len(asks)}
        return bool(declined & self.prior_answered)

    async def _proposal(
        self, args: Mapping[str, Any]
    ) -> Proposal | list[dict[str, Any]] | _PicksNotHeld:
        """The proposal `args`, a `plan` call's arguments, lower to, its problems, or the
        user's picks it cannot hold (`_lowered`)."""
        try:
            draft = Draft.model_validate(args)
        except ValidationError as exc:
            return validation_problems(exc, args)
        draft = _prices_the_user_named(self.entry_asks.taken(self.state, draft))
        self.sent[-1].numbers = self.entry_asks.numbers
        self.draft_ids = tuple(step.id for step in draft.steps)
        self.serves = asks_served(draft)
        self.draft = self.sent[-1].draft = draft
        # Kept before anything can refuse the program (`PLANNED_SPECS_SLOT`).
        _keep_planned(self.state, _specs_read(draft))
        logger.info("plan draft %d states years: %s", len(self.record.drafts), stated_years(draft))
        draft, problems = await self._found_years(draft)
        self.sent[-1].draft = draft
        if problems:
            return problems
        draft = await self._years_moving(draft)
        self.sent[-1].draft = draft
        return self._lowered(draft)

    async def _years_moving(self, draft: Draft) -> Draft:
        """`draft` with the newest year of data that moves followed where the user's words,
        in this turn or an earlier one, name no such year (`with_unnamed_years_moving`);
        as it is where the years they name are unknown (`years_named`)."""
        await settle_stated_scope_read(self.state)
        if (named := years_named(self.state)) is None:
            return draft
        readings = Readings.from_state(self.state, plan=self.prior_plan)
        prior = None if self.prior_plan is None else load_program(self.state, self.prior_plan)
        return with_unnamed_years_moving(draft, readings, named, prior)

    def _refused(self, problems: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """The answer to a program refused on `problems` (`_answer`), each naming the asks
        its step serves, and the draft's unexplained declines (`_unexplained`)."""
        self.sent[-1].problems = self._naming_asks(problems)
        unexplained = self._unexplained()
        room = MAX_PROBLEMS - len(unexplained)
        return self._answer([*self.sent[-1].problems[:room], *unexplained])

    def _unexplained(self) -> list[dict[str, Any]]:
        """The problem naming each ask the last draft declines for a reason no code states
        and no answer of the run has asked about, where the model has a `plan` call left to
        answer it with; the same decline sent again stands."""
        calls = len(self.record.drafts) - len(self.record.second_plans)
        draft = self.sent[-1].draft
        if (
            draft is None
            or calls >= MAX_PLAN_CALLS
            or len(self.record.generations) >= MAX_GENERATIONS
        ):
            return []
        readings = Readings.from_state(self.state, plan=self.prior_plan)
        asks = sorted({*unexplained_declines(draft, readings)} - self.questioned)
        if not asks:
            return []
        self.questioned.update(asks)
        return [
            problem(
                "",
                "declined",
                DECLINE_UNEXPLAINED,
                "",
                remedy=_DECLINE_UNEXPLAINED_TEXT,
                asks=asks,
            )
        ]

    def _naming_asks(self, problems: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """`problems`, each with the asks its step serves where it names none."""
        return [
            each | {"asks": list(asks)}
            if "asks" not in each and (asks := self.serves.get(each["step"]))
            else each
            for each in problems
        ]

    def _answer(self, problems: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """The answer listing `problems`, the first `MAX_PROBLEMS` of them; a dropped
        pick it lists is warned of once the model reads it (`warn`)."""
        answer = problems_answer(as_briefed(problems, self.entry_asks.numbers))
        self.record.problems.update(problem["code"] for problem in answer["problems"])
        # A problem's `say`, the id of a step and the name of a key are words that can
        # quote the user's question.
        logger.info(
            "plan draft %d rejected: %s",
            len(self.record.drafts),
            ", ".join(
                f"{said['code']} at {problem_place(said, self.record.drafts)}"
                for said in answer["problems"]
            ),
        )
        self.record.answers.append(answer["problems"])
        for said in answer["problems"]:
            if said["code"] == "picked_step_dropped":
                # The one-total problem names the step's pick, the left-out one its id.
                slot = (
                    PICKS_WARNED_ONE_TOTAL_SLOT if said["field"] == "picked" else PICKS_WARNED_SLOT
                )
                self.warning.setdefault(slot, set()).add(str(said["step"]))
        return answer

    def _lowered(self, draft: Draft) -> Proposal | list[dict[str, Any]] | _PicksNotHeld:
        """`draft` lowered (`lowered_draft`), or, on an entry the user's words did not
        open, the user's picks of a share denominator on a share it makes a share of
        one total (`scope_picks_not_held`), which no such draft may drop."""
        readings = Readings.from_state(self.state, plan=self.prior_plan)
        # The user's words on an amendment replace a pick (`carried_picks`); a draft
        # the model makes on its own does not.
        unheld = (
            scope_picks_not_held(draft, self.prior_program, readings)
            if self.kind != "amendment"
            else []
        )
        if unheld:
            return _PicksNotHeld(tuple(unheld))
        found, server_set, lowered_from = lowered_draft(
            draft,
            self.state,
            prior_program=self.prior_program,
            prior_plan=self.prior_plan,
            kind=self.kind,
        )
        self.record.server_set += server_set
        self.sent[-1].draft = lowered_from
        if server_set:
            logger.info(
                "plan draft %d: the server set %s",
                len(self.record.drafts),
                ", ".join(
                    f"{one['code']} at {problem_place(one, self.record.drafts)}"
                    for one in server_set
                ),
            )
        if not isinstance(found, Lowered):
            if any(said["code"] == LAST_NOT_SHARED for said in found):
                for share in shares_apart(draft, readings):
                    self._note_gap(share, YEARS_APART_REASON)
            return found
        logger.info(
            "plan draft %d reads years: %s",
            len(self.record.drafts),
            lowered_years(found.proposal.evidence_requirements),
        )
        self.program = lowered_from
        self.unkeyed = found.unkeyed
        self.decline_reasons = found.reasons
        self._log_unexplained_declines()
        return found.proposal

    def _log_unexplained_declines(self) -> None:
        """Warn of each ask the draft declines for no reason a code states, with the
        codes of the problems the draft before it was refused for, which the model declined
        it over: a problem's words can quote the user. The issue behind a
        `requirement_unmeetable` is logged by its code as translation refers it
        (`harness.agents.planner.translate.repairs`)."""
        asks = [ask for ask, reason in self.decline_reasons.items() if reason == UNSTATED_REASON]
        if not asks:
            return
        before = self.record.answers[-1] if self.record.answers else []
        logger.warning(
            "the planner declined asks %s with no code that explains it; the draft before was "
            "refused for: %s",
            sorted(asks),
            ", ".join(said["code"] for said in before) or "nothing",
        )

    def _note_gap(self, step_id: str, gap: str) -> None:
        """Record why Search gave no series the read `step_id` of the last program can use, or
        why the share or ratio `step_id` was refused, by each ask that rests on it, for the
        decline a later program makes of the ask."""
        asks = self.serves.get(step_id, ())
        READ_GAPS_SLOT.write(self.state, READ_GAPS_SLOT.read(self.state) | dict.fromkeys(asks, gap))

    async def _found_years(self, draft: Draft) -> tuple[Draft, list[dict[str, Any]]]:
        """`draft` with the years of each read no reading serves and that leaves an
        end open taken from Search (`takes_searched_years`, `with_window`), or the
        problems where the read lowers to no dataset requirement (`bad_field`, as
        `search_part` refuses it) or Search gives none, by why (`no_data_found`, else
        the `common.mcp.search_gap.Gap`), each with why as the user reads it (`USER_WHY`)."""
        steps: list[DraftStep] = []
        problems: list[dict[str, Any]] = []
        # An ask this draft answers again has no gap but the ones its own reads meet. A share
        # refused for its years is still what the ask is for where the draft answers by any
        # other step, so its reason stands until a draft states a share of two amounts again.
        tried = {ask for step in draft.steps for ask in step.ask}
        shared = {
            ask
            for step in draft.steps
            if step.op is Op.SHARE_OF
            for ask in self.serves.get(step.id, ())
        }
        # The numbers left-out asks take change from one draft to the next.
        own = range(len(self.entry_asks.asks))
        gaps = {
            ask: gap
            for ask, gap in READ_GAPS_SLOT.read(self.state).items()
            if ask in own and ask not in (shared if gap == YEARS_APART_REASON else tried)
        }
        READ_GAPS_SLOT.write(self.state, gaps)
        parts: dict[int, Mapping[str, Any]] = {}
        refused: dict[int, list[dict[str, Any]]] = {}
        for index, step in enumerate(draft.steps):
            if not takes_searched_years(step):
                continue
            try:
                parts[index] = search_part(step)
            except ValidationError as exc:
                refused[index] = requirement_problems(exc, step.id)
        windows = await run_together(self._searched_window(part) for part in parts.values())
        found = dict(zip(parts, windows, strict=True))
        for index, step in enumerate(draft.steps):
            problems += refused.get(index, ())
            window = found.get(index)
            if isinstance(window, _NoYears):
                problems.append(window.problem(step.id))
                self._note_gap(step.id, window.gap.value)
            steps.append(with_window(step, window) if isinstance(window, tuple) else step)
        return draft.model_copy(update={"steps": tuple(steps)}), problems

    async def _searched_window(self, part: Mapping[str, Any]) -> tuple[int, int] | _NoYears:
        """The years Search finds for `part`, the `/v2` answer's first part's served years
        (`served_years`), or why it gives none: `answered_gap`, or the call that failed. A
        search that runs out of time is made twice (`search_within_entry`)."""
        try:
            answer = await search_within_entry(self.tools, {"parts": [part]})
        except ToolSurfaceUnavailableError:
            return _NoYears(kind=ReferralKind.DISCOVERY_UNAVAILABLE)
        v2_answer = (answer.meta or {}).get(SEARCH_ANSWER_META_KEY)
        if answer.is_error and refusal_retryable(answer):
            return _NoYears(kind=ReferralKind.DISCOVERY_UNAVAILABLE)
        if answer.is_error or not isinstance(v2_answer, Mapping):
            return _NoYears(kind=ReferralKind.SEARCH_REFUSED)
        parts = v2_answer.get("parts")
        first = parts[0] if isinstance(parts, list) and parts else None
        if not isinstance(first, Mapping):
            return _NoYears()
        found = first.get("status") in ("definite", "candidates")
        none = _NoYears(unsettled=True) if found else _NoYears(answered_gap(v2_answer, first))
        return served_years(first) or none

    async def _get_skill(self, args: Mapping[str, Any], generation: int) -> dict[str, Any]:
        arguments = {key: value for key, value in args.items() if value is not None}
        try:
            stated = GetSkillArguments.model_validate(arguments)
        except ValidationError as exc:
            return self._answer(validation_problems(exc, arguments))
        page = await read_skill_page(self.tools, stated.model_dump(exclude_none=True))
        self.record.skill_reads.append(
            SkillRead(
                skill_id=str(arguments.get("skill_id")),
                path=arguments.get("path"),
                offset=stated.offset,
                generation=generation,
                page=page,
            )
        )
        return {"text": page}

    def _asked(self, question: str) -> None:
        self.record.asked = question
        self.end("asked")

    def _ask_user(self, args: Mapping[str, Any], call: DraftCall) -> dict[str, Any]:
        if self.asked:
            return self._answer([dict(SECOND_ASK)])
        self.asked = True
        questions = args.get("questions") or []
        if len(questions) != 1:
            return self._answer(
                [problem("", "questions", "one_question", "Ask one question at a time.")]
            )
        try:
            question = AskQuestion.model_validate(questions[0])
        except ValidationError as exc:
            return self._answer([problem("", "questions", "bad_question", str(exc)[:_SAY_CHARS])])
        candidates = [
            {"spec_id": option.spec_id, "label": option.label}
            for option in question.options
            if option.spec_id
        ]
        labels = [option.label for option in question.options if not option.spec_id]
        named = {each["spec_id"] for each in candidates}
        parties = [
            choice
            for choice in choices(self.record.translation or {})
            if choice.name is not None and named & choice.options.keys()
        ]
        if len(parties) == 1 and named <= parties[0].options.keys():
            # The nodes a name fits are offered as the server offers them, all of them and,
            # for a name a sum leaves out, all at once.
            candidates, labels = choice_question(parties[0])["candidates"], []
        answer = planner_tools.ask_user(
            call,
            lambda: self._asked(question.question),
            message=question.question,
            candidates=candidates,
            options=fixed_options(labels),
            recommended_spec_id=None,
            rationale=None,
        )
        if self.ended:
            offered = {each["spec_id"] for each in candidates}
            for choice in choices(self.record.translation or {}):
                if offered & choice.options.keys():
                    hold_sources(self.state, choice, FOUND_SOURCES_SLOT.read(self.state))
            pending = self.state[planner_tools.PENDING_ASK_STATE_KEY]
            note_step(
                self.state, Step(kind="call", call_id=pending["call_id"], args=pending["args"])
            )
            return answer
        return self._answer([tool_problem(answer)])


def _prices_the_user_named(draft: Draft) -> Draft:
    """`draft`, the unit of each read of a measure marked `model_chosen` where the user named its
    prices nowhere (`harness.pipeline.evidence.named_prices.prices_for_data`): the plan settles
    prices nobody chose (`harness.turn.price_gate.price_plan_reads`)."""
    named = prices_for_data()

    def own(step: DraftStep) -> DraftStep:
        unit = step.unit
        if step.spec is not None or unit is None:
            return step
        theirs = named is not None and named.names(unit.prices, unit.base_year)
        return step.model_copy(
            update={"unit": unit.model_copy(update={"model_chosen": not theirs})}
        )

    return draft.model_copy(update={"steps": tuple(map(own, draft.steps))})


def _stated_drop_refused(answer: Mapping[str, Any]) -> bool:
    """Whether a `plan` call's `answer` is the refusal of a search answer that left out
    a choice its words state: admission's or translation's, a referral stopping on
    that code."""
    code = ProblemCode.STATED_CHOICE_NOT_APPLIED.value
    translation = mapping(answer.get("translation")) or {}
    return answer.get("code") == code or translation.get("stop_code") == code


def _refusal_code(answer: Mapping[str, Any]) -> str | None:
    """The code a `plan` call's `answer` refused it on: its own, or its first
    problem's, whether lowering, admission, translation or compiling listed it."""
    if isinstance(code := answer.get("code"), str):
        return code
    problems = answer.get("problems")
    first = problems[0] if isinstance(problems, list) and problems else None
    code = first.get("code") if isinstance(first, Mapping) else None
    return code if isinstance(code, str) else None


def _unadmitted(answer: Mapping[str, Any]) -> dict[str, Any]:
    """The `MinimalRun.proposals` entry of a `plan` call that answered before
    admission, in the shape of a `propose_plan` call admission refused on its
    arguments: an answer listing problems is `invalid_input` on its first problem's
    code and `say`, any other answer its own outcome and code. Nothing went to
    admission, so it sent no kinds and no arguments."""
    if answer.get("outcome") == PROBLEMS:
        first = (answer.get("problems") or [{}])[0]
        outcome, code, message = Outcome.INVALID_INPUT.value, first.get("code"), first.get("say")
    else:
        outcome, code, message = answer.get("outcome"), answer.get("code"), None
    return {"outcome": outcome, "code": code, "message": message, "kinds": [], "args": {}}


def on_record(
    proposal: Proposal, state: dict[str, Any], *, prior_plan: Plan | None
) -> dict[str, Any] | list[dict[str, Any]]:
    """The `propose_plan` arguments `proposal` is sent as, with `state` readied for
    them, or the problem with it. Each program is drafted whole. A first draft goes on
    a state holding no plan. An amendment goes as a patch replacing `prior_plan`, the
    plan the user changed, so admission reads it as the plan amended: only an
    amendment of the plan on record removes an ask, and a decline carried unchanged
    from it was earned when it was recorded
    (`harness.agents.planner.submit.pins._decline_unearned`)."""
    arguments = proposal_arguments(proposal)
    PLAN_ROUNDS_SLOT.write(state, 0)
    edited_prices = plan_prices(state, prior_plan)
    if prior_plan is None and not proposal.removed_asks:
        clear_plan(state)
        return arguments
    if prior_plan is None:
        return [
            problem(
                "",
                "removed_asks",
                "no_change",
                "No change of the user's is being planned; answer or decline each ask.",
            )
        ]
    known, asks = prior_plan.asks, ASKS_SLOT.read(state)
    if len(asks) > len(known) and asks[: len(known)] == known:
        # Admission forgets the asks a plan dropped once its list changes, so a list that only
        # grew, as by a left-out ask a step now answers, states them again.
        accounted = {each["ask"] for each in arguments.get("answered") or ()} | {
            each.get("ask_ref") for each in arguments.get("declined") or ()
        }
        dropped = {*(arguments.get("removed_asks") or ()), *prior_plan.dropped_asks} - accounted
        if dropped:
            arguments["removed_asks"] = sorted(dropped)
    base = patched_whole(prior_plan)
    save_plan(state, base)
    EDITED_PRICES_SLOT.write(state, edited_prices)
    return replacing(arguments, base)


def refuse_vertex_ai(model_name: str, client: Client | None = None) -> None:
    """Refuse to build the planner when its model would call Vertex AI.

    The planner's declarations (`harness.agents.planner.prompt.declaration.declarations`) are the
    Gemini developer API's form, and Vertex AI rejects their optional `anyOf`
    schemas: `ask_user`'s option `spec_id` and question `unit_of` and `prices`, and
    `get_skill`'s `path` and `digest`. `plan` holds none.
    `harness.agents.host.adapter.PlannerAdapter` calls this with the planner's model name
    and the client it calls through.

    A `projects/...` name is refused whatever the client, since it is a Vertex
    AI resource path and the planner runs on the developer API, which serves
    no model by that name. A given client decides by its `vertexai`. With none,
    the planner builds a plain `google.genai.Client()`, whose backend the
    environment decides: `GOOGLE_GENAI_USE_ENTERPRISE` when set, else
    `GOOGLE_GENAI_USE_VERTEXAI`, each true when `true` or `1`. The rule is read
    here without building a client, since building one without an API key or
    credentials raises.

    Args:
        model_name: The Gemini model's name, as the client is sent it.
        client: The client the model calls through, or None for the one the
            planner builds.

    Raises:
        RuntimeError: The client uses Vertex AI, or the name is a Vertex AI
            resource path.
    """
    if model_name.startswith("projects/"):
        raise RuntimeError(
            f"{model_name!r} is a Vertex AI resource path, and the planner runs on the "
            "Gemini developer API, which serves no model by that name. Name the model "
            "as the developer API does (models/... or its bare name)."
        )
    if client is not None:
        vertexai = client.vertexai
    else:
        enterprise = _env_flag("GOOGLE_GENAI_USE_ENTERPRISE")
        vertexai = enterprise if enterprise is not None else _env_flag("GOOGLE_GENAI_USE_VERTEXAI")
    if vertexai:
        raise RuntimeError(
            "The planner's google-genai client uses Vertex AI, which rejects the "
            "planner's tool declarations. Run the planner on a Gemini developer API "
            "key (GOOGLE_API_KEY): give a client built without vertexai, or name the "
            "model without a projects/ path and unset GOOGLE_GENAI_USE_ENTERPRISE and "
            "GOOGLE_GENAI_USE_VERTEXAI."
        )


def _env_flag(name: str) -> bool | None:
    """The environment variable `name` read as google-genai reads a flag.

    `true` or `1`, in any case, is true. Any other value is false, and an unset
    variable gives `None`.
    """
    value = os.environ.get(name)
    return None if value is None else value.lower() in ("true", "1")


__all__ = [
    "DECLINED_ANSWERED",
    "DECLINED_ANSWERED_TEXT",
    "MAX_GENERATIONS",
    "MAX_PLAN_CALLS",
    "NO_CALL_NUDGE",
    "PLAN_CALLS_SPENT",
    "DraftCall",
    "Generation",
    "MinimalRun",
    "SkillRead",
    "on_record",
    "refuse_vertex_ai",
    "run_minimal_planner",
]
